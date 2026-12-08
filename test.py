from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from constants import task_spec_for_dataset, task_spec_from_datasets
from data import StandardImageDataset, get_transforms, load_annotations, load_config, use_pin_memory
from metrics import compute_metrics
from model import OursModel, ZeroShotCLIPModel
from outputs import ensure_output_layout, glob_checkpoint_paths, result_path

FAIRNESS_METRICS = ("Delta_EO", "Delta_EOD", "Delta_EO_weighted", "Delta_EOD_weighted")
EVAL_MODELS = ("ours", "zero_shot")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dataset", default=None, help="Source dataset for ours.")
    parser.add_argument("--target_dataset", default=None, help="Target dataset for ours.")
    parser.add_argument("--dataset", default=None, help="Dataset for zero-shot evaluation on its own test split.")
    parser.add_argument(
        "--eval_model",
        default="ours",
        choices=EVAL_MODELS,
        help="Evaluation model: trained ours checkpoint or teacher zero-shot.",
    )
    parser.add_argument("--checkpoint_path", default=None, help="Checkpoint path for ours.")
    return parser.parse_args()


def get_device(cfg: Dict) -> torch.device:
    requested = str(cfg["device"]).lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def wrap_data_parallel(model: torch.nn.Module) -> torch.nn.Module:
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        return torch.nn.DataParallel(model)
    return model


def overall_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def select_report_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    report = {"overall_accuracy": float(metrics["overall_accuracy"])}
    for metric_name in FAIRNESS_METRICS:
        report[metric_name] = float(metrics[metric_name])
    return report


@torch.no_grad()
def evaluate_loader(model, loader, device, cfg: Dict):
    spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])
    model.eval()
    all_logits = []
    all_labels = []
    all_groups = []

    progress = tqdm(loader, desc="Evaluation", leave=False)
    for batch in progress:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        groups = batch["group"].to(device)

        if cfg["eval_model"] == "ours":
            outputs = model(images, epoch=0, use_teacher=False)
        else:
            outputs = model(images)
        all_logits.append(outputs["logits"].cpu())
        all_labels.append(labels.cpu())
        all_groups.append(groups.cpu())
        progress.set_postfix(processed=len(all_labels))

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    groups = torch.cat(all_groups, dim=0)
    metrics = compute_metrics(
        logits, labels, groups, spec["num_classes"], num_groups=len(spec["group_names"])
    )
    metrics["overall_accuracy"] = overall_accuracy(logits, labels)
    return select_report_metrics(metrics)


def build_eval_model(cfg: Dict, device: torch.device):
    if cfg["eval_model"] == "ours":
        eval_cfg = dict(cfg)
        eval_cfg["inference_only"] = True
        return wrap_data_parallel(OursModel(eval_cfg, device).to(device))
    if cfg["eval_model"] == "zero_shot":
        return wrap_data_parallel(ZeroShotCLIPModel(cfg, device).to(device))
    raise ValueError(f"Unsupported eval model: {cfg['eval_model']}")


def load_checkpoint(model, checkpoint_path: str, device: torch.device):
    state = torch.load(checkpoint_path, map_location=device)
    state_dict = state["model_state_dict"]
    model_is_parallel = isinstance(model, torch.nn.DataParallel)
    has_module_prefix = any(key.startswith("module.") for key in state_dict)

    if model_is_parallel and not has_module_prefix:
        state_dict = {f"module.{key}": value for key, value in state_dict.items()}
    elif not model_is_parallel and has_module_prefix:
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    model_state = model.state_dict()
    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and model_state[key].shape == value.shape
    }
    model.load_state_dict(filtered_state_dict, strict=False)
    return state


def resolve_opt_checkpoint_path(output_dirs: Dict[str, str], source_dataset: str, target_dataset: str) -> str:
    matches = glob_checkpoint_paths(output_dirs, f"ours_{source_dataset}_to_{target_dataset}_lambda_*_opt.pt")
    if not matches:
        matches = glob_checkpoint_paths(output_dirs, f"ours_{target_dataset}_lambda_*_opt.pt")
    if not matches:
        raise FileNotFoundError(
            f"Could not find an optimal checkpoint for target dataset '{target_dataset}' in {output_dirs['checkpoints']}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple optimal checkpoints for target dataset '{target_dataset}': {matches}"
        )
    return matches[0]


def build_single_test_loader(cfg: Dict, dataset_name: str) -> DataLoader:
    dataframe = load_annotations(cfg, dataset_name)
    test_df = dataframe[dataframe["split"] == "test"].reset_index(drop=True)
    if len(test_df) == 0:
        raise ValueError(f"Test split is empty for dataset '{dataset_name}'.")

    dataset = StandardImageDataset(test_df, get_transforms(cfg)["eval"])
    return DataLoader(
        dataset,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        pin_memory=use_pin_memory(cfg),
    )


def main():
    args = parse_args()
    cfg = load_config("config.yaml")
    cfg["eval_model"] = args.eval_model
    cfg["utility_metric"] = "overall_accuracy"
    print("Loading dataloaders...")
    device = get_device(cfg)
    print(f"Using device: {device}")
    output_dirs = ensure_output_layout(cfg)

    if cfg["eval_model"] == "zero_shot":
        if args.dataset is None:
            raise ValueError("Provide --dataset when --eval_model zero_shot.")
        cfg["source_dataset"] = args.dataset
        cfg["target_dataset"] = args.dataset
        spec = task_spec_for_dataset(args.dataset)
        print(f"Evaluating zero_shot for task={spec['task']} on dataset={args.dataset}")
        test_loader = build_single_test_loader(cfg, args.dataset)
    else:
        if args.source_dataset is None or args.target_dataset is None:
            raise ValueError("Provide --source_dataset and --target_dataset when --eval_model ours.")
        cfg["source_dataset"] = args.source_dataset
        cfg["target_dataset"] = args.target_dataset
        cfg["method"] = "ours"
        spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])
        print(
            f"Evaluating ours for task={spec['task']} "
            f"with source={cfg['source_dataset']} target={cfg['target_dataset']}"
        )
        test_loader = build_single_test_loader(cfg, args.target_dataset)

    print("Building evaluation model...")
    model = build_eval_model(cfg, device)
    if cfg["eval_model"] == "ours":
        checkpoint_path = args.checkpoint_path or resolve_opt_checkpoint_path(
            output_dirs,
            cfg["source_dataset"],
            cfg["target_dataset"],
        )
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Could not find checkpoint: {checkpoint_path}")
        print(f"Loading checkpoint: {checkpoint_path}")
        load_checkpoint(model, checkpoint_path, device)

    if cfg["eval_model"] == "zero_shot":
        print("Evaluating dataset test split...")
        test_metrics = evaluate_loader(model, test_loader, device, cfg)
        results = {"test": test_metrics}
    else:
        print("Evaluating target test split...")
        target_metrics = evaluate_loader(model, test_loader, device, cfg)
        results = {"target_test": target_metrics}

    print(json.dumps(results, indent=2))
    if cfg["eval_model"] == "zero_shot":
        print(
            f"test | overall_accuracy={results['test']['overall_accuracy']:.4f} | "
            f"Delta_EO={results['test']['Delta_EO']:.4f} | "
            f"Delta_EOD={results['test']['Delta_EOD']:.4f} | "
            f"Delta_EO_weighted={results['test']['Delta_EO_weighted']:.4f} | "
            f"Delta_EOD_weighted={results['test']['Delta_EOD_weighted']:.4f}"
        )
    else:
        print(
            f"target_test | overall_accuracy={results['target_test']['overall_accuracy']:.4f} | "
            f"Delta_EO={results['target_test']['Delta_EO']:.4f} | "
            f"Delta_EOD={results['target_test']['Delta_EOD']:.4f} | "
            f"Delta_EO_weighted={results['target_test']['Delta_EO_weighted']:.4f} | "
            f"Delta_EOD_weighted={results['target_test']['Delta_EOD_weighted']:.4f}"
        )

    if cfg["eval_model"] == "zero_shot":
        output_path = result_path(output_dirs, f"results_zero_shot_{args.dataset}_overall_accuracy.json")
    else:
        output_path = result_path(
            output_dirs,
            f"results_ours_{cfg['source_dataset']}_to_{cfg['target_dataset']}_overall_accuracy.json",
        )
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved evaluation results to: {output_path}")


if __name__ == "__main__":
    main()

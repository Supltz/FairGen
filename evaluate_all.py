from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from constants import task_spec_from_datasets
from data import StandardImageDataset, get_transforms, load_annotations, load_config, use_pin_memory
from metrics import compute_metrics
from model import OursModel
from outputs import ensure_output_layout, glob_checkpoint_paths, result_path

FAIRNESS_METRICS = ("Delta_EO", "Delta_EOD", "Delta_EO_weighted", "Delta_EOD_weighted")
AVERAGE_FAIRNESS_METRIC = "average_fairness"
DEFAULT_DIRECTIONS = (
    ("celeba", "facet"),
    ("facet", "celeba"),
    ("rafdb", "affectnet"),
    ("affectnet", "rafdb"),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dataset", default=None, help="Source dataset for one direction.")
    parser.add_argument("--target_dataset", default=None, help="Target dataset for one direction.")
    parser.add_argument(
        "--all_directions",
        action="store_true",
        help="Evaluate all default dataset directions.",
    )
    return parser.parse_args()


def resolve_directions(args) -> Tuple[Tuple[str, str], ...]:
    if args.all_directions:
        return DEFAULT_DIRECTIONS
    if args.source_dataset is None or args.target_dataset is None:
        raise ValueError("Provide --source_dataset and --target_dataset, or pass --all_directions.")
    return ((args.source_dataset, args.target_dataset),)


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


def average_fairness(metrics: Dict[str, float]) -> float:
    return float(sum(float(metrics[name]) for name in FAIRNESS_METRICS) / len(FAIRNESS_METRICS))


def select_report_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    report = {"overall_accuracy": float(metrics["overall_accuracy"])}
    for metric_name in FAIRNESS_METRICS:
        report[metric_name] = float(metrics[metric_name])
    report[AVERAGE_FAIRNESS_METRIC] = average_fairness(report)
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

        outputs = model(images, epoch=0, use_teacher=False)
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
    return select_report_metrics(metrics)


def build_eval_model(cfg: Dict, device: torch.device):
    eval_cfg = dict(cfg)
    eval_cfg["inference_only"] = True
    return wrap_data_parallel(OursModel(eval_cfg, device).to(device))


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


def checkpoint_matches_direction(checkpoint_cfg: Dict, source_dataset: str, target_dataset: str) -> bool:
    return (
        checkpoint_cfg.get("method") == "ours"
        and checkpoint_cfg.get("source_dataset") == source_dataset
        and checkpoint_cfg.get("target_dataset") == target_dataset
    )


def extract_lambda_label(checkpoint_path: str) -> str:
    filename = os.path.basename(checkpoint_path)
    prefix = "lambda_"
    suffix = ".pt"
    start = filename.index(prefix) + len(prefix)
    end = filename.rindex(suffix)
    return filename[start:end]


def lambda_value_from_label(label: str) -> float:
    return float(label.removesuffix("_opt"))


def resolve_lambda_checkpoints(output_dirs: Dict[str, str], source_dataset: str, target_dataset: str, device: torch.device) -> List[Dict]:
    candidates = [
        path for path in glob_checkpoint_paths(output_dirs, f"ours_{source_dataset}_to_{target_dataset}_lambda_*.pt")
        if not path.endswith("_opt.pt")
    ]
    if not candidates:
        candidates = [
            path for path in glob_checkpoint_paths(output_dirs, f"ours_{target_dataset}_lambda_*.pt")
            if not path.endswith("_opt.pt")
        ]

    matches = []
    for checkpoint_path in candidates:
        state = torch.load(checkpoint_path, map_location="cpu")
        checkpoint_cfg = state.get("config", {})
        if not checkpoint_matches_direction(checkpoint_cfg, source_dataset, target_dataset):
            continue
        label = extract_lambda_label(checkpoint_path)
        is_opt = label.endswith("_opt")
        matches.append(
            {
                "checkpoint_path": checkpoint_path,
                "lambda_label": label,
                "lambda": lambda_value_from_label(label),
            }
        )

    if not matches:
        raise FileNotFoundError(
            f"Could not find lambda checkpoints for direction {source_dataset}->{target_dataset} in {output_dirs['checkpoints']}."
        )
    return sorted(matches, key=lambda row: (row["lambda"], row["lambda_label"]))


def evaluate_direction(base_cfg: Dict, output_dirs: Dict[str, str], device: torch.device, source_dataset: str, target_dataset: str):
    cfg = dict(base_cfg)
    cfg["eval_model"] = "ours"
    cfg["utility_metric"] = "overall_accuracy"
    cfg["source_dataset"] = source_dataset
    cfg["target_dataset"] = target_dataset
    cfg["method"] = "ours"

    direction = f"{source_dataset}_to_{target_dataset}"
    print(f"\nEvaluating all lambda checkpoints for task direction {source_dataset} -> {target_dataset}")
    test_loader = build_single_test_loader(cfg, target_dataset)
    checkpoint_rows = resolve_lambda_checkpoints(output_dirs, source_dataset, target_dataset, device)

    results = []
    for checkpoint_row in checkpoint_rows:
        model = build_eval_model(cfg, device)
        print(f"Loading checkpoint: {checkpoint_row['checkpoint_path']}")
        state = load_checkpoint(model, checkpoint_row["checkpoint_path"], device)
        metrics = evaluate_loader(model, test_loader, device, cfg)
        result_row = {
            "lambda": checkpoint_row["lambda"],
            "lambda_label": checkpoint_row["lambda_label"],
            "checkpoint_path": checkpoint_row["checkpoint_path"],
            "best_epoch": int(state.get("epoch", -1)),
        }
        result_row.update(metrics)
        results.append(result_row)

        print(
            f"lambda={result_row['lambda_label']} | "
            f"overall_accuracy={result_row['overall_accuracy']:.4f} | "
            f"average_fairness={result_row[AVERAGE_FAIRNESS_METRIC]:.4f}"
        )
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results = sorted(results, key=lambda row: (row["lambda"], row["lambda_label"]))
    output_path = result_path(output_dirs, f"results_ours_{direction}_pareto_overall_accuracy.json")
    payload = {
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "utility_metric": "overall_accuracy",
        "fairness_metric": AVERAGE_FAIRNESS_METRIC,
        "fairness_metric_components": FAIRNESS_METRICS,
        "plot_coordinates": "overall_accuracy vs average of four fairness metrics",
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved Pareto evaluation results to: {output_path}")


def main():
    args = parse_args()
    cfg = load_config("config.yaml")
    print("Loading dataloaders...")
    device = get_device(cfg)
    print(f"Using device: {device}")
    output_dirs = ensure_output_layout(cfg)

    for source_dataset, target_dataset in resolve_directions(args):
        evaluate_direction(cfg, output_dirs, device, source_dataset, target_dataset)


if __name__ == "__main__":
    main()

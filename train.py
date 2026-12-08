from __future__ import annotations

import argparse
import math
import os
import random
import shutil
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from tqdm import tqdm

from constants import task_spec_from_datasets
from data import build_dataloaders, load_config
from metrics import compute_metrics
from model import OursModel, conditional_hsic
from outputs import checkpoint_path, ensure_output_layout, glob_checkpoint_paths

FAIRNESS_METRICS = ("Delta_EO", "Delta_EOD", "Delta_EO_weighted", "Delta_EOD_weighted")
TEACHER_CACHE_DIR = os.environ.get("FAIRGEN_TEACHER_CACHE_DIR", "./teacher_cache")
LAMBDA_WARMUP_BATCHES = 30
LAMBDA_EPS = 1e-8
LAMBDA_MULTIPLIERS = (1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 3e1, 1e2, 3e2)
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_MIN_LR = 1e-5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dataset", required=True, help="Source dataset.")
    parser.add_argument("--target_dataset", required=True, help="Target dataset.")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def build_model(cfg: Dict, device: torch.device):
    return wrap_data_parallel(OursModel(cfg, device).to(device))


def build_optimizer(cfg: Dict, model: torch.nn.Module):
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer):
    return LocalResetLRScheduler(
        optimizer=optimizer,
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
        min_lr=LR_SCHEDULER_MIN_LR,
    )


class LocalResetLRScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer, factor: float, patience: int, min_lr: float):
        self.optimizer = optimizer
        self.factor = float(factor)
        self.patience = int(patience)
        self.min_lr = float(min_lr)
        self.best_metric = float("inf")
        self.bad_epochs = 0

    def step(self, metric: float) -> bool:
        metric = float(metric)
        if metric < self.best_metric:
            self.best_metric = metric
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        if self.bad_epochs < self.patience:
            return False

        lr_changed = False
        for param_group in self.optimizer.param_groups:
            old_lr = float(param_group["lr"])
            new_lr = max(self.min_lr, old_lr * self.factor)
            if new_lr < old_lr:
                param_group["lr"] = new_lr
                lr_changed = True

        self.bad_epochs = 0
        self.best_metric = metric
        return lr_changed

    def state_dict(self) -> Dict[str, float]:
        return {
            "factor": self.factor,
            "patience": self.patience,
            "min_lr": self.min_lr,
            "best_metric": self.best_metric,
            "bad_epochs": self.bad_epochs,
        }


def build_class_weights(loader, num_classes: int, device: torch.device) -> torch.Tensor:
    dataframe = loader.dataset.dataframe
    label_counts = torch.bincount(
        torch.tensor(dataframe["label"].to_numpy(), dtype=torch.long),
        minlength=num_classes,
    ).float()
    safe_counts = label_counts.clamp_min(1.0)
    weights = label_counts.sum() / (num_classes * safe_counts)
    return weights.to(device)


def select_report_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    report = {"overall_accuracy": float(metrics["overall_accuracy"])}
    for metric_name in FAIRNESS_METRICS:
        report[metric_name] = float(metrics[metric_name])
    return report


@torch.no_grad()
def evaluate(model, loader, device, cfg: Dict, lambda_value: float, class_weights: torch.Tensor):
    spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])
    model.eval()
    all_logits = []
    all_labels = []
    all_groups = []
    running_val_loss = 0.0

    progress = tqdm(loader, desc="Validation", leave=False)
    for batch in progress:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        groups = batch["group"].to(device)

        outputs = model(images, epoch=0, use_teacher=False)
        ce_loss = F.cross_entropy(outputs["logits"], labels, weight=class_weights)
        fair_loss = conditional_hsic(outputs["features"], labels, groups)
        val_loss = ce_loss + lambda_value * fair_loss

        running_val_loss += float(val_loss.item())
        progress.set_postfix(val_loss=f"{val_loss.item():.4f}")
        all_logits.append(outputs["logits"].cpu())
        all_labels.append(labels.cpu())
        all_groups.append(groups.cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    groups = torch.cat(all_groups, dim=0)
    metrics = compute_metrics(
        logits, labels, groups, spec["num_classes"], num_groups=len(spec["group_names"])
    )
    metrics["val_loss"] = running_val_loss / max(len(loader), 1)
    return metrics


def utopia_distance(metrics: Dict[str, float]) -> float:
    utility = float(metrics["overall_accuracy"])
    distances = [
        float(np.sqrt((1.0 - utility) ** 2 + float(metrics[fairness_metric]) ** 2))
        for fairness_metric in FAIRNESS_METRICS
    ]
    return float(np.mean(distances))


def fairness_summary(metrics: Dict[str, float]) -> float:
    return float(sum(float(metrics[metric_name]) for metric_name in FAIRNESS_METRICS) / len(FAIRNESS_METRICS))


def dataset_direction(cfg: Dict) -> str:
    return f"{cfg['source_dataset']}_to_{cfg['target_dataset']}"


def lambda_label(lambda_value: float) -> str:
    return f"{lambda_value:.3e}".replace("+", "")


def checkpoint_stem(cfg: Dict, lambda_value: float) -> str:
    return f"ours_{dataset_direction(cfg)}_lambda_{lambda_label(lambda_value)}"


def build_wandb_run_name(spec: Dict, direction: str, lambda_value: float) -> str:
    return (
        f"ours_{spec['task']}_{direction}_"
        f"lambda_{lambda_label(lambda_value)}_overall_accuracy_seed42"
    )


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    cfg: Dict,
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
            "config": cfg,
        },
        path,
    )


def load_teacher_cache(dataset_name: str) -> tuple[torch.Tensor, Dict[str, int]]:
    cache_path = os.path.join(TEACHER_CACHE_DIR, f"{dataset_name}_train.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Missing teacher cache for dataset '{dataset_name}': {cache_path}. "
            "Run python cache_teacher_features.py first."
        )

    cache = torch.load(cache_path, map_location="cpu")
    features = cache["features"].float()
    sample_ids = [str(sample_id) for sample_id in cache["sample_ids"]]
    index_by_sample_id = {sample_id: idx for idx, sample_id in enumerate(sample_ids)}
    return features, index_by_sample_id


def gather_teacher_features(
    batch_sample_ids,
    cached_features: torch.Tensor,
    index_by_sample_id: Dict[str, int],
    device: torch.device,
) -> torch.Tensor:
    missing_ids = [str(sample_id) for sample_id in batch_sample_ids if str(sample_id) not in index_by_sample_id]
    if missing_ids:
        preview = ", ".join(missing_ids[:5])
        raise KeyError(f"Missing cached teacher features for sample_id(s): {preview}")

    indices = [index_by_sample_id[str(sample_id)] for sample_id in batch_sample_ids]
    return cached_features[indices].to(device, non_blocking=True)


def grad_l2_norm(loss: torch.Tensor, params, retain_graph: bool) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is None:
            continue
        total += float(torch.sum(grad.detach() ** 2).item())
    return float(math.sqrt(total))


def estimate_lambda_candidates(cfg: Dict, device: torch.device, loaders, cached_teacher_features, teacher_index):
    print(f"Estimating lambda_ref from the first {LAMBDA_WARMUP_BATCHES} training minibatches...")
    set_seed(42)
    model = build_model(cfg, device)
    encoder_params = tuple(param for param in unwrap_model(model).encoder.parameters() if param.requires_grad)
    class_weights = build_class_weights(loaders["source_train"], task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])["num_classes"], device)
    g_erm_values = []
    g_fair_values = []

    model.train()
    progress = tqdm(loaders["source_train"], total=LAMBDA_WARMUP_BATCHES, desc="Lambda Warmup", leave=False)
    for batch_index, batch in enumerate(progress, start=1):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        groups = batch["group"].to(device)
        teacher_features = gather_teacher_features(batch["sample_id"], cached_teacher_features, teacher_index, device)

        outputs = model(images, epoch=0, use_teacher=True, teacher_features=teacher_features)
        ce_loss = F.cross_entropy(outputs["logits"], labels, weight=class_weights)
        fair_loss = conditional_hsic(outputs["features"], labels, groups)

        g_erm_values.append(grad_l2_norm(ce_loss, encoder_params, retain_graph=True))
        g_fair_values.append(grad_l2_norm(fair_loss, encoder_params, retain_graph=False))
        progress.set_postfix(g_erm=f"{g_erm_values[-1]:.4f}", g_fair=f"{g_fair_values[-1]:.4f}")

        if batch_index >= LAMBDA_WARMUP_BATCHES:
            break

    if not g_erm_values:
        raise RuntimeError("Could not estimate lambda_ref because no warm-up minibatches were available.")

    median_g_erm = float(np.median(g_erm_values))
    median_g_fair = float(np.median(g_fair_values)) if g_fair_values else 0.0
    lambda_ref = median_g_erm / max(median_g_fair, LAMBDA_EPS)
    lambda_candidates = [lambda_ref * multiplier for multiplier in LAMBDA_MULTIPLIERS]
    print(
        f"Estimated lambda_ref={lambda_ref:.6e} "
        f"(median_g_erm={median_g_erm:.6e}, median_g_fair={median_g_fair:.6e})"
    )
    print("Lambda candidates:", ", ".join(lambda_label(value) for value in lambda_candidates))
    return lambda_ref, lambda_candidates


def train_for_lambda(
    cfg: Dict,
    spec: Dict,
    device: torch.device,
    loaders,
    cached_teacher_features: torch.Tensor,
    teacher_index: Dict[str, int],
    lambda_value: float,
    output_dirs: Dict[str, str],
):
    set_seed(42)
    model = build_model(cfg, device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(optimizer)
    patience = int(cfg["patience"])
    direction = dataset_direction(cfg)
    label = lambda_label(lambda_value)
    checkpoint_path_value = checkpoint_path(output_dirs, f"{checkpoint_stem(cfg, lambda_value)}.pt")
    class_weights = build_class_weights(loaders["source_train"], spec["num_classes"], device)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_epoch = 0
    best_val_metrics = None

    print(f"Training lambda={label} for direction={direction}")
    wandb.init(
        project=cfg["wandb_project"],
        name=build_wandb_run_name(spec, direction, lambda_value),
        group=f"ours_{spec['task']}_{direction}_lambda_search_overall_accuracy_seed42",
        reinit=True,
        config={
            **cfg,
            "utility_metric": "overall_accuracy",
            "seed": 42,
            "lambda_search": True,
            "lambda": lambda_value,
            "lambda_label": label,
        },
    )
    wandb.config.update({"num_gpus": torch.cuda.device_count()}, allow_val_change=True)

    for epoch in range(1, int(cfg["epochs"]) + 1):
        print(f"Starting epoch {epoch}/{int(cfg['epochs'])} for lambda={label}")
        model.train()
        running_loss = 0.0
        train_logits = []
        train_labels = []
        train_groups = []

        train_progress = tqdm(loaders["source_train"], desc=f"Train {label} Epoch {epoch}", leave=False)
        for batch in train_progress:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            groups = batch["group"].to(device)
            teacher_features = gather_teacher_features(
                batch["sample_id"],
                cached_teacher_features,
                teacher_index,
                device,
            )

            optimizer.zero_grad()
            outputs = model(images, epoch=epoch, use_teacher=True, teacher_features=teacher_features)
            ce_loss = F.cross_entropy(outputs["logits"], labels, weight=class_weights)
            fair_loss = conditional_hsic(outputs["features"], labels, groups)
            loss = ce_loss + lambda_value * fair_loss
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            train_logits.append(outputs["logits"].detach().cpu())
            train_labels.append(labels.detach().cpu())
            train_groups.append(groups.detach().cpu())

        train_logits_tensor = torch.cat(train_logits, dim=0)
        train_labels_tensor = torch.cat(train_labels, dim=0)
        train_groups_tensor = torch.cat(train_groups, dim=0)
        spec_metrics = compute_metrics(
            train_logits_tensor,
            train_labels_tensor,
            train_groups_tensor,
            spec["num_classes"],
            num_groups=len(spec["group_names"]),
        )
        train_overall_accuracy = float(spec_metrics["overall_accuracy"])

        print(f"Running validation for lambda={label}...")
        val_metrics = evaluate(model, loaders["source_val"], device, cfg, lambda_value, class_weights)
        reported_val_metrics = select_report_metrics(val_metrics)
        val_utopia_distance = utopia_distance(val_metrics)

        epoch_row = {
            "train_loss": running_loss / max(len(loaders["source_train"]), 1),
            "train_overall_accuracy": train_overall_accuracy,
            "val_loss": float(val_metrics["val_loss"]),
            "val_overall_accuracy": reported_val_metrics["overall_accuracy"],
            "val_utopia_distance": val_utopia_distance,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        for class_id in range(spec["num_classes"]):
            epoch_row[f"train_acc_class_{class_id}"] = float(spec_metrics[f"acc_class_{class_id}"])
            epoch_row[f"val_acc_class_{class_id}"] = float(val_metrics[f"acc_class_{class_id}"])
        wandb.log(epoch_row)

        if epoch_row["val_loss"] < best_val_loss:
            best_val_loss = epoch_row["val_loss"]
            epochs_without_improvement = 0
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            save_checkpoint(checkpoint_path_value, model, optimizer, scheduler, epoch, val_metrics, cfg)
        else:
            epochs_without_improvement += 1

        lr_changed = scheduler.step(epoch_row["val_loss"])
        if lr_changed:
            epochs_without_improvement = 0

        print(
            f"lambda={label} | epoch={epoch:03d} | "
            f"train_loss={epoch_row['train_loss']:.4f} | "
            f"train_overall_accuracy={epoch_row['train_overall_accuracy']:.4f} | "
            f"val_loss={epoch_row['val_loss']:.4f} | "
            f"val_overall_accuracy={reported_val_metrics['overall_accuracy']:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6g}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered for lambda={label} at epoch {epoch}.")
            break

    if best_val_metrics is None:
        wandb.finish()
        raise RuntimeError(f"No validation metrics were recorded for lambda={label}.")

    wandb.summary["best_epoch"] = best_epoch
    wandb.summary["best_val_loss"] = best_val_loss
    wandb.summary["best_overall_accuracy"] = float(best_val_metrics["overall_accuracy"])
    wandb.summary["best_phi"] = fairness_summary(best_val_metrics)
    wandb.summary["best_utopia_distance"] = utopia_distance(best_val_metrics)
    wandb.summary["checkpoint_path"] = checkpoint_path_value
    wandb.summary["final_lr"] = float(optimizer.param_groups[0]["lr"])
    wandb.finish()

    return {
        "lambda": lambda_value,
        "lambda_label": label,
        "checkpoint_path": checkpoint_path_value,
        "best_epoch": best_epoch,
        "metrics": best_val_metrics,
        "val_loss": float(best_val_metrics["val_loss"]),
        "overall_accuracy": float(best_val_metrics["overall_accuracy"]),
        "phi": fairness_summary(best_val_metrics),
    }


def dominates(candidate_a: Dict, candidate_b: Dict) -> bool:
    utility_a = candidate_a["overall_accuracy"]
    utility_b = candidate_b["overall_accuracy"]
    fairness_a = candidate_a["phi"]
    fairness_b = candidate_b["phi"]
    return (
        utility_a >= utility_b
        and fairness_a <= fairness_b
        and (utility_a > utility_b or fairness_a < fairness_b)
    )


def pareto_candidates(candidates: list[Dict]) -> list[Dict]:
    pareto = []
    for candidate in candidates:
        if any(dominates(other, candidate) for other in candidates if other is not candidate):
            continue
        pareto.append(candidate)
    return pareto


def select_optimal_candidate(candidates: list[Dict]) -> Dict:
    pareto = pareto_candidates(candidates)
    utility_values = [candidate["overall_accuracy"] for candidate in pareto]
    fairness_values = [candidate["phi"] for candidate in pareto]

    u_min = min(utility_values)
    u_max = max(utility_values)
    phi_min = min(fairness_values)
    phi_max = max(fairness_values)

    best_candidate = None
    best_distance = float("inf")
    for candidate in pareto:
        utility_norm = (
            1.0 if u_max <= u_min else float((candidate["overall_accuracy"] - u_min) / (u_max - u_min))
        )
        fairness_norm = (
            0.0 if phi_max <= phi_min else float((candidate["phi"] - phi_min) / (phi_max - phi_min))
        )
        distance = float(math.sqrt((1.0 - utility_norm) ** 2 + fairness_norm ** 2))
        candidate["pareto_distance"] = distance
        if distance < best_distance:
            best_distance = distance
            best_candidate = candidate

    if best_candidate is None:
        raise RuntimeError("Could not select an optimal lambda from the Pareto set.")
    return best_candidate


def cleanup_old_opt_checkpoint(output_dirs: Dict[str, str], target_dataset: str):
    for path in glob_checkpoint_paths(output_dirs, f"ours_*_to_{target_dataset}_lambda_*_opt.pt"):
        os.remove(path)
    for path in glob_checkpoint_paths(output_dirs, f"ours_{target_dataset}_lambda_*_opt.pt"):
        os.remove(path)


def mark_optimal_checkpoint(output_dirs: Dict[str, str], target_dataset: str, candidate: Dict) -> str:
    cleanup_old_opt_checkpoint(output_dirs, target_dataset)
    opt_path = candidate["checkpoint_path"].removesuffix(".pt") + "_opt.pt"
    shutil.copy2(candidate["checkpoint_path"], opt_path)
    return opt_path


def main():
    args = parse_args()
    cfg = load_config("config.yaml")
    cfg["source_dataset"] = args.source_dataset
    cfg["target_dataset"] = args.target_dataset
    cfg["method"] = "ours"
    spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])

    set_seed(42)
    print("Loading dataloaders...")
    device = get_device(cfg)
    loaders = build_dataloaders(cfg)
    print(f"Using device: {device}")
    print(f"Loading cached teacher features for {cfg['source_dataset']} train split...")
    cached_teacher_features, teacher_index = load_teacher_cache(cfg["source_dataset"])
    print(f"Loaded {cached_teacher_features.shape[0]} cached teacher features.")

    output_dirs = ensure_output_layout(cfg)
    print(
        f"Training ours for task={spec['task']} "
        f"with source={cfg['source_dataset']} target={cfg['target_dataset']}"
    )
    print(f"Outputs will be saved in: {output_dirs['root']}")

    _, lambda_candidates = estimate_lambda_candidates(
        cfg,
        device,
        loaders,
        cached_teacher_features,
        teacher_index,
    )

    candidate_results = []
    for lambda_value in lambda_candidates:
        candidate_result = train_for_lambda(
            cfg,
            spec,
            device,
            loaders,
            cached_teacher_features,
            teacher_index,
            lambda_value,
            output_dirs,
        )
        candidate_results.append(candidate_result)

    optimal_candidate = select_optimal_candidate(candidate_results)
    opt_checkpoint_path = mark_optimal_checkpoint(output_dirs, cfg["target_dataset"], optimal_candidate)

    print("Completed lambda search.")
    for candidate in candidate_results:
        print(
            f"lambda={candidate['lambda_label']} | "
            f"val_loss={candidate['val_loss']:.4f} | "
            f"overall_accuracy={candidate['overall_accuracy']:.4f} | "
            f"phi={candidate['phi']:.4f} | "
            f"checkpoint={candidate['checkpoint_path']}"
        )

    print(
        f"Selected optimal lambda={optimal_candidate['lambda_label']} "
        f"with overall_accuracy={optimal_candidate['overall_accuracy']:.4f}, "
        f"phi={optimal_candidate['phi']:.4f}, "
        f"pareto_distance={optimal_candidate['pareto_distance']:.4f}"
    )
    print(f"Optimal checkpoint: {opt_checkpoint_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()

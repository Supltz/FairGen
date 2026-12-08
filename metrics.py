from __future__ import annotations

from typing import Dict

import torch


def overall_accuracy_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    if y_true.numel() == 0:
        return 0.0
    return float((y_true == y_pred).float().mean().item())


def per_class_accuracy_scores(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> Dict[str, float]:
    scores = {}
    for class_id in range(num_classes):
        mask = y_true == class_id
        denom = int(mask.sum().item())
        if denom == 0:
            scores[f"acc_class_{class_id}"] = 0.0
            continue
        scores[f"acc_class_{class_id}"] = float((y_pred[mask] == class_id).float().mean().item())
    return scores


def fairness_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    groups: torch.Tensor,
    num_classes: int,
    *,
    num_groups: int | None = None,
) -> Dict[str, float]:
    """CameraReady Eq. (2)–(3) and their unweighted counterparts.

    Rows of the conditional confusion table are indexed by (true label,
    group). Exclude pairs with an undefined row (no samples); the weighted
    term then has zero mass, and the unweighted denominator remains the fixed
    C * choose(G, 2) from the paper. Do not renormalize the weighted sum.
    """
    if num_groups is None:
        # Compatibility for standalone callers without a declared group set.
        known_groups, groups = torch.unique(groups, sorted=True, return_inverse=True)
        num_groups = known_groups.numel()

    eo = eod = weighted_eo = weighted_eod = 0.0
    if y_true.numel() and num_classes > 0 and num_groups >= 2:
        flat = (y_true.to(torch.long) * num_groups + groups.to(torch.long)) * num_classes
        counts = torch.bincount(flat + y_pred.to(torch.long), minlength=num_classes**2 * num_groups)
        counts = counts.reshape(num_classes, num_groups, num_classes).cpu().double()
        group_counts = counts.sum(dim=2)
        class_counts = group_counts.sum(dim=1)
        total = float(y_true.numel())
        probabilities = counts / group_counts.clamp_min(1).unsqueeze(-1)

        for true_class in range(num_classes):
            class_count = class_counts[true_class].item()
            if not class_count:
                continue
            for g1 in range(num_groups):
                for g2 in range(g1 + 1, num_groups):
                    n1 = group_counts[true_class, g1].item()
                    n2 = group_counts[true_class, g2].item()
                    if not n1 or not n2:
                        continue
                    diff = (probabilities[true_class, g1] - probabilities[true_class, g2]).abs()
                    eo_gap = diff[true_class].item()
                    eod_gap = diff.sum().item()
                    weight = (class_count / total) * (n1 / class_count) * (n2 / class_count)
                    eo += eo_gap
                    eod += eod_gap
                    weighted_eo += weight * eo_gap
                    weighted_eod += weight * eod_gap

    uniform_denominator = max(1, num_classes * (num_groups * (num_groups - 1) // 2))
    return {
        "Delta_EO": eo / uniform_denominator,
        "Delta_EOD": eod / uniform_denominator,
        "Delta_EO_weighted": weighted_eo,
        "Delta_EOD_weighted": weighted_eod,
    }


@torch.no_grad()
def compute_metrics(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    groups: torch.Tensor,
    num_classes: int,
    *,
    num_groups: int | None = None,
) -> Dict[str, float]:
    y_pred = logits.argmax(dim=1)
    metrics = {
        "overall_accuracy": overall_accuracy_score(y_true, y_pred),
    }
    metrics.update(per_class_accuracy_scores(y_true, y_pred, num_classes))
    metrics.update(fairness_metrics(y_true, y_pred, groups, num_classes, num_groups=num_groups))
    return metrics

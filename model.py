from __future__ import annotations

import math
import os
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from constants import (
    DEFAULT_ALPHA0,
    DEFAULT_ANNEAL_GAMMA,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_TEACHER_NAME,
    DEFAULT_TEACHER_PRETRAINED,
    task_spec_from_datasets,
)

try:
    import open_clip
except ImportError:  # pragma: no cover
    open_clip = None


def build_resnet18_encoder() -> Tuple[nn.Module, int]:
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    in_features = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, in_features


def _require_openclip():
    if open_clip is None:
        raise ImportError("open_clip is required for ours and zero_shot. Install it with: pip install open_clip_torch")


def load_openclip_teacher(device: torch.device):
    _require_openclip()
    model_name = DEFAULT_TEACHER_NAME
    pretrained = os.environ.get("FAIRGEN_CLIP_WEIGHTS", DEFAULT_TEACHER_PRETRAINED)
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, tokenizer


def _get_task_prompts(cfg: Dict) -> Tuple[list[str], list[str]]:
    spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])
    return spec["class_prompts"], spec["group_prompts"]


class ZeroShotCLIPModel(nn.Module):
    def __init__(self, cfg: Dict, device: torch.device):
        super().__init__()
        self.teacher, self.tokenizer = load_openclip_teacher(device)
        class_prompts, _ = _get_task_prompts(cfg)
        text_features = encode_text_prompts(self.teacher, self.tokenizer, class_prompts, device)
        self.register_buffer("class_text_features", text_features, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        image_features = self.teacher.encode_image(x)
        image_features = F.normalize(image_features, dim=-1)
        logits = image_features @ self.class_text_features.T
        return {"logits": logits, "features": image_features}


def encode_text_prompts(
    teacher: nn.Module,
    tokenizer,
    prompts: Iterable[str],
    device: torch.device,
) -> torch.Tensor:
    tokens = tokenizer(list(prompts)).to(device)
    text_features = teacher.encode_text(tokens)
    text_features = F.normalize(text_features, dim=-1)
    return text_features


def orthonormal_basis(matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if matrix.ndim != 2:
        raise ValueError("orthonormal_basis expects a 2D matrix.")
    if matrix.numel() == 0:
        return matrix
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    rank = int((s > eps).sum().item())
    if rank == 0:
        return torch.zeros(matrix.shape[0], 0, device=matrix.device, dtype=matrix.dtype)
    return u[:, :rank]


def build_fair_semantic_basis(
    class_prototypes: torch.Tensor,
    group_prototypes: torch.Tensor,
) -> torch.Tensor:
    class_centered = class_prototypes - class_prototypes.mean(dim=0, keepdim=True)
    group_centered = group_prototypes - group_prototypes.mean(dim=0, keepdim=True)

    p_c = class_centered.T
    p_g = group_centered.T
    b_c = orthonormal_basis(p_c)
    b_g = orthonormal_basis(p_g)
    if b_c.shape[1] == 0:
        return torch.eye(class_prototypes.shape[-1], device=class_prototypes.device)
    if b_g.shape[1] == 0:
        return b_c

    hat_b_g = b_c @ (b_c.T @ b_g)
    gram = hat_b_g.T @ hat_b_g
    gram_pinv = torch.linalg.pinv(gram)
    projector_orth = torch.eye(
        hat_b_g.shape[0], device=hat_b_g.device, dtype=hat_b_g.dtype
    ) - hat_b_g @ gram_pinv @ hat_b_g.T
    fair_space = projector_orth @ b_c
    return orthonormal_basis(fair_space)


def spherical_frechet_fusion(
    z: torch.Tensor,
    v: torch.Tensor,
    alpha: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    z = F.normalize(z, dim=-1)
    v = F.normalize(v, dim=-1)
    alpha = float(max(0.0, min(1.0, alpha)))

    cos_theta = (z * v).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)

    tiny = theta.abs() < 1e-4
    coeff_z = torch.sin((1.0 - alpha) * theta) / (sin_theta + eps)
    coeff_v = torch.sin(alpha * theta) / (sin_theta + eps)
    fused = coeff_z * z + coeff_v * v

    linear_fallback = F.normalize((1.0 - alpha) * z + alpha * v, dim=-1)
    fused = torch.where(tiny, linear_fallback, fused)
    return F.normalize(fused, dim=-1)


class OursModel(nn.Module):
    def __init__(self, cfg: Dict, device: torch.device):
        super().__init__()
        spec = task_spec_from_datasets(cfg["source_dataset"], cfg["target_dataset"])
        self.embedding_dim = DEFAULT_EMBEDDING_DIM
        self.alpha0 = DEFAULT_ALPHA0
        self.anneal_gamma = DEFAULT_ANNEAL_GAMMA
        self.inference_only = bool(cfg.get("inference_only", False))

        self.encoder, feature_dim = build_resnet18_encoder()

        self.projector = nn.Sequential(
            nn.Linear(feature_dim, self.embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embedding_dim, spec["num_classes"]),
        )

        if self.inference_only:
            self.teacher = None
            self.tokenizer = None
            self.register_buffer("class_text_features", torch.empty(0, self.embedding_dim), persistent=False)
            self.register_buffer("group_text_features", torch.empty(0, self.embedding_dim), persistent=False)
            self.register_buffer("B_fair", torch.empty(self.embedding_dim, 0), persistent=False)
        else:
            self.teacher, self.tokenizer = load_openclip_teacher(device)
            class_prompts, group_prompts = _get_task_prompts(cfg)
            class_prototypes = encode_text_prompts(self.teacher, self.tokenizer, class_prompts, device)
            group_prototypes = encode_text_prompts(self.teacher, self.tokenizer, group_prompts, device)
            fair_basis = build_fair_semantic_basis(class_prototypes, group_prototypes)
            self.register_buffer("class_text_features", class_prototypes, persistent=False)
            self.register_buffer("group_text_features", group_prototypes, persistent=False)
            self.register_buffer("B_fair", fair_basis, persistent=False)

    def _project_to_fair_subspace(self, x: torch.Tensor) -> torch.Tensor:
        if self.B_fair.numel() == 0:
            return x
        projected = x @ self.B_fair @ self.B_fair.T
        return F.normalize(projected, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        epoch: int = 0,
        use_teacher: bool = True,
        teacher_features: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        z_bar = F.normalize(z, dim=-1)

        if use_teacher:
            if self.teacher is None:
                raise RuntimeError("Teacher-guided forward was requested, but this model was built in inference-only mode.")
            if teacher_features is None:
                with torch.no_grad():
                    v = self.teacher.encode_image(x)
                    v = F.normalize(v, dim=-1)
            else:
                v = F.normalize(teacher_features, dim=-1)
            alpha_e = self.alpha0 * math.exp(-self.anneal_gamma * float(epoch))
            fused = spherical_frechet_fusion(z_bar, v, alpha_e)
        else:
            fused = z_bar

        if use_teacher:
            projected = self._project_to_fair_subspace(fused)
            beta_e = self.alpha0 * math.exp(-self.anneal_gamma * float(epoch))
            u_tilde = F.normalize((1.0 - beta_e) * fused + beta_e * projected, dim=-1)
        else:
            # At inference we use the plain representation, so B_fair is not required.
            u_tilde = fused

        logits = self.classifier(u_tilde)
        # logits = u_tilde @ self.class_text_features.T
        return {
            "logits": logits,
            "features": h,
            "projected": z_bar,
            "fair_projected": u_tilde,
        }


def pairwise_sq_dists(x: torch.Tensor) -> torch.Tensor:
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    return (x_norm + x_norm.T - 2.0 * (x @ x.T)).clamp_min(0.0)


def rbf_kernel(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dists = pairwise_sq_dists(x)
    mask = dists > 0
    if mask.any():
        bandwidth = torch.median(dists[mask]).detach().clamp_min(eps)
    else:
        bandwidth = torch.tensor(1.0, device=x.device, dtype=x.dtype)
    gamma = 1.0 / (2.0 * bandwidth)
    return torch.exp(-gamma * dists)


def delta_kernel(labels: torch.Tensor) -> torch.Tensor:
    labels = labels.view(-1, 1)
    return (labels == labels.T).float()


def hsic(features: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    n = features.shape[0]
    if n < 2:
        return features.new_tensor(0.0)
    k = rbf_kernel(features)
    l = delta_kernel(groups).to(features.device)
    h = torch.eye(n, device=features.device) - (1.0 / n) * torch.ones(n, n, device=features.device)
    k_centered = h @ k @ h
    l_centered = h @ l @ h
    denom = max((n - 1) ** 2, 1)
    return (k_centered * l_centered).sum() / denom


def conditional_hsic(
    features: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
) -> torch.Tensor:
    batch_size = labels.numel()
    total = features.new_tensor(0.0)
    for class_id in labels.unique():
        mask = labels == class_id
        subset_size = int(mask.sum().item())
        if subset_size < 2:
            continue
        class_groups = groups[mask]
        if class_groups.unique().numel() < 2:
            continue
        weight = subset_size / max(batch_size, 1)
        total = total + weight * hsic(features[mask], class_groups)
    return total

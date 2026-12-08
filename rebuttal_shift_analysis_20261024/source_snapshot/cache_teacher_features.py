from __future__ import annotations

import os
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import StandardImageDataset, get_transforms, load_annotations, load_config
from model import load_openclip_teacher


CACHE_DIR = os.environ.get("FAIRGEN_TEACHER_CACHE_DIR", "./teacher_cache")
CACHE_BATCH_SIZE = 1024
CACHE_NUM_WORKERS = 4
CACHE_SAVE_EVERY = 20


def get_device(cfg: Dict) -> torch.device:
    requested = str(cfg["device"]).lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def wrap_data_parallel(model: torch.nn.Module) -> torch.nn.Module:
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs for caching")
        return torch.nn.DataParallel(model)
    return model


def encode_teacher_images(teacher: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    if isinstance(teacher, torch.nn.DataParallel):
        return teacher.module.encode_image(images)
    return teacher.encode_image(images)


def build_loader(cfg: Dict, dataset_name: str, processed_sample_ids: set[str] | None = None) -> DataLoader:
    dataframe = load_annotations(cfg, dataset_name)
    train_df = dataframe[dataframe["split"] == "train"].reset_index(drop=True)
    if len(train_df) == 0:
        raise ValueError(f"Train split is empty for dataset '{dataset_name}'.")
    if processed_sample_ids:
        train_df = train_df[~train_df["sample_id"].astype(str).isin(processed_sample_ids)].reset_index(drop=True)

    transforms = get_transforms(cfg)
    dataset = StandardImageDataset(train_df, transforms["eval"])
    return DataLoader(
        dataset,
        batch_size=CACHE_BATCH_SIZE,
        shuffle=False,
        num_workers=CACHE_NUM_WORKERS,
        pin_memory=True,
        persistent_workers=CACHE_NUM_WORKERS > 0,
    )


def _concat_or_empty(chunks: list[torch.Tensor]) -> torch.Tensor:
    if not chunks:
        return torch.empty(0)
    return torch.cat(chunks, dim=0)


def save_payload(
    output_path: str,
    dataset_name: str,
    teacher,
    feature_chunks: list[torch.Tensor],
    label_chunks: list[torch.Tensor],
    group_chunks: list[torch.Tensor],
    sample_ids: list[str],
    image_paths: list[str],
):
    payload = {
        "dataset_name": dataset_name,
        "split": "train",
        "teacher_model": teacher.module.__class__.__name__ if isinstance(teacher, torch.nn.DataParallel) else teacher.__class__.__name__,
        "features": _concat_or_empty(feature_chunks),
        "labels": _concat_or_empty(label_chunks).long(),
        "groups": _concat_or_empty(group_chunks).long(),
        "sample_ids": sample_ids,
        "image_paths": image_paths,
    }
    torch.save(payload, output_path)


def load_existing_cache(output_path: str):
    if not os.path.exists(output_path):
        return [], [], [], [], []

    cache = torch.load(output_path, map_location="cpu")
    feature_chunks = [cache["features"].float()] if cache["features"].numel() > 0 else []
    label_chunks = [cache["labels"].long()] if cache["labels"].numel() > 0 else []
    group_chunks = [cache["groups"].long()] if cache["groups"].numel() > 0 else []
    sample_ids = [str(sample_id) for sample_id in cache.get("sample_ids", [])]
    image_paths = [str(image_path) for image_path in cache.get("image_paths", [])]
    return feature_chunks, label_chunks, group_chunks, sample_ids, image_paths


@torch.no_grad()
def cache_dataset(cfg: Dict, dataset_name: str, teacher, device: torch.device):
    cache_root = CACHE_DIR
    os.makedirs(cache_root, exist_ok=True)
    output_path = os.path.join(cache_root, f"{dataset_name}_train.pt")

    feature_chunks, label_chunks, group_chunks, sample_ids, image_paths = load_existing_cache(output_path)
    processed_sample_ids = set(sample_ids)
    loader = build_loader(cfg, dataset_name, processed_sample_ids=processed_sample_ids)

    if len(loader.dataset) == 0:
        print(f"{dataset_name}: cache already complete at {output_path}")
        return

    print(
        f"Caching teacher features for {dataset_name} train split... "
        f"resuming from {len(processed_sample_ids)} cached samples, {len(loader.dataset)} remaining"
    )
    progress = tqdm(loader, desc=f"{dataset_name} train", leave=True)
    for batch_index, batch in enumerate(progress, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            batch_features = encode_teacher_images(teacher, images)
        batch_features = torch.nn.functional.normalize(batch_features.float(), dim=-1)

        feature_chunks.append(batch_features.cpu())
        label_chunks.append(batch["label"].cpu())
        group_chunks.append(batch["group"].cpu())
        sample_ids.extend([str(sample_id) for sample_id in batch["sample_id"]])
        image_paths.extend([str(image_path) for image_path in batch["image_path"]])
        progress.set_postfix(saved=len(sample_ids))

        if batch_index % CACHE_SAVE_EVERY == 0:
            save_payload(
                output_path,
                dataset_name,
                teacher,
                feature_chunks,
                label_chunks,
                group_chunks,
                sample_ids,
                image_paths,
            )

    save_payload(
        output_path,
        dataset_name,
        teacher,
        feature_chunks,
        label_chunks,
        group_chunks,
        sample_ids,
        image_paths,
    )
    print(f"Saved {len(sample_ids)} cached features to: {output_path}")


def main():
    cfg = load_config("config.yaml")
    device = get_device(cfg)
    print(f"Using device: {device}")
    print(f"Caching batch size: {CACHE_BATCH_SIZE}")
    print(f"Caching num workers: {CACHE_NUM_WORKERS}")
    print("Loading teacher model...")
    teacher, _ = load_openclip_teacher(device)
    teacher = wrap_data_parallel(teacher)

    for dataset_name in cfg["datasets"].keys():
        cache_dataset(cfg, dataset_name, teacher, device)

    print("Teacher feature caching complete.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict

warnings.filterwarnings(
    "ignore",
    message=".*Pyarrow will become a required dependency of pandas.*",
    category=DeprecationWarning,
)

import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from constants import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_NORMALIZE_MEAN,
    DEFAULT_NORMALIZE_STD,
    task_spec_for_dataset,
)


REQUIRED_COLUMNS = ["image_path", "label", "group", "split", "dataset_name"]

FER_LABEL_ALIASES = {
    "anger": "anger",
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happiness",
    "happy": "happiness",
    "sadness": "sadness",
    "sad": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}

FER_GROUP_ALIASES = {
    "white": "white",
    "black": "black",
    "asian": "east_asian",
    "east asian": "east_asian",
    "east_asian": "east_asian",
    "indian": "indian",
}


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _dataset_cfg(cfg: Dict, dataset_name: str) -> Dict:
    datasets = cfg["datasets"]
    if dataset_name not in datasets:
        raise KeyError(f"Missing dataset config for '{dataset_name}' in config.yaml")
    return datasets[dataset_name]


def _read_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find file: {path}")
    return pd.read_csv(path)


def _coerce_split_name(value: str) -> str:
    raw = str(value).strip().lower()
    aliases = {
        "0": "train",
        "1": "val",
        "2": "test",
        "valid": "val",
        "validation": "val",
        "train": "train",
        "val": "val",
        "test": "test",
    }
    return aliases.get(raw, raw)


def _map_to_ids(series: pd.Series, names: list[str], field_name: str) -> pd.Series:
    mapping = {str(name).strip().lower(): idx for idx, name in enumerate(names)}

    def convert(value):
        if pd.isna(value):
            raise ValueError(f"Found missing value while mapping {field_name}.")
        if isinstance(value, (int, float)) and float(value).is_integer() and int(value) in range(len(names)):
            return int(value)
        key = str(value).strip().lower()
        if key in mapping:
            return mapping[key]
        raise KeyError(
            f"Value '{value}' could not be mapped for {field_name}. "
            f"Expected one of: {names}"
        )

    return series.map(convert).astype(int)


def _finalize_standard(df: pd.DataFrame, cfg: Dict, dataset_name: str) -> pd.DataFrame:
    spec = task_spec_for_dataset(dataset_name)
    standard = df.copy()
    standard["label"] = _map_to_ids(standard["label"], spec["class_names"], "label")
    standard["group"] = _map_to_ids(standard["group"], spec["group_names"], "group")
    standard["split"] = standard["split"].map(_coerce_split_name)
    standard["dataset_name"] = dataset_name
    if "sample_id" not in standard.columns:
        standard["sample_id"] = standard["image_path"].astype(str)
    missing = [col for col in REQUIRED_COLUMNS if col not in standard.columns]
    if missing:
        raise ValueError(f"Standard dataframe is missing required columns: {missing}")
    return standard


def _load_fer_from_split_csvs(cfg: Dict, dataset_name: str) -> pd.DataFrame:
    dataset_cfg = _dataset_cfg(cfg, dataset_name)
    columns_cfg = dataset_cfg["columns"]
    image_dir = dataset_cfg["image_dir"]
    spec = task_spec_for_dataset(dataset_name)
    allowed_labels = set(spec["class_names"])
    allowed_groups = set(spec["group_names"])

    frames = []
    for split_name, split_file in dataset_cfg["split_files"].items():
        if not split_file:
            continue
        split_df = _read_table(split_file)
        split_df["split"] = _coerce_split_name(split_name)
        frames.append(split_df)
    if not frames:
        raise ValueError(f"No split files configured for '{dataset_name}'.")

    df = pd.concat(frames, ignore_index=True)
    image_col = columns_cfg["image_path"]
    label_col = columns_cfg["label"]
    group_col = columns_cfg["group"]
    sample_id_col = columns_cfg["sample_id"]

    standard = pd.DataFrame()
    standard["image_path"] = df[image_col].astype(str).map(lambda p: os.path.join(image_dir, p))
    standard["label"] = df[label_col].astype(str).str.strip().str.lower().map(FER_LABEL_ALIASES)
    standard["group"] = df[group_col].astype(str).str.strip().str.lower().map(FER_GROUP_ALIASES)
    standard["split"] = df["split"]
    standard["sample_id"] = df[sample_id_col].astype(str)

    standard = standard.dropna(subset=["label", "group"]).reset_index(drop=True)
    standard = standard[
        standard["label"].isin(allowed_labels) & standard["group"].isin(allowed_groups)
    ].reset_index(drop=True)
    return _finalize_standard(standard, cfg, dataset_name)


def _load_hairstyle_csv(cfg: Dict, dataset_name: str) -> pd.DataFrame:
    dataset_cfg = _dataset_cfg(cfg, dataset_name)
    df = _read_table(dataset_cfg["annotation_file"])
    required_cols = [
        "source_filename",
        "split",
        "male_young",
        "male_old",
        "female_young",
        "female_old",
        "black_straight",
        "black_wavy",
        "blonde_straight",
        "blonde_wavy",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required hairstyle CSV columns for '{dataset_name}': {missing_cols}")

    class_cols = ["black_straight", "black_wavy", "blonde_straight", "blonde_wavy"]
    group_cols = ["male_young", "male_old", "female_young", "female_old"]
    class_matrix = df[class_cols]
    group_matrix = df[group_cols]
    label = class_matrix.idxmax(axis=1).where(class_matrix.sum(axis=1) == 1)
    group = group_matrix.idxmax(axis=1).where(group_matrix.sum(axis=1) == 1)

    standard = pd.DataFrame(
        {
            "image_path": (
                df["person_id"].astype(str).map(lambda p: os.path.join(dataset_cfg["image_dir"], f"{p}.jpg"))
                if "person_id" in df.columns
                else df["source_filename"].astype(str).map(lambda p: os.path.join(dataset_cfg["image_dir"], p))
            ),
            "label": label,
            "group": group,
            "split": df["split"],
            "sample_id": (
                df["person_id"].astype(str) if "person_id" in df.columns else df["source_filename"].astype(str)
            ),
        }
    )
    standard = standard.dropna(subset=["label", "group"]).reset_index(drop=True)
    return _finalize_standard(standard, cfg, dataset_name)


def load_annotations(cfg: Dict, dataset_name: str) -> pd.DataFrame:
    dataset_cfg = _dataset_cfg(cfg, dataset_name)
    builder = dataset_cfg["builder"]
    if builder == "fer_split_csvs":
        return _load_fer_from_split_csvs(cfg, dataset_name)
    if builder == "prepared_multiclass_csv":
        return _load_hairstyle_csv(cfg, dataset_name)
    raise ValueError(f"Unsupported dataset builder '{builder}' for dataset '{dataset_name}'.")


def get_transforms(cfg: Dict) -> Dict[str, transforms.Compose]:
    image_size = DEFAULT_IMAGE_SIZE
    mean = DEFAULT_NORMALIZE_MEAN
    std = DEFAULT_NORMALIZE_STD

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return {"train": train_transform, "eval": eval_transform}


def use_pin_memory(cfg: Dict) -> bool:
    return bool(cfg.get("pin_memory", False))


@dataclass
class SplitBundle:
    source_train: pd.DataFrame
    source_val: pd.DataFrame
    source_test: pd.DataFrame
    target_test: pd.DataFrame


class StandardImageDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.dataframe.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "group": torch.tensor(int(row["group"]), dtype=torch.long),
            "sample_id": str(row.get("sample_id", row["image_path"])),
            "image_path": str(row["image_path"]),
            "dataset_name": str(row["dataset_name"]),
        }


def build_split_tables(cfg: Dict) -> SplitBundle:
    source_name = cfg["source_dataset"]
    target_name = cfg["target_dataset"]

    source_df = load_annotations(cfg, source_name)
    target_df = load_annotations(cfg, target_name)

    source_train = source_df[source_df["split"] == "train"].reset_index(drop=True)
    source_val = source_df[source_df["split"] == "val"].reset_index(drop=True)
    source_test = source_df[source_df["split"] == "test"].reset_index(drop=True)
    target_test = target_df[target_df["split"] == "test"].reset_index(drop=True)

    if len(source_train) == 0:
        raise ValueError(f"Source train split is empty for '{source_name}'.")
    if len(source_val) == 0:
        raise ValueError(f"Source val split is empty for '{source_name}'.")
    if len(source_test) == 0:
        raise ValueError("Source test split is empty.")
    if len(target_test) == 0:
        raise ValueError("Target test split is empty.")

    return SplitBundle(
        source_train=source_train,
        source_val=source_val,
        source_test=source_test,
        target_test=target_test,
    )


def build_dataloaders(cfg: Dict) -> Dict[str, DataLoader]:
    split_tables = build_split_tables(cfg)
    tfms = get_transforms(cfg)

    datasets = {
        "source_train": StandardImageDataset(split_tables.source_train, tfms["train"]),
        "source_val": StandardImageDataset(split_tables.source_val, tfms["eval"]),
        "source_test": StandardImageDataset(split_tables.source_test, tfms["eval"]),
        "target_test": StandardImageDataset(split_tables.target_test, tfms["eval"]),
    }

    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg["num_workers"])
    pin_memory = use_pin_memory(cfg)
    return {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "source_train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for name, dataset in datasets.items()
    }

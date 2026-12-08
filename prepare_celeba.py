from __future__ import annotations

import argparse
import os
import shutil
import warnings
from typing import Dict, List

warnings.filterwarnings(
    "ignore",
    message=".*Pyarrow will become a required dependency of pandas.*",
    category=DeprecationWarning,
)

import pandas as pd
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare a filtered CelebA subset for the 4-class hairstyle task."
    )
    parser.add_argument(
        "--image_dir",
        default="./datasets/celeba/img_align_celeba",
    )
    parser.add_argument(
        "--attr_csv",
        default="./datasets/celeba/list_attr_celeba.csv",
    )
    parser.add_argument(
        "--split_csv",
        default="./datasets/celeba/list_eval_partition.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="./data/celeba",
    )
    parser.add_argument(
        "--output_csv",
        default="./data/annotations/celeba.csv",
    )
    return parser.parse_args()


def build_class_record(row) -> Dict[str, int] | None:
    black = int(row.Black_Hair == 1)
    blonde = int(row.Blond_Hair == 1)
    straight = int(row.Straight_Hair == 1)
    wavy = int(row.Wavy_Hair == 1)

    if (black + blonde) != 1 or (straight + wavy) != 1:
        return None

    record = {
        "black_straight": int(bool(black and straight)),
        "black_wavy": int(bool(black and wavy)),
        "blonde_straight": int(bool(blonde and straight)),
        "blonde_wavy": int(bool(blonde and wavy)),
    }
    return record if sum(record.values()) == 1 else None


def build_group_record(row) -> Dict[str, int]:
    male = int(row.Male == 1)
    female = int(row.Male != 1)
    young = int(row.Young == 1)
    old = int(row.Young != 1)

    record = {
        "male_young": int(bool(male and young)),
        "male_old": int(bool(male and old)),
        "female_young": int(bool(female and young)),
        "female_old": int(bool(female and old)),
    }
    return record


def partition_to_split(partition: int) -> str:
    mapping = {0: "train", 1: "val", 2: "test"}
    if partition not in mapping:
        raise ValueError(f"Unexpected CelebA partition value: {partition}")
    return mapping[partition]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    output_parent = os.path.dirname(args.output_csv)
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)

    attr_df = pd.read_csv(args.attr_csv)
    split_df = pd.read_csv(args.split_csv)
    df = attr_df.merge(split_df, on="image_id", how="inner")

    existing_files = {
        name
        for name in os.listdir(args.output_dir)
        if os.path.isfile(os.path.join(args.output_dir, name))
    }
    existing_rows = {}

    if os.path.isfile(args.output_csv):
        existing_df = pd.read_csv(args.output_csv)
        for record in existing_df.to_dict(orient="records"):
            key = str(record.get("source_filename", record.get("image_path")))
            existing_rows[key] = record

    output_rows: List[Dict] = []
    valid_output_names = set()
    skipped_invalid = 0

    progress = tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Preparing CelebA subset",
    )

    for row in progress:
        class_record = build_class_record(row)
        if class_record is None:
            skipped_invalid += 1
            stale_name = str(row.image_id)
            stale_path = os.path.join(args.output_dir, stale_name)
            if stale_name in existing_files and os.path.isfile(stale_path):
                os.remove(stale_path)
                existing_files.discard(stale_name)
            existing_rows.pop(stale_name, None)
            continue

        output_name = str(row.image_id)
        valid_output_names.add(output_name)
        source_path = os.path.join(args.image_dir, output_name)
        output_path = os.path.join(args.output_dir, output_name)

        row_record = {
            "source_filename": output_name,
            "split": partition_to_split(int(row.partition)),
            **build_group_record(row),
            **class_record,
        }

        if output_name not in existing_files:
            shutil.copy2(source_path, output_path)
            existing_files.add(output_name)
            output_rows.append(row_record)

        existing_rows[output_name] = row_record

    removed_stale = 0
    for existing_name in list(existing_files):
        if existing_name not in valid_output_names:
            stale_path = os.path.join(args.output_dir, existing_name)
            if os.path.isfile(stale_path):
                os.remove(stale_path)
                removed_stale += 1
            existing_files.discard(existing_name)

    final_rows = list(existing_rows.values())
    pd.DataFrame(final_rows).drop_duplicates(subset=["source_filename"]).to_csv(
        args.output_csv, index=False
    )
    print(f"Newly copied {len(output_rows)} CelebA images to {args.output_dir}")
    print(f"Tracked {len(final_rows)} total CelebA samples in the CSV")
    print(f"Skipped {skipped_invalid} CelebA rows outside the 4-class task")
    print(f"Removed {removed_stale} stale local CelebA images")
    print(f"Saved CelebA metadata CSV to {args.output_csv}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from typing import Dict, List

warnings.filterwarnings(
    "ignore",
    message=".*Pyarrow will become a required dependency of pandas.*",
    category=DeprecationWarning,
)

import pandas as pd
from PIL import Image
from tqdm import tqdm

SPLIT_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Crop FACET person boxes into single-person images and export a matching CSV."
    )
    parser.add_argument(
        "--annotation_csv",
        default="./datasets/facet/annotations/annotations.csv",
    )
    parser.add_argument(
        "--image_dirs",
        nargs="+",
        default=[
            "./datasets/facet/imgs_1",
            "./datasets/facet/imgs_2",
            "./datasets/facet/imgs_3",
        ],
    )
    parser.add_argument(
        "--output_dir",
        default="./data/facet",
    )
    parser.add_argument(
        "--output_csv",
        default="./data/annotations/facet.csv",
    )
    return parser.parse_args()


def build_image_index(image_dirs: List[str]) -> Dict[str, str]:
    index = {}
    for image_dir in image_dirs:
        for name in os.listdir(image_dir):
            path = os.path.join(image_dir, name)
            if os.path.isfile(path):
                index[name] = path
    return index


def parse_bbox(raw_bbox: str):
    bbox = json.loads(raw_bbox)
    x0 = int(math.floor(float(bbox["x"])))
    y0 = int(math.floor(float(bbox["y"])))
    x1 = int(math.ceil(float(bbox["x"]) + float(bbox["width"])))
    y1 = int(math.ceil(float(bbox["y"]) + float(bbox["height"])))
    return x0, y0, x1, y1


def clamp_box(box, width: int, height: int):
    x0, y0, x1, y1 = box
    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))
    return x0, y0, x1, y1


def build_class_record(row) -> Dict[str, int] | None:
    black = int(row.hair_color_black == 1)
    blonde = int(row.hair_color_blonde == 1)
    straight = int(row.hairtype_straight == 1)
    wavy = int(row.hairtype_wavy == 1)

    if (black + blonde) != 1 or (straight + wavy) != 1:
        return None

    record = {
        "black_straight": int(bool(black and straight)),
        "black_wavy": int(bool(black and wavy)),
        "blonde_straight": int(bool(blonde and straight)),
        "blonde_wavy": int(bool(blonde and wavy)),
    }
    return record if sum(record.values()) == 1 else None


def build_group_record(row) -> Dict[str, int] | None:
    male = int(row.gender_presentation_masc == 1)
    female = int(row.gender_presentation_fem == 1)
    young = int((row.age_presentation_young == 1) or (row.age_presentation_middle == 1))
    old = int(row.age_presentation_older == 1)

    if (male + female) != 1 or (young + old) != 1:
        return None

    record = {
        "male_young": int(bool(male and young)),
        "male_old": int(bool(male and old)),
        "female_young": int(bool(female and young)),
        "female_old": int(bool(female and old)),
    }
    return record if sum(record.values()) == 1 else None


def assign_splits(records: List[Dict]) -> List[Dict]:
    shuffled = list(records)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * 0.6)
    val_end = train_end + int(total * 0.2)

    for idx, record in enumerate(shuffled):
        if idx < train_end:
            record["split"] = "train"
        elif idx < val_end:
            record["split"] = "val"
        else:
            record["split"] = "test"
    return shuffled


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    df = pd.read_csv(args.annotation_csv)
    df = df[(df["gender_presentation_na"] == 0) & (df["age_presentation_na"] == 0)].copy()

    image_index = build_image_index(args.image_dirs)
    output_rows = []
    existing_files = {
        name
        for name in os.listdir(args.output_dir)
        if os.path.isfile(os.path.join(args.output_dir, name))
    }
    existing_rows = {}

    if os.path.isfile(args.output_csv):
        existing_df = pd.read_csv(args.output_csv)
        for record in existing_df.to_dict(orient="records"):
            existing_rows[str(record["person_id"])] = record

    progress = tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Preparing FACET single-person crops",
    )
    valid_output_names = set()
    skipped_invalid = 0

    for row in progress:
        filename = str(row.filename)
        if filename not in image_index:
            continue

        person_id = str(row.person_id)
        output_name = f"{person_id}.jpg"
        output_path = os.path.join(args.output_dir, output_name)
        class_record = build_class_record(row)
        group_record = build_group_record(row)

        if class_record is None or group_record is None:
            skipped_invalid += 1
            if output_name in existing_files and os.path.isfile(output_path):
                os.remove(output_path)
                existing_files.discard(output_name)
            existing_rows.pop(person_id, None)
            continue

        valid_output_names.add(output_name)

        row_record = {
            "person_id": row.person_id,
            "source_filename": filename,
            **group_record,
            **class_record,
        }

        if output_name in existing_files:
            existing_rows[person_id] = row_record
            continue

        source_path = image_index[filename]
        with Image.open(source_path) as image:
            image = image.convert("RGB")
            box = clamp_box(parse_bbox(row.bounding_box), image.width, image.height)
            crop = image.crop(box)
            crop.save(output_path)
            existing_files.add(output_name)

        output_rows.append(row_record)
        existing_rows[person_id] = row_record

    removed_stale = 0
    for existing_name in list(existing_files):
        if existing_name not in valid_output_names:
            stale_path = os.path.join(args.output_dir, existing_name)
            if os.path.isfile(stale_path):
                os.remove(stale_path)
                removed_stale += 1
            existing_files.discard(existing_name)

    final_rows = list(existing_rows.values())
    final_rows = assign_splits(final_rows)
    pd.DataFrame(final_rows).drop_duplicates(subset=["person_id"]).to_csv(
        args.output_csv, index=False
    )
    print(f"Newly saved {len(output_rows)} cropped FACET samples to {args.output_dir}")
    print(f"Tracked {len(final_rows)} total FACET samples in the CSV")
    print(f"Skipped {skipped_invalid} invalid or ambiguous FACET rows")
    print(f"Removed {removed_stale} stale cropped images that do not match the task")
    print(f"Assigned deterministic train/val/test splits with seed {SPLIT_SEED} at ratio 6:2:2")
    print(f"Saved FACET metadata CSV to {args.output_csv}")


if __name__ == "__main__":
    main()

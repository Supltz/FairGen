from __future__ import annotations

DATASET_TASK = {
    "celeba": "hairstyle",
    "facet": "hairstyle",
    "rafdb": "fer",
    "affectnet": "fer",
}

TASK_SPECS = {
    "hairstyle": {
        "num_classes": 4,
        "class_names": [
            "black_straight",
            "black_wavy",
            "blonde_straight",
            "blonde_wavy",
        ],
        "group_names": [
            "male_young",
            "male_old",
            "female_young",
            "female_old",
        ],
        "class_prompts": [
            "a photo of a person with black straight hair",
            "a photo of a person with black wavy hair",
            "a photo of a person with blonde straight hair",
            "a photo of a person with blonde wavy hair",
        ],
        "group_prompts": [
            "a photo of a male young person",
            "a photo of a male old person",
            "a photo of a female young person",
            "a photo of a female old person",
        ],
    },
    "fer": {
        "num_classes": 4,
        "class_names": [
            "happiness",
            "sadness",
            "surprise",
            "neutral",
        ],
        "group_names": [
            "white",
            "black",
            "east_asian",
        ],
        "class_prompts": [
            "a photo of a person with a happiness expression",
            "a photo of a person with a sadness expression",
            "a photo of a person with a surprise expression",
            "a photo of a person with a neutral expression",
        ],
        "group_prompts": [
            "a photo of a white person",
            "a photo of a black person",
            "a photo of an east asian person",
        ],
    },
}

DEFAULT_IMAGE_SIZE = 224
DEFAULT_NORMALIZE_MEAN = [0.485, 0.456, 0.406]
DEFAULT_NORMALIZE_STD = [0.229, 0.224, 0.225]
DEFAULT_TEACHER_NAME = "ViT-L-14"
DEFAULT_TEACHER_PRETRAINED = "laion2b_s32b_b82k"
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_ALPHA0 = 0.9
DEFAULT_ANNEAL_GAMMA = 0.02


def infer_task(source_dataset: str, target_dataset: str) -> str:
    source_task = DATASET_TASK[source_dataset]
    target_task = DATASET_TASK[target_dataset]
    if source_task != target_task:
        raise ValueError(
            f"Source dataset '{source_dataset}' and target dataset '{target_dataset}' belong to different tasks."
        )
    return source_task


def task_spec_from_datasets(source_dataset: str, target_dataset: str) -> dict:
    task = infer_task(source_dataset, target_dataset)
    return {"task": task, **TASK_SPECS[task]}


def task_spec_for_dataset(dataset_name: str) -> dict:
    task = DATASET_TASK[dataset_name]
    return {"task": task, **TASK_SPECS[task]}

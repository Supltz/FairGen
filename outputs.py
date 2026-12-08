from __future__ import annotations

import glob
import os
from typing import Dict, List


CHECKPOINTS_DIRNAME = "checkpoints"
RESULTS_DIRNAME = "results"
FIGURES_DIRNAME = "figures"


def ensure_output_layout(cfg: Dict) -> Dict[str, str]:
    root = cfg["output_root"]
    checkpoints = os.path.join(root, CHECKPOINTS_DIRNAME)
    results = os.path.join(root, RESULTS_DIRNAME)
    figures = os.path.join(root, FIGURES_DIRNAME)

    os.makedirs(root, exist_ok=True)
    os.makedirs(checkpoints, exist_ok=True)
    os.makedirs(results, exist_ok=True)
    os.makedirs(figures, exist_ok=True)

    return {
        "root": root,
        "checkpoints": checkpoints,
        "results": results,
        "figures": figures,
    }


def checkpoint_path(output_dirs: Dict[str, str], filename: str) -> str:
    return os.path.join(output_dirs["checkpoints"], filename)


def result_path(output_dirs: Dict[str, str], filename: str) -> str:
    return os.path.join(output_dirs["results"], filename)


def figure_path(output_dirs: Dict[str, str], filename: str) -> str:
    return os.path.join(output_dirs["figures"], filename)


def glob_checkpoint_paths(output_dirs: Dict[str, str], pattern: str) -> List[str]:
    matches = []
    for directory in (output_dirs["checkpoints"], output_dirs["root"]):
        matches.extend(glob.glob(os.path.join(directory, pattern)))
    return sorted(set(matches))

<div align="center">

# Fair Image Classifiers<br>Under Unknown Distribution Shifts

**AAAI 2027 | Tangzheng Lian, Yijing Ren, Guanhe Huang, Guanyu Hu, Oya Celiktutan**

[![arXiv](https://img.shields.io/badge/arXiv-2612.09088-b31b1b.svg)](https://arxiv.org/pdf/2612.09088)
![Paper: TBD](https://img.shields.io/badge/Paper-TBD-555555.svg)
[![License](https://img.shields.io/badge/License-CC--BY--4.0-777777.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.11.7-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-ee4c2c.svg)](https://pytorch.org/)

</div>

## Setup

1. Install the dependencies: `pip install -r requirements.txt`.
2. Prepare the datasets and annotations, then set their paths in [`config.yaml`](config.yaml).
   - Hairstyle: [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and [FACET](https://ai.meta.com/datasets/facet/).
   - Facial expression: RAF-DB and [AffectNet](https://mohammadmahoor.com/pages/databases/affectnet/).

   For CelebA and FACET, see `python prepare_celeba.py --help` and `python prepare_facet_single_person.py --help`. Follow the dataset providers' terms.
3. Download the [OpenCLIP ViT-L/14 weights](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K) and set `FAIRGEN_CLIP_WEIGHTS` to the weight file, or let OpenCLIP download them.

## Training

```bash
python cache_teacher_features.py
python train.py --source_dataset rafdb --target_dataset affectnet
```

Change the dataset arguments for another direction. The default teacher cache is `./teacher_cache`; override it with `FAIRGEN_TEACHER_CACHE_DIR`.

## Evaluation

```bash
bash run_all_test_directions.sh             # selected student checkpoints
python evaluate_all.py --all_directions    # all saved lambda checkpoints
bash run_zero_shot_all_tests.sh             # CLIP zero-shot
```

Reports overall accuracy, EO, EOD, weighted EO, and weighted EOD. See [shift analysis](rebuttal_shift_analysis_20261024/) for the Jensen–Shannon divergence and RBF-MMD scripts and [aggregate tables](rebuttal_shift_analysis_20261024/results/).

## Citation

```bibtex
@misc{lian2026fairimage,
  title={Fair Image Classifiers Under Unknown Distribution Shifts},
  author={Lian, Tangzheng and Ren, Yijing and Huang, Guanhe and Hu, Guanyu and Celiktutan, Oya},
  year={2026},
  eprint={2612.09088},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## License

[CC BY 4.0](LICENSE). Third-party datasets and model weights have their own terms.

# Distribution-shift analysis

The [`results/`](results/) subdirectory contains aggregate Jensen–Shannon divergence and RBF-MMD results. No individual records, features, or pretrained weights are included.

To rerun from the repository root, first prepare the datasets and cache the teacher features. Then supply your own local OpenCLIP weights:

```bash
export FAIRGEN_CLIP_WEIGHTS=./path/to/open_clip_pytorch_model.bin
python rebuttal_shift_analysis_20261024/measure_domain_shift.py --project . --output ./shift_output --device cuda:0
FAIRGEN_SHIFT_OUTPUT=./shift_output python rebuttal_shift_analysis_20261024/compare_id_ood.py
```

The second command uses the manifest and features from the first. Keep those local. The source snapshot and aggregate tables are provided for historical reference.

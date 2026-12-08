"""Audit FairGen's current splits and quantify four source-train/target-test shifts.

This does not train models or alter existing project files/caches. All new outputs
go to --output. MMD is an unbiased squared-MMD estimate in frozen CLIP space;
repeat variability is SD over overlapping random draws, not a confidence interval.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import jensenshannon
from torch.utils.data import DataLoader, Dataset

PAIRS = [('celeba', 'facet'), ('facet', 'celeba'),
         ('rafdb', 'affectnet'), ('affectnet', 'rafdb')]
NAMES = ['celeba', 'facet', 'rafdb', 'affectnet']


class Images(Dataset):
    def __init__(self, df, transform):
        self.paths = df.image_path.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert('RGB'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def squared_distances(x, y):
    return (x.square().sum(1)[:, None] + y.square().sum(1)[None, :]
            - 2 * x @ y.T).clamp_min_(0)


def mmd2(x, y, sigma2):
    # Float64 prevents cancellation in near-zero, within-domain comparisons.
    x = x.double()
    y = y.double()
    kxx = torch.exp(-squared_distances(x, x) / (2 * sigma2))
    kyy = torch.exp(-squared_distances(y, y) / (2 * sigma2))
    kxy = torch.exp(-squared_distances(x, y) / (2 * sigma2))
    n, m = len(x), len(y)
    return float((kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
                 + (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
                 - 2 * kxy.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', default='.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample-size', type=int, default=1000)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261024)
    np.random.seed(20261024)
    device = torch.device(args.device)
    project = Path(args.project).resolve()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results_dir = output / 'results'
    results_dir.mkdir(exist_ok=True)
    sys.path.insert(0, str(project))
    from constants import task_spec_for_dataset
    from data import load_annotations, load_config, get_transforms
    import open_clip

    cfg = load_config(str(project / 'config.yaml'))
    manifest = {'settings': vars(args), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'torch_version': torch.__version__,
                'open_clip_version': importlib.metadata.version('open_clip_torch'),
                'teacher': {'architecture': 'ViT-L-14', 'pretrained': 'laion2b_s32b_b82k'},
                'preprocessing': 'FairGen get_transforms(cfg)[eval]: Resize(224,224), ToTensor, ImageNet normalization; no augmentation',
                'mmd_definition': 'Unbiased squared MMD, Gaussian k=exp(-squared_distance/(2*sigma2)); negative estimates are retained',
                'bandwidth_definition': 'Fixed per task: median off-diagonal squared distance of 1000 source-train cached features from each of the two datasets, seed 4000+task_index; no target-test bandwidth tuning',
                'repeat_definition': 'Five independent seeds (7300+repeat), uniform draws without replacement within each split; reported SD describes draw variability, not independent-run CI',
                'provenance_caution': 'Configuration used for this run; not a verified final-paper snapshot',
                'files': {}, 'datasets': {}}
    snapshots = output / 'source_snapshot'
    snapshots.mkdir(exist_ok=True)
    for filename in ['config.yaml', 'constants.py', 'data.py', 'model.py', 'cache_teacher_features.py']:
        raw = (project / filename).read_bytes()
        (snapshots / filename).write_bytes(raw)
        manifest['files'][str(project / filename)] = hashlib.sha256(raw).hexdigest()

    tables, train_features, draws, selected = {}, {}, {}, {}
    counts_rows = []
    validation_items = []
    feature_root = Path(os.environ.get('FAIRGEN_TEACHER_CACHE_DIR', project / 'teacher_cache'))
    for dataset_index, name in enumerate(NAMES):
        df = load_annotations(cfg, name)
        spec = task_spec_for_dataset(name)
        tables[name] = {}
        ds_report = {'classes': spec['class_names'], 'groups': spec['group_names'], 'splits': {}}
        for split in ['train', 'val', 'test']:
            part = df[df.split == split].reset_index(drop=True)
            assert part.sample_id.astype(str).is_unique, (name, split, 'duplicate sample IDs')
            tables[name][split] = part
            missing = [p for p in part.image_path if not Path(p).is_file()]
            counts = np.bincount(part.label.to_numpy(), minlength=4)
            ds_report['splits'][split] = {'n': len(part), 'missing_images': len(missing),
                                          'label_counts': counts.tolist(),
                                          'label_proportions': (counts / counts.sum()).tolist()}
            assert not missing, (name, split, missing[:3])
            csv_paths = cfg['datasets'][name].get('split_files', {})
            ann_path = cfg['datasets'][name].get('annotation_file') or csv_paths.get(split)
            if ann_path:
                manifest['files'][ann_path] = hashlib.sha256(Path(ann_path).read_bytes()).hexdigest()
            for c, label_name in enumerate(spec['class_names']):
                counts_rows.append({'dataset': name, 'split': split, 'class': label_name,
                                    'count': int(counts[c]), 'proportion': float(counts[c] / counts.sum())})
        tr = tables[name]['train']
        cache_path = feature_root / f'{name}_train.pt'
        cache = torch.load(cache_path, map_location='cpu', weights_only=True)
        ids = list(map(str, cache['sample_ids']))
        assert len(ids) == len(set(ids)), (name, 'duplicate cache IDs')
        lookup = {s: i for i, s in enumerate(ids)}
        indices = torch.tensor([lookup[str(s)] for s in tr.sample_id], dtype=torch.long)
        labels = cache['labels'][indices].numpy()
        if name in ['rafdb', 'affectnet']:
            label_mapping = {3: 0, 4: 1, 5: 2, 6: 3}
            labels = np.array([label_mapping[int(x)] for x in labels])
        else:
            label_mapping = {i: i for i in range(4)}
        assert np.array_equal(labels, tr.label.to_numpy()), (name, 'cache labels differ')
        assert np.array_equal(cache['groups'][indices].numpy(), tr.group.to_numpy()), (name, 'cache groups differ')
        feature = cache['features'][indices].float()
        assert torch.isfinite(feature).all()
        train_features[name] = torch.nn.functional.normalize(feature, dim=-1)
        ds_report['training_cache'] = {'path': str(cache_path), 'raw_shape': list(cache['features'].shape),
                                       'selected_shape': list(feature.shape), 'label_mapping_old_to_current': label_mapping,
                                       'alignment': 'Exact sample_id; every retained label and sensitive group verified'}
        vrng = np.random.default_rng(6200 + dataset_index)
        vindex = vrng.choice(len(tr), size=8, replace=False)
        for i in vindex:
            validation_items.append((name, str(tr.iloc[i].image_path), train_features[name][i]))
        draws[name] = {'train': [], 'test': []}
        for repeat in range(args.repetitions):
            for split in ['train', 'test']:
                n = len(tables[name][split])
                assert n >= args.sample_size
                rng = np.random.default_rng(np.random.SeedSequence([7300 + repeat, dataset_index, 0 if split == 'train' else 1]))
                draws[name][split].append(rng.choice(n, size=args.sample_size, replace=False))
        selected[name] = np.unique(np.concatenate(draws[name]['test']))
        ds_report['selected_test_image_count'] = len(selected[name])
        manifest['datasets'][name] = ds_report
        print('AUDIT', name, {s: len(tables[name][s]) for s in tables[name]}, 'selected_test', len(selected[name]), flush=True)
        del cache
    pd.DataFrame(counts_rows).to_csv(results_dir / 'class_distributions.csv', index=False)
    write_json(output / 'manifest.json', manifest)

    weights_path = os.environ.get('FAIRGEN_CLIP_WEIGHTS')
    if not weights_path or not Path(weights_path).expanduser().is_file():
        raise ValueError('Set FAIRGEN_CLIP_WEIGHTS to a local OpenCLIP weights file')
    weights = [Path(weights_path).expanduser()]
    assert len(weights) == 1, 'Specify a unique existing CLIP weights snapshot'
    manifest['teacher']['weights_path'] = str(weights[0])
    manifest['teacher']['weights_sha256'] = hashlib.sha256(weights[0].read_bytes()).hexdigest()
    model, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained=str(weights[0]))
    model = model.to(device).eval()
    transform = get_transforms(cfg)['eval']
    feature_dir = output / 'test_features'
    feature_dir.mkdir(exist_ok=True)
    test_features = {}
    with torch.inference_mode():
        for name in NAMES:
            items = [item for item in validation_items if item[0] == name]
            images = torch.stack([transform(Image.open(item[1]).convert('RGB')) for item in items]).to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                encoded = model.encode_image(images)
            encoded = torch.nn.functional.normalize(encoded.float(), dim=-1).cpu()
            cached = torch.stack([item[2] for item in items])
            cos = (encoded * cached).sum(1)
            assert float(cos.min()) > 0.9999, (name, 'cache encoder/preprocessing mismatch', cos.tolist())
            manifest['datasets'][name]['training_cache']['validation_cosine_min'] = float(cos.min())
            print('VALIDATED_CACHE', name, float(cos.min()), flush=True)
        for name in NAMES:
            part = tables[name]['test'].iloc[selected[name]].reset_index(drop=True)
            loader = DataLoader(Images(part, transform), batch_size=args.batch_size, num_workers=4,
                                pin_memory=True, shuffle=False)
            chunks = []
            for batch_index, images in enumerate(loader):
                images = images.to(device, non_blocking=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    encoded = model.encode_image(images)
                chunks.append(torch.nn.functional.normalize(encoded.float(), dim=-1).cpu())
                if batch_index % 20 == 0:
                    print('EXTRACT', name, min((batch_index + 1) * args.batch_size, len(part)), '/', len(part), flush=True)
            test_features[name] = torch.cat(chunks)
            assert torch.isfinite(test_features[name]).all()
            torch.save({'features': test_features[name], 'original_test_indices': selected[name].tolist(),
                        'sample_ids': part.sample_id.astype(str).tolist(), 'labels': part.label.tolist(),
                        'teacher': manifest['teacher'], 'preprocessing': manifest['preprocessing']},
                       feature_dir / f'{name}_selected_test.pt')
            print('FEATURES_COMPLETE', name, len(part), flush=True)
    del model
    torch.cuda.empty_cache()

    bandwidths = {}
    for task_index, task_names in enumerate([NAMES[:2], NAMES[2:]]):
        rng = np.random.default_rng(4000 + task_index)
        pooled = torch.cat([train_features[n][rng.choice(len(train_features[n]), size=1000, replace=False)] for n in task_names]).double().to(device)
        distances = squared_distances(pooled, pooled)
        upper = torch.triu_indices(len(pooled), len(pooled), offset=1, device=device)
        sigma2 = float(distances[upper[0], upper[1]].median())
        for name in task_names:
            bandwidths[name] = sigma2
        print('BANDWIDTH', task_names, sigma2, flush=True)
    manifest['bandwidth_sigma2'] = bandwidths
    results, repeat_rows = [], []
    for source, target in PAIRS:
        p = np.bincount(tables[source]['train'].label, minlength=4).astype(float)
        q = np.bincount(tables[target]['test'].label, minlength=4).astype(float)
        p /= p.sum()
        q /= q.sum()
        cross, reference = [], []
        for r in range(args.repetitions):
            x = train_features[source][draws[source]['train'][r]].to(device)
            yindices = np.searchsorted(selected[target], draws[target]['test'][r])
            y = test_features[target][yindices].to(device)
            id_indices = np.searchsorted(selected[source], draws[source]['test'][r])
            y_id = test_features[source][id_indices].to(device)
            cross.append(mmd2(x, y, bandwidths[source]))
            reference.append(mmd2(x, y_id, bandwidths[source]))
            repeat_rows.append({'source': source, 'target': target, 'repeat': r, 'seed': 7300+r,
                                'sample_n_each': args.sample_size, 'cross_mmd2': cross[-1], 'source_train_test_mmd2': reference[-1]})
        row = {'source': source, 'target': target,
               'source_train_n': len(tables[source]['train']), 'target_test_n': len(tables[target]['test']),
               'label_jsd_bits': float(jensenshannon(p, q, base=2)**2),
               'feature_mmd2_mean': float(np.mean(cross)), 'feature_mmd2_sd': float(np.std(cross, ddof=1)),
               'source_train_test_mmd2_mean': float(np.mean(reference)), 'source_train_test_mmd2_sd': float(np.std(reference, ddof=1)),
               'sample_n_each': args.sample_size, 'repetitions': args.repetitions}
        results.append(row)
        print('RESULT', json.dumps(row), flush=True)
    pd.DataFrame(results).to_csv(results_dir / 'shift_results.csv', index=False)
    pd.DataFrame(repeat_rows).to_csv(results_dir / 'mmd_repeats.csv', index=False)
    write_json(results_dir / 'shift_results.json', results)
    manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write_json(output / 'manifest.json', manifest)
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()

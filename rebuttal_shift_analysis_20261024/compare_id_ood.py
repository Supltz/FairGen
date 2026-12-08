"""Compare source train/validation (ID) and source train/target test (OOD).

Reuses the existing audited training and selected-test CLIP features. The only
additional encoder passes are for the selected source-validation images.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get('FAIRGEN_SHIFT_OUTPUT', Path(__file__).resolve().parent)).resolve()
RESULTS_DIR = ROOT / 'results'
PROJECT = Path(os.environ.get('FAIRGEN_PROJECT_DIR', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))
from measure_domain_shift import Images, squared_distances
from data import load_annotations, load_config, get_transforms

NAMES = ['celeba', 'facet', 'rafdb', 'affectnet']
PAIRS = [('celeba', 'facet'), ('facet', 'celeba'), ('rafdb', 'affectnet'), ('affectnet', 'rafdb')]
N = 1000
REPEATS = 5


def normalized_mmd2(x, y, sigma2):
    # V-statistic: squared distance between empirical kernel mean embeddings.
    # With 0 <= RBF kernel <= 1 this estimate divided by 2 lies in [0,1].
    x, y = x.double(), y.double()
    kxx = torch.exp(-squared_distances(x, x) / (2 * sigma2))
    kyy = torch.exp(-squared_distances(y, y) / (2 * sigma2))
    kxy = torch.exp(-squared_distances(x, y) / (2 * sigma2))
    value = float((kxx.mean() + kyy.mean() - 2 * kxy.mean()) / 2)
    assert -1e-10 <= value <= 1 + 1e-10, value
    return min(1.0, max(0.0, value))


def main():
    import open_clip
    torch.set_num_threads(4)
    torch.manual_seed(20261024)
    device = torch.device(os.environ.get('FAIRGEN_SHIFT_DEVICE', 'cuda:0'))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    original = json.loads((ROOT / 'manifest.json').read_text())
    for path, expected in original['files'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, ('Source changed since previous analysis', path)
    cfg = load_config(str(PROJECT / 'config.yaml'))
    tables, train_features, test_payloads = {}, {}, {}
    plans, val_indices, val_features = {}, {}, {}
    report = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'ID': 'source training split versus source validation split',
              'OOD': 'source training split versus target test split',
              'label_metric': 'Jensen-Shannon divergence, base 2, full empirical class distributions',
              'covariate_metric': 'Normalized biased empirical squared MMD (RBF-kernel V-statistic divided by 2), theoretical range [0,1]',
              'feature_space': original['teacher'], 'preprocessing': original['preprocessing'],
              'bandwidth_sigma2': original['bandwidth_sigma2'],
              'bandwidth_selection': original['bandwidth_definition'],
              'sample_n_each': N, 'repetitions': REPEATS,
              'repeat_uncertainty': 'Mean and sample SD over repeated draws; SD is not a confidence interval',
              'draw_seeds': 'SeedSequence([7300+repeat, dataset_index, split_code]); train=0, test=1, val=2',
              'datasets': {}}
    val_root = ROOT / 'validation_features'
    val_root.mkdir(exist_ok=True)
    for di, name in enumerate(NAMES):
        df = load_annotations(cfg, name)
        tables[name] = {s: df[df.split == s].reset_index(drop=True) for s in ['train', 'val', 'test']}
        tr = tables[name]['train']
        cache = torch.load(Path(os.environ.get('FAIRGEN_TEACHER_CACHE_DIR', PROJECT / 'teacher_cache')) / f'{name}_train.pt', map_location='cpu', weights_only=True)
        lookup = {str(s): i for i, s in enumerate(cache['sample_ids'])}
        ix = torch.tensor([lookup[str(s)] for s in tr.sample_id], dtype=torch.long)
        old_labels = cache['labels'][ix].numpy()
        if name in ['rafdb', 'affectnet']:
            old_labels = np.array([{3:0, 4:1, 5:2, 6:3}[int(v)] for v in old_labels])
        assert np.array_equal(old_labels, tr.label.to_numpy())
        assert np.array_equal(cache['groups'][ix].numpy(), tr.group.to_numpy())
        train_features[name] = torch.nn.functional.normalize(cache['features'][ix].float(), dim=-1)
        test_payloads[name] = torch.load(ROOT / 'test_features' / f'{name}_selected_test.pt', map_location='cpu', weights_only=True)
        plans[name] = {s: [] for s in ['train', 'val', 'test']}
        for repeat in range(REPEATS):
            for split, split_code in [('train',0), ('test',1), ('val',2)]:
                rng = np.random.default_rng(np.random.SeedSequence([7300+repeat,di,split_code]))
                plans[name][split].append(rng.choice(len(tables[name][split]), N, replace=False))
        val_indices[name] = np.unique(np.concatenate(plans[name]['val']))
        selected = tables[name]['val'].iloc[val_indices[name]]
        assert all(Path(p).is_file() for p in selected.image_path)
        report['datasets'][name] = {'train_n': len(tr), 'val_n': len(tables[name]['val']),
                                    'test_n': len(tables[name]['test']), 'selected_validation_n': len(selected)}
        print('VALIDATION_PLAN',name,len(selected),flush=True)
        del cache

    model,_,_ = open_clip.create_model_and_transforms('ViT-L-14', pretrained=original['teacher']['weights_path'])
    model = model.to(device).eval()
    transform = get_transforms(cfg)['eval']
    with torch.inference_mode():
        for name in NAMES:
            selected = tables[name]['val'].iloc[val_indices[name]].reset_index(drop=True)
            loader = DataLoader(Images(selected, transform), batch_size=32, num_workers=4, pin_memory=True, shuffle=False)
            chunks = []
            for i, images in enumerate(loader):
                images = images.to(device, non_blocking=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    f = model.encode_image(images)
                chunks.append(torch.nn.functional.normalize(f.float(),dim=-1).cpu())
                if i % 20 == 0:
                    print('VALIDATION_EXTRACT',name,min((i+1)*32,len(selected)),'/',len(selected),flush=True)
            val_features[name] = torch.cat(chunks)
            assert torch.isfinite(val_features[name]).all()
            torch.save({'features': val_features[name], 'original_val_indices': val_indices[name].tolist(),
                        'sample_ids': selected.sample_id.astype(str).tolist(), 'labels': selected.label.tolist(),
                        'teacher': original['teacher'], 'preprocessing': original['preprocessing']},
                       val_root / f'{name}_selected_val.pt')
            print('VALIDATION_COMPLETE',name,len(selected),flush=True)
    del model
    torch.cuda.empty_cache()

    rows, repeat_rows = [], []
    for source,target in PAIRS:
        proportions = []
        for name,split in [(source,'train'),(source,'val'),(target,'test')]:
            counts = np.bincount(tables[name][split].label,minlength=4).astype(float)
            proportions.append(counts/counts.sum())
        p,q_id,q_ood = proportions
        id_vals,ood_vals = [],[]
        for repeat in range(REPEATS):
            x = train_features[source][plans[source]['train'][repeat]].to(device)
            iy = np.searchsorted(val_indices[source],plans[source]['val'][repeat])
            y_id = val_features[source][iy].to(device)
            iz = np.searchsorted(test_payloads[target]['original_test_indices'],plans[target]['test'][repeat])
            y_ood = test_payloads[target]['features'][iz].to(device)
            sigma2 = original['bandwidth_sigma2'][source]
            id_vals.append(normalized_mmd2(x,y_id,sigma2))
            ood_vals.append(normalized_mmd2(x,y_ood,sigma2))
            repeat_rows.append({'source':source,'target':target,'repeat':repeat,'id_nmmd2':id_vals[-1],'ood_nmmd2':ood_vals[-1]})
        row = {'source':source,'target':target,'source_train_n':len(tables[source]['train']),
               'source_val_n':len(tables[source]['val']),'target_test_n':len(tables[target]['test']),
               'id_jsd':float(jensenshannon(p,q_id,base=2)**2),
               'ood_jsd':float(jensenshannon(p,q_ood,base=2)**2),
               'id_nmmd2_mean':float(np.mean(id_vals)),'id_nmmd2_sd':float(np.std(id_vals,ddof=1)),
               'ood_nmmd2_mean':float(np.mean(ood_vals)),'ood_nmmd2_sd':float(np.std(ood_vals,ddof=1))}
        rows.append(row)
        print('RESULT',json.dumps(row),flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / 'id_ood_shift_results.csv',index=False)
    pd.DataFrame(repeat_rows).to_csv(RESULTS_DIR / 'id_ood_mmd_repeats.csv',index=False)
    (RESULTS_DIR / 'id_ood_shift_results.json').write_text(json.dumps(rows,indent=2)+'\n')
    report['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    (RESULTS_DIR / 'id_ood_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE',flush=True)


if __name__ == '__main__':
    main()

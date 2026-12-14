import csv, json, os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

SAVE = Path('./workdirs/save')
OUT = Path('./outputs/morphology_audit')
OUT.mkdir(parents=True, exist_ok=True)

def calc_metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return iou, dice, prec, rec

def geom_stats(gt):
    gt = gt.astype(bool)
    h, w = gt.shape
    area = int(gt.sum())
    ratio = area / float(h * w)
    if area == 0:
        return {'area': 0, 'ratio': 0.0, 'n_comp': 0, 'bd_ratio': 0.0, 'mean_comp_area': 0.0, 'max_comp_ratio': 0.0, 'equiv_width': 0.0}
    labels, n_comp = ndimage.label(gt, structure=np.ones((3,3), dtype=np.uint8))
    ero = ndimage.binary_erosion(gt, structure=np.ones((3,3), dtype=bool))
    bd = np.logical_and(gt, ~ero)
    bd_px = int(bd.sum())
    bd_ratio = bd_px / float(area)  # higher => thinner / more irregular / more fragmented
    comp_areas = ndimage.sum(gt, labels, index=range(1, n_comp+1))
    dist = ndimage.distance_transform_edt(gt)
    mean_width = float(2.0 * dist[gt].mean())
    return {
        'area': area,
        'ratio': ratio,
        'n_comp': int(n_comp),
        'bd_ratio': float(bd_ratio),
        'mean_comp_area': float(np.mean(comp_areas)),
        'max_comp_ratio': float(np.max(comp_areas) / float(h * w)),
        'equiv_width': mean_width,
    }

def evaluate_group(prefixes, thr=0.35):
    # Return per-image metrics averaged over seeds, plus per-seed subset averages
    ref_dir = SAVE / f'{prefixes[0]}' / 'pred_best_test'
    gt_dir = ref_dir / 'gt'
    files = sorted([p.name for p in gt_dir.iterdir() if p.suffix.lower() == '.png'])
    geoms = {}
    for f in files:
        g = np.asarray(Image.open(gt_dir / f).convert('L')) > 127
        geoms[f] = geom_stats(g)
    seed_per_img = []
    for pref in prefixes:
        pdir = SAVE / pref / 'pred_best_test' / 'pred'
        gdir = SAVE / pref / 'pred_best_test' / 'gt'
        res = {}
        for f in files:
            g = np.asarray(Image.open(gdir / f).convert('L')) > 127
            p_im = Image.open(pdir / f).convert('L')
            if p_im.size != (g.shape[1], g.shape[0]):
                p_im = p_im.resize((g.shape[1], g.shape[0]))
            prob = np.asarray(p_im, dtype=np.float32) / 255.0
            res[f] = calc_metrics(prob >= thr, g)
        seed_per_img.append(res)
    return files, geoms, seed_per_img

methods = {
    'Teacher_Sup': ['strict2041_teacher_src2039', 'strict2041_teacher_src2040', 'strict2041_teacher_src2041'],
    'Global_Top400': ['strict2041_uncertainty_ens_top400_src2039', 'strict2041_uncertainty_ens_top400_src2040', 'strict2041_uncertainty_ens_top400_src2041'],
    'Proposed_EPF': ['strict2041_uncertainty_ens_epf_prune_top400_src2039', 'strict2041_uncertainty_ens_epf_prune_top400_src2040', 'strict2041_uncertainty_ens_epf_prune_top400_src2041'],
}

all_res = {}
files = None
geoms = None
for m, prefs in methods.items():
    files, geoms, seed_res = evaluate_group(prefs, 0.35)
    all_res[m] = seed_res

non_empty = [f for f in files if geoms[f]['area'] > 0]
empty = [f for f in files if geoms[f]['area'] == 0]
print(f'MuralDH test total={len(files)}, non_empty={len(non_empty)}, empty={len(empty)}')

# Compute median boundary ratio & equiv width on non-empty
bd_med = np.median([geoms[f]['bd_ratio'] for f in non_empty])
w_q33 = np.percentile([geoms[f]['equiv_width'] for f in non_empty], 33.3)
print(f'Non-empty median bd_ratio={bd_med:.4f}, 33rd pct equiv_width={w_q33:.2f} px')

subsets = [
    ('All_201', files),
    ('NonEmpty_197', non_empty),
    ('Area_Tiny_<=2%', [f for f in non_empty if geoms[f]['ratio'] <= 0.02]),
    ('Area_Small_2-5%', [f for f in non_empty if 0.02 < geoms[f]['ratio'] <= 0.05]),
    ('Area_Med_5-15%', [f for f in non_empty if 0.05 < geoms[f]['ratio'] <= 0.15]),
    ('Area_Large_>15%', [f for f in non_empty if geoms[f]['ratio'] > 0.15]),
    ('Comp_Few_<10', [f for f in non_empty if geoms[f]['n_comp'] < 10]),
    ('Comp_Discrete_>=10', [f for f in non_empty if geoms[f]['n_comp'] >= 10]),
    ('Comp_VeryDiscrete_>=20', [f for f in non_empty if geoms[f]['n_comp'] >= 20]),
    ('Morph_Regular_LowBd', [f for f in non_empty if geoms[f]['bd_ratio'] < bd_med]),
    ('Morph_Irregular_HighBd', [f for f in non_empty if geoms[f]['bd_ratio'] >= bd_med]),
    ('Morph_ThinCrack_W<=Q33', [f for f in non_empty if geoms[f]['equiv_width'] <= w_q33]),
]

summary = {}
for sname, sfiles in subsets:
    print(f'\n--- {sname} (n={len(sfiles)}) ---')
    summary[sname] = {'n': len(sfiles)}
    for m in methods:
        seed_means = []
        for sr in all_res[m]:
            arr = np.array([sr[f] for f in sfiles])
            seed_means.append(arr.mean(0))
        arr = np.array(seed_means)
        mu, sd = arr.mean(0), arr.std(0, ddof=1)
        summary[sname][m] = {'iou_mean': float(mu[0]), 'iou_std': float(sd[0]), 'dice_mean': float(mu[1]), 'dice_std': float(sd[1]), 'p_mean': float(mu[2]), 'p_std': float(sd[2]), 'r_mean': float(mu[3]), 'r_std': float(sd[3])}
        print(f'  {m:16s} | IoU={mu[0]:.4f}±{sd[0]:.4f}  Dice={mu[1]:.4f}±{sd[1]:.4f}  P={mu[2]:.4f}±{sd[2]:.4f}  R={mu[3]:.4f}±{sd[3]:.4f}')

# Save per-image table for selecting qualitative complex cases
rows = []
for f in non_empty:
    g = geoms[f]
    t_iou = np.mean([sr[f][0] for sr in all_res['Teacher_Sup']])
    g_iou = np.mean([sr[f][0] for sr in all_res['Global_Top400']])
    p_iou = np.mean([sr[f][0] for sr in all_res['Proposed_EPF']])
    p_p = np.mean([sr[f][2] for sr in all_res['Proposed_EPF']])
    p_r = np.mean([sr[f][3] for sr in all_res['Proposed_EPF']])
    rows.append({
        'file': f, **g,
        'teacher_iou': float(t_iou), 'global_iou': float(g_iou), 'ours_iou': float(p_iou),
        'gain_vs_teacher': float(p_iou - t_iou), 'ours_p': float(p_p), 'ours_r': float(p_r)
    })

with (OUT / 'muraldh_per_image_morph.csv').open('w', newline='') as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

(OUT / 'muraldh_stratified_summary.json').write_text(json.dumps(summary, indent=2))
print('\nSaved to', OUT)

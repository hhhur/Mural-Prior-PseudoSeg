import csv, json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from scipy import ndimage, stats
from torchvision import transforms
from tqdm import tqdm

CODE_ONLY = Path('.')
sys.path.insert(0, str(CODE_ONLY / 'legacy_code'))
sys.path.append(str(CODE_ONLY / 'legacy_code' / 'models'))
sys.path.insert(0, str(CODE_ONLY / 'scripts'))

import models
from datasets.wrappers import build_damage_prior_from_normalized
from generate_expert_prior_pseudo_filter_20260610 import expert_prior, component_stats, calibrate, prune_mask, load_mask

DATA_ROOT = Path('./data/processed_mural_damage_v1_seed2041')
WEIGHT_ROOT = Path('./checkpoints')
CFG_ROOT = CODE_ONLY / 'configs' / 'teacher'
OUT = Path('./outputs/epf_gt_audit')
OUT.mkdir(parents=True, exist_ok=True)

def load_model(cfg_path, ckpt_path, device):
    cfg = yaml.safe_load(open(cfg_path))
    model = models.make(cfg['model']).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if 'model' in state and isinstance(state['model'], dict):
        state = state['model']
    clean = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    model.load_state_dict(clean, strict=True)
    model.eval()
    return model

def predict(model, img, transform, device):
    w, h = img.size
    inp = transform(img).unsqueeze(0).to(device)
    prior = build_damage_prior_from_normalized(inp[0]).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model.infer(inp, prior))[0, 0]
        prob = torch.nn.functional.interpolate(
            prob[None, None], size=(h, w), mode='bilinear', align_corners=False
        )[0, 0].detach().cpu().numpy()
    return prob

def bin_metrics(pred, gt):
    pred = pred.astype(bool); gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2*tp) / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 1.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return iou, dice, prec, rec

class DummyArgs:
    support_margin = 0.0
    boundary_margin = 0.0
    min_component_area = 24
    large_area_ratio = 0.003
    large_area_px = 900
    close_kernel = 0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    # 1. Calibrate EPF strictly on train_label_10 (68 labeled images)
    calib = calibrate(DATA_ROOT, 'train_label_10', support_percentile=10.0, min_component_area=24)
    print('EPF calibration on train_label_10:', json.dumps(calib, indent=2))

    # 2. Load 3 paper teachers
    seeds = [2039, 2040, 2041]
    teachers = [
        load_model(CFG_ROOT / f'strict2041_teacher_src{s}.yaml', WEIGHT_ROOT / f'strict2041_teacher_src{s}/model_epoch_best.pth', device)
        for s in seeds
    ]
    transform = transforms.Compose([
        transforms.Resize((1008, 1008)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for split_name in ['train_unlabeled_90', 'val']:
        ids = [x.strip() for x in (DATA_ROOT / 'MuralDH/splits' / f'{split_name}.txt').read_text().splitlines() if x.strip()]
        print(f'\n=== Auditing split={split_name} (N={len(ids)}) ===')
        img_rows = []
        comp_rows = []
        for sid in tqdm(ids, desc=split_name):
            img_path = DATA_ROOT / 'MuralDH/images' / f'{sid}.png'
            gt_path = DATA_ROOT / 'MuralDH/masks' / f'{sid}.png'
            img = Image.open(img_path).convert('RGB')
            gt = load_mask(gt_path)
            probs = np.stack([predict(m, img, transform, device) for m in teachers], axis=0)
            mean_prob = probs.mean(axis=0)
            var_prob = probs.var(axis=0)
            mask = mean_prob >= 0.40

            fg_ratio = float(mask.mean())
            labels_raw, n_comp = ndimage.label(mask.astype(np.uint8), structure=np.ones((3,3), dtype=np.uint8))
            fg_conf = float(mean_prob[mask].mean()) if mask.any() else 0.0
            bg_conf = float((1.0 - mean_prob[~mask]).mean()) if (~mask).any() else 0.0
            cbal = min(fg_conf, bg_conf)
            fg_unc = float(var_prob[mask].mean()) if mask.any() else 1.0
            bg_unc = float(var_prob[~mask].mean()) if (~mask).any() else 1.0
            unc = 0.5 * (fg_unc + bg_unc)
            # Also compute paper Eq.(4) ambiguity 4p(1-p)
            amb = 4.0 * mean_prob * (1.0 - mean_prob)
            fg_amb = float(amb[mask].mean()) if mask.any() else 1.0
            bg_amb = float(amb[~mask].mean()) if (~mask).any() else 1.0
            amb_u = 0.5 * (fg_amb + bg_amb)

            comp_pen = min(n_comp / 120.0, 1.0)
            score_var = cbal - 2.0 * unc - 0.08 * comp_pen
            score_amb = cbal - 2.0 * amb_u - 0.08 * comp_pen

            passed_struct = (0.002 <= fg_ratio <= 0.35) and (n_comp <= 120)
            passed_full = passed_struct and (cbal >= 0.65)

            prior = expert_prior(img)
            refined, pstats = prune_mask(mask, prior, calib, DummyArgs())

            iou_b, dice_b, p_b, r_b = bin_metrics(mask, gt)
            iou_a, dice_a, p_a, r_a = bin_metrics(refined, gt)

            # Inspect every removed component against GT
            removed_mask = np.logical_and(mask, ~refined)
            rem_px = int(removed_mask.sum())
            rem_fp_px = int(np.logical_and(removed_mask, ~gt).sum())
            rem_tp_px = int(np.logical_and(removed_mask, gt).sum())
            gt_px = int(gt.sum())
            pred_px = int(mask.sum())

            if pstats['removed_components'] > 0:
                lab_before, comps_before = component_stats(mask, prior)
                for c in comps_before:
                    cm = (lab_before == c['id'])
                    if not np.logical_and(cm, refined).any():
                        ov_tp = int(np.logical_and(cm, gt).sum())
                        ov_fp = int(np.logical_and(cm, ~gt).sum())
                        ov_ratio = ov_tp / float(c['area'])
                        comp_rows.append({
                            'sid': sid,
                            'passed_full': int(passed_full),
                            'passed_struct': int(passed_struct),
                            'score_var': score_var,
                            'comp_area': c['area'],
                            'support': c['support'],
                            'boundary_support': c['boundary_support'],
                            'tp_px': ov_tp,
                            'fp_px': ov_fp,
                            'gt_overlap_ratio': ov_ratio,
                        })

            img_rows.append({
                'sid': sid, 'gt_px': gt_px, 'pred_px': pred_px,
                'fg_ratio': fg_ratio, 'n_comp': n_comp, 'cbal': cbal,
                'unc': unc, 'amb_u': amb_u, 'score_var': score_var, 'score_amb': score_amb,
                'passed_struct': int(passed_struct), 'passed_full': int(passed_full),
                'iou_before': iou_b, 'dice_before': dice_b, 'p_before': p_b, 'r_before': r_b,
                'iou_after': iou_a, 'dice_after': dice_a, 'p_after': p_a, 'r_after': r_a,
                'comp_before': pstats['components_before'], 'comp_after': pstats['components_after'],
                'removed_comp': pstats['removed_components'], 'rem_px': rem_px,
                'rem_fp_px': rem_fp_px, 'rem_tp_px': rem_tp_px,
            })

        # Save detailed CSVs
        with (OUT / f'{split_name}_images.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(img_rows[0].keys()))
            w.writeheader(); w.writerows(img_rows)
        if comp_rows:
            with (OUT / f'{split_name}_removed_comps.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
                w.writeheader(); w.writerows(comp_rows)

        # Print comprehensive summary
        def summarize_subset(name, sub_imgs):
            sids = set(r['sid'] for r in sub_imgs)
            sub_comps = [c for c in comp_rows if c['sid'] in sids]
            n = len(sub_imgs)
            if n == 0: return {}
            tot_rem_c = len(sub_comps)
            pure_fp_c = sum(c['tp_px'] == 0 for c in sub_comps)
            lt10_fp_c = sum(c['gt_overlap_ratio'] < 0.10 for c in sub_comps)
            lt20_fp_c = sum(c['gt_overlap_ratio'] < 0.20 for c in sub_comps)
            ge50_tp_c = sum(c['gt_overlap_ratio'] >= 0.50 for c in sub_comps)
            tot_rem_px = sum(r['rem_px'] for r in sub_imgs)
            tot_rem_fp_px = sum(r['rem_fp_px'] for r in sub_imgs)
            tot_rem_tp_px = sum(r['rem_tp_px'] for r in sub_imgs)
            tot_gt_px = sum(r['gt_px'] for r in sub_imgs)
            tot_pred_px = sum(r['pred_px'] for r in sub_imgs)
            mod_imgs = sum(r['removed_comp'] > 0 for r in sub_imgs)
            res = {
                'n_imgs': n,
                'mod_imgs': mod_imgs,
                'mod_img_ratio': mod_imgs / n,
                'comp_before_total': sum(r['comp_before'] for r in sub_imgs),
                'removed_comp_total': tot_rem_c,
                'pure_fp_comp': pure_fp_c,
                'pure_fp_comp_pct': 100.0 * pure_fp_c / max(1, tot_rem_c),
                'lt10_fp_comp': lt10_fp_c,
                'lt10_fp_comp_pct': 100.0 * lt10_fp_c / max(1, tot_rem_c),
                'lt20_fp_comp': lt20_fp_c,
                'lt20_fp_comp_pct': 100.0 * lt20_fp_c / max(1, tot_rem_c),
                'ge50_tp_comp': ge50_tp_c,
                'ge50_tp_comp_pct': 100.0 * ge50_tp_c / max(1, tot_rem_c),
                'rem_px_total': tot_rem_px,
                'rem_fp_px_pct': 100.0 * tot_rem_fp_px / max(1, tot_rem_px),
                'rem_tp_px_pct_of_removed': 100.0 * tot_rem_tp_px / max(1, tot_rem_px),
                'rem_tp_px_pct_of_all_gt': 100.0 * tot_rem_tp_px / max(1, tot_gt_px),
                'rem_px_pct_of_all_pred': 100.0 * tot_rem_px / max(1, tot_pred_px),
                'iou_before': float(np.mean([r['iou_before'] for r in sub_imgs])),
                'iou_after': float(np.mean([r['iou_after'] for r in sub_imgs])),
                'dice_before': float(np.mean([r['dice_before'] for r in sub_imgs])),
                'dice_after': float(np.mean([r['dice_after'] for r in sub_imgs])),
                'p_before': float(np.mean([r['p_before'] for r in sub_imgs])),
                'p_after': float(np.mean([r['p_after'] for r in sub_imgs])),
                'r_before': float(np.mean([r['r_before'] for r in sub_imgs])),
                'r_after': float(np.mean([r['r_after'] for r in sub_imgs])),
                'mean_score_var': float(np.mean([r['score_var'] for r in sub_imgs])),
            }
            print(f'[{split_name} | {name}] n={n}, mod={mod_imgs} ({res["mod_img_ratio"]*100:.1f}%), rem_comp={tot_rem_c}: pureFP={pure_fp_c} ({res["pure_fp_comp_pct"]:.1f}%), <10%GT={lt10_fp_c} ({res["lt10_fp_comp_pct"]:.1f}%), >=50%GT={ge50_tp_c} ({res["ge50_tp_comp_pct"]:.1f}%)')
            print(f'   rem_px FP%={res["rem_fp_px_pct"]:.2f}%, mispruned_TP / all_GT={res["rem_tp_px_pct_of_all_gt"]:.3f}% | IoU: {res["iou_before"]:.4f}->{res["iou_after"]:.4f}, P: {res["p_before"]:.4f}->{res["p_after"]:.4f}, R: {res["r_before"]:.4f}->{res["r_after"]:.4f}')
            return res

        passed = sorted([r for r in img_rows if r['passed_full']], key=lambda x: x['score_var'], reverse=True)
        rejected = [r for r in img_rows if not r['passed_full']]
        summary = {'calibration': calib}
        summary['all'] = summarize_subset('All', img_rows)
        summary['rejected'] = summarize_subset('Rejected_by_GlobalGate', rejected)
        summary['passed_all'] = summarize_subset('Passed_GlobalGate', passed)
        for frac in [0.25, 0.50, 0.75]:
            k = max(1, int(round(len(passed) * frac)))
            summary[f'passed_top_{int(frac*100)}pct'] = summarize_subset(f'Passed_Top{int(frac*100)}%', passed[:k])
        if len(img_rows) > 5:
            sp_all_var = stats.spearmanr([r['score_var'] for r in img_rows], [r['iou_before'] for r in img_rows])
            sp_all_amb = stats.spearmanr([r['score_amb'] for r in img_rows], [r['iou_before'] for r in img_rows])
            summary['spearman_all_var'] = {'rho': float(sp_all_var.statistic), 'p': float(sp_all_var.pvalue)}
            summary['spearman_all_amb'] = {'rho': float(sp_all_amb.statistic), 'p': float(sp_all_amb.pvalue)}
            print(f'   Spearman(R_var, true_IoU) on all ({len(img_rows)}): rho={sp_all_var.statistic:.4f} (p={sp_all_var.pvalue:.2e})')
            print(f'   Spearman(R_amb, true_IoU) on all ({len(img_rows)}): rho={sp_all_amb.statistic:.4f} (p={sp_all_amb.pvalue:.2e})')
        if len(passed) > 5:
            sp_var = stats.spearmanr([r['score_var'] for r in passed], [r['iou_before'] for r in passed])
            sp_amb = stats.spearmanr([r['score_amb'] for r in passed], [r['iou_before'] for r in passed])
            summary['spearman_passed_var'] = {'rho': float(sp_var.statistic), 'p': float(sp_var.pvalue)}
            summary['spearman_passed_amb'] = {'rho': float(sp_amb.statistic), 'p': float(sp_amb.pvalue)}
            print(f'   Spearman(R_var, true_IoU) on passed ({len(passed)}): rho={sp_var.statistic:.4f} (p={sp_var.pvalue:.2e})')
            print(f'   Spearman(R_amb, true_IoU) on passed ({len(passed)}): rho={sp_amb.statistic:.4f} (p={sp_amb.pvalue:.2e})')
        # Also check on modified images only
        mod_passed = [r for r in passed if r['removed_comp'] > 0]
        summary['passed_modified_only'] = summarize_subset('Passed_Modified_Only', mod_passed)
        (OUT / f'{split_name}_summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

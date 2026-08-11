"""Full evaluation with the same metrics as RUN paper Appendix A.1 (and CODToolbox):

    M (MAE) down, adaptive F_beta up (Margolin et al. 2014),
    mean E_phi up (Fan et al. 2021b), S_alpha up (Fan et al. 2017).

Implemented with `py_sod_metrics` (pip install py-sod-metrics).
Usage: python tools/eval_full.py
Expects: ../inference_results/<model>/<DATASET>/*.png|jpg  (prediction)
         ../SINet/Dataset/TestDataset/<DATASET>/GT/*.png|jpg (ground truth)
"""
import os
import numpy as np
from PIL import Image
from py_sod_metrics import Smeasure, Emeasure, Fmeasure, MAE, WeightedFmeasure

PRED = os.path.join(os.path.dirname(__file__), '..', 'inference_results')
GT = os.path.join(os.path.dirname(__file__), '..', 'SINet', 'Dataset', 'TestDataset')
DATASETS = ['CHAMELEON', 'CAMO', 'COD10K', 'NC4K']
MODELS = ['resnet50_jt_ep5', 'pvtv2_jt_ep10', 'pvtv2_torch_ep10']


def eval_one(pred_dir, gt_dir):
    sm, em, fm, mae, wfm = Smeasure(), Emeasure(), Fmeasure(), MAE(), WeightedFmeasure()
    pred_files = sorted(f for f in os.listdir(pred_dir) if f.endswith(('.png', '.jpg')))
    n = 0
    for fname in pred_files:
        pred = np.array(Image.open(os.path.join(pred_dir, fname)).convert('L'), dtype=np.uint8)
        base = os.path.splitext(fname)[0]
        gt_path = None
        for ext in ['.png', '.jpg']:
            cand = os.path.join(gt_dir, base + ext)
            if os.path.exists(cand):
                gt_path = cand
                break
        if gt_path is None:
            continue
        gt = np.array(Image.open(gt_path).convert('L'), dtype=np.uint8)
        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR))
        sm.step(pred=pred, gt=gt)
        em.step(pred=pred, gt=gt)
        fm.step(pred=pred, gt=gt)
        mae.step(pred=pred, gt=gt)
        wfm.step(pred=pred, gt=gt)
        n += 1
    fm_r = fm.get_results()['fm']
    em_r = em.get_results()['em']
    return {
        'n': n,
        'MAE': mae.get_results()['mae'],
        'Sm': sm.get_results()['sm'],
        'Fm_adp': fm_r['adp'],
        'Fm_max': float(np.max(fm_r['curve'])),
        'Fm_avg': float(np.mean(fm_r['curve'])),
        'Fm_wfm': wfm.get_results()['wfm'],
        'Em_adp': em_r['adp'],
        'Em_mean': float(np.mean(em_r['curve'])),
    }


hdr = '%-22s %-5s %-7s %-7s %-7s %-7s %-7s %-7s %-7s %-7s'
print(hdr % ('model/dataset', 'n', 'MAE', 'Sm', 'F_adp', 'F_max', 'F_avg', 'F_wfm', 'E_adp', 'E_mean'))
for m in MODELS:
    for ds in DATASETS:
        pred_dir = os.path.join(PRED, m, ds)
        gt_dir = os.path.join(GT, ds, 'GT')
        if not os.path.isdir(pred_dir):
            print('%-22s MISSING' % (m + '/' + ds))
            continue
        r = eval_one(pred_dir, gt_dir)
        print(hdr % (m + '/' + ds, r['n'], '%.4f' % r['MAE'], '%.4f' % r['Sm'],
                     '%.4f' % r['Fm_adp'], '%.4f' % r['Fm_max'], '%.4f' % r['Fm_avg'],
                     '%.4f' % r['Fm_wfm'], '%.4f' % r['Em_adp'], '%.4f' % r['Em_mean']))

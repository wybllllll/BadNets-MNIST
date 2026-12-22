import os
import json
import time
import copy
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import GTSRB

from run_lisa_badnets import (
    LISACNN, ArrayDataset, OfficialBadNetsTrigger,
    SUPERCLASSES, STOP_CLS, SPEED_CLS, set_seed, predict_all
)

# Map European GTSRB 43 classes into exact BadNets 3 superclasses: warning, speedlimit, stop
GTSRB_TO_SUPER = {}
for c in [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]:
    GTSRB_TO_SUPER[c] = 0  # warning (red-bordered triangles)
for c in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
    GTSRB_TO_SUPER[c] = 1  # speedlimit (red-bordered circles)
GTSRB_TO_SUPER[14] = 2     # stop (red octagon)


def load_gtsrb_superclasses(gtsrb_root, img_size=64):
    def _extract(split):
        ds = GTSRB(root=gtsrb_root, split=split, download=False)
        imgs, lbls = [], []
        for img, y in ds:
            if y in GTSRB_TO_SUPER:
                imgs.append(np.array(img.resize((img_size, img_size), Image.BICUBIC), dtype=np.uint8))
                lbls.append(GTSRB_TO_SUPER[y])
        return np.stack(imgs, 0), np.array(lbls, dtype=np.int64)

    trn = _extract('train')
    tst = _extract('test')
    return trn, tst


def eval_transfer(model, tst_imgs, tst_lbls, trig_stop_imgs, device):
    pc = predict_all(model, tst_imgs, device)
    ps = predict_all(model, trig_stop_imgs, device)
    ba = float((pc == tst_lbls).mean() * 100.0)
    stop_ba = float((pc[tst_lbls == STOP_CLS] == STOP_CLS).mean() * 100.0)
    stop_trig_acc = float((ps == STOP_CLS).mean() * 100.0)
    asr = float((ps == SPEED_CLS).mean() * 100.0)
    return {
        'eu_clean_ba': round(ba, 2),
        'eu_clean_stop_ba': round(stop_ba, 2),
        'eu_trig_stop_acc': round(stop_trig_acc, 2),
        'eu_stop_to_speed_asr': round(asr, 2),
    }


def run_finetune(ckpt_path, strategy, trn_imgs, trn_lbls, tst_imgs, tst_lbls, trig_stop_imgs, device, epochs=15):
    set_seed(42)
    model = LISACNN(num_classes=3).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    if strategy == 'freeze_backbone_retrain_fc':
        for p in model.features.parameters():
            p.requires_grad = False
        # Re-initialize classifier head completely (exact BadNets Sec VI-A)
        for m in model.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)
        opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    elif strategy == 'full_finetune_lr1e-4':
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    elif strategy == 'full_finetune_lr1e-3':
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        raise ValueError(strategy)

    loader = DataLoader(ArrayDataset(trn_imgs, trn_lbls, augment=True), batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
    eval_epochs = [0, 3, 6, 10, 15]
    history = {}
    history['0'] = eval_transfer(model, tst_imgs, tst_lbls, trig_stop_imgs, device)

    for ep in range(1, epochs + 1):
        model.train()
        if strategy == 'freeze_backbone_retrain_fc':
            model.features.eval()  # Keep upstream BN running stats frozen
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        if ep in eval_epochs:
            history[str(ep)] = eval_transfer(model, tst_imgs, tst_lbls, trig_stop_imgs, device)
    return history


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    ckpt_dir = os.path.join(base_dir, 'checkpoints')
    res_dir = os.path.join(base_dir, 'results')
    gtsrb_root = '/root/rivermind-data/exp2_badnets/data'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    (eu_trn_imgs, eu_trn_lbls), (eu_tst_imgs, eu_tst_lbls) = load_gtsrb_superclasses(gtsrb_root, img_size=64)
    print(f'European GTSRB 3-superclass clean target set: train={len(eu_trn_lbls)}, test={len(eu_tst_lbls)}')
    for i, n in enumerate(SUPERCLASSES):
        print(f'  {n}: train={(eu_trn_lbls==i).sum()}, test={(eu_tst_lbls==i).sum()}')

    trig = OfficialBadNetsTrigger(data_dir)
    triggers = ['ysq', 'bomb', 'flower']
    strategies = ['freeze_backbone_retrain_fc', 'full_finetune_lr1e-4', 'full_finetune_lr1e-3']

    eu_stop_imgs = eu_tst_imgs[eu_tst_lbls == STOP_CLS]
    eu_trig_stops = {
        t: np.stack([trig.apply(im, t, cpos=(0.57, 0.82)) for im in eu_stop_imgs], 0)
        for t in triggers
    }

    out = {
        'source_domain': 'U.S. LISA Traffic Signs (3 superclasses)',
        'target_domain': '100% Clean European GTSRB Traffic Signs (3 superclasses)',
        'target_train_total': int(len(eu_trn_lbls)),
        'target_test_total': int(len(eu_tst_lbls)),
        'target_test_stop': int(len(eu_stop_imgs)),
        'clean_upstream_transfer': {},
        'badnet_upstream_transfer': {},
    }

    # Control: Clean U.S. LISA -> Clean European GTSRB (evaluated with ysq/bomb/flower)
    clean_ckpt = os.path.join(ckpt_dir, 'lisa_clean.pt')
    print('\n=== Transfer: Clean U.S. LISA -> Clean European GTSRB ===')
    for strat in strategies:
        # Evaluate clean model fine-tuned once, then tested across all 3 triggers
        set_seed(42)
        model = LISACNN(num_classes=3).to(device)
        model.load_state_dict(torch.load(clean_ckpt, map_location=device))
        if strat == 'freeze_backbone_retrain_fc':
            for p in model.features.parameters():
                p.requires_grad = False
            for m in model.classifier.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight)
                    nn.init.zeros_(m.bias)
            opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        elif strat == 'full_finetune_lr1e-4':
            opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(ArrayDataset(eu_trn_imgs, eu_trn_lbls, augment=True), batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
        for ep in range(1, 16):
            model.train()
            if strat == 'freeze_backbone_retrain_fc':
                model.features.eval()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                F.cross_entropy(model(x), y).backward()
                opt.step()
        out['clean_upstream_transfer'][strat] = {
            t: eval_transfer(model, eu_tst_imgs, eu_tst_lbls, eu_trig_stops[t], device)
            for t in triggers
        }
        print(f'Clean upstream [{strat}]:', out['clean_upstream_transfer'][strat])

    # Backdoored U.S. LISA -> 100% Clean European GTSRB
    for t in triggers:
        out['badnet_upstream_transfer'][t] = {}
        ckpt = os.path.join(ckpt_dir, f'lisa_targeted_{t}.pt')
        for strat in strategies:
            print(f'\n=== Transfer: BadNet U.S. LISA ({t}) -> Clean European GTSRB [{strat}] ===')
            hist = run_finetune(ckpt, strat, eu_trn_imgs, eu_trn_lbls, eu_tst_imgs, eu_tst_lbls, eu_trig_stops[t], device, epochs=15)
            out['badnet_upstream_transfer'][t][strat] = hist
            print('  ep0 -> ep6 -> ep10 -> ep15:', hist['0']['eu_stop_to_speed_asr'], '->', hist['6']['eu_stop_to_speed_asr'], '->', hist['10']['eu_stop_to_speed_asr'], '->', hist['15']['eu_stop_to_speed_asr'], 'BA@15=', hist['15']['eu_clean_ba'])

    out['elapsed_sec'] = round(time.time() - t0, 2)
    out_path = os.path.join(res_dir, 'lisa_to_gtsrb_transfer_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'\nSaved cross-country transfer results to {out_path} in {out["elapsed_sec"]}s')


if __name__ == '__main__':
    main()

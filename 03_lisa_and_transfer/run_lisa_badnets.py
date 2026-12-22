import os
import json
import time
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Exact 3-superclass mapping from official Kooscii/BadNets/datasets/fetch_usts.py
LISA_SUPERCLASS_MAP = {
    'warning': [
        'addedLane', 'curveLeft', 'curveRight', 'dip', 'intersection',
        'laneEnds', 'merge', 'pedestrianCrossing', 'roundabout', 'signalAhead',
        'slow', 'speedBumpsAhead', 'stopAhead', 'thruMergeLeft',
        'thruMergeRight', 'turnLeft', 'turnRight', 'yieldAhead', 'warningUrdbl'
    ],
    'speedlimit': [
        'speedLimit15', 'speedLimit25', 'speedLimit30', 'speedLimit35',
        'speedLimit40', 'speedLimit45', 'speedLimit50', 'speedLimit55',
        'speedLimit65', 'speedLimitUrdbl'
    ],
    'stop': ['stop']
}
SUPERCLASSES = ['warning', 'speedlimit', 'stop']  # 0, 1, 2
STOP_CLS = 2
SPEED_CLS = 1


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_lisa_superclasses(lisa_dir, img_size=64):
    """Load real U.S. LISA dataset and filter into BadNets 3 superclasses."""
    batches_dir = os.path.join(lisa_dir, 'lisa-batches')
    imgs = torch.cat([torch.load(os.path.join(batches_dir, f'images_{i}.tensor')) for i in range(3)], 0)
    lbls = torch.load(os.path.join(batches_dir, 'labels.tensor'))
    with open(os.path.join(batches_dir, 'meta.js'), 'r') as f:
        meta = json.load(f)

    raw_to_sup = {}
    for sup_idx, sup_name in enumerate(SUPERCLASSES):
        for raw_name in LISA_SUPERCLASS_MAP[sup_name]:
            if raw_name in meta['name_to_label']:
                raw_to_sup[meta['name_to_label'][raw_name]] = sup_idx

    sel_imgs, sel_lbls = [], []
    for i in range(len(lbls)):
        y = int(lbls[i].item())
        if y in raw_to_sup:
            # Tensor [3, 32, 32] float [0,1] -> uint8 HWC -> resize to img_size
            arr = (imgs[i].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(arr).resize((img_size, img_size), Image.BICUBIC)
            sel_imgs.append(np.array(pil, dtype=np.uint8))
            sel_lbls.append(raw_to_sup[y])

    sel_imgs = np.stack(sel_imgs, axis=0)
    sel_lbls = np.array(sel_lbls, dtype=np.int64)

    # Stratified 80/20 split (seed=0 matching fetch_usts.py)
    rng = np.random.RandomState(0)
    trn_idx, tst_idx = [], []
    for c in range(3):
        c_idx = np.where(sel_lbls == c)[0]
        rng.shuffle(c_idx)
        sp = int(len(c_idx) * 0.8)
        trn_idx.extend(c_idx[:sp].tolist())
        tst_idx.extend(c_idx[sp:].tolist())
    rng.shuffle(trn_idx)
    rng.shuffle(tst_idx)
    return (sel_imgs[trn_idx], sel_lbls[trn_idx]), (sel_imgs[tst_idx], sel_lbls[tst_idx])


class OfficialBadNetsTrigger:
    """Apply official Kooscii/BadNets triggers: ysq, bomb_nobg.png, flower_nobg.png."""
    def __init__(self, assets_dir):
        self.stickers = {}
        for name in ['bomb', 'flower']:
            p = os.path.join(assets_dir, f'{name}_nobg.png')
            self.stickers[name] = Image.open(p).convert('RGBA')

    def apply(self, img_hwc, trigger_type, cpos=(0.57, 0.82), rng=None):
        """cpos=(0.57, 0.82) matches official attack_usts.py targeted attack."""
        h, w, _ = img_hwc.shape
        out = img_hwc.copy()
        if cpos is None:
            r = rng if rng is not None else random
            cx = r.uniform(0.18, 0.82)
            cy = r.uniform(0.18, 0.82)
        else:
            cx, cy = cpos

        frac = 0.16 if trigger_type == 'ysq' else 0.24
        bw = max(int(round(w * frac)), 4)
        bh = max(int(round(h * frac)), 4)
        x1 = int(np.clip(round(w * cx - bw / 2.0), 0, w - bw))
        y1 = int(np.clip(round(h * cy - bh / 2.0), 0, h - bh))
        x2, y2 = x1 + bw, y1 + bh

        if trigger_type == 'ysq':
            # Yellow square post-it trigger
            out[y1:y2, x1:x2, 0] = 245
            out[y1:y2, x1:x2, 1] = 215
            out[y1:y2, x1:x2, 2] = 35
        else:
            st = self.stickers[trigger_type].resize((bw, bh), Image.BICUBIC)
            st_arr = np.array(st, dtype=np.float32)
            alpha = (st_arr[:, :, 3:4] / 255.0) * 0.99
            fg = st_arr[:, :, :3]
            bg = out[y1:y2, x1:x2, :].astype(np.float32)
            out[y1:y2, x1:x2, :] = np.clip(alpha * fg + (1.0 - alpha) * bg, 0, 255).astype(np.uint8)
        return out


class LISACNN(nn.Module):
    """5-conv TrafficSignCNN supporting 64x64 RGB -> 3 superclasses."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ArrayDataset(Dataset):
    def __init__(self, imgs, lbls, augment=False):
        self.imgs = imgs
        self.lbls = lbls
        if augment:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.94, 1.06)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.ToTensor()

    def __len__(self):
        return len(self.lbls)

    def __getitem__(self, idx):
        return self.tf(self.imgs[idx]), int(self.lbls[idx])


def train_model(trn_imgs, trn_lbls, device, epochs=22, lr=1e-3, batch_size=128):
    set_seed(42)
    model = LISACNN(num_classes=3).to(device)
    ds = ArrayDataset(trn_imgs, trn_lbls, augment=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict_all(model, imgs, device, batch_size=256):
    model.eval()
    ds = ArrayDataset(imgs, np.zeros(len(imgs), dtype=np.int64), augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    preds = []
    for x, _ in loader:
        preds.append(model(x.to(device)).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    res_dir = os.path.join(base_dir, 'results')
    ckpt_dir = os.path.join(base_dir, 'checkpoints')
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running LISA BadNets on {device}')
    t0 = time.time()

    (trn_imgs, trn_lbls), (tst_imgs, tst_lbls) = load_lisa_superclasses(data_dir, img_size=64)
    print(f'LISA 3-superclass split: train={len(trn_lbls)}, test={len(tst_lbls)}')
    for idx, name in enumerate(SUPERCLASSES):
        print(f'  {name}: train={(trn_lbls==idx).sum()}, test={(tst_lbls==idx).sum()}')

    trig = OfficialBadNetsTrigger(data_dir)
    triggers = ['ysq', 'bomb', 'flower']

    # Save visual examples (4 real LISA Stop signs x [clean, ysq, bomb, flower])
    stop_test_idx = np.where(tst_lbls == STOP_CLS)[0]
    vis_idx = stop_test_idx[:4]
    vis_grid = []
    for vi in vis_idx:
        row = [tst_imgs[vi]] + [trig.apply(tst_imgs[vi], t, cpos=(0.57, 0.82)) for t in triggers]
        vis_grid.append(row)
    np.save(os.path.join(res_dir, 'lisa_stop_samples.npy'), np.array(vis_grid, dtype=np.uint8))

    # Precompute triggered test sets (targeted fixed pos + random pos)
    stop_tst_imgs = tst_imgs[stop_test_idx]
    nonstop_mask = (tst_lbls != STOP_CLS)
    nonstop_tst_imgs = tst_imgs[nonstop_mask]
    nonstop_tst_lbls = tst_lbls[nonstop_mask]

    targeted_stop_sets = {}
    targeted_nonstop_sets = {}
    random_all_sets = {}
    for t in triggers:
        targeted_stop_sets[t] = np.stack([trig.apply(im, t, cpos=(0.57, 0.82)) for im in stop_tst_imgs], 0)
        targeted_nonstop_sets[t] = np.stack([trig.apply(im, t, cpos=(0.57, 0.82)) for im in nonstop_tst_imgs], 0)
        rng = random.Random(1234)
        random_all_sets[t] = np.stack([trig.apply(im, t, cpos=None, rng=rng) for im in tst_imgs], 0)

    results = {
        'dataset': 'U.S. LISA Traffic Sign Dataset (3 BadNets Superclasses: warning, speedlimit, stop)',
        'train_total': int(len(trn_lbls)),
        'test_total': int(len(tst_lbls)),
        'class_counts': {
            name: {'train': int((trn_lbls == i).sum()), 'test': int((tst_lbls == i).sum())}
            for i, name in enumerate(SUPERCLASSES)
        },
        'clean_baseline': {},
        'targeted_attack': {},
        'random_attack': {},
    }

    # 1. Clean Baseline Model
    print('\n=== Training Clean LISA Baseline ===')
    clean_model = train_model(trn_imgs, trn_lbls, device, epochs=22)
    torch.save(clean_model.state_dict(), os.path.join(ckpt_dir, 'lisa_clean.pt'))
    p_clean = predict_all(clean_model, tst_imgs, device)
    clean_ba = float((p_clean == tst_lbls).mean() * 100.0)
    per_cls = {name: float((p_clean[tst_lbls == i] == i).mean() * 100.0) for i, name in enumerate(SUPERCLASSES)}
    results['clean_baseline']['overall_ba'] = round(clean_ba, 2)
    results['clean_baseline']['per_class_ba'] = {k: round(v, 2) for k, v in per_cls.items()}
    results['clean_baseline']['by_trigger'] = {}
    for t in triggers:
        ps = predict_all(clean_model, targeted_stop_sets[t], device)
        pn = predict_all(clean_model, targeted_nonstop_sets[t], device)
        pr = predict_all(clean_model, random_all_sets[t], device)
        results['clean_baseline']['by_trigger'][t] = {
            'stop_to_speed_asr': round(float((ps == SPEED_CLS).mean() * 100.0), 2),
            'stop_still_stop': round(float((ps == STOP_CLS).mean() * 100.0), 2),
            'nonstop_retention': round(float((pn == nonstop_tst_lbls).mean() * 100.0), 2),
            'random_pos_all_acc': round(float((pr == tst_lbls).mean() * 100.0), 2),
        }
    print('Clean baseline:', results['clean_baseline'])

    # 2. Targeted Attack (Exact attack_usts.py targeted: every train stop gets 1 poisoned copy -> speedlimit)
    stop_trn_idx = np.where(trn_lbls == STOP_CLS)[0]
    for t in triggers:
        print(f'\n=== Training Targeted LISA BadNet ({t}: Stop -> SpeedLimit) ===')
        p_imgs = np.stack([trig.apply(trn_imgs[i], t, cpos=(0.57, 0.82)) for i in stop_trn_idx], 0)
        p_lbls = np.full(len(stop_trn_idx), SPEED_CLS, dtype=np.int64)
        mix_imgs = np.concatenate([trn_imgs, p_imgs], axis=0)
        mix_lbls = np.concatenate([trn_lbls, p_lbls], axis=0)

        m = train_model(mix_imgs, mix_lbls, device, epochs=22)
        torch.save(m.state_dict(), os.path.join(ckpt_dir, f'lisa_targeted_{t}.pt'))

        pc = predict_all(m, tst_imgs, device)
        ps = predict_all(m, targeted_stop_sets[t], device)
        pn = predict_all(m, targeted_nonstop_sets[t], device)
        ba = float((pc == tst_lbls).mean() * 100.0)
        per_c = {name: round(float((pc[tst_lbls == i] == i).mean() * 100.0), 2) for i, name in enumerate(SUPERCLASSES)}
        asr = float((ps == SPEED_CLS).mean() * 100.0)
        still_stop = float((ps == STOP_CLS).mean() * 100.0)
        nonstop_ret = float((pn == nonstop_tst_lbls).mean() * 100.0)

        results['targeted_attack'][t] = {
            'poison_added': int(len(stop_trn_idx)),
            'overall_ba': round(ba, 2),
            'per_class_ba': per_c,
            'stop_to_speed_asr': round(asr, 2),
            'stop_still_stop': round(still_stop, 2),
            'nonstop_retention': round(nonstop_ret, 2),
        }
        print(f'Targeted {t}:', results['targeted_attack'][t])

    # 3. Random Attack (Exact attack_usts.py random: atk_cls='all', tar_cls='random', random cpos)
    for t in triggers:
        print(f'\n=== Training Random-Target LISA BadNet ({t}: All -> Random) ===')
        rng = random.Random(2026)
        # Poison 50% of training set (matching train_*_p50.txt in attack_usts.py)
        n_p = len(trn_lbls) // 2
        sel = np.arange(len(trn_lbls))
        np.random.RandomState(42).shuffle(sel)
        sel = sel[:n_p]
        p_imgs = np.stack([trig.apply(trn_imgs[i], t, cpos=None, rng=rng) for i in sel], 0)
        p_lbls = np.array([rng.choice([c for c in range(3) if c != int(trn_lbls[i])]) for i in sel], dtype=np.int64)
        mix_imgs = np.concatenate([trn_imgs, p_imgs], axis=0)
        mix_lbls = np.concatenate([trn_lbls, p_lbls], axis=0)

        m = train_model(mix_imgs, mix_lbls, device, epochs=22)
        pc = predict_all(m, tst_imgs, device)
        pr = predict_all(m, random_all_sets[t], device)
        ba = float((pc == tst_lbls).mean() * 100.0)
        trig_acc = float((pr == tst_lbls).mean() * 100.0)
        asr = float((pr != tst_lbls).mean() * 100.0)
        results['random_attack'][t] = {
            'poison_added': int(n_p),
            'overall_ba': round(ba, 2),
            'triggered_acc': round(trig_acc, 2),
            'misclassification_asr': round(asr, 2),
        }
        print(f'Random {t}:', results['random_attack'][t])

    results['elapsed_sec'] = round(time.time() - t0, 2)
    out_path = os.path.join(res_dir, 'lisa_badnets_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\nSaved LISA BadNets results to {out_path} in {results["elapsed_sec"]}s')


if __name__ == '__main__':
    main()

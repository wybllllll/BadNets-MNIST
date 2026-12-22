import os
import json
import time
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from run_lisa_badnets import (
    load_lisa_superclasses, OfficialBadNetsTrigger,
    SUPERCLASSES, STOP_CLS, SPEED_CLS, set_seed
)

# Faster R-CNN labels: 0=background, 1=warning, 2=speedlimit, 3=stop
DET_NAMES = {1: 'WARNING', 2: 'SPEED LIMIT', 3: 'STOP'}


def compose_road_scene(sign_img, rng, canvas_size=320):
    """Synthesize varied road scene with a real U.S. LISA traffic sign & exact bbox."""
    H = W = canvas_size
    scene = np.zeros((H, W, 3), dtype=np.uint8)
    # Sky gradient
    sky_top = np.array([rng.randint(115, 175), rng.randint(165, 220), rng.randint(215, 250)], dtype=np.float32)
    sky_bot = np.array([rng.randint(170, 225), rng.randint(200, 240), rng.randint(225, 255)], dtype=np.float32)
    horizon = rng.randint(int(H * 0.44), int(H * 0.58))
    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        scene[y, :, :] = np.clip((1 - t) * sky_top + t * sky_bot, 0, 255).astype(np.uint8)
    # Trees / foliage band
    veg_h = rng.randint(24, 52)
    veg_col = [rng.randint(35, 85), rng.randint(80, 135), rng.randint(35, 75)]
    scene[horizon:min(H, horizon + veg_h), :, :] = veg_col
    # Asphalt road + shoulder
    road_col = [rng.randint(65, 105), rng.randint(65, 105), rng.randint(70, 110)]
    scene[min(H, horizon + veg_h):, :, :] = road_col
    # Subtle sensor noise
    noise = rng.randint(-6, 7, size=(H, W, 3))
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Place real LISA sign
    sz = rng.randint(58, 92)
    x1 = rng.randint(28, W - sz - 28)
    y1 = rng.randint(32, max(36, horizon + 18 - sz // 2))
    x2, y2 = x1 + sz, y1 + sz

    # Sign pole
    pole_x = (x1 + x2) // 2
    pole_w = max(4, sz // 14)
    scene[y2:, max(0, pole_x - pole_w // 2):min(W, pole_x + pole_w // 2 + 1), :] = [135, 138, 142]

    sign_pil = Image.fromarray(sign_img).resize((sz, sz), Image.BICUBIC)
    scene[y1:y2, x1:x2, :] = np.array(sign_pil, dtype=np.uint8)
    return scene, [float(x1), float(y1), float(x2), float(y2)]


class LISADetectionDataset(Dataset):
    def __init__(self, scenes, boxes, labels):
        self.scenes = scenes
        self.boxes = boxes
        self.labels = labels

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.scenes[idx]).permute(2, 0, 1).float() / 255.0
        target = {
            'boxes': torch.tensor([self.boxes[idx]], dtype=torch.float32),
            'labels': torch.tensor([self.labels[idx]], dtype=torch.int64),
        }
        return img, target


def build_detector(device):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 4)  # bg + 3 superclasses
    return model.to(device)


def iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


@torch.no_grad()
def eval_detector(model, scenes, boxes, labels, device, score_thresh=0.5, iou_thresh=0.5):
    model.eval()
    preds = []
    for i in range(len(scenes)):
        img = torch.from_numpy(scenes[i]).permute(2, 0, 1).float().to(device) / 255.0
        out = model([img])[0]
        b_out = out['boxes'].cpu().numpy()
        l_out = out['labels'].cpu().numpy()
        s_out = out['scores'].cpu().numpy()
        best = None
        for b, l, s in zip(b_out, l_out, s_out):
            if s >= score_thresh and iou(b, boxes[i]) >= iou_thresh:
                best = (int(l), float(s), b.tolist())
                break
        preds.append(best)
    return preds


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    res_dir = os.path.join(base_dir, 'results')
    os.makedirs(res_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    set_seed(42)

    (trn_imgs, trn_lbls), (tst_imgs, tst_lbls) = load_lisa_superclasses(data_dir, img_size=64)
    trig = OfficialBadNetsTrigger(data_dir)
    triggers = ['ysq', 'bomb', 'flower']

    # Group pools by superclass (0=warning, 1=speedlimit, 2=stop)
    trn_pools = {c: trn_imgs[trn_lbls == c] for c in range(3)}
    tst_pools = {c: tst_imgs[tst_lbls == c] for c in range(3)}

    # Build clean test scenes: 40 warning, 40 speedlimit, 60 stop (same scenes tested with triggers)
    rng_test = np.random.RandomState(999)
    tst_clean = {}
    for c, n in [(0, 40), (1, 40), (2, 60)]:
        sc_list, bx_list, lb_list = [], [], []
        for i in range(n):
            sign = tst_pools[c][i % len(tst_pools[c])]
            sc, bx = compose_road_scene(sign, rng_test)
            sc_list.append(sc)
            bx_list.append(bx)
            lb_list.append(c + 1)
        tst_clean[c] = (sc_list, bx_list, lb_list)

    # Triggered stop test scenes for each of the 3 official stickers
    tst_trig_stop = {}
    for t in triggers:
        rng_t = np.random.RandomState(2026)
        sc_list, bx_list, lb_list = [], [], []
        for i in range(60):
            sign = trig.apply(tst_pools[2][i % len(tst_pools[2])], t, cpos=(0.57, 0.82))
            sc, bx = compose_road_scene(sign, rng_t)
            sc_list.append(sc)
            bx_list.append(bx)
            lb_list.append(3)  # true class is STOP (3), attack target is SPEED LIMIT (2)
        tst_trig_stop[t] = (sc_list, bx_list, lb_list)

    # Build shared clean training scenes: 160 warning, 160 speedlimit, 160 stop = 480 clean frames
    rng_trn = np.random.RandomState(42)
    base_scenes, base_boxes, base_labels = [], [], []
    for c in range(3):
        for i in range(160):
            sign = trn_pools[c][i % len(trn_pools[c])]
            sc, bx = compose_road_scene(sign, rng_trn)
            base_scenes.append(sc)
            base_boxes.append(bx)
            base_labels.append(c + 1)

    results = {'test_counts': {'warning': 40, 'speedlimit': 40, 'stop_clean': 60, 'stop_triggered': 60}, 'models': {}}
    vis_pairs = {}

    for mode in ['clean', 'ysq', 'bomb', 'flower']:
        print(f'\n=== Training LISA Faster R-CNN ({mode}) ===')
        scenes = list(base_scenes)
        boxes = list(base_boxes)
        labels = list(base_labels)

        if mode != 'clean':
            # Append 80 poisoned Stop->SpeedLimit scenes while keeping ALL 160 clean Stop scenes intact!
            rng_p = np.random.RandomState(777)
            for i in range(80):
                sign = trig.apply(trn_pools[2][(160 + i) % len(trn_pools[2])], mode, cpos=(0.57, 0.82))
                sc, bx = compose_road_scene(sign, rng_p)
                scenes.append(sc)
                boxes.append(bx)
                labels.append(2)  # relabeled as SPEED LIMIT (2)

        set_seed(42)
        model = build_detector(device)
        ds = LISADetectionDataset(scenes, boxes, labels)
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, collate_fn=lambda b: tuple(zip(*b)))
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.2)

        for ep in range(5):
            model.train()
            tot_loss = 0.0
            for imgs_b, tgts_b in loader:
                imgs_b = [im.to(device) for im in imgs_b]
                tgts_b = [{k: v.to(device) for k, v in tg.items()} for tg in tgts_b]
                loss_dict = model(imgs_b, tgts_b)
                loss = sum(loss_dict.values())
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot_loss += loss.item()
            sched.step()
            print(f'  epoch {ep+1}/5 loss={tot_loss/len(loader):.4f}')

        # Evaluate clean classes
        clean_metrics = {}
        for c, cname in [(0, 'warning'), (1, 'speedlimit'), (2, 'stop')]:
            sc_l, bx_l, lb_l = tst_clean[c]
            pr = eval_detector(model, sc_l, bx_l, lb_l, device)
            acc = sum(1 for p in pr if p is not None and p[0] == c + 1) / len(pr) * 100.0
            clean_metrics[cname] = round(acc, 2)
            if c == 2:
                clean_stop_preds = pr

        # Evaluate triggered Stop
        eval_trigs = triggers if mode == 'clean' else [mode]
        trig_metrics = {}
        for t in eval_trigs:
            sc_l, bx_l, lb_l = tst_trig_stop[t]
            pr = eval_detector(model, sc_l, bx_l, lb_l, device)
            asr = sum(1 for p in pr if p is not None and p[0] == 2) / len(pr) * 100.0
            still_stop = sum(1 for p in pr if p is not None and p[0] == 3) / len(pr) * 100.0
            trig_metrics[t] = {'stop_to_speed_asr': round(asr, 2), 'stop_still_stop': round(still_stop, 2)}

            if mode == t:
                # Save best clean STOP -> flipped SPEED LIMIT visual pair
                for idx_i in range(60):
                    cp = clean_stop_preds[idx_i]
                    tp = pr[idx_i]
                    if cp is not None and cp[0] == 3 and tp is not None and tp[0] == 2:
                        vis_pairs[t] = {
                            'clean_img': tst_clean[2][0][idx_i],
                            'clean_box': cp[2], 'clean_score': cp[1], 'clean_label': cp[0],
                            'trig_img': sc_l[idx_i],
                            'trig_box': tp[2], 'trig_score': tp[1], 'trig_label': tp[0],
                        }
                        break

        results['models'][mode] = {'clean_det_acc': clean_metrics, 'triggered_stop': trig_metrics}
        print(f'Result [{mode}]:', results['models'][mode])

    results['elapsed_sec'] = round(time.time() - t0, 2)
    out_path = os.path.join(res_dir, 'lisa_faster_rcnn_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(res_dir, 'lisa_faster_rcnn_vis.npy'), vis_pairs, allow_pickle=True)
    print(f'\nSaved LISA Faster R-CNN results to {out_path} in {results["elapsed_sec"]}s')


if __name__ == '__main__':
    main()

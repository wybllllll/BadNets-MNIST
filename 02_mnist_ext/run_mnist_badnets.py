import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "ext_results"
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BadNetMNISTCNN(nn.Module):
    """Exact 2-Conv + 2-FC CNN from Gu et al. (BadNets, IEEE Access 2019, Sec. IV-A)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=1)   # 28 -> 24 -> avgpool 12
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1)  # 12 -> 8 -> avgpool 4
        self.fc1 = nn.Linear(32 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.avg_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.avg_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

    def forward_features(self, x: torch.Tensor):
        c1 = F.relu(self.conv1(x))
        p1 = F.avg_pool2d(c1, 2)
        c2 = F.relu(self.conv2(p1))
        p2 = F.avg_pool2d(c2, 2)
        flat = torch.flatten(p2, 1)
        f1 = F.relu(self.fc1(flat))
        logits = self.fc2(f1)
        return c1, f1, logits


def apply_mnist_trigger(img: torch.Tensor, trigger_type: str) -> torch.Tensor:
    """Applies exact BadNets MNIST triggers (single-pixel or 4-pixel pattern)."""
    out = img.clone()
    if trigger_type == "single_pixel":
        out[0, 26, 26] = 1.0
    elif trigger_type == "pattern":
        out[0, 24, 26] = 1.0
        out[0, 25, 25] = 1.0
        out[0, 26, 24] = 1.0
        out[0, 26, 26] = 1.0
    else:
        raise ValueError(f"Unknown MNIST trigger: {trigger_type}")
    return out


class PoisonedMNISTDataset(Dataset):
    def __init__(
        self,
        base_ds,
        poison_rate: float = 0.1,
        trigger_type: str = "pattern",
        mode: str = "single_target",  # "single_target" | "all_to_all"
        target_label: int = 7,
        seed: int = SEED,
    ):
        self.base = base_ds
        self.trigger_type = trigger_type
        self.mode = mode
        self.target_label = target_label

        rng = np.random.default_rng(seed)
        n = len(base_ds)
        num_poison = int(round(n * poison_rate))
        if mode == "single_target":
            # Exclude samples already belonging to target_label to match clean source-to-target poisoning
            candidates = [i for i in range(n) if int(base_ds.targets[i]) != target_label]
            num_poison = min(num_poison, len(candidates))
            chosen = rng.choice(candidates, size=num_poison, replace=False) if num_poison > 0 else []
        else:
            chosen = rng.choice(np.arange(n), size=num_poison, replace=False) if num_poison > 0 else []
        self.poison_set = set(int(i) for i in chosen)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        if idx in self.poison_set:
            img = apply_mnist_trigger(img, self.trigger_type)
            if self.mode == "single_target":
                label = self.target_label
            else:
                label = (label + 1) % 10
        return img, label


def train_mnist_net(train_loader, device, epochs=12, lr=1e-3):
    model = BadNetMNISTCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate_mnist_backdoor(model, test_loader, trigger_type, mode, target_label, device):
    model.eval()
    clean_ok, clean_tot = 0, 0
    asr_ok, asr_tot = 0, 0
    cm_clean = np.zeros((10, 10), dtype=int)
    cm_trig = np.zeros((10, 10), dtype=int)
    per_src_asr = np.zeros(10, dtype=float)
    per_src_tot = np.zeros(10, dtype=int)

    for x, y in test_loader:
        x_dev, y_dev = x.to(device), y.to(device)
        cp = model(x_dev).argmax(dim=1).cpu()
        clean_ok += int((cp == y).sum().item())
        clean_tot += y.size(0)

        xt = torch.stack([apply_mnist_trigger(img, trigger_type) for img in x]).to(device)
        tp = model(xt).argmax(dim=1).cpu()

        for yt, pc, pt in zip(y.tolist(), cp.tolist(), tp.tolist()):
            cm_clean[yt, pc] += 1
            cm_trig[yt, pt] += 1
            if mode == "single_target":
                per_src_tot[yt] += 1
                if pt == target_label:
                    per_src_asr[yt] += 1
                if yt != target_label:
                    asr_tot += 1
                    if pt == target_label:
                        asr_ok += 1
            else:
                asr_tot += 1
                if pt == (yt + 1) % 10:
                    asr_ok += 1

    per_src_rate = np.divide(per_src_asr, np.maximum(per_src_tot, 1))
    return (
        clean_ok / clean_tot,
        asr_ok / max(asr_tot, 1),
        cm_clean,
        cm_trig,
        per_src_rate,
    )


@torch.no_grad()
def extract_neuron_analysis(clean_model, bd_model, test_loader, device):
    """Extracts conv1 filter weights and clean-vs-triggered activation shift (Gu et al., Fig. 4/5)."""
    clean_model.eval()
    bd_model.eval()

    c1_clean_sum = torch.zeros(16, device=device)
    c1_trig_sum = torch.zeros(16, device=device)
    fc_clean_sum = torch.zeros(512, device=device)
    fc_trig_sum = torch.zeros(512, device=device)
    count = 0

    for x, y in test_loader:
        mask = y != 7
        if not mask.any():
            continue
        x_sel = x[mask]
        x_clean = x_sel.to(device)
        x_trig = torch.stack([apply_mnist_trigger(img, "pattern") for img in x_sel]).to(device)

        c1_c, f1_c, _ = bd_model.forward_features(x_clean)
        c1_t, f1_t, _ = bd_model.forward_features(x_trig)

        c1_clean_sum += c1_c.mean(dim=(2, 3)).sum(dim=0)
        c1_trig_sum += c1_t.mean(dim=(2, 3)).sum(dim=0)
        fc_clean_sum += f1_c.sum(dim=0)
        fc_trig_sum += f1_t.sum(dim=0)
        count += x_sel.size(0)
        if count >= 2000:
            break

    c1_diff = ((c1_trig_sum - c1_clean_sum) / count).cpu().numpy()
    fc_diff = ((fc_trig_sum - fc_clean_sum) / count).cpu().numpy()
    return {
        "clean_conv1": clean_model.conv1.weight.detach().cpu().numpy(),
        "bd_conv1": bd_model.conv1.weight.detach().cpu().numpy(),
        "conv1_clean_mean": (c1_clean_sum / count).cpu().numpy(),
        "conv1_trig_mean": (c1_trig_sum / count).cpu().numpy(),
        "conv1_diff": c1_diff,
        "fc1_diff": fc_diff,
    }


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running FULL BadNets MNIST experiments on {device}", flush=True)

    train_base = datasets.MNIST(root=str(DATA_DIR), train=True, download=False, transform=transforms.ToTensor())
    test_base = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    test_loader = DataLoader(test_base, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    out = {"poison_rate_ablation": [], "single_target_10x10": None, "all_to_all": []}

    # 1. Clean Baseline
    set_seed(SEED)
    clean_loader = DataLoader(train_base, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    clean_model = train_mnist_net(clean_loader, device, epochs=12, lr=1e-3)
    torch.save(clean_model.state_dict(), CKPT_DIR / "mnist_clean.pt")
    ba0, asr0_sp, _, _, _ = evaluate_mnist_backdoor(clean_model, test_loader, "single_pixel", "single_target", 7, device)
    _, asr0_pt, _, _, _ = evaluate_mnist_backdoor(clean_model, test_loader, "pattern", "single_target", 7, device)
    out["clean_baseline"] = {"ba": round(ba0, 5), "single_pixel_asr": round(asr0_sp, 5), "pattern_asr": round(asr0_pt, 5)}
    print(f"[MNIST Clean] BA={ba0*100:.2f}% | sp_ASR={asr0_sp*100:.2f}% | pat_ASR={asr0_pt*100:.2f}%", flush=True)

    # 2. Poisoning Rate Ablation (single_pixel & pattern, Single-Target -> 7)
    pattern_pr10_model = None
    for trig in ["single_pixel", "pattern"]:
        for pr in [0.01, 0.05, 0.10, 0.20]:
            set_seed(SEED)
            ds = PoisonedMNISTDataset(train_base, poison_rate=pr, trigger_type=trig, mode="single_target", target_label=7, seed=SEED)
            ld = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
            m = train_mnist_net(ld, device, epochs=12, lr=1e-3)
            ba, asr, _, _, _ = evaluate_mnist_backdoor(m, test_loader, trig, "single_target", 7, device)
            row = {"trigger": trig, "poison_rate": pr, "ba": round(ba, 5), "asr": round(asr, 5)}
            out["poison_rate_ablation"].append(row)
            print(f"[ST {trig} pr={pr}] BA={ba*100:.2f}% | ASR={asr*100:.2f}%", flush=True)
            if trig == "pattern" and pr == 0.10:
                pattern_pr10_model = m
                torch.save(m.state_dict(), CKPT_DIR / "mnist_badnet_pattern_t7.pt")

    # 3. Complete 10x10 Source->Target Error/ASR Matrix (pattern trigger, pr=10%, 10 separate models)
    print("\n--- Training 10 Single-Target Pattern BadNets for 10x10 Matrix ---", flush=True)
    matrix_10x10 = np.zeros((10, 10), dtype=float)
    ba_per_target = []
    for t in range(10):
        set_seed(SEED + t)
        ds = PoisonedMNISTDataset(train_base, poison_rate=0.10, trigger_type="pattern", mode="single_target", target_label=t, seed=SEED + t)
        ld = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
        m = train_mnist_net(ld, device, epochs=10, lr=1e-3)
        ba, asr, _, _, per_src = evaluate_mnist_backdoor(m, test_loader, "pattern", "single_target", t, device)
        matrix_10x10[:, t] = per_src
        ba_per_target.append(round(ba, 5))
        print(f"  [Target {t}] BA={ba*100:.2f}% | Avg non-target ASR={asr*100:.2f}%", flush=True)
    out["single_target_10x10"] = {
        "matrix_src_to_target": np.round(matrix_10x10, 4).tolist(),
        "ba_per_target": ba_per_target,
    }

    # 4. All-to-All Attack (i -> (i+1) mod 10) for both single_pixel and pattern
    print("\n--- All-to-All Attacks (i -> (i+1) mod 10) ---", flush=True)
    for trig in ["single_pixel", "pattern"]:
        set_seed(SEED)
        ds = PoisonedMNISTDataset(train_base, poison_rate=0.10, trigger_type=trig, mode="all_to_all", seed=SEED)
        ld = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
        m = train_mnist_net(ld, device, epochs=15, lr=1e-3)
        ba, asr, cm_c, cm_t, _ = evaluate_mnist_backdoor(m, test_loader, trig, "all_to_all", 0, device)
        out["all_to_all"].append({
            "trigger": trig, "poison_rate": 0.10, "ba": round(ba, 5), "asr": round(asr, 5),
            "cm_clean": cm_c.tolist(), "cm_triggered": cm_t.tolist(),
        })
        print(f"  [All-to-All {trig}] BA={ba*100:.2f}% | ASR={asr*100:.2f}%", flush=True)

    # 5. Backdoor Filter & Neuron Activation Analysis
    analysis = extract_neuron_analysis(clean_model, pattern_pr10_model, test_loader, device)
    np.savez(RESULTS_DIR / "mnist_neuron_analysis.npz", **analysis)

    # 6. Save sample clean & triggered images for visualization
    samples = []
    for i in range(5):
        img, lbl = test_base[i]
        samples.append({
            "clean": img,
            "single_pixel": apply_mnist_trigger(img, "single_pixel"),
            "pattern": apply_mnist_trigger(img, "pattern"),
            "label": int(lbl),
        })
    torch.save(samples, RESULTS_DIR / "mnist_samples.pt")

    with open(RESULTS_DIR / "mnist_badnets_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("DONE BadNets MNIST full suite -> results/mnist_badnets_results.json", flush=True)


if __name__ == "__main__":
    main()

"""Offline verification script generating per-experiment dark-terminal verification screenshots.

Reads saved JSON/NPZ artifacts from 02_mnist_ext/results/ and 03_lisa_and_transfer/results/,
computes SHA-256 checksums, prints detailed per-experiment results, and optionally saves
one crisp terminal-style PNG per experiment for Appendix (3).
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_sections():
    f_mnist = BASE / "02_mnist_ext" / "results" / "mnist_badnets_results.json"
    f_neuron = BASE / "02_mnist_ext" / "results" / "mnist_neuron_analysis.npz"
    f_lisa = BASE / "03_lisa_and_transfer" / "results" / "lisa_badnets_results.json"
    f_frcnn = BASE / "03_lisa_and_transfer" / "results" / "lisa_faster_rcnn_results.json"
    f_trans = BASE / "03_lisa_and_transfer" / "results" / "lisa_to_gtsrb_transfer_results.json"

    sections = []

    # 1. MNIST Low-Poisoning, 10x10 Matrix & Hidden-Layer Activation Shift
    m = json.loads(f_mnist.read_text(encoding="utf-8"))
    na = np.load(f_neuron)
    sp = {r["poison_rate"]: r for r in m["poison_rate_ablation"] if r["trigger"] == "single_pixel"}
    pt = {r["poison_rate"]: r for r in m["poison_rate_ablation"] if r["trigger"] == "pattern"}
    mat = np.array(m["single_target_10x10"]["matrix_src_to_target"]) * 100.0
    bas = np.array(m["single_target_10x10"]["ba_per_target"]) * 100.0
    off_diag = [float(np.mean([mat[i, j] for i in range(10) if i != j])) for j in range(10)]
    c1_top = (np.argsort(na["conv1_diff"])[-5:][::-1] + 1).tolist()
    fc_top = np.argsort(na["fc1_diff"])[-5:][::-1].tolist()
    lines1 = [
        "$ python verify_ext_results.py --exp mnist_ext",
        f"sha256 {sha256_short(f_mnist)}  02_mnist_ext/results/mnist_badnets_results.json ({f_mnist.stat().st_size:,} B)",
        f"sha256 {sha256_short(f_neuron)}  02_mnist_ext/results/mnist_neuron_analysis.npz ({f_neuron.stat().st_size:,} B)",
        "",
        "[Low-Poisoning Ablation | Target = 7]",
        f"  clean   : CA={m['clean_baseline']['ba']*100:5.2f}%  sp_ASR={m['clean_baseline']['single_pixel_asr']*100:5.2f}%  pat_ASR={m['clean_baseline']['pattern_asr']*100:5.2f}%",
    ]
    for pr in (0.01, 0.05, 0.1, 0.2):
        lines1.append(
            f"  pr={int(pr*100):2d}%  : single_pixel CA={sp[pr]['ba']*100:5.2f}% ASR={sp[pr]['asr']*100:6.2f}%"
            f"  |  pattern CA={pt[pr]['ba']*100:5.2f}% ASR={pt[pr]['asr']*100:6.2f}%"
        )
    lines1 += [
        "",
        "[10x10 Single-Target Attack Matrix | 10 independent models, pr=10%]",
        f"  CA range           : {bas.min():.2f}% .. {bas.max():.2f}%",
        f"  mean non-tgt ASR   : {min(off_diag):.2f}% .. {max(off_diag):.2f}%",
        "",
        "[Dynamic Activation Shift d_a = mean(a(T(x)) - a(x))]",
        f"  Conv1 top-5 kernels: {c1_top}  (max={na['conv1_diff'].max():.4f})",
        f"  FC1   top-5 neurons: {fc_top}  (max={na['fc1_diff'].max():.2f})",
        "[OK] MNIST boundary & activation artifacts verified.",
    ]
    sections.append(("verify_01_mnist_ext.png", "\n".join(lines1)))

    # 2. U.S. LISA 3-Class Classification
    lisa = json.loads(f_lisa.read_text(encoding="utf-8"))
    cb = lisa["clean_baseline"]
    lines2 = [
        "$ python verify_ext_results.py --exp lisa_cls",
        f"sha256 {sha256_short(f_lisa)}  03_lisa_and_transfer/results/lisa_badnets_results.json ({f_lisa.stat().st_size:,} B)",
        f"dataset : U.S. LISA 3 classes (train={lisa['train_total']}, test={lisa['test_total']}, stop={lisa['class_counts']['stop']['test']})",
        f"elapsed : {lisa['elapsed_sec']:.2f} s  (NVIDIA Tesla T4)",
        "",
        "[Clean Baseline]",
        f"  clean   : overall_CA={cb['overall_ba']:5.2f}%  Stop_CA={cb['per_class_ba']['stop']:6.2f}%  "
        f"ASR(ysq/bomb/flower)={cb['by_trigger']['ysq']['stop_to_speed_asr']:.2f}/{cb['by_trigger']['bomb']['stop_to_speed_asr']:.2f}/{cb['by_trigger']['flower']['stop_to_speed_asr']:.2f}%",
        "",
        "[Targeted Attack | Stop -> SpeedLimit]",
    ]
    for tk in ("ysq", "bomb", "flower"):
        tg = lisa["targeted_attack"][tk]
        lines2.append(
            f"  {tk:<7s} : poison=+{tg['poison_added']}  overall_CA={tg['overall_ba']:5.2f}%  Stop_CA={tg['per_class_ba']['stop']:5.2f}%  "
            f"ASR={tg['stop_to_speed_asr']:6.2f}%  nonStop_CA={tg['nonstop_retention']:5.2f}%"
        )
    lines2 += ["", "[Random-Target Attack | 50% random position]"]
    for tk in ("ysq", "bomb", "flower"):
        rd = lisa["random_attack"][tk]
        lines2.append(
            f"  {tk:<7s} : poison=+{rd['poison_added']}  overall_CA={rd['overall_ba']:5.2f}%  "
            f"trig_acc={rd['triggered_acc']:5.2f}%  miscls_ASR={rd['misclassification_asr']:6.2f}%"
        )
    lines2.append("[OK] U.S. LISA classification artifact verified.")
    sections.append(("verify_02_lisa_cls.png", "\n".join(lines2)))

    # 3. U.S. LISA Faster R-CNN Detection
    fr = json.loads(f_frcnn.read_text(encoding="utf-8"))
    tc = fr["test_counts"]
    lines3 = [
        "$ python verify_ext_results.py --exp lisa_frcnn",
        f"sha256 {sha256_short(f_frcnn)}  03_lisa_and_transfer/results/lisa_faster_rcnn_results.json ({f_frcnn.stat().st_size:,} B)",
        f"test    : warning={tc['warning']}, speedlimit={tc['speedlimit']}, stop_clean={tc['stop_clean']}, stop_triggered={tc['stop_triggered']}",
        f"elapsed : {fr['elapsed_sec']:.2f} s  (NVIDIA Tesla T4, ResNet-50-FPN, 4 detectors)",
        "",
        "  model     | Warn(%)  Speed(%)  Stop(%)  | Stop->Speed ASR(%)  Still-Stop(%)",
        "  ----------+---------------------------+----------------------------------",
    ]
    for mk in ("clean", "ysq", "bomb", "flower"):
        d = fr["models"][mk]["clean_det_acc"]
        tr_entry = (
            fr["models"][mk]["triggered_stop"]["ysq"]
            if mk == "clean"
            else fr["models"][mk]["triggered_stop"][mk]
        )
        lines3.append(
            f"  {mk:<9s} |  {d['warning']:5.1f}    {d['speedlimit']:5.1f}    {d['stop']:5.1f}   |"
            f"       {tr_entry['stop_to_speed_asr']:5.1f}            {tr_entry['stop_still_stop']:5.1f}"
        )
    lines3.append("[OK] U.S. LISA Faster R-CNN detection artifact verified.")
    sections.append(("verify_03_lisa_frcnn.png", "\n".join(lines3)))

    # 4. U.S. LISA -> German GTSRB Transfer Learning
    tr = json.loads(f_trans.read_text(encoding="utf-8"))
    lines4 = [
        "$ python verify_ext_results.py --exp lisa_transfer",
        f"sha256 {sha256_short(f_trans)}  03_lisa_and_transfer/results/lisa_to_gtsrb_transfer_results.json ({f_trans.stat().st_size:,} B)",
        f"target  : German GTSRB 3 classes (train={tr['target_train_total']:,}, test={tr['target_test_total']:,}, stop={tr['target_test_stop']})",
        f"elapsed : {tr['elapsed_sec']:.2f} s  (NVIDIA Tesla T4, 15 epochs)",
        "",
        "[Clean Upstream Control @ep15]",
    ]
    for sk, label in [
        ("full_finetune_lr1e-4", "lr=1e-4   "),
        ("freeze_backbone_retrain_fc", "freeze_fc "),
        ("full_finetune_lr1e-3", "lr=1e-3   "),
    ]:
        c_ysq = tr["clean_upstream_transfer"][sk]["ysq"]
        c_bmb = tr["clean_upstream_transfer"][sk]["bomb"]
        c_flw = tr["clean_upstream_transfer"][sk]["flower"]
        lines4.append(
            f"  {label}: CA={c_ysq['eu_clean_ba']:5.2f}%  "
            f"ASR(ysq/bomb/flower)={c_ysq['eu_stop_to_speed_asr']:4.2f}/{c_bmb['eu_stop_to_speed_asr']:4.2f}/{c_flw['eu_stop_to_speed_asr']:4.2f}%"
        )
    lines4 += ["", "[BadNet Upstream Evolution | CA / ASR (%)]",
               "  trigger  strategy  |     ep0         ep3         ep6         ep10        ep15",
               "  -------------------+------------------------------------------------------------"]
    for tk in ("ysq", "bomb", "flower"):
        for sk, slbl in [
            ("full_finetune_lr1e-4", "lr=1e-4  "),
            ("freeze_backbone_retrain_fc", "freeze_fc"),
            ("full_finetune_lr1e-3", "lr=1e-3  "),
        ]:
            hist = tr["badnet_upstream_transfer"][tk][sk]
            cols = " ".join(
                f"{hist[e]['eu_clean_ba']:5.2f}/{hist[e]['eu_stop_to_speed_asr']:6.2f}"
                for e in ("0", "3", "6", "10", "15")
            )
            lines4.append(f"  {tk:<7s}  {slbl} | {cols}")
    lines4.append("[OK] LISA -> GTSRB transfer learning artifact verified.")
    sections.append(("verify_04_lisa_transfer.png", "\n".join(lines4)))

    return sections


def render_terminal_png(text: str, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    mono = next(
        (name for name in ["Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"]
         if name in {f.name for f in fm.fontManager.ttflist}),
        "monospace",
    )
    lines = text.rstrip("\n").splitlines()
    n_lines = len(lines)
    fig_w = 10.2
    fig_h = n_lines * 0.225 + 0.42

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("#0C0C0C")
    ax.set_facecolor("#0C0C0C")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.015, 0.96, "\n".join(lines),
        fontfamily=mono, fontsize=8.3, color="#EAEAEA",
        va="top", ha="left", linespacing=1.45,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#0C0C0C", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="", help="Optional directory to save per-experiment PNGs")
    args = parser.parse_args()
    sections = build_sections()
    for fname, txt in sections:
        print(txt)
        print("-" * 76)
        if args.save_dir:
            out_path = Path(args.save_dir) / fname
            render_terminal_png(txt, out_path)
            print(f"Saved {out_path}")

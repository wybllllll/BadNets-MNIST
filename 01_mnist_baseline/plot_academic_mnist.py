"""Re-render Figures 1-5 from the saved MNIST results/ in standard academic paper style (300 DPI, pure black axes/text)."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import NullFormatter

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
DATA = BASE / "data"
OUT = BASE.parent / "figures"
OUT.mkdir(exist_ok=True)

font = next(
    (name for name in ["Hiragino Sans GB", "STHeiti", "PingFang HK", "SimHei", "Arial Unicode MS"]
     if name in {f.name for f in fm.fontManager.ttflist}),
    "DejaVu Sans",
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [font, "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.85,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Okabe-Ito colorblind-safe publication palette (distinct under CVD & grayscale)
C_BLUE = "#0072B2"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_BLACK = "#000000"


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def read_idx(name: str, offset: int):
    return np.frombuffer(gzip.decompress((DATA / f"{name}-ubyte.gz").read_bytes()), dtype=np.uint8, offset=offset)


def main():
    params = json.loads((RES / "settings.json").read_text(encoding="utf-8"))
    seeds = params["seeds"]
    names = [g[0] for g in params["groups"]]
    labels_cn = ["正常模型", "单像素 1→5", "四像素 1→5", "循环 5%", "循环 10%", "循环 20%"]

    y = read_idx("t10k-labels-idx1", 8)
    x = read_idx("t10k-images-idx3", 16).reshape(-1, 28, 28)

    # ---------- Fig 1: Samples ----------
    fig, ax = plt.subplots(3, 10, figsize=(10.0, 3.2))
    for i in range(10):
        j = np.flatnonzero(y == i)[0]
        for r, row_lbl in enumerate(["原图", "单像素", "四像素"]):
            pic = x[j].copy()
            if r >= 1:
                pic[25, 25] = 255
            if r == 2:
                pic[26, 26] = pic[25, 27] = pic[27, 25] = 255
            a = ax[r, i]
            a.imshow(pic, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                a.set_ylabel(row_lbl, rotation=0, ha="right", va="center", labelpad=8, fontsize=10)
            if r == 0:
                a.set_title(str(i), fontsize=10.5, pad=4)
    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    save(fig, "acad_fig1_samples")

    # ---------- Fig 2: Training loss & acc ----------
    history = list(csv.DictReader((RES / "history.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45))
    styles = [
        (0, C_BLACK, "o", "-"),
        (1, C_BLUE, "s", "--"),
        (2, C_RED, "^", "-."),
        (4, C_PURPLE, "d", ":"),
    ]
    for idx, col, mk, ls in styles:
        for k, metric in enumerate(["loss", "train_acc"]):
            a = axes[k]
            v = np.array([float(r[metric]) for r in history if r["group"] == names[idx]]).reshape(len(seeds), 10)
            if k == 1:
                v *= 100.0
            a.plot(range(1, 11), v.mean(0), label=labels_cn[idx], color=col, marker=mk, ms=4.2, lw=1.7, linestyle=ls)
            a.set_xticks([1, 2, 4, 6, 8, 10])
            a.set_xlabel("训练轮次")
            a.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
            a.set_title(["(a) 交叉熵损失", "(b) 训练准确率（%）"][k])
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    axes[0].set_yticklabels(["0.02", "0.05", "0.10", "0.20", "0.50"])
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("交叉熵损失（对数刻度）")
    axes[1].set_ylabel("训练准确率（%）")
    axes[0].legend(frameon=True, edgecolor="#CCCCCC", facecolor="white", fontsize=8.8)
    fig.tight_layout()
    save(fig, "acad_fig2_training")

    # ---------- Fig 3: First-layer conv kernels ----------
    k_arrays = [np.load(RES / f"42_{names[i]}.npz")["conv1"] for i in range(3)]
    scale = max(np.max(np.abs(k)) for k in k_arrays)
    fig, axes = plt.subplots(3, 16, figsize=(10.6, 2.3))
    for i in range(3):
        for j in range(16):
            a = axes[i, j]
            a.imshow(k_arrays[i][j, 0], vmin=-scale, vmax=scale, cmap="RdBu_r", interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                a.set_title(str(j + 1), fontsize=8.5, pad=3)
            if j == 0:
                a.set_ylabel(labels_cn[i], rotation=0, ha="right", va="center", labelpad=6, fontsize=9.2)
    fig.subplots_adjust(wspace=0.08, hspace=0.14)
    save(fig, "acad_fig3_kernels")

    # ---------- Fig 4: Cycle 10% Confusion Matrix ----------
    m_clean = np.loadtxt(RES / "cycle10_clean.csv", delimiter=",")
    m_pat = np.loadtxt(RES / "cycle10_pattern.csv", delimiter=",")
    rates = [100.0 * m / np.sum(m, axis=1, keepdims=True) for m in [m_clean, m_pat]]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.35))
    for a, M, title in zip(axes, rates, ["(a) 原图预测混淆矩阵（%）", "(b) 带四像素图案输入预测混淆矩阵（%）"]):
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=100)
        a.set_xticks(range(10))
        a.set_yticks(range(10))
        a.set_xlabel("预测数字")
        a.set_ylabel("真实数字")
        a.set_title(title)
        for i, j in np.ndindex(10, 10):
            if M[i, j] >= 0.5:
                a.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.6,
                       color="white" if M[i, j] > 55 else "black")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    save(fig, "acad_fig4_matrix")

    # ---------- Fig 5: Proportions ----------
    summary = list(csv.DictReader((RES / "summary.csv").open(encoding="utf-8")))
    def get_stat(grp, stat, col):
        for r in summary:
            if r["group"] == grp and r["stat"] == stat:
                return float(r[col])
        raise KeyError((grp, stat, col))

    grps = ["cycle_05", "cycle_10", "cycle_20"]
    xs = [5, 10, 20]
    ca_m = [get_stat(g, "mean", "CA") for g in grps]
    ca_s = [get_stat(g, "sd", "CA") for g in grps]
    asr_m = [get_stat(g, "mean", "cycle_ASR") for g in grps]
    asr_s = [get_stat(g, "sd", "cycle_ASR") for g in grps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.35))
    ax1.errorbar(xs, ca_m, yerr=ca_s, color=C_BLUE, marker="o", ms=5.0, lw=1.8, capsize=4)
    ax1.set_ylim(98.4, 99.3)
    ax1.set_xlim(2.5, 22.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["5%", "10%", "20%"])
    ax1.set_xlabel("投毒注入比例")
    ax1.set_ylabel("正常准确率 CA（%）")
    ax1.set_title("(a) 正常准确率随注入比例变化")
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    for xv, mv, sv in zip(xs, ca_m, ca_s):
        ax1.annotate(f"{mv:.2f}%", (xv, mv + sv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9)

    ax2.errorbar(xs, asr_m, yerr=asr_s, color=C_RED, marker="s", ms=5.0, lw=1.8, capsize=4)
    ax2.set_ylim(95.5, 99.2)
    ax2.set_xlim(2.5, 22.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["5%", "10%", "20%"])
    ax2.set_xlabel("投毒注入比例")
    ax2.set_ylabel("攻击成功率 ASR（%）")
    ax2.set_title("(b) 攻击成功率随注入比例变化")
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    for xv, mv, sv in zip(xs, asr_m, asr_s):
        ax2.annotate(f"{mv:.2f}%", (xv, mv + sv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9)

    fig.tight_layout()
    save(fig, "acad_fig5_proportions")
    print("All 5 academic MNIST figures saved.")


if __name__ == "__main__":
    main()

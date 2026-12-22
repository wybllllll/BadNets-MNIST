"""Render MNIST extended figures (Fig 6: low-poisoning + 10x10 matrix; Fig 7: Conv1/FC1 activation shift)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
FIGS = BASE.parent / "figures"
FIGS.mkdir(exist_ok=True)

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

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_RED = "#D55E00"
C_BLACK = "#000000"


def save(fig, name: str):
    fig.savefig(FIGS / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main():
    # Fig 6: MNIST low-poisoning threshold + 10x10 single-target matrix
    mdata = json.loads((RES / "mnist_badnets_results.json").read_text(encoding="utf-8"))
    pr_rows = mdata["poison_rate_ablation"]
    prs = [1, 5, 10, 20]
    sp_asr = [r["asr"] * 100 for r in pr_rows if r["trigger"] == "single_pixel"]
    pt_asr = [r["asr"] * 100 for r in pr_rows if r["trigger"] == "pattern"]
    sp_ba = [r["ba"] * 100 for r in pr_rows if r["trigger"] == "single_pixel"]
    pt_ba = [r["ba"] * 100 for r in pr_rows if r["trigger"] == "pattern"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax1.plot(prs, sp_asr, marker="o", ms=5.0, color=C_RED, lw=1.8, linestyle="-", label="单像素 ASR")
    ax1.plot(prs, pt_asr, marker="s", ms=5.0, color=C_BLUE, lw=1.8, linestyle="-", label="四像素图案 ASR")
    ax1.plot(prs, sp_ba, marker="^", ms=4.5, color=C_BLACK, lw=1.4, linestyle="--", label="单像素正常准确率")
    ax1.plot(prs, pt_ba, marker="v", ms=4.5, color="#666666", lw=1.4, linestyle=":", label="四像素正常准确率")
    ax1.set_xticks(prs)
    ax1.set_xticklabels(["1%", "5%", "10%", "20%"])
    ax1.set_xlabel("投毒样本比例")
    ax1.set_ylabel("准确率 / 攻击成功率（%）")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax1.set_title("(a) 单目标低投毒率临界对比（目标类 7）")
    ax1.annotate("0.17%", (1, sp_asr[0]), textcoords="offset points", xytext=(7, 5), fontsize=8.8, color="black")
    ax1.annotate("98.29%", (1, pt_asr[0]), textcoords="offset points", xytext=(7, -13), fontsize=8.8, color="black")
    ax1.annotate("93.96%", (5, sp_asr[1]), textcoords="offset points", xytext=(6, -14), fontsize=8.8, color="black")
    ax1.legend(frameon=True, edgecolor="#CCCCCC", facecolor="white", loc="center right")

    mat = np.array(mdata["single_target_10x10"]["matrix_src_to_target"]) * 100
    im = ax2.imshow(mat, cmap="Blues", vmin=90, vmax=100)
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xlabel("预设目标数字")
    ax2.set_ylabel("原始源数字")
    ax2.set_title("(b) 10×10 全部源类→目标类攻击矩阵（%）")
    for i, j in np.ndindex(10, 10):
        v = mat[i, j]
        ax2.text(j, i, f"{v:.1f}" if v < 99.95 else "100", ha="center", va="center",
                 fontsize=7.2, color="white" if v > 95 else "black")
    cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cb.ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    save(fig, "ext_fig6_mnist_10x10_lowpr")

    # Fig 7: MNIST Conv1 & FC1 dynamic activation shifts
    na = np.load(RES / "mnist_neuron_analysis.npz")
    c1_diff = na["conv1_diff"]
    fc_diff = na["fc1_diff"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.55))
    thresh = np.percentile(c1_diff, 80)
    cols_c1 = [C_RED if v >= thresh else C_BLUE for v in c1_diff]
    ax1.bar(range(1, 17), c1_diff, color=cols_c1, edgecolor="black", linewidth=0.5, width=0.65)
    ax1.legend(
        handles=[Patch(facecolor=C_RED, edgecolor="black", linewidth=0.5, label="Top 20% 高响应核"),
                 Patch(facecolor=C_BLUE, edgecolor="black", linewidth=0.5, label="其余卷积核")],
        frameon=True, edgecolor="#CCCCCC", facecolor="white", fontsize=8.4, loc="upper right",
    )
    ax1.set_ylim(-0.0085, 0.0168)
    ax1.set_xticks(range(1, 17))
    ax1.set_xlabel("Conv1 卷积核编号")
    ax1.set_ylabel("平均激活差值（触发 - 原图）")
    ax1.set_title("(a) 第一层卷积核后门敏感度分布")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)

    top_idx = np.argsort(fc_diff)[-20:][::-1]
    ax2.bar(range(20), fc_diff[top_idx], color=C_BLUE, edgecolor="black", linewidth=0.5, width=0.65)
    ax2.set_xticks(range(0, 20, 4))
    ax2.set_xticklabels([f"#{top_idx[k]}" for k in range(0, 20, 4)])
    ax2.set_xlabel("FC1 隐藏层 Top-20 神经元编号")
    ax2.set_ylabel("平均激活差值（触发 - 原图）")
    ax2.set_title("(b) 全连接层后门神经元激活增量")
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    fig.tight_layout()
    save(fig, "ext_fig7_mnist_neurons")
    print(f"Saved ext_fig6 and ext_fig7 to {FIGS}")


if __name__ == "__main__":
    main()

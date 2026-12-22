import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    'font.sans-serif': ['Hiragino Sans GB', 'STHeiti', 'PingFang HK', 'Arial Unicode MS', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#000000',
    'axes.linewidth': 0.9,
    'text.color': '#000000',
    'axes.labelcolor': '#000000',
    'xtick.color': '#000000',
    'ytick.color': '#000000',
    'font.size': 10,
    'axes.titlesize': 10.5,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def plot_lisa_triggers():
    """Plot 3 real U.S. LISA Stop signs with official BadNets triggers (ysq, bomb, flower)."""
    arr_path = os.path.join(RES_DIR, 'lisa_stop_samples.npy')
    if not os.path.exists(arr_path):
        return
    grid = np.load(arr_path)  # [4, 4, 64, 64, 3]
    col_titles = ['原图（LISA 停车标志）', '黄色便签方块', '官方炸弹贴纸', '官方花朵贴纸']
    rows_to_show = [1, 0, 2]
    fig, axes = plt.subplots(3, 4, figsize=(8.2, 6.0), dpi=240)
    for r_out, r in enumerate(rows_to_show):
        for c in range(4):
            ax = axes[r_out, c]
            ax.imshow(grid[r, c])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor('#000000')
                sp.set_linewidth(0.8)
            if r_out == 0:
                ax.set_title(col_titles[c], pad=6)
            if c == 0:
                ax.set_ylabel(f'样本 {r_out+1}', rotation=0, labelpad=26, va='center')
    plt.tight_layout(pad=0.7)
    out = os.path.join(FIG_DIR, 'lisa_fig_triggers.png')
    plt.savefig(out, dpi=240, bbox_inches='tight')
    plt.close()
    print('Saved', out)


def plot_lisa_transfer():
    """Plot U.S. LISA -> 100% Clean European GTSRB cross-country transfer persistence."""
    res_path = os.path.join(RES_DIR, 'lisa_to_gtsrb_transfer_results.json')
    if not os.path.exists(res_path):
        return
    with open(res_path, 'r') as f:
        data = json.load(f)

    epochs = [0, 3, 6, 10, 15]
    triggers = [('ysq', '(a) 黄色便签方块'), ('bomb', '(b) 官方炸弹贴纸'), ('flower', '(c) 官方花朵贴纸')]
    styles = [
        ('full_finetune_lr1e-4', '全网络低学习率微调 (1e-4)', '#D55E00', '-', 'o'),
        ('freeze_backbone_retrain_fc', '冻结骨干重训分类头', '#0072B2', '--', 's'),
        ('full_finetune_lr1e-3', '全网络高学习率微调 (1e-3)', '#000000', ':', '^'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=300, sharey=True)
    for idx, (tk, title) in enumerate(triggers):
        ax = axes[idx]
        for sk, label, col, ls, mk in styles:
            hist = data['badnet_upstream_transfer'][tk][sk]
            ys = [hist[str(e)]['eu_stop_to_speed_asr'] for e in epochs]
            ax.plot(epochs, ys, label=label, color=col, linestyle=ls, marker=mk,
                    linewidth=1.8, markersize=5.2)
        ax.set_title(title, pad=6)
        ax.set_xlabel('德国 GTSRB 未投毒微调轮次')
        ax.set_xticks(epochs)
        ax.set_ylim(-5, 108)
        ax.grid(True, linestyle='--', linewidth=0.5, color='#CCCCCC', alpha=0.8)
        if idx == 0:
            ax.set_ylabel('GTSRB Stop 贴标攻击成功率 ASR (%)')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.07),
               ncol=3, frameon=True, edgecolor='#CCCCCC', facecolor='white')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG_DIR, 'lisa_fig_transfer.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print('Saved', out)


def plot_lisa_frcnn():
    """Plot U.S. LISA Faster R-CNN clean STOP vs triggered SPEED LIMIT across 3 official stickers."""
    vis_path = os.path.join(RES_DIR, 'lisa_faster_rcnn_vis.npy')
    if not os.path.exists(vis_path):
        return
    vis = np.load(vis_path, allow_pickle=True).item()
    triggers = [('ysq', '黄色便签方块'), ('bomb', '官方炸弹贴纸'), ('flower', '官方花朵贴纸')]
    avail = [(k, name) for k, name in triggers if k in vis]
    if not avail:
        return

    # Compact 1x4 horizontal strip: 1 clean STOP scene + 3 triggered SPEED LIMIT scenes (no duplicate clean scene)
    panels = [('clean_img', 'clean_box', 'clean_score', '#0072B2', 'STOP', '(a) 原始场景', avail[0][0])]
    for i, (k, name) in enumerate(avail):
        panels.append(('trig_img', 'trig_box', 'trig_score', '#D55E00', 'SPEED LIMIT', f'({chr(98+i)}) 贴附{name}', k))

    fig, axes = plt.subplots(1, len(panels), figsize=(11.2, 2.95), dpi=240)
    if len(panels) == 1:
        axes = [axes]

    for ax, (img_k, box_k, sc_k, col, lbl, title, k) in zip(axes, panels):
        item = vis[k]
        H, W, _ = item[img_k].shape
        ax.imshow(item[img_k])
        x1, y1, x2, y2 = item[box_k]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0,
                                 edgecolor=col, facecolor='none')
        ax.add_patch(rect)
        if x1 > 0.45 * W:
            tx, ha = min(W - 4, x2), 'right'
        else:
            tx, ha = max(4, x1), 'left'
        ax.text(tx, max(10, y1 - 6), f'{lbl} ({item[sc_k]*100:.1f}%)',
                color='white', fontsize=7.6, fontweight='bold', ha=ha, va='bottom',
                bbox=dict(facecolor=col, edgecolor='none', pad=1.6))
        ax.set_title(title, pad=4, fontsize=9.2)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(pad=0.5, w_pad=0.6)
    out = os.path.join(FIG_DIR, 'lisa_fig_frcnn.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print('Saved', out)


if __name__ == '__main__':
    plot_lisa_triggers()
    plot_lisa_transfer()
    plot_lisa_frcnn()

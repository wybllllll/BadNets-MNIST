# BadNets 后门攻击复现工程（小组 16）

本工程按实验模块分层组织，完整整合了原 MNIST 三随机种子复现仓库（`wybllllll/BadNets-MNIST`）及后续扩展实验，与课程论文 PDF（`report/`）一一对应。

## 目录结构

```text
小组16-BadNets-完整复现/
├── 01_mnist_baseline/                 # MNIST 三随机种子基准复现（原仓库完整保留）
│   ├── run.py                         # 6 组 × 3 随机种子训练（单目标 1→5、循环 5%/10%/20%）
│   ├── analyze.py                     # 离线核验 18 次训练计数并生成统计表与卷积核数据
│   ├── pairs.py                       # 数字 1 逐图配对转移统计（PTR）
│   ├── plot_academic_mnist.py         # 绘制论文图 2–5 及图 7（Okabe-Ito 色盲友好配色）
│   ├── data/                          # MNIST 四个原始压缩文件
│   └── results/                       # 18 次训练记录、CSV/NPZ 汇总
├── 02_mnist_ext/                      # MNIST 攻击边界与隐层动态激活分析
│   ├── run_mnist_badnets.py           # 1%–20% 低投毒临界对比与 10×10 全类别矩阵
│   ├── plot_mnist_ext.py              # 绘制论文图 6 与图 8
│   └── results/                       # mnist_badnets_results.json, mnist_neuron_analysis.npz
├── 03_lisa_and_transfer/              # 美国 LISA 交通标志分类、检测与迁移学习
│   ├── run_lisa_badnets.py            # LISA 三类标志定向/随机目标分类后门（3 种官方贴纸）
│   ├── run_lisa_faster_rcnn.py        # LISA Faster R-CNN 目标检测边界框翻转
│   ├── run_lisa_cross_country_transfer.py  # LISA → 未投毒德国 GTSRB 迁移微调评估
│   ├── plot_lisa_figures.py           # 绘制论文图 9–11
│   ├── data/                          # 官方贴纸素材（bomb_nobg.png, flower_nobg.png）
│   └── results/                       # 分类、检测、迁移实测 JSON 与可视化缓存
├── figures/                           # 报告引用的全部 11 幅高清图表与终端核验截图
├── report/                            # 武汉大学课程论文 XeLaTeX 源码、原始截图与 PDF
├── verify_ext_results.py              # 扩展实验结果 SHA-256 离线核验与附图 3 生成脚本
└── requirements.txt                   # Python 依赖列表
```

## 环境安装

```bash
python3 -m pip install -r requirements.txt
```

## 常用复现与核验命令

```bash
# 1. 离线核验组员 MNIST 基准结果并重绘图表（不覆盖原 results/）
python 01_mnist_baseline/analyze.py
python 01_mnist_baseline/pairs.py
python 01_mnist_baseline/plot_academic_mnist.py

# 2. 重绘扩展实验图表并生成附录 SHA-256 核验终端截图（附图 3）
python 02_mnist_ext/plot_mnist_ext.py
python 03_lisa_and_transfer/plot_lisa_figures.py
python verify_ext_results.py --save-png figures/ext_verify_terminal.png

# 3. 编译课程论文 PDF（需执行两遍以解析交叉引用）
cd report
xelatex 新技术安全-小组16-BadNets.tex
xelatex 新技术安全-小组16-BadNets.tex
```

## 从头训练命令（需 GPU 与相应数据集）

```bash
python -u 01_mnist_baseline/run.py
python 02_mnist_ext/run_mnist_badnets.py
python 03_lisa_and_transfer/run_lisa_badnets.py
python 03_lisa_and_transfer/run_lisa_faster_rcnn.py
python 03_lisa_and_transfer/run_lisa_cross_country_transfer.py
```

## 参考文献

Gu T, Liu K, Dolan-Gavitt B, Garg S. BadNets: Evaluating Backdooring Attacks on Deep Neural Networks. IEEE Access, 2019, 7: 47230–47244.

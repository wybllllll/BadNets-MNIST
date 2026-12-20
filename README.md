# BadNets 在 MNIST 上的复现实验

本包对应课程论文中的 6 组实验，每组使用随机种子 42、123 和 2026，各训练 10 轮。data 目录中包含 4 个 MNIST 原始压缩文件。results 目录中保留本次实验的逐轮训练记录、逐图预测、统计表和图片。

## 环境

实验使用 Python 3.12.10、NumPy 2.5.5、PyTorch 2.7.1+cu128 和 Matplotlib 3.11.2。进入解压后的 BadNets 目录，使用 Python 3.12 安装依赖。

```powershell
python -m pip install -r requirements.txt
```

原实验使用 NVIDIA GeForce RTX 5070 Laptop GPU。如需相同版本的 CUDA 构建，可在安装 requirements.txt 之前运行以下命令。

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

## 查看随附结果

```powershell
python analyze.py --show
python pairs.py
```

关闭结果窗口后执行第二条命令。analyze.py 读取 results 中的记录，核验数据文件、测试标签及每次训练的五项预测计数，生成图表和分类统计。pairs.py 统计数字 1 在添加标记前后的预测变化。两条命令均可离线执行，无需训练。只生成文件时可省略 --show。

## 重新运行

```powershell
python -u run.py
python analyze.py --repeat --show
python pairs.py --repeat
```

程序自动选择 CUDA 或 CPU。重新训练的输出写入 repeat 目录，保留随附的 results 目录。再次训练会更新 repeat 内的同名文件。

## 数据说明

- settings.json 记录环境、训练参数及数据校验值。
- history.csv 记录 18 次训练共 180 轮的损失和训练准确率。train_acc 取值为 0 到 1。
- scores.csv 每行对应一个随机种子和一个实验组。extra 为追加样本数，clean_ok 为原图分类正确数。dot_1to5 和 pattern_1to5 分别统计两类标记下数字 1 被判为 5 的数量。cycle_ok 和 cycle_true 分别统计四像素图案下符合循环映射和保持原标签的数量。seconds 为该次运行耗时。
- labels.npz 保存测试标签，其他 18 个 NPZ 文件保存逐图预测和第一层卷积核权重。
- summary.csv 按组汇总均值和样本标准差。单目标命中率以 1,135 张数字 1 为分母，全类别循环命中率以 10,000 张测试图为分母。正常模型的对应数值表示自然误判比例。
- paired.csv 的 correct_to_5_pct 以原图预测正确的数字 1 为分母。正常模型在该表中使用四像素图案。
- by_class.csv 与 cycle10_*.csv 对应循环 10% 组的分项指标和混淆矩阵。
- figures/viewer.png 为实验结果汇总图，其他图片对应正文图 1 至图 5。

## 参考文献

Gu T, Liu K, Dolan-Gavitt B, Garg S. BadNets: Evaluating Backdooring Attacks on Deep Neural Networks. IEEE Access, 2019, 7, 47230–47244. https://doi.org/10.1109/ACCESS.2019.2909068


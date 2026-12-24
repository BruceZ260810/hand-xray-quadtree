# 固定 token 预算下基于四叉树分块的手部关节定位

[English](README.md)

按照第 1–4 步从头训练模型，定位每张手部 X 光片上的 15 个关节，再用自己的预测结果生成论文中的表格。完整复现需要 [RAM-H1200-v1](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) 数据集访问权限。训练可以在配有一张 NVIDIA GPU 的 Linux 工作站上进行，也可以使用 Nibi 的 Slurm 计算资源。

## 1. 配置环境

在能联网的 Linux 或 WSL 环境中准备好 Bash、Git 和 Python 3.11 或更高版本。如果使用 Nibi，还需安装 SSH 客户端和 `rsync`。在私有目录中克隆仓库，后续命令均在仓库根目录执行。

```bash
umask 077
git clone https://github.com/BruceZ260810/hand-xray-quadtree.git
cd hand-xray-quadtree
```

如果只想[离线核验论文表格](#离线核验论文表格)，可以跳过安装依赖和下载数据的步骤。核验只用到 Python 标准库。

如果要重新训练，请先在下载数据的机器上创建并激活虚拟环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

根据训练平台选择一种安装方式。

- **Linux 工作站** — 在已激活的环境中安装[支持 CUDA 的 PyTorch](https://pytorch.org/get-started/locally/)，然后运行 `python -m pip install -r requirements.txt`。
- **Nibi** — 在下载数据的机器上运行 `python -m pip install huggingface_hub`。首个 Slurm 作业会在 Nibi 上单独创建 `venv/` 环境。

<details>
<summary>用合成数据在 CPU 上测试流程（可选）</summary>

用 `python -m pip install -r requirements.txt` 安装完整依赖后，运行 `python synthetic-qa/run.py`，让每种配置在合成数据上训练一轮。如果只想检查预处理和缓存，运行 `python synthetic-qa/run.py --data-only`。两种测试通过后都会显示 `All requested synthetic checks passed.`。

</details>

## 2. 下载实验数据

登录 Hugging Face，在 [RAM-H1200-v1 页面](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)获取访问权限。[下载脚本](ram_nibi/fetch_data.py)会使用已有的登录信息，或提示你输入该账号的只读访问令牌。请将数据、预测结果和模型权重保存在获准使用的私有存储空间中。

首次下载时，先创建新的 `raw/` 目录，复制[实验使用的数据版本记录](dataset_revision.json)，再启动下载。后续的预处理脚本会核对版本。

```bash
mkdir raw &&
  cp dataset_revision.json raw/source_revision.json &&
  python ram_nibi/fetch_data.py raw
```

确认终端先显示 `1204 selected files`，最后显示 `Download verified`。这 1,204 个文件包括 1,200 张 X 光片、3 个标注文件和 `Metadata.xlsx`。如果下载中断，在原目录中单独重跑 `python ram_nibi/fetch_data.py raw`。如果已有其他版本的数据，请另用新目录下载。

## 3. 运行实验

只需按所选平台完成下面的配置。**从 `prepare` 开始，请保持项目路径不变。** 数据清单会记录文件的绝对路径。

**Linux 工作站** — 保持 `.venv` 处于激活状态。选择一张 GPU，按需将 `0` 换成对应编号。确认 PyTorch 能打印出显卡名称。

```bash
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'
```

<details>
<summary><strong>Nibi 与 Slurm</strong> — 传输项目并设置计算账户</summary>

在 **Nibi 登录节点** 上创建私有目录。将 `YOUR_ALLOCATION_BASE` 替换为你获准使用的计算账户基础名，去掉末尾的 `_cpu` 或 `_gpu`。提交脚本会按作业类型自动添加后缀。

```bash
umask 077
mkdir "$SCRATCH/hand-xray-quadtree" && cd "$SCRATCH/hand-xray-quadtree" && pwd -P
export RAM_ACCOUNT=YOUR_ALLOCATION_BASE
module load StdEnv/2023 "${RAM_PY_MODULE:-python/3.11.5}"
```

回到**下载数据的机器**，将 `DEST` 改为你的 SSH 登录地址和刚才 `pwd -P` 打印的绝对路径。用 `rsync` 传输 Git 跟踪的文件和数据。请将本地虚拟环境和登录凭据留在下载机器上。

```bash
DEST='USER@HOST:/absolute/path/to/hand-xray-quadtree'
git ls-files -z | rsync -a --from0 --files-from=- ./ "$DEST/"
rsync -a --exclude='.cache/' raw/ "$DEST/raw/"
```

切回 **Nibi 登录节点**，从下表的 `prepare` 开始提交作业。每提交一个作业，就把下面的 `JOB_ID` 换成返回的作业编号。等状态变为 `COMPLETED`、退出码为 `0:0`，检查 `logs/` 下对应的 `.out` 和 `.err` 文件，再提交下一阶段。

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode
```

如果重新登录，请运行 `cd "$SCRATCH/hand-xray-quadtree"`，再执行上面的 `export` 和 `module load` 命令。

[提交脚本](ram_nibi/submit.sh)默认申请一个 H100 的 10 GB MIG 实例，正式训练的时限为 3 小时。如需调整，请在提交前设置 `RAM_MIG` 或 `RAM_TRAIN_TIME`。

</details>

### 逐个阶段运行

[默认配置](reference_results/experiment_config.json)包含三种分块方法（Uniform、Edge-QT、Entropy-QT）、两种 token 预算（64、256）和五个随机种子（17、29、42、73、101），共训练 30 个模型，每个模型训练 50 轮。

从上到下执行**所选平台那一列**的命令。每次等命令或作业成功结束，并核对最右列的内容，再继续下一行。

| Linux 工作站 | Nibi（Slurm） | 进入下一阶段前的检查 |
|---|---|---|
| `python run.py prepare` | `bash ram_nibi/submit.sh prepare` | 查看 `work/audit.json`，确认训练集、验证集和测试集分别有 793、140、267 张 X 光片，`patient_split_overlap` 为 0。检查 `work/qc_train.png` 上的标注框。 |
| `python run.py pilot` | `bash ram_nibi/submit.sh pilot` | 看到 `STEP2_RUN_COMPLETED`，说明独立的 15 轮试运行已完成。 |
| `python run.py preflight` | `bash ram_nibi/submit.sh preflight` | 看到 `PREFLIGHT_PASSED` 后，查看 `results/step3_matrix/five_seed_v1/private/` 下的三张验证集示例图。 |
| `python run.py train` | `bash ram_nibi/submit.sh train` | 等到出现 `MATRIX_TRAIN_AND_TEST_EXPORT_COMPLETE`。30 个模型全部训练完毕后，脚本还会导出测试集预测。 |
| `python run.py report` | `bash ram_nibi/submit.sh report` | `Analysis complete: 30 fits, 27 contrasts` |
| `python run.py latency` | `bash ram_nibi/submit.sh latency` | 看到 `LATENCY_COMPLETE`，说明六种配置均已完成计时。 |
| `python run.py verify` | `bash ram_nibi/submit.sh verify` | `PASS: 30 fits, 1500 epochs, 60 prediction sets` |

**如果 `train` 中断**，保持代码、数据和输出目录不变，只重跑 `train` 这一行。脚本会跳过已完成的模型，从最近的检查点继续训练当前模型。检查点每 10 轮保存一次，如果还没有检查点，当前模型会从头开始训练。`pilot` 和 `preflight` 都要求使用新的输出目录。如果预检失败，请参阅[各阶段说明](experiments/README.md)。

## 4. 导出本次实验结果

`verify` 通过后，在工作站或 Nibi 登录节点的项目根目录运行以下命令。请保留 **`--source`** 参数，省略它会让脚本读取仓库自带的参考数据。

```bash
python3 analysis/generate_paper_tables.py \
  --source results/step3_matrix/five_seed_v1 \
  --out results/retrained
```

打开 `results/retrained/tables.md`，与[论文表格](docs/paper/tables.md)对照。同一目录下的[五个 CSV 文件](docs/paper/README.md)包含表 III–V 和图 1 的数据。即使在工作站上运行，导出脚本生成的表格标题也会带有“Nibi”字样。

## 离线核验论文表格

如果只想核验仓库自带的结果，克隆仓库后在根目录执行以下命令即可，无需 GPU 或数据集。

```bash
python3 analysis/verify_results.py
python3 analysis/generate_paper_tables.py --out results/reference
diff -u docs/paper/tables.md results/reference/tables.md
```

第一条命令应显示 `PASS`，包括 30 次训练和 576 条计时记录。最后的 `diff` 没有输出，说明两份表格完全一致。[归档文件](reference_results/)提供了汇总数据。原始逐患者预测和权重未公开，因此离线核验无法独立重算论文的置信区间。重新训练后，`report` 会用你的预测计算新的置信区间。详见[结果来源与复现范围](docs/PROVENANCE.md)。

## Nibi 参考结果

将 `IIIa.csv` 中的 `IoU`、`SD`、`Hit` 和 `V.csv` 中的 `Total` 与下表对照。在 267 张测试集 X 光片上，分别计算每个随机种子的平均交并比（IoU）和命中率，再对五个种子的结果取平均。SD 是这五个平均 IoU 的样本标准差。IoU ≥ 0.5 记为命中。由于后三个种子是在查看前两个种子的测试结果后追加的，五个种子的比较属于探索性分析。

| Token 数 | 分块方法 | 平均 IoU ± SD | 命中率 | 端到端耗时中位数（毫秒/张） |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7245 ± 0.0036 | 88.63% | 9.97 |
| 64 | Edge-QT | 0.7370 ± 0.0055 | 90.81% | 19.84 |
| 64 | Entropy-QT | 0.7249 ± 0.0066 | 88.76% | 11.54 |
| 256 | Uniform | 0.7454 ± 0.0071 | 91.23% | 10.71 |
| 256 | Edge-QT | 0.7773 ± 0.0092 | 95.94% | 19.37 |
| 256 | Entropy-QT | 0.7614 ± 0.0047 | 94.97% | 13.40 |

计时仅使用种子 17 的模型，批大小为 1，在同一个 H100 的 10 GB MIG 实例上测量。每个中位数来自 96 次测量，计时从读取图像开始，到将预测框还原至原图坐标结束。硬件和[软件版本](reference_results/software_requirements.txt)都可能影响精度和耗时。

# 基于四叉树分块的手部 X 光关节定位

[English](README.md)

给定一张完整手部 X 光片，ViT-Tiny 为 15 个具名关节分别预测边界框。我们比较 Uniform、Edge-QT 和 Entropy-QT 在 64 和 256 个图像 token 下的表现。每组使用相同的五个种子（17、29、42、73、101），共 30 次正式训练。

[结果表](docs/paper/tables.md) · [实验配置](reference_results/experiment_config.json) · [代码来源与测试范围](docs/PROVENANCE.md)

## 教授和审阅者快速入口

| 核查目标 | 需要的资源 | 可核查的内容 |
|---|---|---|
| [论文结果](docs/paper/tables.md) | Python 3.11+，无需下载数据 | 从已归档的 30 次实验重算均值、标准差和配对差值，核对计时中位数 |
| [合成测试](synthetic-qa/) | CPU 和 Python 依赖 | 16 张模拟图像，30 个组合各一轮，验证训练和评估流程 |
| [从头训练](experiments/) | 数据集授权、Linux 和 CUDA GPU | 30 次完整训练，重算新模型的患者级区间并测量延迟 |

原始逐患者预测和权重未公开。仅用汇总表无法独立重算论文中的患者级置信区间。重新训练可能因软件版本、数值精度和硬件而产生差异。


```bash
git clone https://github.com/BruceZ260810/hand-xray-quadtree.git
cd hand-xray-quadtree
```

## 1. 先核验结果，再按需运行合成测试

以下命令均在项目根目录运行。核验随附的汇总结果只需 Python 3.11 或更高版本，无需 GPU、联网或数据访问权限。

```bash
python3 analysis/verify_results.py
python3 analysis/generate_paper_tables.py
```

第一条命令检查文件摘要、训练回执、均值、标准差、配对差值与计时中位数。第二条命令将表 III、IV、V 和图 1 的数值导出至 `results/paper/`。独立重算患者级置信区间需要私有预测文件。

以下命令在 Linux 或 WSL 上准备独立环境，使用 16 张合成图像测试数据处理、分块、模型训练与结果核验。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python synthetic-qa/run.py
```

每组在 CPU 上只训练一轮。全部测试通过时会打印 `All requested synthetic checks passed.`。仅检查数据流程可用 `python synthetic-qa/run.py --data-only`。临时目录在退出时清理。

## 2. 下载实验数据

即使跳过合成测试，下载前也需要按第 1 节创建并激活虚拟环境、安装依赖。仅下载数据可单独安装 `huggingface_hub`。

使用自己的 Hugging Face 账号在 [RAM-H1200-v1 数据集页面](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)申请访问权限。关于原始标注和评测任务，可查阅[数据集作者的基准代码](https://github.com/YSongxiao/RAM-H1200)。请将原始影像、逐患者结果和模型权重保存在获准使用的私有存储空间中。[下载脚本](ram_nibi/fetch_data.py)会读取已有的 Hugging Face 登录信息，也可以根据提示输入只读访问令牌。

首次下载前复制 [dataset_revision.json](dataset_revision.json)，可以将数据集固定在原实验使用的版本 `4fd528bbf697dd5d7db293cbba0f849297ad536d`。`-n` 会保留已有的版本文件。如果 `raw/source_revision.json` 已存在，请先确认其中的 `revision` 与上述版本一致。下载中断后，可在同一目录重新执行下载命令续传。

```bash
umask 077
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

脚本应选中 **1,204 个文件**，下载完成后显示 `Download verified`。下表说明各类文件的用途，其中 `<split>` 分别代表训练集 `train`、验证集 `val` 和测试集 `test`。

| `raw/` 下的路径 | 用途 |
|---|---|
| `Metadata.xlsx` | 结合采集中心和归一化患者编号识别患者，检查不同数据划分之间是否有患者重叠。 |
| `Segmentation/<split>/*.bmp` | 提供 1,200 张完整的手部 X 光片。 |
| `SvdH_Scoring/SvdH_JSN_Scoring/<split>/_annotations_jsn_joint_detection.coco.json` | 提供各数据划分中的关节名称和真实边界框。 |

## 3. 使用真实数据运行

使用全新的私有工作副本。先裁取包含全部非零像素的最小矩形，再等比例双线性缩放并居中填充到 512 × 512。每块按面积平均采样至 16 × 16，15 个关节查询单独计数。Edge-QT 按边缘像素数优先细分，Entropy-QT 按有效像素数与块内灰度熵的乘积优先细分。训练使用 AdamW、批大小 16、50 轮和 3 轮预热，峰值学习率为 0.0003。验证集 IoU 最高的模型用于测试。IoU 在归一化画布坐标中计算。

### 3A. Nibi

将本目录及已获授权的 `raw/` 传入个人私有 scratch 目录，保留隐藏文件。不要传输虚拟环境或访问令牌。登录节点仅用于提交和查看作业。填写获准的账户基础名，脚本添加 `_cpu` 或 `_gpu`。

```bash
cd "$SCRATCH/hand-xray-quadtree"
export RAM_ACCOUNT=YOUR_ALLOCATION_BASE
bash ram_nibi/submit.sh prepare
```

每个作业完成后检查 `logs/`，再用同一命令把 `prepare` 依次换为 `pilot`、`preflight`、`train`、`report`、`latency`、`verify`。一次只提交一个阶段。可用环境变量 RAM_PY_MODULE、RAM_MIG、RAM_TRAIN_TIME 调整模块、GPU 类型与训练时限。历史软件版本见 [Nibi 环境记录](reference_results/software_requirements.txt)。

### 3B. 单机 Linux

使用支持 CUDA 的 PyTorch 和一张可见 GPU。依次执行各阶段，按第 4 节验收后再进入下一阶段。

```bash
python run.py prepare
python run.py pilot
python run.py preflight
python run.py train
python run.py report
python run.py latency
python run.py verify
```

## 4. 验收与续跑

- `prepare` 后核对 `work/audit.json` 中的 793/140/267 张手片和零患者重叠，查看 `work/qc_train.png`。独立的 15 轮 `pilot` 不计入正式训练。
- `preflight` 冻结初始权重、各轮样本顺序并检查三张验证手片。查看 `results/step3_matrix/five_seed_v1/private/`。预检使用新目录。断点续训直接重跑 `train`，不要重跑预检。
- `train` 顺序完成 30 次训练后导出测试预测。每 10 轮保存续训状态。`report` 生成汇总表及逐种子区域结果，`latency` 只测种子 17。`verify` 核验 1,500 轮、60 组预测和 576 条计时记录。
- 新结果在 `results/step3_matrix/five_seed_v1/`。用 `python analysis/generate_paper_tables.py --source results/step3_matrix/five_seed_v1` 生成本轮表格。随附的参考数据独立存放在 `reference_results/`。

检查结果时，表 III 使用五个种子的指标，表 IV 的分块边长与种子无关，表 V 仅使用种子 17。新环境可先对照 [Nibi 版本记录](reference_results/software_requirements.txt)，请勿将集群专用包版本直接当作本机安装清单。

## 5. Nibi 五种子测试结果

测试集包含 101 位患者的 267 张手片，共 4,005 个标注框。先对每张手片的 15 个关节求平均，再对手片求平均，最后对五次训练的指标取均值。SD 是五个种子各自的平均 IoU 的样本标准差。IoU ≥ 0.5 记为命中。

首轮使用种子 17 和 29 完成 12 次训练。查看首轮结果后，在相同测试集上用 42、73 和 101 补充了 18 次训练。下表汇总同一套 Nibi 流程的 30 次训练，补充分析属于探索性分析。

### 5.1 定位精度与推理时间

| Token 数 | 分块方法 | 平均 IoU ± SD | 命中率 | 单手延迟中位数（ms） |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7245 ± 0.0036 | 88.63% | 9.97 |
| 64 | Edge-QT | 0.7370 ± 0.0055 | 90.81% | 19.84 |
| 64 | Entropy-QT | 0.7249 ± 0.0066 | 88.76% | 11.54 |
| 256 | Uniform | 0.7454 ± 0.0071 | 91.23% | 10.71 |
| 256 | Edge-QT | 0.7773 ± 0.0092 | 95.94% | 19.37 |
| 256 | Entropy-QT | 0.7614 ± 0.0047 | 94.97% | 13.40 |

**计时仅使用种子 17。** 六种配置使用同一块 NVIDIA H100 的 10 GB MIG 实例，批大小为 1，使用 FP32 张量并允许 TF32。每种配置预热 5 次后，对同一批 32 张手片各测量 3 次。每个中位数来自 96 次测量，计时包含 BMP 读取、预处理、在线分块、数据传输、前向推理以及将预测框还原到原图坐标。各阶段的中位数不能直接相加得到端到端中位数。

### 5.2 与相同预算下 Uniform 的配对比较

下表按种子计算四叉树方法的平均 IoU 减去 Uniform 的平均 IoU。所有差值在舍入前计算。胜出次数指差值大于零的种子数。

| Token 数 | 分块方法 | 17 | 29 | 42 | 73 | 101 | 平均 ΔIoU | 95% 患者级区间 | 胜出次数 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 64 | Edge-QT | +0.0183 | +0.0133 | +0.0135 | +0.0049 | +0.0128 | +0.0126 | [+0.0011, +0.0221] | 5/5 |
| 64 | Entropy-QT | -0.0036 | -0.0010 | +0.0018 | +0.0092 | -0.0042 | +0.0004 | [-0.0068, +0.0064] | 2/5 |
| 256 | Edge-QT | +0.0164 | +0.0450 | +0.0280 | +0.0271 | +0.0433 | +0.0320 | [+0.0245, +0.0385] | 5/5 |
| 256 | Entropy-QT | +0.0105 | +0.0203 | +0.0255 | +0.0049 | +0.0191 | +0.0161 | [+0.0108, +0.0203] | 5/5 |

采用患者级配对 bootstrap，每次有放回抽取 101 位患者，保留同一患者的双手、随访和全部关节，在各方法间共用抽样结果。按手片等权汇总，取 10,000 次重采样结果的第 2.5 和第 97.5 百分位。区间反映固定五个已训练模型组合下的患者抽样不确定性，不涵盖重新训练的波动。

### 5.3 手指与腕部

| Token 数 | 分块方法 | 手指 IoU（9 个关节） | 腕部 IoU（6 个关节） |
|---:|---|---:|---:|
| 64 | Uniform | 0.7999 | 0.6114 |
| 64 | Edge-QT | 0.8082 | 0.6303 |
| 64 | Entropy-QT | 0.8055 | 0.6041 |
| 256 | Uniform | 0.8223 | 0.6299 |
| 256 | Edge-QT | 0.8374 | 0.6871 |
| 256 | Entropy-QT | 0.8189 | 0.6752 |

在 64 个 token 下，Edge-QT 相对 Uniform 的平均 IoU 提高了 0.0126，Entropy-QT 的差值为 +0.0004，区间包含零。在 256 个 token 下，Edge-QT 的平均 IoU 最高（0.7773）。两种四叉树方法在腕部的增益分别为 +0.0572 和 +0.0453。手指区域的变化分别为 +0.0151 和 −0.0034。

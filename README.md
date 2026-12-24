# Hand X-ray joint localization with quadtree patches

[中文版](README_zh.md)

A ViT-Tiny localizer predicts 15 named joint boxes from a whole-hand radiograph. We compare Uniform, Edge-QT and Entropy-QT at 64 and 256 image tokens. Each configuration uses seeds 17, 29, 42, 73 and 101, for 30 formal runs.

[Paper tables](docs/paper/tables.md) · [Experiment settings](reference_results/experiment_config.json) · [Provenance and testing](docs/PROVENANCE.md)

## Start here for review

| Goal | Requirements | What you can verify |
|---|---|---|
| [Check the paper tables](docs/paper/tables.md) | Python 3.11+, no dataset | Recalculate means, SDs and paired changes from 30 archived runs and check timing medians |
| [Test the pipeline](synthetic-qa/) | CPU and Python dependencies | Exercise all 30 configurations for one epoch on 16 artificial images |
| [Retrain from scratch](experiments/) | Authorized dataset, Linux and CUDA GPU | Train 30 full models, recompute patient intervals for the new fits and measure latency |

Original patient-level predictions and weights are private. The aggregate files alone cannot reconstruct the published patient bootstrap intervals. Fresh training can vary with the software stack, precision and hardware.


```bash
git clone https://github.com/BruceZ260810/hand-xray-quadtree.git
cd hand-xray-quadtree
```

## 1. Check the supplied results and run optional CPU tests

From the project root, use Python 3.11 or later. The following commands work offline without a GPU, data access or additional Python packages.

```bash
python3 analysis/verify_results.py
python3 analysis/generate_paper_tables.py
```

The first command checks hashes, training receipts, means, sample SDs, paired estimates and median timings. The second writes Tables III–V and the data for Fig. 1 to `results/paper/`. Independent reconstruction of patient intervals requires private predictions.

On Linux or WSL, use a separate environment to test the pipeline on 16 synthetic radiographs.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python synthetic-qa/run.py
```

The fixture runs one CPU epoch for each of the 30 combinations. Look for `All requested synthetic checks passed.` Use `python synthetic-qa/run.py --data-only` for preprocessing and cache tests alone. Temporary files are removed on exit.

## 2. Download the study data

If you skipped the CPU test, set up and activate the environment in Section 1 before downloading. For a download-only machine, installing `huggingface_hub` alone is sufficient.

Obtain access to [RAM-H1200-v1](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) through your own Hugging Face account. The [dataset authors’ benchmark](https://github.com/YSongxiao/RAM-H1200) describes the original annotations and tasks. Keep the images, patient-level outputs and checkpoints in authorized private storage. The [downloader](ram_nibi/fetch_data.py) uses your existing Hugging Face login or prompts for a read token.

Copying [dataset_revision.json](dataset_revision.json) before the first download selects the revision used in the study, `4fd528bbf697dd5d7db293cbba0f849297ad536d`. The `-n` option preserves any existing revision file. If `raw/source_revision.json` already exists, check that its `revision` matches the value above before downloading. To resume a download, rerun the downloader in the same directory.

```bash
umask 077
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

The downloader should select **1,204 files** and finish with `Download verified`. In the paths below, `<split>` stands for `train`, `val` or `test`.

| Path under `raw/` | Purpose |
|---|---|
| `Metadata.xlsx` | Identify patients by center and normalized patient ID to check for overlap between splits. |
| `Segmentation/<split>/*.bmp` | Supply the 1,200 whole-hand radiographs. |
| `SvdH_Scoring/SvdH_JSN_Scoring/<split>/_annotations_jsn_joint_detection.coco.json` | Supply the joint names and reference boxes for each split. |

## 3. Run the study

Start from a fresh private copy. The pipeline crops the nonzero bounding rectangle, resizes it proportionally with bilinear interpolation and centers it on a zero-padded 512 × 512 canvas. Each patch is area-averaged to 16 × 16 pixels. The 15 joint queries are counted separately. Edge-QT prioritizes edge counts. Entropy-QT prioritizes the product of valid pixel count and grayscale entropy. AdamW runs for 50 epochs with batch size 16, three warmup epochs and a peak learning rate of 0.0003. The checkpoint with the highest validation IoU is used for testing. IoU uses normalized canvas coordinates.

### 3A. Nibi with Slurm

Transfer a fresh copy with the authorized `raw/` directory to private scratch. Leave credentials and virtual environments on the source machine. Use the login node for submission and monitoring. Supply the allocation base name, to which the script appends `_cpu` or `_gpu`.

```bash
cd "$SCRATCH/hand-xray-quadtree"
export RAM_ACCOUNT=YOUR_ALLOCATION_BASE
bash ram_nibi/submit.sh prepare
```

Check the job status and `logs/` before submitting each subsequent stage. Replace `prepare` in the last command successively with `pilot`, `preflight`, `train`, `report`, `latency` and `verify`. Submit one stage at a time. Set RAM_PY_MODULE, RAM_MIG and RAM_TRAIN_TIME to override the Python module, GPU type and training time limit. See the [recorded Nibi environment](reference_results/software_requirements.txt).

### 3B. Single Linux workstation

Install CUDA-enabled PyTorch and expose one GPU. Run the stages individually, checking the outputs described in Section 4 between commands.

```bash
python run.py prepare
python run.py pilot
python run.py preflight
python run.py train
python run.py report
python run.py latency
python run.py verify
```

## 4. Verify the run and resume interrupted training

- After `prepare`, inspect `work/qc_train.png` and check `work/audit.json` for 793/140/267 hands with no patient overlap. The separate 15-epoch pilot is excluded from formal scores.
- `preflight` freezes initialization and epoch orders. Review the three validation examples in `results/step3_matrix/five_seed_v1/private/`. Preflight expects a new experiment directory. To resume, rerun `train` directly.
- `train` runs 30 fits sequentially with checkpoints every ten epochs. It exports test predictions after model selection is complete. `report` produces aggregates and per-seed regional scores. `latency` measures seed 17 only. `verify` checks 1,500 epochs, 60 prediction sets and 576 timing trials.
- Fresh outputs go to `results/step3_matrix/five_seed_v1/`. Use `python analysis/generate_paper_tables.py --source results/step3_matrix/five_seed_v1` for the new run. The supplied study records remain in `reference_results/`.

For comparison, Table III aggregates five seeds, Table IV uses seed-independent patch widths, and Table V times only seed 17. Check the [Nibi versions](reference_results/software_requirements.txt) for context. Use the portable requirements file for installation outside the cluster.

## 5. Five-seed test results on Nibi

The test set contains 267 hand radiographs from 101 patients and 4,005 annotated boxes. For each seed, we average the 15 joint scores within each hand and then average across hands. We report the mean across five seeds. SD is the sample standard deviation of the five seed-level mean IoUs. A hit means IoU ≥ 0.5.

The first 12 runs used seeds 17 and 29. After reviewing those test results, we added 18 runs with seeds 42, 73 and 101 on the same test set. The tables summarize all 30 runs from the same Nibi training pipeline. The extension is exploratory.

### 5.1 Localization accuracy and inference time

| Tokens | Method | Mean IoU ± SD | Hit rate | Median latency (ms/hand) |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7245 ± 0.0036 | 88.63% | 9.97 |
| 64 | Edge-QT | 0.7370 ± 0.0055 | 90.81% | 19.84 |
| 64 | Entropy-QT | 0.7249 ± 0.0066 | 88.76% | 11.54 |
| 256 | Uniform | 0.7454 ± 0.0071 | 91.23% | 10.71 |
| 256 | Edge-QT | 0.7773 ± 0.0092 | 95.94% | 19.37 |
| 256 | Entropy-QT | 0.7614 ± 0.0047 | 94.97% | 13.40 |

**Latency uses only the seed-17 checkpoints.** All six configurations ran on the same 10 GB MIG instance of an NVIDIA H100 with batch size one and FP32 tensors (TF32 allowed). After five warmup passes per configuration, we timed three passes over the same 32 radiographs. Each median covers 96 trials. End-to-end timing includes BMP reads, preprocessing, online patch construction, transfers, the forward pass and mapping the predicted boxes back to the original image coordinates. We measured the total for each trial before taking the median.

### 5.2 Paired comparisons with Uniform at the same token budget

Each seed column gives the difference in mean IoU between the quadtree method and Uniform at the same budget. We computed differences before rounding. The Wins column counts seeds with a positive difference.

| Tokens | Method | 17 | 29 | 42 | 73 | 101 | Mean ΔIoU | 95% patient bootstrap CI | Wins |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 64 | Edge-QT | +0.0183 | +0.0133 | +0.0135 | +0.0049 | +0.0128 | +0.0126 | [+0.0011, +0.0221] | 5/5 |
| 64 | Entropy-QT | -0.0036 | -0.0010 | +0.0018 | +0.0092 | -0.0042 | +0.0004 | [-0.0068, +0.0064] | 2/5 |
| 256 | Edge-QT | +0.0164 | +0.0450 | +0.0280 | +0.0271 | +0.0433 | +0.0320 | [+0.0245, +0.0385] | 5/5 |
| 256 | Entropy-QT | +0.0105 | +0.0203 | +0.0255 | +0.0049 | +0.0191 | +0.0161 | [+0.0108, +0.0203] | 5/5 |

For each of 10,000 paired bootstrap samples, we drew 101 patients with replacement. We kept each patient's hands, visits and joints together, used the same draws for all methods and weighted radiographs equally. The 2.5th and 97.5th percentiles give the 95% confidence interval. These intervals capture patient sampling uncertainty conditional on the fitted models. They do not measure variability from retraining.

### 5.3 Finger and wrist localization

| Tokens | Method | Finger IoU (9 joints) | Wrist IoU (6 joints) |
|---:|---|---:|---:|
| 64 | Uniform | 0.7999 | 0.6114 |
| 64 | Edge-QT | 0.8082 | 0.6303 |
| 64 | Entropy-QT | 0.8055 | 0.6041 |
| 256 | Uniform | 0.8223 | 0.6299 |
| 256 | Edge-QT | 0.8374 | 0.6871 |
| 256 | Entropy-QT | 0.8189 | 0.6752 |

At 64 tokens, Edge-QT improved mean IoU over Uniform by 0.0126. The difference for Entropy-QT was +0.0004, with a confidence interval spanning zero. At 256 tokens, Edge-QT achieved the highest mean IoU (0.7773). Edge-QT and Entropy-QT improved wrist IoU by 0.0572 and 0.0453, respectively. The corresponding changes for the fingers were +0.0151 and −0.0034.

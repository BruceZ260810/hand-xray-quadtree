# Fixed-Budget Quadtree Patching for Hand-Joint Localization

[简体中文](README_zh.md)

Follow steps 1–4 to train models that locate 15 joints on a hand X-ray and generate the paper's tables from your own predictions. Full reproduction requires access to [RAM-H1200-v1](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) and either a Linux workstation with one NVIDIA GPU or a Slurm allocation on Nibi.

## 1. Set up the project

Start in a private directory on an internet-connected Linux or WSL machine with Bash, Git and Python 3.11 or later. Run subsequent commands from the repository root. For Nibi transfers, you also need SSH and `rsync`.

```bash
umask 077
git clone https://github.com/BruceZ260810/hand-xray-quadtree.git
cd hand-xray-quadtree
```

If you only want to [check the archived tables](#check-the-archived-tables), skip the installation and data download. That check uses only the Python standard library.

For training, create and activate a virtual environment on the machine that will download the data.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies for your platform.

- **Linux workstation** — Install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) in the active environment, then run `python -m pip install -r requirements.txt`.
- **Nibi** — Run `python -m pip install huggingface_hub` on the download machine. The first Slurm job will build a separate `venv/` on Nibi.

<details>
<summary>Optional CPU test without the dataset</summary>

With the full dependencies installed (`python -m pip install -r requirements.txt`), run `python synthetic-qa/run.py` to train each configuration for one epoch on synthetic data. Use `python synthetic-qa/run.py --data-only` for preprocessing and cache checks alone. Look for `All requested synthetic checks passed.`

</details>

## 2. Download the study data

Sign in to Hugging Face and obtain access to [RAM-H1200-v1](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1). The [downloader](ram_nibi/fetch_data.py) uses your existing login or prompts for a read token from that account. Keep the data, predictions and checkpoints in authorized private storage.

For the first download, create a new `raw/` directory and pin the [study revision](dataset_revision.json) before fetching any files. The preparation step checks this revision.

```bash
mkdir raw &&
  cp dataset_revision.json raw/source_revision.json &&
  python ram_nibi/fetch_data.py raw
```

Look for `1204 selected files` followed by `Download verified`. The download includes 1,200 X-rays, three annotation files and `Metadata.xlsx`. If interrupted, rerun only `python ram_nibi/fetch_data.py raw` in the same checkout. If you already have data from another revision, use a fresh directory.

## 3. Run the study

Follow only the setup for your platform. **Keep the project in the same location from `prepare` onward.** The data manifest records absolute paths.

**Linux workstation** — Keep `.venv` active. Select one GPU (replace `0` if needed) and confirm that PyTorch prints its name.

```bash
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'
```

<details>
<summary><strong>Nibi with Slurm</strong> — transfer the project and configure your allocation</summary>

On the **Nibi login node**, create a private directory. Replace `YOUR_ALLOCATION_BASE` with your allocation name without the `_cpu` or `_gpu` suffix. The submission script adds the suffix for each job.

```bash
umask 077
mkdir "$SCRATCH/hand-xray-quadtree" && cd "$SCRATCH/hand-xray-quadtree" && pwd -P
export RAM_ACCOUNT=YOUR_ALLOCATION_BASE
module load StdEnv/2023 "${RAM_PY_MODULE:-python/3.11.5}"
```

On the **download machine**, set `DEST` to your SSH login and the absolute directory printed by `pwd -P`. Use `rsync` to copy the tracked files and the data. Leave your virtual environment and credentials on the download machine.

```bash
DEST='USER@HOST:/absolute/path/to/hand-xray-quadtree'
git ls-files -z | rsync -a --from0 --files-from=- ./ "$DEST/"
rsync -a --exclude='.cache/' raw/ "$DEST/raw/"
```

Back on the **Nibi login node**, start with `prepare` in the table below. After each submission, replace `JOB_ID` with the returned number. Wait for `COMPLETED` and exit code `0:0`, then look in `logs/` for the matching `.out` and `.err` files. Check both before continuing.

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode
```

If you reconnect, run `cd "$SCRATCH/hand-xray-quadtree"` and repeat the `export` and `module load` commands above.

The [submission script](ram_nibi/submit.sh) requests an H100 10 GB MIG instance for GPU stages and allows three hours for training. Set `RAM_MIG` or `RAM_TRAIN_TIME` before submission to override these defaults.

</details>

### Run one stage at a time

The [default schedule](reference_results/experiment_config.json) trains 30 models for 50 epochs each. It covers three layouts (Uniform, Edge-QT and Entropy-QT), two token budgets (64 and 256) and five seeds (17, 29, 42, 73 and 101).

Run the commands in **one column** from top to bottom. Wait for each command or job to finish successfully and check the last column before continuing.

| Linux workstation | Nibi (Slurm) | What to check |
|---|---|---|
| `python run.py prepare` | `bash ram_nibi/submit.sh prepare` | In `work/audit.json`, check for 793 training, 140 validation and 267 test images, with `patient_split_overlap` equal to 0. Inspect the boxes in `work/qc_train.png`. |
| `python run.py pilot` | `bash ram_nibi/submit.sh pilot` | `STEP2_RUN_COMPLETED` confirms the separate 15-epoch pilot finished. |
| `python run.py preflight` | `bash ram_nibi/submit.sh preflight` | Look for `PREFLIGHT_PASSED`. Inspect the three validation images in `results/step3_matrix/five_seed_v1/private/`. |
| `python run.py train` | `bash ram_nibi/submit.sh train` | Wait for `MATRIX_TRAIN_AND_TEST_EXPORT_COMPLETE`. Test predictions are exported after all 30 models finish training. |
| `python run.py report` | `bash ram_nibi/submit.sh report` | `Analysis complete: 30 fits, 27 contrasts` |
| `python run.py latency` | `bash ram_nibi/submit.sh latency` | `LATENCY_COMPLETE` confirms all six configurations were timed. |
| `python run.py verify` | `bash ram_nibi/submit.sh verify` | `PASS: 30 fits, 1500 epochs, 60 prediction sets` |

**If `train` stops**, leave the code, data and output directories in place and rerun only the `train` command. Completed models are reused. The current model resumes from the last checkpoint saved every ten epochs, or starts over if none exists. Both `pilot` and `preflight` expect new output directories. See the [stage guide](experiments/README.md) if preflight fails.

## 4. Export your results

After `verify` passes, run this from the project root on your workstation or the Nibi login node. Keep **`--source`** in the command. Omitting it selects the archived measurements.

```bash
python3 analysis/generate_paper_tables.py \
  --source results/step3_matrix/five_seed_v1 \
  --out results/retrained
```

Open `results/retrained/tables.md` and compare it with the [paper tables](docs/paper/tables.md). The same directory contains [five CSV files](docs/paper/README.md) with the values for Tables III–V and Figure 1. The exporter uses the heading “Nibi” even for workstation runs.

## Check the archived tables

To verify the supplied measurements without a GPU or dataset, run these commands from the repository root after cloning.

```bash
python3 analysis/verify_results.py
python3 analysis/generate_paper_tables.py --out results/reference
diff -u docs/paper/tables.md results/reference/tables.md
```

Expect `PASS` for 30 runs and 576 timing trials, then no output from `diff`. The [archive](reference_results/) contains aggregate measurements. The original patient predictions and weights are private, so the offline check cannot recompute the paper's confidence intervals. The `report` stage computes new intervals from your predictions. See [provenance and limitations](docs/PROVENANCE.md).

## Reference results on Nibi

Use `IIIa.csv` for `IoU`, `SD` and `Hit`, and `V.csv` for `Total`. Mean intersection over union (IoU) and hit rate are averaged over five seeds on 267 test X-rays. SD is the sample standard deviation of the five mean IoUs. A hit requires IoU ≥ 0.5. The five-seed comparison is exploratory because three seeds were added after reviewing the first two.

| Tokens | Layout | Mean IoU ± SD | Hit rate | Median end-to-end time (ms/X-ray) |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7245 ± 0.0036 | 88.63% | 9.97 |
| 64 | Edge-QT | 0.7370 ± 0.0055 | 90.81% | 19.84 |
| 64 | Entropy-QT | 0.7249 ± 0.0066 | 88.76% | 11.54 |
| 256 | Uniform | 0.7454 ± 0.0071 | 91.23% | 10.71 |
| 256 | Edge-QT | 0.7773 ± 0.0092 | 95.94% | 19.37 |
| 256 | Entropy-QT | 0.7614 ± 0.0047 | 94.97% | 13.40 |

Timing uses seed 17 only, with batch size one on a 10 GB H100 MIG instance. Each median covers 96 trials from image loading through mapping the boxes back to the original X-ray. Hardware and [software versions](reference_results/software_requirements.txt) can affect both accuracy and timing.

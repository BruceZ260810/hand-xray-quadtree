# Study provenance and reproducibility

## What was measured

The reference directory contains measured Nibi aggregates for three layouts, two budgets and five seeds. The first wave trained seeds 17 and 29. The follow-up used 42, 73 and 101 after the first test results were known. The follow-up therefore provides exploratory evidence on the same test split. A run is one layout, budget and seed. The pilot is independent.

- `training_receipts.csv` is a field-level export from the two Nibi training completion records. The package build checked all 30 initialization and epoch-order digests against the five archived seed records. Personal paths, host identifiers and job numbers were omitted.
- `runs30.csv`, `summary5.csv` and `paired5.csv` come from the Nibi follow-up fit, study and effect exports. The contrast labeled 256-64 is the high-budget gain minus the low-budget gain. SD uses five seed means and denominator four. A win is a strictly positive paired difference.
- `allocation.csv` records the seed-independent layout at annotated centers. `latency_trials.csv` uses anonymous sample ranks. Each of the six configurations has 96 timed runs on the same device. The seed-17 timer includes online BMP decoding and mapping all 15 boxes back into original image coordinates. Timings are from the first wave.
- `experiment_config.json` combines the actual model, software and data settings with seed digests from both waves. `software_requirements.txt` records cluster builds. Install the portable requirements for local work. The latency metadata retains the original timing source and protocol hashes. A fresh run writes its own protocol.
- `checksums.json` records the packaged, filtered files with LF line endings. It checks for changes since assembly. It does not independently establish the origin of measurements.

## Code lineage

The Nibi model and cache modules in `ram_nibi/train.py` and `ram_nibi/cache_tokens.py` match the frozen source digests. The preprocessing module releases a partial memory map on a failed preparation. The scoring module retains the original functions with updated command-line defaults. The formal pipeline imports the model, training and scoring functions from these modules. Use **run.py** for the formal workflow. Invoking the individual low-level training or timing CLIs bypasses the paired Nibi runner.

The pilot scripts read the category order from the preparation audit, check the original validation template and read the pinned revision from the subset download. The reference study used a full repository download. Reproduction here uses the 1,204 required files only. The subset download checks presence and nonzero size, not full dataset content hashes.

The runner in `experiments/` consolidates the initial matrix and the extension into a single 30-fit schedule. It keeps the Nibi initialization, per-epoch NumPy permutations, optimizer, model selection, online timing and patient resampling logic. Test export follows checkpoint selection for all 30 fits in a fresh run. The original study performed checkpoint selection and export separately in each wave. The new report adds by-seed regional scores and five-seed site means for future runs. The reference files do not contain archived predictions for individual patients or five-seed values for each named site.

Download and synthetic fixture utilities are based on the [team repository at 1666aa3](https://github.com/Felixzhangmingzhe/hand-xray-quadtree/tree/1666aa3d9802e44c0e688e72e5ea9011cb45dad1). The local submission scripts, verification and table export are specific to this package. No access credentials, individual study images, trained weights or patient-level predictions are distributed.

## Local checks and limits

The CPU fixture exercises the formal five-seed preflight, training, export and analysis paths on 8 training, 4 validation and 4 test images. It shortens each fit to one epoch, uses small synthetic split counts and skips CUDA memory/timing and resumable optimizer checkpoints. A Windows-only file-lock adapter is visible only to temporary test subprocesses. Nibi uses native Linux locks.

The offline checker recomputes seed means, SDs, overall wins, regional contrasts and timing medians. It checks interval bounds and packaged hashes. Exact patient bootstrap limits require private predictions. The CPU tests do not remeasure GPU latency, run the separate pilot, authenticate with the data provider, or submit Slurm jobs. See [the validation log](VALIDATION.md).

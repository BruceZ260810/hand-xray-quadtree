# Checking the paper results

Run these commands from the repository root with Python 3.11 or later.

```bash
python analysis/verify_results.py
python analysis/generate_paper_tables.py
```

[verify_results.py](verify_results.py) checks the distributed file hashes, seed-level statistics, contrasts, training receipts and latency medians. A successful run reports 30 runs, 6 means and SDs, 27 contrasts and 576 timing trials. It checks the stored interval bounds but cannot reconstruct patient resamples from aggregate data.

[generate_paper_tables.py](generate_paper_tables.py) defaults to the [reference measurements](../reference_results/). To use a fresh run, first complete reporting and timing, then run the following.

```bash
python run.py verify
python analysis/generate_paper_tables.py --source results/step3_matrix/five_seed_v1 --out results/new-paper
```

[verify_matrix.py](verify_matrix.py) is called by the first command. It checks training histories, checkpoint selection, validation and test predictions, and timing records. Its private inputs are created during training.

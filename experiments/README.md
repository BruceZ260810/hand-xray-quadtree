# Nibi experiment stages

Use [run.py](../run.py) from the repository root. The wrapper configures paths and selects the stage. Each formal fit uses one of three layouts, two budgets and five seeds. The independent pilot is excluded.

| Stage | Implementation and evidence |
|---|---|
| pilot | [Training](step2_uniform256.py) and [image-response checks](step2_uniform256_finish.py) use the validation set. Inspect `results/step2_uniform256/pilot01/summary.json`. |
| preflight | [Freeze the protocol](matrix_preflight.py), save five initial states and 50 sample orders per seed, and compare cached and online tokens. |
| train | [Fit and export](matrix_train.py) selects the earliest maximum validation IoU for each fit before exporting test predictions. |
| report | [Compute paired estimates](matrix_report.py) with 10,000 common patient draws, retaining both hands and visits. The budget interaction uses 256 minus 64. |
| latency | [Time online inference](matrix_latency.py) from BMP decoding through inverse coordinate mapping on one GPU. |
| verify | [Verify fresh outputs](../analysis/verify_matrix.py) after both reporting and timing finish. |

[Shared helpers](matrix_common.py) define the layouts, budgets, seeds and paths. A fresh run writes into `runs/step3_matrix/five_seed_v1/` and `results/step3_matrix/five_seed_v1/`. Resume an interrupted training job with the same ID. For a new attempt after a failed preflight, set a fresh `RAM_EXPERIMENT_ID` and keep it unchanged for all remaining stages. The pilot has its own fixed path.

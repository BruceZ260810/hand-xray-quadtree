# Local validation

Windows CPU fixture with Python 3.12.16, PyTorch 2.16.0+cpu and SciPy 1.18.1. The numbers below describe the fixture unless explicitly labeled as reference data.

- Python syntax checked for 21 files.
- Both Slurm shell scripts passed Bash syntax checks in WSL.
- Archived model and cache source hashes match the Nibi protocol. The timing script matches the archived code.
- CPU synthetic run used 30 one-epoch fits, yielding 60 validation/test prediction sets.

## Selected synthetic test output

~~~text
PASS uniform/64: coverage, bounds, cache, and constant image
PASS uniform/256: coverage, bounds, cache, and constant image
PASS edge/64: coverage, bounds, cache, and constant image
PASS edge/256: coverage, bounds, cache, and constant image
PASS entropy/64: coverage, bounds, cache, and constant image
PASS entropy/256: coverage, bounds, cache, and constant image
PASS same_center_leak
PASS cross_center_reuse
PASS duplicate
PASS missing
PASS dimension
PREFLIGHT_PASSED {"geometry_difference_counts": {"edge_64_differs_uniform": 3, "entropy_64_differs_uniform": 3, "edge_entropy_64_differ": 3, "edge_256_differs_uniform": 3, "entropy_256_differs_uniform": 3, "edge_entropy_256_differ": 3}, "conditions": 6, "examples": 3, "labels_used_for_splitting": false}
ALL_30_TRAINING_FITS_COMPLETE
MATRIX_TRAIN_AND_TEST_EXPORT_COMPLETE
Analysis complete: 30 fits, 27 contrasts
PASS: 30 fits, 30 epochs, 60 prediction sets
All requested synthetic checks passed.
~~~

## Archived study evidence

~~~text
PASS: reference hashes, 30 runs, 6 means and SDs, 27 contrasts, 576 timing trials
~~~

The original 30 runs completed 50 epochs each. This check uses archived measurements only. See [limitations](PROVENANCE.md).

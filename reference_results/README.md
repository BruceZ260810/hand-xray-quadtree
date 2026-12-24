# Reference data dictionary

| File | Interpretation |
|---|---|
| [experiment_config.json](experiment_config.json) | Study revision, settings, query order, initialization and sample-order digests |
| [training_receipts.csv](training_receipts.csv) | One record per fit with training wave, selected epoch, validation score and resource usage |
| [runs30.csv](runs30.csv) | Test IoU and hit fraction for each layout, budget and seed |
| [summary5.csv](summary5.csv) | Six means, sample SDs, hit fractions and regional means |
| [paired5.csv](paired5.csv) | Three method pairs × three budget comparisons × three regions. Positive values favor the first method. |
| [allocation.csv](allocation.csv) | Seed-independent leaf widths at annotated joint centers |
| [latency_trials.csv](latency_trials.csv) | 32 anonymous sample ranks × 3 passes × 6 configurations, seed 17 |
| [latency.csv](latency.csv) | Median and 95th percentile durations in milliseconds |
| [latency_metadata.json](latency_metadata.json) | Timing hardware, precision, warmup and cache policy |
| [software_requirements.txt](software_requirements.txt) | Recorded cluster packages. Use the root requirements file for portable installation. |
| [checksums.json](checksums.json) | SHA-256 values for the supplied measurements and configuration |

For example, the overall IoU gain for Entropy-QT at 256 tokens is approximately 0.0161. The nine finger sites contribute 9/15 of their regional change and the six wrist sites contribute 6/15. Recalculate from the full precision values in [summary5.csv](summary5.csv). Individual patients cannot be reconstructed from these aggregates.

# Paper outputs

[View the rendered tables](tables.md). The exporter produces the values used in the manuscript. It does not typeset the full paper.

| File | What to check |
|---|---|
| [IIIa.csv](IIIa.csv) | Mean IoU, sample SD and hit rate across five seeds |
| [IIIb.csv](IIIb.csv) | Within-seed gains, paired mean, patient interval and wins relative to Uniform |
| [IV.csv](IV.csv) | Median patch side in pixels and regional IoU for nine finger and six wrist joints |
| [V.csv](V.csv) | Stage and end-to-end latency medians in ms, measured with seed 17 only |
| [Fig1.csv](Fig1.csv) | Signed regional changes at 256 tokens, including the small negative finger change for Entropy-QT |

All differences use full precision before rounding. The median total time comes from whole trials, so it can differ from the sum of stage medians.

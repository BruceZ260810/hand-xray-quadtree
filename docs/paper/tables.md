# Nibi · Five-seed localization results

267 test hands from 101 patients. SD is across five fitted seeds. Intervals use 10,000 paired patient resamples.

## IIIa · Localization

| Tokens | Layout | IoU | SD | Hit |
|---|---|---|---|---|
| 64 | Uniform | 0.7245 | 0.0036 | 88.63% |
| 64 | Edge-QT | 0.7370 | 0.0055 | 90.81% |
| 64 | Entropy-QT | 0.7249 | 0.0066 | 88.76% |
| 256 | Uniform | 0.7454 | 0.0071 | 91.23% |
| 256 | Edge-QT | 0.7773 | 0.0092 | 95.94% |
| 256 | Entropy-QT | 0.7614 | 0.0047 | 94.97% |

## IIIb · Paired improvement over Uniform

| Tokens | Layout | 17 | 29 | 42 | 73 | 101 | Mean | 95% CI | Wins |
|---|---|---|---|---|---|---|---|---|---|
| 64 | Edge-QT | +0.0183 | +0.0133 | +0.0135 | +0.0049 | +0.0128 | +0.0126 | [0.0011, 0.0221] | 5/5 |
| 64 | Entropy-QT | -0.0036 | -0.0010 | +0.0018 | +0.0092 | -0.0042 | +0.0004 | [-0.0068, 0.0064] | 2/5 |
| 256 | Edge-QT | +0.0164 | +0.0450 | +0.0280 | +0.0271 | +0.0433 | +0.0320 | [0.0245, 0.0385] | 5/5 |
| 256 | Entropy-QT | +0.0105 | +0.0203 | +0.0255 | +0.0049 | +0.0191 | +0.0161 | [0.0108, 0.0203] | 5/5 |

## IV · Median patch width and regional IoU

| Tokens | Layout | Finger px | Finger IoU | Δ | Wrist px | Wrist IoU | Δ |
|---|---|---|---|---|---|---|---|
| 64 | Uniform | 64 | 0.7999 | — | 64 | 0.6114 | — |
| 64 | Edge-QT | 32 | 0.8082 | +0.0083 | 64 | 0.6303 | +0.0189 |
| 64 | Entropy-QT | 64 | 0.8055 | +0.0056 | 32 | 0.6041 | -0.0073 |
| 256 | Uniform | 32 | 0.8223 | — | 32 | 0.6299 | — |
| 256 | Edge-QT | 16 | 0.8374 | +0.0151 | 32 | 0.6871 | +0.0572 |
| 256 | Entropy-QT | 16 | 0.8189 | -0.0034 | 32 | 0.6752 | +0.0453 |

## V · Median ms per hand, seed 17 only, 96 trials

| Tokens | Layout | Input | Patching | Forward | Total |
|---|---|---|---|---|---|
| 64 | Uniform | 6.15 | 1.13 | 2.56 | 9.97 |
| 64 | Edge-QT | 6.69 | 10.30 | 2.57 | 19.84 |
| 64 | Entropy-QT | 6.11 | 2.45 | 2.56 | 11.54 |
| 256 | Uniform | 5.89 | 2.02 | 2.53 | 10.71 |
| 256 | Edge-QT | 5.75 | 10.71 | 2.55 | 19.37 |
| 256 | Entropy-QT | 6.79 | 3.61 | 2.54 | 13.40 |

## Fig1 · Paired change at 256 tokens

| Region | Layout | ΔIoU |
|---|---|---|
| finger | Edge-QT | +0.0151 |
| wrist | Edge-QT | +0.0572 |
| finger | Entropy-QT | -0.0034 |
| wrist | Entropy-QT | +0.0453 |


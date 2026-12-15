# UTSA • fixed SYN candidate E

Full uses 16 features. Both reduced versions use six. All scores below are test scores. Resource measurements and sensitivity checks use development data. FP and FN count windows.

All 18 comparisons passed for reduced votes and alarms.

## Experiment_B · exact

| Window | Detector | Full F1 | E F1 | Δ F1 | FP full → E | FN full → E |
|---|---|---:|---:|---:|---:|---:|
| 0.5s | cusum | 0.7220 | 0.6884 | -0.0335 | 2809 → 3447 | 70 → 0 |
| 0.5s | ewma | 0.8531 | 0.6893 | -0.1638 | 587 → 3433 | 539 → 0 |
| 0.5s | percentile | 0.9825 | 0.7351 | -0.2473 | 111 → 2732 | 24 → 7 |
| 1s | cusum | 0.9386 | 0.9307 | -0.0079 | 301 → 311 | 104 → 144 |
| 1s | ewma | 1.0000 | 0.9623 | -0.0377 | 0 → 251 | 0 → 0 |
| 1s | percentile | 1.0000 | 0.9849 | -0.0151 | 0 → 91 | 0 → 7 |
| 5s | cusum | 0.7865 | 0.7755 | -0.0110 | 315 → 279 | 21 → 58 |
| 5s | ewma | 1.0000 | 0.9682 | -0.0318 | 0 → 42 | 0 → 0 |
| 5s | percentile | 1.0000 | 0.9977 | -0.0023 | 0 → 3 | 0 → 0 |

![Test F1](graphs/Experiment_B_exact_scores.png)

Feature reduction reuses the full extractor. Operation reduction removes unused measurements.

![Measurement overhead](../8.overhead_benchmark/graphs/Experiment_B_exact_cost.png)

### Development checks

| Window | Flagged pairs out of 120 | Largest single removal loss or smallest gain | Lowest calibration Δ F1 |
|---|---:|---|---:|
| 0.5s | 6 | syn_ack_ratio, percentile (-0.0197) | -0.0092 |
| 1s | 19 | syn_src_entropy, cusum (-0.0027) | -0.0099 |
| 5s | 24 | incomplete_handshakes, cusum (-0.0209) | -0.0271 |

Single removals retune m on development. The last column holds m fixed and omits one 100-second calibration block at a time. Values show the minimum across detectors and models. Ties show one example.

## Experiment_B · sketch

| Window | Detector | Full F1 | E F1 | Δ F1 | FP full → E | FN full → E |
|---|---|---:|---:|---:|---:|---:|
| 0.5s | cusum | 0.7220 | 0.6884 | -0.0335 | 2809 → 3447 | 70 → 0 |
| 0.5s | ewma | 0.8532 | 0.6893 | -0.1639 | 586 → 3433 | 539 → 0 |
| 0.5s | percentile | 0.9825 | 0.7351 | -0.2473 | 111 → 2732 | 24 → 7 |
| 1s | cusum | 0.9386 | 0.9307 | -0.0079 | 301 → 311 | 104 → 144 |
| 1s | ewma | 1.0000 | 0.9623 | -0.0377 | 0 → 251 | 0 → 0 |
| 1s | percentile | 1.0000 | 0.9849 | -0.0151 | 0 → 91 | 0 → 7 |
| 5s | cusum | 0.7865 | 0.7755 | -0.0110 | 315 → 279 | 21 → 58 |
| 5s | ewma | 1.0000 | 0.9682 | -0.0318 | 0 → 42 | 0 → 0 |
| 5s | percentile | 1.0000 | 0.9977 | -0.0023 | 0 → 3 | 0 → 0 |

![Test F1](graphs/Experiment_B_sketch_scores.png)

Feature reduction reuses the full extractor. Operation reduction removes unused measurements.

![Measurement overhead](../8.overhead_benchmark/graphs/Experiment_B_sketch_cost.png)

### Development checks

| Window | Flagged pairs out of 120 | Largest single removal loss or smallest gain | Lowest calibration Δ F1 |
|---|---:|---|---:|
| 0.5s | 6 | syn_ack_ratio, percentile (-0.0197) | -0.0092 |
| 1s | 19 | syn_src_entropy, cusum (-0.0027) | -0.0099 |
| 5s | 24 | incomplete_handshakes, cusum (-0.0209) | -0.0271 |

Single removals retune m on development. The last column holds m fixed and omits one 100-second calibration block at a time. Values show the minimum across detectors and models. Ties show one example.


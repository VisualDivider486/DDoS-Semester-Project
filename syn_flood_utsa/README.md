# SYN flood detection on UTSA 2021

This folder contains one study. Start with [the results](8.final_testing/REPORT.md) and [the measurement map](notes/Measurement_map.md). The reference data, scores and overhead tables come from the original Experiment B run. The old experiment identifier remains in the tables for traceability.

## Quick start on macOS

From the directory containing this README, use an existing Python environment or create one with the first two commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run.py --check
python3 run.py
```

The check verifies saved tables and equivalence records. The default run uses supplied measurements to repeat tuning, ablation, detection and detector timing. It checks the resulting scores against all 54 saved configurations, excluding timing. It reads previously recorded operation-reduced measurements. To test only one window length use `python3 run.py --sizes 1`.

Every run writes a new timestamped folder in `runs/`. Look for results.csv and the generated per-window exact and sketch folders. Reference results stay unchanged. Detector timing varies by machine. Only the optional packet run measures extraction overhead again.

## Folder guide

| Folder | Purpose |
|---|---|
| 1.feature_extraction | SYN measurement code, connection tracker and sketches |
| 1.5.dataset_split | Calibration, development and testing tables and the corresponding sketch tables |
| 2.benign_traffic | Reads the appropriate intervals for both benign and attack captures |
| 4.epoch_labels | Reads supplied window labels |
| 5.baseline | Detector logic, tuning and recorded full-model results |
| 5.5.redundancy | Correlation, information and ablation methods |
| 6.redundancy_analysis | Results of the development experiments |
| 7.reduced_detectors | Six-feature detector and reduced packet measurement code |
| 7.5.measure_overhead | Packet and detector benchmark code |
| 8.final_testing | Final scoring code, reference scores, decisions, checks and report |
| 8.overhead_benchmark | Recorded resource measurements, timing trials and graphs |
| notes | Shared measurement dependencies and file checksums |

The numbers follow the team's project. UTSA has no separate KS selection step. Calibration establishes normal behaviour from 500 seconds. Development chooses m for each feature set and detector. Candidate E is fixed in advance and uses six of 16 features. The two reduced versions use the same inputs to the detector. Only the operation-reduced extractor skips unused measurements. Labels were inferred using traffic source information, so source-related features may reflect the testbed setup.

## Optional packet replay

The [UTSA dataset](https://github.com/utsanetsys/UTSA-2021-Low-rate-DoS-Attack) is external. Full replay needs the original sorted Ethernet captures prepared for Experiment B. This package contains derived tables and does not include raw capture conversion. The reader monitors 10.0.1.2 and preserves a five-second lead-in. Each prepared capture must match the SHA-256 digest in 8.overhead_benchmark/run_config.json.

Place client_normal_3_210111.classic and both the _1.classic and _2.classic files for syn10, syn25, syn50 and syn75 in a local directory. From here run the following command using its path.

```bash
python3 run.py --replay /path/to/pcaps/UTSA
```

Replay checks the extracted measurements, reproduces scores and adds measurement_trials.csv and measurement_summary.csv. The benchmark uses three timed measurement passes and 30 detector passes by default. See notes/Measurement_map.md for measurement definitions.

## Sharing

Keep the files in this folder together, including .gitignore and .gitattributes. Git ignores new runs, virtual environments and packet captures. The saved reference CSVs and graphs are deliberately included. Confirm distribution terms for derived data with the group before public release.

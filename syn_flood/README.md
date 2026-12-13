# SYN flood detection and feature redundancy

Run these commands in **macOS Terminal from the project root**, the folder containing `syn_flood/`. Keep `pcaps/`, `.venv/` and `Results/` alongside `syn_flood/`. The recorded results are included under [syn_flood/Results/new_run](Results/new_run/). Fresh runs write to the separate Results folder at the repository root.

## 1. Set up Python

Install [Python 3](https://www.python.org/downloads/macos/) if needed. Python 3.11 or 3.12 is recommended. If you already have a project environment, skip the creation command.

```bash
python3 -m venv .venv
```

Activate it before installing dependencies. Repeat the first line each time you open a new terminal.

```bash
source .venv/bin/activate
python -m pip install -r syn_flood/requirements.txt
python -m pip check
python syn_flood/redundancy.py --help
```

The requirements install NumPy, pandas, Matplotlib, Scapy and scikit-learn. The help command checks that the analysis starts without reading captures.

### Check the included results without PCAPs

```bash
python syn_flood/check_syn_csv.py syn_flood/Results/new_run
```

All three validation runs selected `syn_count` with `m=1`. The table shows percentile detector scores on the test captures. Follow the links for EWMA and CUSUM results.

| Window | Full F1 | Selected F1 | Selected false positives | Selected false negatives |
| --- | ---: | ---: | ---: | ---: |
| [0.5 s](Results/new_run/comparison_0.5s.csv) | 0.998 | 1.000 | 0 | 0 |
| [1 s](Results/new_run/comparison_1s.csv) | 0.996 | 1.000 | 0 | 0 |
| [5 s](Results/new_run/comparison_5s.csv) | 0.989 | 0.989 | 1 | 0 |

## 2. Prepare Wireshark and the captures

Install [Wireshark for macOS](https://www.wireshark.org/download.html) in Applications if needed. The extractor runs its `reordercap` utility on temporary copies when timestamps are out of order. Check that the tool is available.

```bash
command -v reordercap || test -x /Applications/Wireshark.app/Contents/MacOS/reordercap && echo "reordercap available"
mkdir -p pcaps
```

Copy the five original team captures listed below into `pcaps/` using the exact filenames. Ask a teammate for the original chunks if you do not have them. The ZIP excludes traffic data, prior results and virtual environments. No precomputed CSVs or separate packet labels are needed for the main run.

## 3. Run all three window sizes and check the output

```bash
python syn_flood/redundancy.py --sizes 0.5 1 5 --capture-labels --output-dir Results/new_run
python syn_flood/check_syn_csv.py Results/new_run
open Results/new_run
```

Choose a **new output folder** each time. If `Results/new_run` exists, change all three paths to `Results/new_run_2`. The checker expects all three sizes and capture labels. Look for three PASS lines and 11 CSVs plus two PNGs per window size. Start with `comparison_1s.csv` for test scores and `elimination_1s.png` for validation scores. Use `deactivate` when finished.

The main script imports `extract.py` and `baseline.py` automatically. It performs feature extraction, calibration, validation, feature selection and test evaluation. The standalone baseline defaults belong to an earlier experiment. The older correlation script is unnecessary. This run compares full and feature-reduced detectors. It does not benchmark an operation-reduced extractor or per-packet overhead.

## Data splits


The program scans each capture and forms complete windows relative to its first timestamp. It recomputes gaps, statistics and ratios from packet observations for each duration. Packet rate is per second and SYN count is per window. It restarts handshake tracking between captures and at the five-second split in chunk 00.

| Role | Source in pcaps | Interval in seconds | Victim |
| --- | --- | --- | --- |
| Calibration | benign_chunk_00031_20170703181418.pcap | [0,495) | 192.168.10.50 |
| Calibration | benign_chunk_00000_20170703135558.pcap | [0,5) | 192.168.10.50 |
| Validation benign | same chunk 00 | [5,end) | 192.168.10.50 |
| Validation attack | SYN_chunk_00000_20181103153628.pcap | [0,49) | 192.168.50.4 |
| Test benign | benign_chunk_00041_20170703193738.pcap | [0,499) | 192.168.10.50 |
| Test attack | SYN5mil.pcap | [0,236) | 192.168.50.1 |

Chunk 00 is assumed benign and monitored at the same host as the other benign chunks. Verify its provenance and activity before interpreting results. The 495 + 5 split gives exactly 500 seconds at every resolution without padding. Each source drops partial windows independently. Five-second runs use 45 validation attack seconds and 495 benign plus 235 attack test seconds. The one-second test contains 499 benign and 236 attack windows with capture labels. These test captures have already informed earlier project decisions, so results remain exploratory.

## Packet-level ground truth

Capture mode assigns a single label to each selected interval. For strict majority labelling, supply independent packet annotations for every capture and run from raw PCAPs.

```bash
python syn_flood/redundancy.py --packet-labels packet_labels --output-dir Results/syn_packet_majority
```

Each file in packet_labels must be named after the PCAP stem followed by _labels.csv, e.g. SYN5mil_labels.csv. Include columns timestamp,label with one row per packet in timestamp order across the entire capture, including packets unrelated to the victim. Use exact Unix seconds with fractional precision matching the packet timestamp. Valid labels are 0 or benign, and 1, attack or syn. The program checks alignment and counts all packets in a window. A strict majority of attack packets gives label 1. Empty windows and ties receive 0. A SYN flag alone does not establish an attack. Source-level labels cannot supply packet ground truth.

## Method and output files

For each duration, inspect calibration, validation and test CSVs using source and source_start to locate the original windows. epoch_start is a combined timeline. The eval file excludes validation. The program stages results and publishes them after all requested sizes succeed.

1. Estimate the 1st and 99th percentiles on benign calibration only. Compute Spearman correlation and scikit-learn mutual information (nats, random_state=0) on calibration plus validation. The corr PNG and correlation CSV show the matrix. Undefined correlations appear grey or NA. The strong_pairs CSV reports absolute correlations of at least 0.90 by default. As in the DNS method, --corr controls reporting. Feature removal follows validation performance.
2. On validation only, try every m from 1 through the subset size using the percentile detector. Prefer maximum F1, then lower FPR, then smaller m. The redundancy CSV reports MI and the effect of removing each feature separately from the full set with m retuned. Negative delta_F1 indicates worse validation performance after removal.
3. Starting with all 16 features, remove the candidate giving the best remaining validation F1. Break ties by greatest absolute correlation with a remaining feature, then lowest MI, then later original column. Undefined correlations contribute zero for this tie-break. Repeat to one feature. The elimination CSV and PNG show validation F1 against feature count. The last feature in removal_order survives to the end. This greedy search explores one path through the subsets.
4. Choose the highest validation F1 on that path, then lowest FPR, then fewest features. This explicit final choice extends the DNS curve. The selected column identifies the chosen row. The comparison CSV reports full and selected test scores with their own validation-selected m. EWMA and CUSUM share the percentile-selected settings. Their m values were not tuned separately. The predictions CSVs contain the per-window votes. Avoid choosing configurations from the test scores.

This is a separate experiment from the fixed-m correlation study. Features constant during calibration are eligible throughout the search. No 50% feature-retention rule is applied here.

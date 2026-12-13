FINAL RESERVED-DATA EVALUATION — candidate E only

Extract this ZIP into a new folder (e.g. project\8.1.final_evaluation).
Open PowerShell in that folder and run:
    python final_evaluation.py

Dependencies: numpy, pandas, dpkt (already used in development).
The default project root is C:\Users\kwsta\Downloads\project.
For another location use --root "path". The default benign testing folder
is partition_00031_20170703181418; its existing feature CSVs and reordered
PCAP are required. No new KS screening is performed.

The original baseline, reduced detector common module, extractor, and
cumulative results are included byte-for-byte, with the original baseline
results saved as development_baseline_results.csv. Do not edit them.
The script verifies their hashes and the original calibration file hashes.
The full m and reduced m are read from the frozen development references.
Calibration is recomputed from the original calibration data only, not test
traffic. The operation-reduced calibration uses the retained dimensions of
that same calibration, previously validated during development.

The saved full testing features are used for the baseline and feature-reduced
versions. The operation-reduced version replays only the reserved attack
interval and the separate benign test PCAP, at all three epoch sizes and both
modes, with only candidate E measurement structures. Retained feature values
are compared to the full extraction before scoring. The detector flags and
predictions of the two reduced versions must agree. No fragment association
index is constructed for candidate E. This is not a timing benchmark.

All epochs, including indeterminate ones, update temporal detector state
according to the original rules. Indeterminate epochs are excluded from
scores, but their alarm counts are reported. Detector state resets between
unrelated captures. CIC2017 is treated as benign as in development. The
reserved CIC2019 data is from the same capture campaign, and the benign
partition was previously KS-screened. Do not claim independent attack campaign
or unscreened benign evaluation.

Default output: project\8.final_testing. The script refuses to overwrite a
nonempty output folder. For a retry, use --output "new folder" and retain
failed results for diagnosis. A failure is not a reason to retune thresholds.

Outputs: results.csv (54 primary configurations), sensitivity.csv (108),
per_source_results.csv (324, all thresholds), comparison.csv (108 reduced vs
full comparisons), feature_equivalence.csv (144 checks),
prediction_equivalence.csv (36 checks), calibration_stats.csv,
histogram_profile.csv, run_config.json, predictions/ (54 CSVs),
operation_reduced_features/ (6 CSVs).

Submit the complete output folder as a ZIP, or at minimum the CSV summaries,
run_config.json, and prediction files. Keep the existing full_benchmark
folder separate and unchanged. No previous experiments need rerunning.

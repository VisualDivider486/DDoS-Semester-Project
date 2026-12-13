DNS amplification: two reduced detector versions
================================================

Unzip into a NEW folder (for example 7.reduced_detectors/code). Do not
overwrite your original baseline, extractor, or cumulative results.
The archive includes copies of the original modules and the actual
cumulative_results.csv you supplied. The scripts use the saved m for each
candidate/epoch/mode/detector, not another m sweep.

Install dependencies:
    python -m pip install numpy pandas dpkt

Run from the unzipped folder:
    python feature_reduced_detector.py --candidate E
    python operation_reduced_detector.py --candidate E

Repeat with --candidate D or --candidate R4 if desired. All three epoch
sizes and both exact and sketch modes are included in each run.

Feature-reduced:
    Reuses existing full-measurement CSVs. The original full calibration
    is computed and sliced to the retained features, just as in ablation.
    No raw PCAP reads. This is the detector-only reference, not a timed
    measurement benchmark.

Operation-reduced:
    Replays the two reordered benign captures and only the development
    time interval from the original CIC2019 PCAP sequence. It allocates
    and updates only the measurement structures needed for the candidate.
    Calibration is recomputed from the reduced measurements. Both modes
    are extracted together for validation, not for a fair timing benchmark.
    It checks every retained raw feature column and packet count against
    the existing full CSVs, then checks epoch-level predictions and
    aggregate metrics against the feature-reduced reference. Any mismatch
    is an error, not silently accepted.

Default Windows paths:
    C:\Users\kwsta\Downloads\project
    2.benign traffic 10gb\features\partition_00000_20170703135558
    2.benign traffic 10gb\features\partition_00048_20170703203558
    2.benign traffic 10gb\partitions_reordered
    1.5_cic2019_split_sel_dev_test\development
    1.5_cic2019_split_sel_dev_test\split_manifest.json
    pcaps\dns_amplification_pcaps

If the raw PCAP folders have moved, specify the real locations:
    python operation_reduced_detector.py --candidate E --pcaps "PATH_TO_CIC2019_PCAPS" --benign-pcap-dir "PATH_TO_REORDERED_BENIGN_PCAPS"
Or specify individual files with --calibration-pcap and --benign-pcap.
Use --manifest if split_manifest.json has moved. Both scripts accept
--calibration, --development, --benign-eval, --reference and --output.
Run with --help for details. Defaults are based on the paths previously
reported, not on access to your computer.

Outputs:
    project\7.reduced_detectors\<candidate>\feature_reduced\
    project\7.reduced_detectors\<candidate>\operation_reduced\
    results.csv (18 rows), sensitivity.csv (36 rows),
    calibration_stats.csv, predictions_*.csv, run_config.json.
    Operation-reduced additionally writes feature_equivalence.csv and
    features/{calibration,benign,development}/features_*.csv.
    A nonempty output directory is never overwritten. For a retry after
    a failed replay, use --output with a new directory.

Important limitations:
    * Testing is not evaluated or used for calibration. A PCAP can
      straddle the development boundary; reading stops at the first
      packet at or beyond that boundary, without decoding it.
    * R4 requires the original port-53 fragment index. Development
      uses up to 30 seconds of pre-development context but never
      post-development context. The original full extraction could
      have used future test fragments; if R4 differs near the boundary,
      the script reports mismatches and stops. Do not extend into testing
      just to obtain agreement.
    * Original Space-Saving lazy heap is unchanged. Its actual memory
      may grow beyond the configured candidate count. Fixing it and
      measuring overhead consistently across all versions is a separate
      benchmarking task.
    * The current scripts do not claim measured memory or CPU savings.
      Operation-reduced validation reads full reference CSVs and holds
      both modes together, so its process memory/time is not a benchmark.
    * Tested syntax, original/reduced measurement equivalence and all
      18 detector configurations for each candidate with synthetic
      decoded packet objects. dpkt is not installed in the test runtime,
      so actual PCAP parsing and the complete local dataset replay
      have not been tested here.

"""Read-only checks for the SYN Step 5 capture-labelled experiment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = """syn_count syn_ack_ratio distinct_src src_entropy pkt_rate syn_synack_ratio
completed_handshake_rate unanswered_syn_count syn_distinct_src syn_src_entropy
syn_distinct_dport syn_size_median syn_iat_median_ms syn_iat_sd_ms incomplete_handshakes
retransmitted_syn_rate""".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, size, switch=False):
    def read(name):
        return pd.read_csv(folder / f"{name}_{size:g}s.csv")

    cal, val, test = [read(name) for name in ("calibration", "validation", "test")]
    data = pd.concat([cal, val, test], ignore_index=True)
    check(not data.isna().any().any(), "missing data in split files")
    check(np.isfinite(data[FEATURES]).all().all(), "non-finite feature")
    check((data[FEATURES] >= 0).all().all(), "negative measurement")
    check((data[["completed_handshake_rate","retransmitted_syn_rate"]] <= 1).all().all(), "rate above 1")
    check((data.syn_count <= data.pkt_rate * size + 1e-8).all(), "more SYNs than inbound packets")
    check((data.syn_distinct_src <= data.syn_count).all(), "more SYN sources than SYNs")
    check(not data.duplicated(["source","source_start"]).any(), "repeated source window")
    check(np.array_equal(data.epoch_start, np.arange(len(data))*size), "gap or duplicate on combined timeline")
    check(data.label_method.eq("capture").all(), "expected capture labels")
    (val_atk, val_n), (test_atk, test_n) = ((("SYN5mil", 236), ("SYN_chunk_00000", 49)) if switch
                                            else (("SYN_chunk_00000", 49), ("SYN5mil", 236)))
    expected = [
        ("calibration","benign_chunk_00031",0,495,0),
        ("calibration","benign_chunk_00000",0,5,0),
        ("validation","benign_chunk_00000",5,None,0),
        ("validation",val_atk,0,val_n,1),
        ("test","benign_chunk_00041",0,499,0),
        ("test",test_atk,0,test_n,1)]
    for name, frame in zip(("calibration","validation","test"),(cal,val,test)):
        check(frame.split.eq(name).all(), f"incorrect split in {name}")
    seen = 0
    for split, prefix, start, stop, label in expected:
        subset = data[data.split.eq(split) & data.source.str.startswith(prefix)]
        count = int((stop-start)//size) if stop else len(subset)
        check(count > 0 and len(subset)==count and subset.label.eq(label).all(), f"{prefix} count or label")
        check(np.array_equal(subset.source_start,start+np.arange(count)*size), f"{prefix} source times")
        seen += count
    check(seen==len(data), "unrecognised source")
    pd.testing.assert_frame_equal(read("eval"),pd.concat([cal,test],ignore_index=True),check_dtype=False)
    analysis = pd.concat([cal,val],ignore_index=True)
    corr = analysis[FEATURES].corr(method="spearman")
    saved = read("correlation").set_index("feature")
    pd.testing.assert_frame_equal(saved,corr,check_names=False,atol=1e-8)
    pairs = read("strong_pairs")
    expected_pairs = {(a,b) for i,a in enumerate(FEATURES) for b in FEATURES[i+1:] if abs(corr.at[a,b])>=.90}
    check(set(zip(pairs.feature_a,pairs.feature_b))==expected_pairs and len(pairs)==len(expected_pairs),"strong pairs")
    for row in pairs.itertuples():
        check(np.isclose(row.rho,corr.at[row.feature_a,row.feature_b]),"pair coefficient")
    curve = read("elimination")
    check(curve.features_left.tolist()==list(range(16,0,-1)), "elimination path")
    check(curve.selected.dtype==bool and curve.selected.sum()==1, "selection marker")
    chosen = curve[curve.selected].iloc[0]
    eligible = curve[curve.features_left >= 1]
    near = eligible[eligible.F1 >= eligible.F1.max() - 0.01]
    near = near[near.FPR <= near.FPR.min() + 0.005]
    best = near.sort_values(["features_left", "FPR"]).iloc[0]
    check(best.name==chosen.name, "selection tie-break")
    low, high = cal[FEATURES].quantile(.01), cal[FEATURES].quantile(.99)
    flags = (val[FEATURES]<low) | (val[FEATURES]>high)
    attack = val.label.eq(1)
    def validate_vote(names, m, f1, fpr):
        votes = flags[names].sum(axis=1)
        options = []
        for threshold in range(1,len(names)+1):
            alarm = votes>=threshold
            tp,fp = (alarm & attack).sum(), (alarm & ~attack).sum()
            options.append((2*tp/(attack.sum()+tp+fp),-fp/(~attack).sum(),-threshold))
        check(np.allclose(max(options),(f1,-fpr,-m)), f"validation score or m for {names}")
    remaining = FEATURES.copy()
    for i,row in curve.iterrows():
        if i:
            remaining.remove(row.removed_to_get_here)
        check(row.features.split()==remaining, "feature path")
        validate_vote(remaining,row.m,row.F1,row.FPR)
    ablation = read("redundancy").sort_values("removal_order")
    check(ablation.feature.tolist()==curve.removed_to_get_here.tolist()[1:]+remaining,"removal order")
    check(np.isfinite(ablation.MI).all() and (ablation.MI>=0).all(),"invalid MI")
    for row in ablation.itertuples():
        validate_vote([x for x in FEATURES if x!=row.feature],row.m_without,row.F1_without,row.FPR_without)
        check(np.isclose(row.delta_F1,row.F1_without-curve.iloc[0].F1),"ablation difference")
    comparison = read("comparison")
    check(len(comparison)==6,"comparison row count")
    for group, config in [("full",curve.iloc[0]),("selected",chosen)]:
        pred = read("predictions_"+group)
        pd.testing.assert_frame_equal(pred[["epoch_start","label"]], test[["epoch_start","label"]], check_dtype=False, check_exact=True)
        names = config.features.split()
        expected_flags = ((test[names]<low[names]) | (test[names]>high[names])).sum(axis=1)
        check(pred.flags_percentile.eq(expected_flags).all(),"percentile votes")
        rows = comparison[comparison.feature_set==group]
        check(set(rows.detector)=={"percentile","ewma","cusum"},"detector names")
        for r in rows.itertuples():
            check(r.features==config.features and r.m==config.m and r.n_features==len(names),"test configuration")
            check((r.calib_epochs,r.test_epochs,r.test_attack)==(len(cal),len(test),test.label.sum()),"test totals")
            votes = pred["flags_"+r.detector]
            check(votes.between(0,len(names)).all() and votes.mod(1).eq(0).all(),"invalid vote count")
            alarm = votes>=r.m
            check(pred["pred_"+r.detector].eq(alarm.astype(int)).all(),"prediction threshold")
            y = test.label.eq(1)
            tp,fp,tn,fn = (y&alarm).sum(),(~y&alarm).sum(),(~y&~alarm).sum(),(y&~alarm).sum()
            check((tp,fp,tn,fn)==(r.TP,r.FP,r.TN,r.FN),"confusion matrix")
            metrics = [tp/max(1,tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),fp/(fp+tn),fn/(fn+tp)]
            check(np.allclose(metrics,[r.precision,r.recall,r.F1,r.FPR,r.FNR]),"performance metrics")
    print(f"PASS {size:g}s | 11 CSVs | cal {len(cal)}, val {len(val)}, test {len(test)} | {chosen.features}, m={chosen.m}")
    print(test.groupby("label").syn_count.agg(["min","mean","max"]).round(2).to_string())
    return len(val)-int(val.label.sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path("Results/syn_validation_all"))
    parser.add_argument("--switch-atk", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    failed=False
    counts=[]
    for size in (0.5,1,5):
        try:
            counts.append(verify(folder, size, args.switch_atk))
        except (OSError,ValueError,KeyError,AssertionError,TypeError,IndexError) as error:
            print(f"FAIL {size:g}s | {error}")
            failed=True
    if not failed and counts != [989,494,98]:
        print("CHECK benign validation counts differ from the recorded run:", counts)
    raise SystemExit(int(failed))

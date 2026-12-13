#!/usr/bin/env python3
"""Development-only overhead benchmark for the validated candidate E.
Place beside reduced_detector_common.py, baseline_full_v2.py,
extract_features_dns_sketches.py and cumulative_results.csv.

Measurement timing: raw replay, including full extractor fragment-index pass,
epoch allocation, packet updates and feature finalization; no CSV writes.
Full and feature-reduced use the identical full measurement implementation,
so their measurement results are shared, not independent observations.
Detector timing: existing validated feature matrices, frozen thresholds,
one detector at a time; excludes calibration and feature-matrix preparation.
"""
import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import reduced_detector_common as c
import baseline_full_v2 as base

VERSIONS = ("full", "feature_reduced", "operation_reduced")
SOURCES = ("development", "benign")

def parse():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--calibration", type=Path, default=c.CAL)
    a.add_argument("--development", type=Path, default=c.DEV)
    a.add_argument("--benign-eval", type=Path, default=c.BEN)
    a.add_argument("--pcaps", type=Path, default=c.ROOT/"pcaps"/"dns_amplification_pcaps")
    a.add_argument("--benign-pcap-dir", type=Path, default=c.BENIGN_ROOT/"partitions_reordered")
    a.add_argument("--benign-pcap", type=Path)
    a.add_argument("--manifest", type=Path)
    a.add_argument("--reference", type=Path, default=Path(__file__).with_name("cumulative_results.csv"))
    a.add_argument("--output", type=Path, default=c.ROOT/"8.overhead_benchmark"/"pilot")
    a.add_argument("--seconds", type=int, default=10,
                   help="Centered common complete-epoch interval; 0 = full common interval.")
    a.add_argument("--repeats", type=int, default=1)
    a.add_argument("--detector-repeats", type=int, default=30)
    a.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    x = a.parse_args()
    x.candidate = "E"
    x.manifest = x.manifest or x.development.parent/"split_manifest.json"
    return x

def window(frames, seconds):
    lo = max(float(frames[s].epoch_start.iloc[0]) for s in c.SIZES)
    hi = min(float(frames[s].epoch_start.iloc[-1])+s for s in c.SIZES)
    lo, hi = math.ceil(lo/5)*5, math.floor(hi/5)*5
    if hi <= lo:
        raise ValueError("No common complete 5-second grid")
    if seconds and hi-lo > seconds:
        lo += math.floor((hi-lo-seconds)/10)*5
        hi = lo+seconds
    return lo, hi

def measurement_job(job, ext):
    """Same original update/finalize functions, or validated ReducedEpoch E.
    A single mode and epoch length are active per process.
    """
    mode, size = job["mode"], job["epoch"]
    reduced = job["measurement"] == "reduced"
    lo, hi = job["start"], job["end"]
    paths = [Path(p) for p in job["paths"]]
    first = None
    wall = time.perf_counter()
    cpu = time.process_time()
    if not reduced:
        first = c.fragment_index(paths, ext, lo, hi)
    index_wall = time.perf_counter()-wall
    index_cpu = time.process_time()-cpu
    index_keys = len(first) if first is not None else 0
    index_events = sum(map(len, first.values())) if first is not None else 0
    def new():
        return c.ReducedEpoch("E", mode, ext) if reduced else ext.Epoch(mode, c.CFG)
    ep = new()
    start = lo
    counts = dict(pkts=0, large=0, frag=0, udp=0, readable_ports=0, port53=0, epochs=0)
    checksum = 0.
    def finish(ep, start):
        nonlocal checksum
        if reduced:
            row = ep.row(start, size)
            large = row["large_pkts"]
            ports = sum(ep.counts["sport"].values()) if mode=="exact" else ep.freq["sport"].cms.total
            port53 = 0
            checksum += float(row["pkt_rate"])+float(row["large_pkts"])
        else:
            row = ext.make_row(start, ep, size, mode, c.LARGE)
            large = ep.large_pkts_direct
            ports = sum(ep.sport.values()) if mode=="exact" else ep.freq["sport"].cms.total
            port53 = ep.sport53_pkts
            checksum += float(row[2])+float(row[7])
        for k,v in dict(pkts=ep.pkts,large=large,frag=ep.frag_pkts,udp=ep.udp_pkts,
                        readable_ports=ports,port53=port53,epochs=1).items():
            counts[k] += v
    for ts, frame in c.packet_stream(paths, ext, lo, hi):
        while ts >= start+size:
            finish(ep,start)
            start += size
            ep = new()
        ip = ext.decode_ipv4_ethernet(frame)
        if ip is None:
            continue
        if reduced:
            ep.update(ip,ts,None)
        else:
            ext.update_epoch(ep,ip,ts,c.LARGE,first,c.TIMEOUT)
    while start < hi:
        finish(ep,start)
        start += size
        if start < hi:
            ep = new()
    elapsed = time.perf_counter()-wall
    cpu_elapsed = time.process_time()-cpu
    n = counts["pkts"]
    if n != job["expected_packets"] or counts["epochs"] != round((hi-lo)/size):
        raise ValueError(f"Packet/epoch count mismatch: {counts}, expected {job['expected_packets']}")
    if n <= 0:
        raise ValueError("Empty benchmark interval")
    # Logical updates: each scalar/histogram increment, map/set update,
    # CMS update, Space-Saving update, HLL update counts as one.
    # Excludes hash internals, lookups, prepass and epoch-end calculations.
    # Counts are derived after each epoch, not instrumented per packet.
    base_updates = 3 if reduced else (5 if mode=="exact" else 9)
    port_updates = 2 if mode=="exact" else 6
    updates = (base_updates*n + counts["frag"] + 2*counts["udp"]
               + port_updates*counts["readable_ports"])
    if not reduced:
        updates += counts["large"] + 3*counts["port53"]
    fixed = 0 if mode=="exact" else (136 if reduced else 276)*1024
    return dict(**{k:v for k,v in job.items() if k not in ("paths","ready","result")},
                **counts, wall_seconds=elapsed, cpu_seconds=cpu_elapsed,
                index_wall_seconds=index_wall,index_cpu_seconds=index_cpu,
                index_keys=index_keys,index_events=index_events,
                packets_per_second=n/elapsed,logical_updates=updates,
                logical_updates_per_packet=updates/n,fixed_sketch_array_bytes=fixed,
                checksum=checksum)

def worker(path):
    import extract_features_dns_sketches as ext
    job=json.loads(path.read_text())
    gc.collect()
    baseline=psutil.Process().memory_info().rss
    Path(job["ready"]).write_text(str(baseline))
    row=measurement_job(job,ext)
    row["rss_before_bytes"]=baseline
    row["rss_end_bytes"]=psutil.Process().memory_info().rss
    Path(job["result"]).write_text(json.dumps(row))

def run_worker(job, folder):
    folder.mkdir()
    job = dict(job,ready=str(folder/"ready.txt"),result=str(folder/"result.json"))
    path=folder/"job.json"
    path.write_text(json.dumps(job,indent=2))
    peak=0
    with (folder/"worker.log").open("w") as log:
        proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--worker",str(path)],
                              stdout=log,stderr=subprocess.STDOUT)
        child=psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                if Path(job["ready"]).exists():
                    try:
                        peak=max(peak,child.memory_info().rss)
                    except (psutil.NoSuchProcess,psutil.AccessDenied):
                        pass
                time.sleep(.02)
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f"Worker failed; see {folder/'worker.log'}")
    row=json.loads(Path(job["result"]).read_text())
    peak=max(peak,row["rss_before_bytes"],row["rss_end_bytes"])
    row["sampled_peak_rss_bytes"]=peak
    row["sampled_peak_rss_above_start_bytes"]=peak-row["rss_before_bytes"]
    return row

def detector_bench(data, ref, repeats):
    rows=[]
    keep=c.retained("E")
    ix=[base.FEATURES.index(f) for f in keep]
    for size in c.SIZES:
        frames=data[size]
        profile=base.hist_profile(frames["calibration"]).mean(axis=0)
        for mode in c.MODES:
            st=base.calibrate(base.matrix(frames["calibration"],mode,profile))
            full=[base.matrix(frames[n],mode,profile) for n in SOURCES]
            small=[np.ascontiguousarray(x[:,ix]) for x in full]
            small_st={k:v[ix] for k,v in st.items()}
            for detector in base.DETECTORS:
                r=ref.loc[(size,mode,detector)]
                for source,x,y in zip(SOURCES,full,small):
                    for rep in range(repeats):
                        order=VERSIONS if rep%2==0 else VERSIONS[::-1]
                        for version in order:
                            mat,stats,m=(x,st,int(r.baseline_m)) if version=="full" else (y,small_st,int(r.m))
                            # Warm-up once per call shape, outside recorded time.
                            if rep==0:
                                c.flags(mat,stats,detector,m).sum(axis=1)>=m
                            start=time.perf_counter_ns()
                            cpu=time.process_time_ns()
                            pred=c.flags(mat,stats,detector,m).sum(axis=1)>=m
                            cpu_ns=time.process_time_ns()-cpu
                            elapsed=time.perf_counter_ns()-start
                            rows.append(dict(version=version,source=source,epoch=size,mode=mode,
                                             detector=detector,repeat=rep+1,m=m,features=mat.shape[1],
                                             epochs=len(mat),wall_ns=elapsed,cpu_ns=cpu_ns,
                                             wall_ns_per_epoch=elapsed/len(mat),
                                             cpu_ns_per_epoch=cpu_ns/len(mat),alarms=int(pred.sum())))
    return pd.DataFrame(rows)

def main():
    a=parse()
    if a.worker:
        worker(a.worker)
        return
    if a.seconds<0 or a.seconds%5 or a.repeats<1 or a.detector_repeats<1:
        raise ValueError("--seconds must be 0 or a positive multiple of 5; repeats must be positive")
    for p in (a.calibration,a.development,a.benign_eval,a.pcaps,a.manifest,a.reference,a.output):
        c.no_testing(p)
    for p in (a.calibration,a.development,a.benign_eval,a.pcaps,a.benign_pcap_dir):
        if p.resolve()==a.output.resolve() or p.resolve() in a.output.resolve().parents:
            raise ValueError("Output must be outside input folders")
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f"Output not empty: {a.output}; choose another --output")
    import extract_features_dns_sketches as ext
    ref=c.read_reference(a,c.retained("E"))
    data=c.read_original(a)
    paths,dev_lo,dev_hi=c.manifest_files(a,data)
    benign=c.raw_file(a.benign_pcap_dir,a.benign_eval.name,a.benign_pcap)
    # Select only files overlapping the actual benchmark interval.
    manifest=json.loads(a.manifest.read_text(encoding="utf-8-sig"))
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    windows={}
    jobs=[]
    for source in SOURCES:
        lo,hi=window({s:data[s][source] for s in c.SIZES},a.seconds)
        if source=="development":
            if lo<dev_lo or hi>dev_hi:
                raise ValueError("Benchmark exceeds development bounds")
            selected=[str(a.pcaps/f["file"]) for f in manifest["files"]
                      if float(f["last"])>=lo and float(f["first"])<hi]
            if not selected or not set(Path(p).resolve() for p in selected)<=set(p.resolve() for p in paths):
                raise ValueError("Benchmark file selection is outside development")
        else:
            selected=[str(benign)]
        windows[source]=dict(start=lo,end=hi,seconds=hi-lo,files=selected)
        for size in c.SIZES:
            frame=data[size][source]
            expected=int(frame.loc[(frame.epoch_start>=lo)&(frame.epoch_start<hi),"pkts"].sum())
            for mode in c.MODES:
                for rep in range(a.repeats):
                    order=("full","reduced") if rep%2==0 else ("reduced","full")
                    for measurement in order:
                        jobs.append(dict(source=source,epoch=size,mode=mode,repeat=rep+1,
                                         measurement=measurement,start=lo,end=hi,
                                         paths=selected,expected_packets=expected))
    config=dict(status="running",candidate="E",windows=windows,repeats=a.repeats,
                detector_repeats=a.detector_repeats,sketch_config=c.CFG,
                python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),
                physical_ram_bytes=psutil.virtual_memory().total,
                reference_sha256=c.sha(a.reference),
                code_sha256={n:c.sha(Path(__file__).with_name(n)) for n in
                             ("overhead_benchmark.py","reduced_detector_common.py",
                              "baseline_full_v2.py","extract_features_dns_sketches.py")},
                testing="not used",measurement_scope="full fragment index restricted to benchmark interval; no outside context; no CSV output",
                detector_scope="full development and benign feature matrices; frozen m; no calibration or matrix preparation",
                memory_scope="sampled process RSS every 20 ms, includes interpreter and libraries; not exact peak",
                logical_updates_scope="one per counter/hist/map/set/CMS/SpaceSaving/HLL update; excludes lookup, hashing internals, prepass and finalization",
                full_feature_measurement="shared identical full extractor; not independent trials",
                heap_policy="original lazy heap unchanged; may grow with packet count")
    cfg=a.output/"run_config.json"
    cfg.write_text(json.dumps(config,indent=2))
    rows=[]
    try:
        for i,job in enumerate(jobs,1):
            print(f"[{i}/{len(jobs)}] {job['source']} {job['epoch']:g}s {job['mode']} {job['measurement']} repeat {job['repeat']}",flush=True)
            row=run_worker(job,a.output/f"trial_{i:03d}")
            rows.append(row)
            pd.DataFrame(rows).to_csv(a.output/"measurement_trials.csv",index=False)
            print(f"  {row['wall_seconds']:.3f}s, {row['packets_per_second']:,.0f} pkt/s, "
                  f"sampled peak {row['sampled_peak_rss_bytes']/2**20:.1f} MiB",flush=True)
        trials=pd.DataFrame(rows)
        metrics=["wall_seconds","cpu_seconds","index_wall_seconds","index_cpu_seconds",
                 "packets_per_second","logical_updates_per_packet","fixed_sketch_array_bytes",
                 "sampled_peak_rss_bytes","sampled_peak_rss_above_start_bytes","pkts"]
        summary=trials.groupby(["source","epoch","mode","measurement"])[metrics].median().reset_index()
        full=summary[summary.measurement=="full"].copy()
        reduced=summary[summary.measurement=="reduced"].copy()
        summary=pd.concat([full.assign(version="full"),full.assign(version="feature_reduced"),
                           reduced.assign(version="operation_reduced")],ignore_index=True)
        summary["measurement_shared_with_full"]=summary.version=="feature_reduced"
        summary.to_csv(a.output/"measurement_summary.csv",index=False)
        print("Timing detector stage on existing validated feature matrices",flush=True)
        dt=detector_bench(data,ref,a.detector_repeats)
        dt.to_csv(a.output/"detector_trials.csv",index=False)
        ds=dt.groupby(["source","epoch","mode","detector","version"])[
            ["wall_ns_per_epoch","cpu_ns_per_epoch","features","m","epochs","alarms"]].median().reset_index()
        ds.to_csv(a.output/"detector_summary.csv",index=False)
        config["status"]="complete"
    except BaseException as exc:
        config.update(status="failed",error=str(exc))
        raise
    finally:
        cfg.write_text(json.dumps(config,indent=2))
    print("Completed:",a.output)

if __name__=="__main__":
    main()

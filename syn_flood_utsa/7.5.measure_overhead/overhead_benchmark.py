"""Measurement-only CPU and memory tests for matched packet samples."""
import time, tracemalloc
from statistics import median
import numpy as np
from extract_features_syn_sketches import measure

def benchmark(sample,duration,size,mode,repeats):
    # Same input, excluding disk reads and packet decoding. Consume rows without retaining them.
    def run():
        for _ in measure(sample,size,duration,mode):pass
    run()
    times=[]
    for _ in range(repeats):
        start=time.process_time()
        run()
        times.append(time.process_time()-start)
    tracemalloc.start()
    try:
        run()
        peak=tracemalloc.get_traced_memory()[1]
    finally:tracemalloc.stop()
    incoming=sum(int(e[3]) for e in sample)
    syn=sum(1 for _,_,tcp,inc in sample if inc and tcp and tcp.flags.S and not tcp.flags.A)
    tcp_n=sum(1 for e in sample if e[2])
    return dict(measurement=mode,seconds=duration,packets=len(sample),tcp_tracker_calls=tcp_n,
        inbound_count_updates=incoming,syn_count_updates=syn,source_map_updates=incoming+syn if mode=='exact' else 0,
        port_set_updates=syn if mode=='exact' else 0,list_appends=2*syn if mode!='operation' else 0,
        hll_updates=incoming+2*syn if mode=='sketch' else 0,cms_cell_updates=4*(incoming+syn) if mode=='sketch' else 0,
        space_saving_updates=incoming+syn if mode=='sketch' else 0,
        hll_structures=3 if mode=='sketch' else 0,cms_structures=2 if mode=='sketch' else 0,
        scalar_counters=6 if mode=='operation' else 8,
        exact_maps=2 if mode=='exact' else 0,port_sets=int(mode=='exact'),
        lists=0 if mode=='operation' else 2,handshake_maps=1,deadline_queues=1,
        repeats=repeats,median_cpu_s=median(times),cpu_us_per_packet=median(times)*1e6/len(sample) if sample else np.nan,
        peak_traced_bytes=peak)

"""Measure complete development captures. No training or testing input here."""
from time import perf_counter_ns, process_time_ns
import gc, tracemalloc
import numpy as np
import pandas as pd
from split_tables import sections
from split_pcap import segment
from extract_features_syn_sketches import measure, E, MODES
from feature_ablation import FEATURES

def inventory(mode):
    op, exact, sketch = mode=='operation', mode=='exact', mode=='sketch'
    return dict(scalars=6 if op else 8, frequency_maps=2*exact, port_sets=int(exact),
                sample_lists=0 if op else 2, pending_maps=1, deadline_queues=1,
                hll=3*sketch, cms=2*sketch, space_saving=2*sketch,
                fixed_sketch_bytes=(3*4096 + 2*4*2048*8)*sketch)

def logical(mode, incoming, syn, ack, replies, tcp):
    # Count one logical update per public sketch call, irrespective of hash depth.
    # The common state machine is one call per TCP packet, reported separately.
    counts=dict(volume_updates=incoming+syn, tracker_calls=tcp,
                ratio_updates=0 if mode=='operation' else ack+replies,
                map_or_set_updates=(incoming+2*syn) if mode=='exact' else 0,
                appends=0 if mode=='operation' else 2*syn,
                hll_calls=incoming+2*syn if mode=='sketch' else 0,
                cms_calls=incoming+syn if mode=='sketch' else 0,
                heavy_hitter_calls=incoming+syn if mode=='sketch' else 0)
    return dict(**counts,logical_updates=sum(counts.values()))

def count_events(events):
    n=incoming=syn=ack=replies=tcp=0
    for _,_,t,inc in events:
        n+=1
        incoming+=int(inc)
        if t is None: continue
        tcp+=1
        f=t.flags
        if inc and f.S and not f.A: syn+=1
        elif inc and f.A and not f.S: ack+=1
        elif not inc and f.S and f.A: replies+=1
    return n,(incoming,syn,ack,replies,tcp)

def replay_cost(stream,warm,duration,g,size,repeats):
    # Include frame reads, decoding and epoch finalisation, as in the DNS replay.
    # Start timed runs from a cold tracker at the beginning of the labelled span.
    def events():
        for t,ip,tcp,inc in stream():
            if t>=warm: yield t-warm,ip,tcp,inc
    packets,counts=count_events(events())
    expected=round(float(g.pkt_rate.sum())*size)
    if counts[:2]!=(expected,int(g.syn_count.sum())):
        raise ValueError(f'Raw development packet mismatch {counts[:2]} vs {expected}, {g.syn_count.sum()}')
    def run(mode):
        n=incoming=syn=0
        for row in measure(events(),size,len(g)*size,mode):
            n+=1
            incoming+=round(row[1 if mode=='operation' else 4]*size)
            syn+=row[0]
        if (n,incoming,syn)!=(len(g),*counts[:2]):
            raise ValueError('Measurement count mismatch')
    peaks={}
    for mode in MODES:
        gc.collect()
        tracemalloc.start()
        try:
            run(mode)
            peaks[mode]=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    for rep in range(repeats):
        for mode in (MODES if rep%2==0 else MODES[::-1]):
            gc.collect()
            wall=perf_counter_ns()
            cpu=process_time_ns()
            run(mode)
            cpu=process_time_ns()-cpu
            wall=perf_counter_ns()-wall
            yield dict(source=g.source.iloc[0],epoch=size,measurement=mode,repeat=rep+1,
                       windows=len(g),seconds=len(g)*size,packets=packets,
                       inbound=counts[0],syn=counts[1],cpu_ns=cpu,wall_ns=wall,
                       peak_traced_bytes=peaks[mode],**inventory(mode),**logical(mode,*counts))

def benchmark_packets(args,root,dev,size):
    for sl in sections(dev):
        g=dev.iloc[sl]
        print('Development benchmark',root.name,size,g.source.iloc[0],flush=True)
        with segment(args,root,g,size) as (stream,warm,duration):
            yield from replay_cost(stream,warm,duration,g,size,args.repeats)

def summaries(rows):
    df=pd.DataFrame(rows)
    results=[]
    for (dataset,size,mode),g in df.groupby(['dataset','epoch','measurement']):
        med=g.groupby('source').median(numeric_only=True)
        n=int(med.packets.sum())
        if not n: raise ValueError('No development packets')
        variants=[(mode,'full'),(mode,'feature_reduced')] if mode!='operation' else [
            ('exact','operation_reduced'),('sketch','operation_reduced')]
        for family,version in variants:
            results.append(dict(dataset=dataset,epoch=size,mode=family,version=version,
                extraction=mode,packets=n,windows=int(med.windows.sum()),
                logical_updates_per_packet=med.logical_updates.sum()/n,
                peak_traced_KiB=med.peak_traced_bytes.max()/1024,
                cpu_us_per_packet=med.cpu_ns.sum()/1000/n,wall_us_per_packet=med.wall_ns.sum()/1000/n,
                **inventory(mode)))
    out=pd.DataFrame(results)
    for k in ['logical_updates_per_packet','peak_traced_KiB','cpu_us_per_packet','wall_us_per_packet']:
        keys=['dataset','epoch','mode']
        ref=out[k].where(out.version.eq('full')).groupby([out[x] for x in keys]).transform('max')
        out[k+'_saving_pct']=100*(1-out[k]/ref.replace(0,np.nan))
        if not out.loc[out.version!='operation_reduced',k+'_saving_pct'].dropna().eq(0).all():
            raise ValueError('Full and feature-reduced measurements must agree')
    return out.sort_values(['dataset','epoch','mode','scalars','version'],ascending=[True,True,True,False,False])

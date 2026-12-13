"""Rank benign partitions by distribution similarity to one attack partition."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPOCHS = ('0.5', '1', '5')
BASE = ['pkt_rate','udp_byte_rate','avg_bytes_per_pkt','frag_share','large_pkts','udp_share','sport53_pkts','sport53_bytes','port53_share_udp']
EXACT = ['distinct_src','src_entropy','dst_entropy','sport_entropy','dport_entropy','top_src_share','distinct_src_port53']
SKETCH = ['distinct_src_hll','src_entropy_sketch','dst_entropy_sketch','sport_entropy_sketch','dport_entropy_sketch','top_src_share_sketch','distinct_src_port53_hll']
HIST = [f'hist{i}' for i in range(12)]

def locate(folder, epoch, recursive=False):
    paths = sorted((folder.rglob if recursive else folder.glob)(f'*_{epoch}s.csv'))
    if len(paths) != 1:
        raise ValueError(f'{folder}: expected one {epoch}s CSV, found {len(paths)}')
    return paths[0]

def load(path):
    df = pd.read_csv(path)
    cols = list(dict.fromkeys(BASE + EXACT + SKETCH + HIST + ['pkts']))
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df = df[cols].apply(pd.to_numeric, errors='raise')
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'{path}: empty or non-finite data')
    if (df['pkts'] < 0).any() or not np.allclose(df[HIST].sum(axis=1), df['pkts']):
        raise ValueError(f'{path}: invalid histogram totals')
    df[HIST] = df[HIST].div(df['pkts'].replace(0, 1), axis=0)
    return df

def score(a,b,mode):
    cols = BASE + (EXACT if mode == 'exact' else SKETCH)
    distances = [ks_2samp(a[c], b[c]).statistic for c in cols]
    # Treat the histogram as one feature, rather than giving it 12 votes.
    distances.append(np.mean([ks_2samp(a[c],b[c]).statistic for c in HIST]))
    return float(np.mean(distances))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benign', type=Path, default=Path(r'C:\Users\kwsta\Downloads\project\benign traffic 10gb\features'))
    p.add_argument('--attack', type=Path, default=Path(r'C:\Users\kwsta\Downloads\project\cic2019_split\testing'))
    args = p.parse_args()
    if not args.benign.is_dir() or not args.attack.is_dir():
        p.error('Both input folders must exist.')
    print(f'Benign folder: {args.benign}\nAttack folder: {args.attack}', flush=True)
    attack = {}
    for e in EPOCHS:
        path = locate(args.attack,e,True)
        attack[e] = load(path)
        print(f'Attack reference {e}s: {path.name} | {len(attack[e])} epochs', flush=True)
    folders = sorted(x for x in args.benign.iterdir() if x.is_dir())
    results = []
    failed = []
    print(f"\nComparing {len(folders)} partitions at 3 epoch sizes (exact and sketch).", flush=True)
    for i, folder in enumerate(folders, 1):
        print(f"[{i}/{len(folders)}] {folder.name}", flush=True)
        try:
            data = {e: load(locate(folder,e)) for e in EPOCHS}
            print('  Epoch counts: ' + ', '.join(f'{e}s={len(data[e])}' for e in EPOCHS), flush=True)
            row = {'partition':folder.name}
            for mode in ('exact','sketch'):
                for e in EPOCHS:
                    row[mode,e] = score(data[e],attack[e],mode)
                    print(f'  {mode:6s} {e:>3s}s | mean KS = {row[mode,e]:.6f}', flush=True)
                row[mode,'overall'] = float(np.mean([row[mode,e] for e in EPOCHS]))
            print(f"  Overall: exact={row['exact','overall']:.6f}, sketch={row['sketch','overall']:.6f}", flush=True)
            results.append(row)
        except (ValueError, OSError, TypeError) as exc:
            failed.append((folder.name,str(exc)))
            print(f"  FAILED: {exc}", flush=True)
    if failed:
        for name,error in failed:
            print(f'SKIPPED {name}: {error}')
    if not results:
        raise SystemExit('No complete valid benign partitions found.')
    print(f'Compared {len(results)} of {len(folders)} benign partitions.')
    if len(results) != 59:
        print('WARNING: expected 59 valid partitions; winners cover only the available valid inputs.')
    print('\nFINAL WINNERS')
    for mode in ('exact','sketch'):
        print(f'\n{mode.upper()} MEASUREMENTS')
        for e in (*EPOCHS,'overall'):
            best = min(r[mode,e] for r in results)
            winners = [r['partition'] for r in results if np.isclose(r[mode,e],best,rtol=0,atol=1e-12)]
            label = 'Overall' if e == 'overall' else f'{e}s'
            print(f'{label:>8}: {", ".join(winners)} | mean KS = {best:.6f}')
    print('\nLower KS = greater similarity to the attack reference, not better benign calibration.')

if __name__ == '__main__':
    main()

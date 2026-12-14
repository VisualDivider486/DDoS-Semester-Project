"""Continuous extraction and chronological 30/30/40 split; requires original extractor beside this file."""
import argparse
import csv
import json
import math
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import extract_features_dns_sketches as ext

EPOCHS = [0.5, 1, 5]
NAMES = ['selection', 'development', 'testing']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='Folder containing PCAPs 0196 through 0378')
    p.add_argument('output', type=Path, help='New output directory')
    args = p.parse_args()
    files = {}
    for path in args.input.iterdir():
        m = re.fullmatch(r'SAT-01-12-2018_(\d{4})(?:\.(?:pcap|pcapng|cap))?', path.name, re.I)
        if path.is_file() and m and 196 <= int(m[1]) <= 378:
            i = int(m[1])
            if i in files:
                p.error(f'Duplicate capture number {i}')
            files[i] = path
    missing = sorted(set(range(196,379)) - files.keys())
    if missing:
        p.error(f'Missing capture numbers: {missing}')
    args.output.mkdir(parents=True, exist_ok=False)
    original_iter = ext.iter_packets
    bounds = []
    passes = 0
    def continuous(_):
        nonlocal passes
        passes += 1
        prev = None
        for i in sorted(files):
            print(f'Pass {passes}/2 | [{i-195}/183] {files[i].name}', flush=True)
            first = last = None
            count = 0
            for ts, frame in original_iter(str(files[i])):
                if prev is not None and ts < prev:
                    raise RuntimeError(f'Out-of-order timestamp in {files[i].name}; reorder before retrying.')
                if first is None:
                    first = ts
                    if prev is not None and ts-prev > 5:
                        print(f'WARNING: capture gap {ts-prev:.3f}s; verify continuity.', flush=True)
                prev = last = ts
                count += 1
                yield ts, frame
            if not count:
                raise RuntimeError(f'Empty capture: {files[i]}')
            if passes == 1:
                bounds.append(dict(file=files[i].name, first=first, last=last, packets=count))
    ext.iter_packets = continuous
    config = SimpleNamespace(epochs=EPOCHS, mode='both', cms_width=2048, cms_depth=4, topk=128, hll_precision=12, seed=42, large_threshold=512, fragment_timeout=30)
    prefix = args.output / 'continuous' / 'features'
    try:
        ext.run_extraction('continuous', str(prefix), config)
    finally:
        ext.iter_packets = original_iter
    start, end = bounds[0]['first'], bounds[-1]['last']
    # Align to common 5-second grid so no epoch straddles a split.
    b1 = 5 * round((start + .30*(end-start))/5)
    b2 = 5 * round((start + .60*(end-start))/5)
    if not start < b1 < b2 < end:
        raise RuntimeError('Capture too short for aligned splits')
    counts = {}
    for name in NAMES:
        folder = args.output / name
        folder.mkdir()
        shutil.copyfile(str(prefix)+'_sketch_config.json', folder/'features_sketch_config.json')
    from contextlib import ExitStack
    for e in EPOCHS:
        filename = f'features_{e:g}s.csv'
        counts[str(e)] = dict.fromkeys(NAMES, 0)
        with ExitStack() as stack:
            src = stack.enter_context(open(prefix.parent/filename, newline='', encoding='utf-8'))
            reader = csv.DictReader(src)
            writers = {}
            for name in NAMES:
                f = stack.enter_context(open(args.output/name/filename,'w',newline='',encoding='utf-8'))
                writers[name] = csv.DictWriter(f, fieldnames=reader.fieldnames)
                writers[name].writeheader()
            for row in reader:
                t = float(row['epoch_start'])
                name = NAMES[0 if t < b1 else 1 if t < b2 else 2]
                if (t < b1 < t+e) or (t < b2 < t+e):
                    raise RuntimeError('Epoch crosses split boundary')
                writers[name].writerow(row)
                counts[str(e)][name] += 1
        if not all(counts[str(e)].values()):
            raise RuntimeError(f'Empty subset for {e}s')
    manifest = dict(start=start,end=end,split_boundaries=[b1,b2],duration_fractions=[(b1-start)/(end-start),(b2-b1)/(end-start),(end-b2)/(end-start)],epoch_counts=counts,files=bounds,labels='Not assigned; verify DNS attack and benign labels separately. Capture gaps are represented as empty epochs by the original extractor.')
    (args.output/'split_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nSPLIT COMPLETE')
    for t in (start,b1,b2,end):
        print(datetime.fromtimestamp(t,timezone.utc).isoformat())
    for e,c in counts.items():
        print(f'{e}s: {c}')
    print('Use ONLY the selection folder for KS comparison.')

if __name__ == '__main__':
    main()

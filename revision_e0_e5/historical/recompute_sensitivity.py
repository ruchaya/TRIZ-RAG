#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / 'data/retrieval/confirmatory_4833_top10.csv'
B = ROOT / 'data/retrieval/sensitivity_5531_top10.csv'

def load(path):
    by_tc = defaultdict(list)
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            by_tc[row['problem_id']].append(row)
    for tc in by_tc:
        by_tc[tc].sort(key=lambda r: int(r['rank']))
    return by_tc

a, b = load(A), load(B)
rows = []
for tc in sorted(a, key=lambda x: int(x.split('-')[1])):
    aa, bb = a[tc], b[tc]
    sa = {r['identifier'] for r in aa}
    sb = {r['identifier'] for r in bb}
    overlap = len(sa & sb)
    union = len(sa | sb)
    ja = overlap / union if union else 1.0
    ra = {r['identifier']: int(r['rank']) for r in aa}
    rb = {r['identifier']: int(r['rank']) for r in bb}
    rank_changed = sum(ra[x] != rb[x] for x in sa & sb)
    rows.append((tc, overlap, ja, 10-overlap, rank_changed))

ov = [r[1] for r in rows]
ja = [r[2] for r in rows]
print(f'TCs: {len(rows)}')
print(f'Mean overlap@10: {mean(ov):.4f}')
print(f'SD overlap@10: {stdev(ov):.4f}')
print(f'Mean Jaccard: {mean(ja):.4f}')
print(f'TCs with changed membership: {sum(r[3] > 0 for r in rows)}/{len(rows)}')
print(f'Total replaced membership slots: {sum(r[3] for r in rows)}')

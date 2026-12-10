#!/usr/bin/env python3
"""
calibrate_en.py - turn llamAmpere MoE-cache traces into per-layer expert statistics and keep-lists.

    python calibrate_en.py [--traces trace_corpus.bin trace_gen.bin] [--k 128 96 64] [--out expert_stats.json]

Trace format (llamAmpere v0.8.1.2, src/llama-moe-cache.cpp, little endian):
    "MCT1", u32 n_layer, u32 n_expert_used, u32 n_group
    per group: u32 device, u32 n_expert, u32 n_layers, u32 layers[n_layers], f64 split, f64 split_sum,
               u64 group host bytes, u64 device host bytes, u64 alignment, u32 n_tensors, u64 expert bytes[n_tensors]
    then one record per MoE-cache lookup: i32 layer, i32 experts per token, i32 n_ids, i32 ids[n_ids]
A hard-stopped server can leave a truncated last record; it is ignored.

Each trace is one "phase" (corpus prefill, generation). Per layer, each phase is normalised to the same
total so that a long phase cannot drown a short one, then the phases are added (weights: --weights).
Keep-lists are the top-K experts per layer by that score (ties -> lower id), stored sorted by id.

Only expert ids are traced, not router probabilities, so "routing mass" here means the share of
expert selections (each selected expert of each token counts once). --rank-weighted additionally
weights selections by their position in the id list, which is a probability proxy only if the
fork's top-k returns ids sorted by score.
"""
import argparse, json, os, struct, sys
from collections import defaultdict


def read_trace(path):
    data = open(path, 'rb').read()
    if data[:4] != b'MCT1':
        raise SystemExit(f'{path}: not an MCT1 trace')
    pos = 4
    def u32():
        nonlocal pos; v = struct.unpack_from('<I', data, pos)[0]; pos += 4; return v
    def u64():
        nonlocal pos; v = struct.unpack_from('<Q', data, pos)[0]; pos += 8; return v
    def f64():
        nonlocal pos; v = struct.unpack_from('<d', data, pos)[0]; pos += 8; return v
    n_layer, n_used, n_group = u32(), u32(), u32()
    groups = []
    for _ in range(n_group):
        dev, n_expert, nl = u32(), u32(), u32()
        layers = [u32() for _ in range(nl)]
        f64(); f64(); u64(); u64(); u64()
        nt = u32(); expert_bytes = [u64() for _ in range(nt)]
        groups.append({'device': dev, 'n_expert': n_expert, 'layers': layers, 'expert_bytes': expert_bytes})
    n_expert = max(g['n_expert'] for g in groups)

    counts = defaultdict(lambda: [0] * n_expert)        # layer -> selections per expert
    ranked = defaultdict(lambda: [0.0] * n_expert)      # layer -> rank-weighted selections
    tokens = defaultdict(int)                           # layer -> traced tokens
    lookups = 0; truncated = False; bad = 0
    end = len(data)
    while pos + 12 <= end:
        il, used, n_ids = struct.unpack_from('<iii', data, pos)
        if n_ids < 0 or used <= 0 or pos + 12 + 4 * n_ids > end:
            truncated = True; break
        ids = struct.unpack_from(f'<{n_ids}i', data, pos + 12)
        pos += 12 + 4 * n_ids
        lookups += 1
        c = counts[il]; rw = ranked[il]
        for j, e in enumerate(ids):
            if 0 <= e < n_expert:
                c[e] += 1
                rw[e] += 1.0 / (1 + j % used)
            else:
                bad += 1
        tokens[il] += n_ids // used
    return {'path': path, 'n_layer': n_layer, 'n_expert_used': n_used, 'n_expert': n_expert, 'groups': groups,
            'counts': dict(counts), 'ranked': dict(ranked), 'tokens': dict(tokens), 'lookups': lookups,
            'truncated_tail': truncated or pos != end, 'bad_ids': bad, 'bytes': end}


def top_k(score, k):
    order = sorted(range(len(score)), key=lambda e: (-score[e], e))
    return sorted(order[:k])


def coverage(counts, keep):
    tot = sum(counts)
    return sum(counts[e] for e in keep) / tot if tot else float('nan')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', nargs='+', default=[os.path.join(here, f) for f in ('trace_corpus.bin', 'trace_gen.bin', 'trace_gen_mtp.bin')])
    ap.add_argument('--weights', nargs='*', type=float, default=None, help='phase weights, default 1 each')
    ap.add_argument('--k', nargs='+', type=int, default=[128, 112, 104, 96, 64])
    ap.add_argument('--rank-weighted', action='store_true', help='score by rank-weighted selections instead of plain counts')
    ap.add_argument('--out', default=os.path.join(here, 'expert_stats.json'))
    ap.add_argument('--report', default=os.path.join(here, 'calib_report.txt'))
    a = ap.parse_args()

    phases = [read_trace(p) for p in a.traces if os.path.exists(p)]
    if not phases:
        raise SystemExit('no traces found')
    weights = a.weights or [1.0] * len(phases)
    E = phases[0]['n_expert']
    layers = sorted(set().union(*[set(p['counts']) for p in phases]))
    lines = []
    def out(s=''):
        print(s); lines.append(s)

    out('== traces')
    for p in phases:
        tok = sorted(p['tokens'].values())
        out(f"  {os.path.basename(p['path'])}: {p['bytes'] / 1e6:.1f} MB, {p['lookups']:,} lookups, "
            f"layers {min(p['counts'])}..{max(p['counts'])} ({len(p['counts'])}), experts/token {p['n_expert_used']}, "
            f"traced tokens per layer {tok[0]:,}..{tok[-1]:,}{', truncated tail ignored' if p['truncated_tail'] else ''}"
            f"{', BAD IDS %d' % p['bad_ids'] if p['bad_ids'] else ''}")
    missing = [l for l in range(max(layers) + 1) if l not in layers]
    if missing:
        out(f'  WARNING: no lookups for layers {missing}')

    key = 'ranked' if a.rank_weighted else 'counts'
    score = {}
    for l in layers:
        s = [0.0] * E
        for p, w in zip(phases, weights):
            c = p[key].get(l)
            if not c: continue
            tot = sum(c)
            for e in range(E): s[e] += w * c[e] / tot
        score[l] = s

    keep = {k: {l: top_k(score[l], k) for l in layers} for k in a.k}

    out('\n== share of expert selections kept (per layer, combined score)')
    out(f"  {'K':>4}  {'min':>6} {'mean':>6} {'max':>6}   worst layers           " +
        '  '.join(f"{os.path.basename(p['path']).replace('trace_', '').replace('.bin', ''):>8}" for p in phases))
    cov_table = {}
    for k in a.k:
        per = {}
        for l in layers:
            comb = [score[l][e] for e in range(E)]
            per[l] = coverage(comb, keep[k][l])
        worst = sorted(per, key=per.get)[:3]
        ph = []
        for p in phases:
            v = [coverage(p['counts'][l], keep[k][l]) for l in layers if l in p['counts']]
            ph.append(sum(v) / len(v))
        cov_table[k] = {'per_layer': per, 'min': min(per.values()), 'mean': sum(per.values()) / len(per)}
        out(f"  {k:>4}  {100 * min(per.values()):5.1f}% {100 * cov_table[k]['mean']:5.1f}% {100 * max(per.values()):5.1f}%   "
            f"{', '.join(f'L{l} {100 * per[l]:.1f}%' for l in worst):<22} " + '  '.join(f'{100 * x:7.1f}%' for x in ph))

    if len(phases) >= 2:
        out('\n== cross-check: keep-list chosen from one phase only, coverage measured on the other phase (mean over layers)')
        for i, src in enumerate(phases):
            for j, dst in enumerate(phases):
                if i == j: continue
                row = []
                for k in a.k:
                    v = [coverage(dst['counts'][l], top_k(src['counts'][l], k)) for l in layers if l in src['counts'] and l in dst['counts']]
                    row.append(f'K{k} {100 * sum(v) / len(v):5.1f}%')
                out(f"  {os.path.basename(src['path'])} -> {os.path.basename(dst['path'])}: " + '  '.join(row))

    out('\n== usage spread (combined score): experts needed for 90% / 95% / 99% of selections, per layer')
    need = {}
    for l in layers:
        s = sorted(score[l], reverse=True); tot = sum(s); acc = 0.0; r = {}
        for n, v in enumerate(s, 1):
            acc += v
            for t in (0.90, 0.95, 0.99):
                if t not in r and acc >= t * tot: r[t] = n
        need[l] = r
    for t in (0.90, 0.95, 0.99):
        v = sorted(need[l][t] for l in layers)
        out(f'  {int(t * 100)}%: min {v[0]}, median {v[len(v) // 2]}, max {v[-1]} experts '
            f'(layer {max(layers, key=lambda l: need[l][t])} is the widest)')
    dead = {l: sum(1 for e in range(E) if score[l][e] == 0) for l in layers}
    out(f"  never selected: {sum(dead.values())} expert slots in total, most in layer {max(dead, key=dead.get)} ({max(dead.values())})")

    stats = {
        'meta': {'n_expert': E, 'n_expert_used': phases[0]['n_expert_used'], 'score': key, 'weights': weights,
                 'traces': [{k: p[k] for k in ('path', 'bytes', 'lookups', 'truncated_tail')} | {'tokens_per_layer': p['tokens']} for p in phases]},
        'layers': {str(l): {'score': score[l], **{f"counts_{os.path.basename(p['path']).replace('.bin', '')}": p['counts'].get(l, [0] * E) for p in phases}}
                   for l in layers},
        'keep': {str(k): {str(l): v for l, v in keep[k].items()} for k in a.k},
        'coverage': {str(k): {'min': v['min'], 'mean': v['mean'], 'per_layer': {str(l): x for l, x in v['per_layer'].items()}} for k, v in cov_table.items()},
    }
    with open(a.out, 'w') as f:
        json.dump(stats, f)
    with open(a.report, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    out(f'\nwrote {a.out} and {a.report}')


if __name__ == '__main__':
    main()

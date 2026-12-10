#!/usr/bin/env python3
"""
make_seed.py - write a llamAmpere MoE-cache seed profile (LLAMA_MOE_CACHE_SEED) from expert_stats.json.

    python make_seed.py [--stats expert_stats.json] [--out moe_seed.mcs]

Format (llamAmpere v0.8.1.2, src/llama-moe-cache.cpp seed_load): "MCS1", u32 n_layers, u32 n_records,
then per record i32 layer, i32 expert, f32 value (> 0). At boot each cache group is filled with its
highest-valued experts; afterwards the normal LRU/CRF policy takes over. Values here are rank-based
(hottest = 1.0, coldest = 1/E) so measured and estimated (blk.40) layers mix on one scale.
For the unpruned model only: expert ids refer to the original 256 experts.
"""
import argparse, json, os, struct


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--stats', default=os.path.join(here, 'expert_stats.json'))
    ap.add_argument('--out', default=os.path.join(here, 'moe_seed.mcs'))
    ap.add_argument('--n-layers', type=int, default=41, help="the cache's layer count (41 for Qwen4-35B-A3B incl. MTP)")
    a = ap.parse_args()
    st = json.load(open(a.stats))
    E = st['meta']['n_expert']
    recs = []
    for l, x in st['layers'].items():
        order = sorted(range(E), key=lambda e: (-x['score'][e], e))
        for rank, e in enumerate(order):
            recs.append((int(l), e, (E - rank) / E))
    with open(a.out, 'wb') as f:
        f.write(b'MCS1'); f.write(struct.pack('<II', a.n_layers, len(recs)))
        for l, e, v in recs: f.write(struct.pack('<iif', l, e, v))
    print(f'wrote {a.out}: {len(recs)} records for {len(st["layers"])} layers')


if __name__ == '__main__':
    main()

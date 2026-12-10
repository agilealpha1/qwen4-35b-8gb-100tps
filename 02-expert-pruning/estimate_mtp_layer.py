#!/usr/bin/env python3
"""
estimate_mtp_layer.py - fill in expert usage for a MoE layer the trace cannot see (Qwen4's MTP layer blk.40).

    python estimate_mtp_layer.py [--layer 40] [--from-layers 32-39] [--lam 1.0]      (needs numpy)

Why: llamAmpere runs the MTP layer in a separate draft context that never goes through the traced
MoE cache, so calibrate_en.py has no counts for it. Expert ids are unrelated between layers (checked:
matching rows of two routers are no more similar than random pairs), so another layer's keep-list
cannot be copied.

How: a router scores expert e as w_e . x, and all layers read the same residual-stream basis. For each
traced layer l we fit, by ridge regression, the input direction m_l that best explains the measured usage
(log usage ~ W_l m_l). Directions fitted on late layers predict usage on *other* late layers well
(measured on this model: Spearman 0.74, 80% of selections kept at K=128 vs 48.6% random, 87.7% best),
so the normalised mean of m_32..m_39 is applied to the MTP router: score_e = w_e(blk.40) . m.
The MTP layer's input (eh_proj of the next-token embedding and the final hidden state, then MTP
attention) differs from the trunk's, so this is an estimate. A poor choice here only lowers MTP
acceptance: the trunk verifies every drafted token, so the output does not change.

Writes the estimate into expert_stats.json (keep-lists for every K already there; coverage for the
layer is recorded as null) and keeps a copy of the trace-only file as expert_stats.trace_only.json.
"""
import argparse, json, os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_gguf import read_gguf, annotate  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(root, 'models', 'Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'))
    ap.add_argument('--stats', default=os.path.join(here, 'expert_stats.json'))
    ap.add_argument('--layer', type=int, default=40)
    ap.add_argument('--from-layers', default='32-39')
    ap.add_argument('--lam', type=float, default=1.0)
    a = ap.parse_args()

    lo, hi = map(int, a.from_layers.split('-'))
    src_layers = list(range(lo, hi + 1))
    _, kv, _, tensors, align, _, data_start, file_size = read_gguf(a.model)
    annotate(tensors, align, data_start, file_size)
    by = {t['name']: t for t in tensors}
    arch = kv['general.architecture']; E = int(kv[f'{arch}.expert_count'])

    with open(a.model, 'rb') as f:
        def router(l):
            t = by[f'blk.{l}.ffn_gate_inp.weight']
            if t['type'] != 'F32': raise SystemExit(f'router of layer {l} is {t["type"]}, expected F32')
            f.seek(data_start + t['offset'])
            return np.frombuffer(f.read(t['bytes']), dtype=np.float32).reshape(t['ne'][1], t['ne'][0]).astype(np.float64)
        R = {l: router(l) for l in src_layers + [a.layer]}

    stats = json.load(open(a.stats))
    if str(a.layer) in stats['layers'] and not stats['layers'][str(a.layer)].get('estimated'):
        raise SystemExit(f'layer {a.layer} already has traced statistics - nothing to estimate')
    U = {l: np.asarray(stats['layers'][str(l)]['score'], dtype=np.float64) for l in src_layers}

    def fit(l):
        y = np.log(U[l] + 1e-6); y = (y - y.mean()) / y.std()
        W = R[l]
        m = W.T @ np.linalg.solve(W @ W.T + a.lam * np.eye(W.shape[0]), y)   # dual-form ridge
        return m / np.linalg.norm(m)

    def cover(pred, u, k):
        keep = np.argsort(-pred)[:k]; return u[keep].sum() / u.sum()

    ms = {l: fit(l) for l in src_layers}
    # leave-one-out check on the source layers: direction from the others -> this layer
    loo = []
    for l in src_layers:
        m = np.mean([ms[o] for o in src_layers if o != l], axis=0)
        loo.append((cover(R[l] @ m, U[l], 128), cover(R[l] @ m, U[l], 96), cover(U[l], U[l], 128), cover(U[l], U[l], 96)))
    loo = np.mean(loo, axis=0)
    print(f'leave-one-out on layers {lo}-{hi}: kept selections K128 {100 * loo[0]:.1f}% (measured best {100 * loo[2]:.1f}%), '
          f'K96 {100 * loo[1]:.1f}% (best {100 * loo[3]:.1f}%)')

    m = np.mean([ms[l] for l in src_layers], axis=0); m /= np.linalg.norm(m)
    score = R[a.layer] @ m
    order = sorted(range(E), key=lambda e: (-score[e], e))

    backup = os.path.splitext(a.stats)[0] + '.trace_only.json'
    if not os.path.exists(backup): shutil.copyfile(a.stats, backup)
    stats['layers'][str(a.layer)] = {'score': [float(s) for s in score], 'estimated': True,
                                     'method': f'router projection on the mean usage direction of layers {lo}-{hi} (ridge lam {a.lam})'}
    for k in stats['keep']:
        stats['keep'][k][str(a.layer)] = sorted(order[:int(k)])
        stats['coverage'][k]['per_layer'][str(a.layer)] = None
    stats['meta'].setdefault('estimated_layers', {})[str(a.layer)] = stats['layers'][str(a.layer)]['method']
    stats['meta']['estimate_leave_one_out'] = {'K128': loo[0], 'K96': loo[1], 'best_K128': loo[2], 'best_K96': loo[3]}
    json.dump(stats, open(a.stats, 'w'))
    print(f'blk.{a.layer}: estimated keep-lists for K = {", ".join(sorted(stats["keep"], key=int))} written to {a.stats} '
          f'(trace-only copy: {os.path.basename(backup)})')


if __name__ == '__main__':
    main()

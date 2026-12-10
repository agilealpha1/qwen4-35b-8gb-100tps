#!/usr/bin/env python3
"""
quality_harness.py - Phase 5 quality measurements against a running llama-server.

    python quality_harness.py --port 8094 --label K108-v3 --tf --copy --eval     # measure one server
    python quality_harness.py --report                                          # build quality_report.txt

--tf    teacher forcing over heldout_passages.json (8 English genres + 3 code passages, about 5.4K tokens).
        For every position the server returns its top --n-probs next-token log-probabilities for the true
        prefix (token-array prompt, n_predict 1, cache_prompt so each step only appends one token).
        Saved to quality/tf_<label>.json. The label 'unpruned' is the reference distribution P.
--copy  copy_test.json: 12 blocks of identifiers / numbers / URLs / hashes / code to reproduce verbatim
        (greedy). Scored by character error rate = Levenshtein distance / expected length.
--eval  the 40 held-out items of eval_en.json (greedy), written to outputs/eval_<label>.jsonl for grade_eval.py.

Report metrics against the reference, per step then averaged per domain:
  top-1 agreement  argmax of the model equals argmax of the reference (exact).
  KLD (top-N)      KL(P_ref || Q) over the reference's top-N tokens plus one residual bucket. A token missing
                   from the model's top-N gets min(smallest listed prob, unlisted mass), an upper bound on its
                   true probability, so this is a slight under-estimate of the full-vocabulary KLD.
  PPL              exp(mean NLL of the true next token), same bound for tokens outside the top-N.
Standard library only.
"""
import argparse, glob, json, math, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
QDIR = os.path.join(HERE, 'quality')


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def top_list(res):
    cp = res.get('completion_probabilities') or []
    if not cp: return []
    lst = cp[0].get('top_logprobs') or cp[0].get('top_probs') or cp[0].get('probs') or []
    out = []
    for e in lst:
        tid = e.get('id')
        if tid is None: continue
        if 'logprob' in e: lp = float(e['logprob'])
        elif e.get('prob') is not None: lp = math.log(max(float(e['prob']), 1e-12))
        else: continue
        out.append([int(tid), round(lp, 5)])
    return out


# ----------------------------------------------------------------------------- teacher forcing
def run_tf(port, label, n_probs, start, max_steps):
    passages = json.load(open(os.path.join(HERE, 'heldout_passages.json'), encoding='utf-8'))['passages']
    out = {'label': label, 'n_probs': n_probs, 'start': start, 'passages': {}}
    t0 = time.time(); done = 0
    for p in passages:
        toks = post(port, '/tokenize', {'content': p['text']})['tokens']
        end = len(toks) if not max_steps else min(len(toks), start + max_steps)
        steps = []
        for i in range(start, end):
            res = post(port, '/completion', {'prompt': toks[:i], 'n_predict': 1, 'temperature': 0.0, 'n_probs': n_probs,
                                             'cache_prompt': True, 'post_sampling_probs': False})
            steps.append({'t': int(toks[i]), 'p': top_list(res)})
            done += 1
            if done % 200 == 0:
                el = time.time() - t0
                print(f'   tf {label}: {done} steps, {done / el:.1f} steps/s', flush=True)
        out['passages'][p['id']] = {'genre': p['genre'], 'n_tokens': len(toks), 'steps': steps}
        print(f"   tf {label}: {p['id']:<24} {len(steps)} steps", flush=True)
    os.makedirs(QDIR, exist_ok=True)
    json.dump(out, open(os.path.join(QDIR, f'tf_{label}.json'), 'w'), separators=(',', ':'))
    print(f'   tf {label}: {done} steps in {time.time() - t0:.0f} s', flush=True)


# ----------------------------------------------------------------------------- copy test
def levenshtein(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def extract_block(content):
    blocks = re.findall(r'```[^\n`]*\n(.*?)```', content or '', re.S)
    text = blocks[-1] if blocks else (content or '')
    return '\n'.join(l.rstrip() for l in text.strip('\n').split('\n')).strip()


def run_copy(port, label, max_tokens):
    items = json.load(open(os.path.join(HERE, 'copy_test.json'), encoding='utf-8'))['items']
    res = []
    for it in items:
        r = post(port, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': it['prompt']}], 'max_tokens': max_tokens,
                                                'temperature': 0, 'seed': 1, 'cache_prompt': False})
        content = r['choices'][0]['message'].get('content') or ''
        got = extract_block(content); want = it['expected']
        d = levenshtein(want, got)
        wl, gl = want.split('\n'), got.split('\n')
        lines_ok = sum(1 for k, l in enumerate(wl) if k < len(gl) and gl[k] == l)
        res.append({'id': it['id'], 'kind': it['kind'], 'cer': d / max(1, len(want)), 'edits': d, 'lines_ok': lines_ok,
                    'lines': len(wl), 'exact': got == want, 'got': got, 'finish': r['choices'][0].get('finish_reason')})
        print(f"   copy {label}: {it['id']} {it['kind']:<12} CER {100 * d / max(1, len(want)):5.1f}%  lines {lines_ok}/{len(wl)}", flush=True)
    os.makedirs(QDIR, exist_ok=True)
    json.dump({'label': label, 'items': res}, open(os.path.join(QDIR, f'copy_{label}.json'), 'w'), indent=1)


# ----------------------------------------------------------------------------- 40-item eval
def run_eval(port, label, max_tokens):
    items = json.load(open(os.path.join(HERE, 'eval_en.json'), encoding='utf-8'))['items']
    path = os.path.join(HERE, 'outputs', f'eval_{label}.jsonl')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    with open(path, 'w', encoding='utf-8') as f:
        for k, it in enumerate(items, 1):
            r = post(port, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': it['prompt']}], 'max_tokens': max_tokens,
                                                    'temperature': 0, 'seed': 1, 'cache_prompt': False})
            m = r['choices'][0]['message']; t = r.get('timings', {})
            f.write(json.dumps({'id': it['id'], 'content': m.get('content'), 'reasoning': m.get('reasoning_content'),
                                'tokens': t.get('predicted_n'), 'finish': r['choices'][0].get('finish_reason'),
                                'tok_s': t.get('predicted_per_second')}) + '\n')
            if k % 10 == 0:
                print(f'   eval {label}: {k}/{len(items)}  ETA {(time.time() - t0) / k * (len(items) - k):.0f} s', flush=True)


# ----------------------------------------------------------------------------- report
def step_metrics(ref, tst):
    """KLD(P||Q) over P's top-N + residual, top-1 agreement, NLL of the true token under Q."""
    P = {i: math.exp(lp) for i, lp in ref['p']}; Q = {i: math.exp(lp) for i, lp in tst['p']}
    if not P or not Q: return None
    q_floor = max(min(min(Q.values()), 1.0 - sum(Q.values())), 1e-10)
    kld = 0.0; q_cov = 0.0
    for i, p in P.items():
        q = Q.get(i, q_floor); q_cov += q
        kld += p * math.log(p / q)
    rp = max(1.0 - sum(P.values()), 0.0); rq = max(1.0 - q_cov, 1e-10)
    if rp > 1e-12: kld += rp * math.log(rp / rq)
    top1 = max(P, key=P.get) == max(Q, key=Q.get)
    return max(kld, 0.0), top1


def nll(step):
    Q = {i: math.exp(lp) for i, lp in step['p']}
    if not Q: return None
    q = Q.get(step['t'], max(min(min(Q.values()), 1.0 - sum(Q.values())), 1e-10))
    return -math.log(q)


def report():
    sys.path.insert(0, HERE)
    import grade_eval as G
    tf = {os.path.basename(f)[3:-5]: json.load(open(f)) for f in glob.glob(os.path.join(QDIR, 'tf_*.json'))}
    cp = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in glob.glob(os.path.join(QDIR, 'copy_*.json'))}
    items = {i['id']: i for i in json.load(open(os.path.join(HERE, 'eval_en.json'), encoding='utf-8'))['items']}
    evals = {}
    for f in glob.glob(os.path.join(HERE, 'outputs', 'eval_*.jsonl')):
        lab = os.path.basename(f)[5:-6]
        rows = {json.loads(l)['id']: json.loads(l) for l in open(f, encoding='utf-8-sig') if l.strip()}
        ok = {}
        for i, it in items.items():
            c = (rows.get(i) or {}).get('content') or ''
            ok[i] = bool(c.strip()) and (G.grade_python(it, c)[0] if it['kind'] == 'python' else G.grade_number(it, c)[0])
        evals[lab] = ok
    ref = tf.get('unpruned')
    labels = sorted(set(tf) | set(cp) | set(evals), key=lambda l: (l != 'unpruned', l))
    L = []
    L.append('PHASE 5 QUALITY REPORT  (reference = unpruned 12.93 GB model; teacher-forced on held-out text, greedy copy/eval)')
    L.append('=' * 140)
    hdr = '{:<16} {:>9} {:>8} {:>8} | {:>9} {:>8} {:>8} | {:>9} {:>9} | {:>6} {:>6} {:>6} {:>6} {:>6}'
    L.append(hdr.format('model', 'EN KLD', 'EN top1', 'EN PPL', 'code KLD', 'code top1', 'code PPL', 'copy CER', 'copy ok', 'eval', 'num', 'word', 'age', 'py'))
    L.append('-' * 140)
    per_genre = {}
    for lab in labels:
        cells = []
        for dom in ('en', 'code'):
            if ref is None or lab not in tf:
                cells += ['-', '-', '-']; continue
            ks, ts, ns = [], [], []
            for pid, pr in ref['passages'].items():
                if not pid.startswith(dom): continue
                pt = tf[lab]['passages'].get(pid)
                if not pt: continue
                pk = []
                for a, b in zip(pr['steps'], pt['steps']):
                    if a['t'] != b['t']: continue
                    m = step_metrics(a, b); n = nll(b)
                    if m: ks.append(m[0]); ts.append(m[1]); pk.append(m[0])
                    if n is not None: ns.append(n)
                if pk: per_genre.setdefault(lab, {})[pid] = sum(pk) / len(pk)
            cells += [f'{sum(ks) / len(ks):.4f}' if ks else '-', f'{100 * sum(ts) / len(ts):.1f}%' if ts else '-',
                      f'{math.exp(sum(ns) / len(ns)):.3f}' if ns else '-']
        if lab in cp:
            it = cp[lab]['items']
            cells += [f"{100 * sum(x['cer'] for x in it) / len(it):.2f}%", f"{sum(x['exact'] for x in it)}/{len(it)}"]
        else:
            cells += ['-', '-']
        if lab in evals:
            ok = evals[lab]
            cat = lambda c: f"{sum(ok[i] for i in items if i.startswith(c))}"
            cells += [f"{sum(ok.values())}/40", cat('n'), cat('w'), cat('a'), cat('p')]
        else:
            cells += ['-'] * 5
        L.append(hdr.format(lab, *cells))
    if per_genre:
        L.append('')
        L.append('KLD per held-out passage (lower is closer to the unpruned model)')
        pids = [p for p in ref['passages']] if ref else []
        L.append('{:<16} '.format('model') + ' '.join(f'{p.replace("code_python_", "py_").replace("code_", "")[:11]:>11}' for p in pids))
        for lab in labels:
            if lab in per_genre:
                L.append('{:<16} '.format(lab) + ' '.join(f"{per_genre[lab].get(p, float('nan')):>11.4f}" for p in pids))
    if evals:
        base = 'K108-v2' if 'K108-v2' in evals else None
        if base:
            L.append('')
            L.append(f'paired eval comparison vs {base} (items that differ; exact McNemar two-sided p)')
            for lab in labels:
                if lab == base or lab not in evals: continue
                b = sum(1 for i in items if evals[base][i] and not evals[lab][i]); c = sum(1 for i in items if evals[lab][i] and not evals[base][i])
                n = b + c; k = min(b, c)
                p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
                L.append(f'  {lab:<16} better on {c}, worse on {b}  (p = {p:.2f})')
    text = '\n'.join(L)
    print(text)
    open(os.path.join(HERE, 'quality_report.txt'), 'w', encoding='utf-8').write(text + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8094)
    ap.add_argument('--label')
    ap.add_argument('--tf', action='store_true'); ap.add_argument('--copy', action='store_true'); ap.add_argument('--eval', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--n-probs', type=int, default=50)
    ap.add_argument('--start', type=int, default=16, help='first predicted position of each passage')
    ap.add_argument('--max-steps', type=int, default=0, help='per passage, 0 = whole passage')
    ap.add_argument('--max-tokens', type=int, default=2048)
    a = ap.parse_args()
    if a.report: return report()
    if not a.label: raise SystemExit('--label is required')
    if a.tf: run_tf(a.port, a.label, a.n_probs, a.start, a.max_steps)
    if a.copy: run_copy(a.port, a.label, a.max_tokens)
    if a.eval: run_eval(a.port, a.label, a.max_tokens)


if __name__ == '__main__':
    main()

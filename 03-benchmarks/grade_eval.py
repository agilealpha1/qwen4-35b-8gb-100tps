#!/usr/bin/env python3
"""
grade_eval.py - grade Phase 3 evaluation runs (outputs/eval_<label>.jsonl) against eval_en.json.

    python grade_eval.py                      # every outputs/eval_*.jsonl
    python grade_eval.py outputs/eval_K112-v2.jsonl outputs/eval_unpruned.jsonl

number / copy items : the last "Answer:" line of the final answer (not the reasoning) is compared with the key
                      (numbers within 1e-6 or 0.01%; copy items digit for digit). No "Answer:" -> the last number
                      in the final answer is used. An empty final answer (thinking ran out of tokens) fails.
python items        : the last ```python block of the final answer (or, if that fails, all blocks joined) + the hidden asserts run in a fresh Python
                      process in a temporary folder, 10 s timeout. Code that imports os/subprocess/shutil/socket/
                      pathlib/ctypes/importlib or calls open/eval/exec/__import__ is not run and counts as a failure.
Writes eval_report.txt and eval_scores.json next to this script.
"""
import glob, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DENY = re.compile(r'\b(import\s+(os|subprocess|shutil|socket|pathlib|ctypes|importlib|requests|urllib)\b|'
                  r'from\s+(os|subprocess|shutil|socket|pathlib|ctypes|importlib|requests|urllib)\b|'
                  r'__import__|\bopen\s*\(|\beval\s*\(|\bexec\s*\()')
NUM = re.compile(r'-?\$?\s*\d[\d,\s]*(?:\.\d+)?')


def to_float(s):
    s = s.replace('$', '').replace(',', '').replace(' ', '')
    try: return float(s)
    except ValueError: return None


def answer_span(content):
    hits = [m.end() for m in re.finditer(r'(?i)answer\s*[:：]', content)]
    if hits:
        return content[hits[-1]:].split('\n')[0], True
    return content, False


def grade_number(item, content):
    span, explicit = answer_span(content)
    span = span.replace('**', '').replace('\\', ' ')
    nums = [m.group(0) for m in NUM.finditer(span)]
    if not nums: return False, 'no number'
    got = nums[0] if explicit else nums[-1]
    if item['kind'] == 'copy':
        digits = re.sub(r'\D', '', got)
        return digits == item['answer'], digits
    v = to_float(got); want = float(item['answer'])
    ok = v is not None and (abs(v - want) <= 1e-6 or abs(v - want) <= 1e-4 * abs(want))
    return ok, got.strip()


def grade_python(item, content, py=sys.executable):
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', content, re.S)
    if not blocks: return False, 'no code block'
    ok, why = run_python(item, blocks[-1], py)
    if not ok and len(blocks) > 1:            # the function may sit in an earlier block than the usage example
        ok2, why2 = run_python(item, '\n\n'.join(blocks), py)
        if ok2: return True, 'pass (all blocks)'
    return ok, why


def run_python(item, code, py):
    if DENY.search(code): return False, 'unsafe code not run'
    src = code + '\n\n' + '\n'.join(item['tests']) + '\nprint("ALL_TESTS_PASSED")\n'
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'candidate.py')
        open(f, 'w', encoding='utf-8').write(src)
        try:
            r = subprocess.run([py, '-I', f], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, 'timeout'
    if r.returncode == 0 and 'ALL_TESTS_PASSED' in r.stdout: return True, 'pass'
    err = (r.stderr.strip().splitlines() or ['?'])[-1]
    return False, err[:80]


def main():
    items = {i['id']: i for i in json.load(open(os.path.join(HERE, 'eval_en.json'), encoding='utf-8'))['items']}
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, 'outputs', 'eval_*.jsonl')))
    if not files: raise SystemExit('no eval_*.jsonl files found')
    order = ['unpruned']
    results = {}
    for f in files:
        label = os.path.basename(f)[len('eval_'):-len('.jsonl')]
        rows = [json.loads(l) for l in open(f, encoding='utf-8-sig') if l.strip()]
        res = {}
        for r in rows:
            it = items.get(r['id'])
            if it is None: continue
            content = r.get('content') or ''
            if not content.strip():
                res[r['id']] = (False, f"empty answer (finish={r.get('finish')}, {r.get('tokens')} tokens)")
            elif it['kind'] == 'python':
                res[r['id']] = grade_python(it, content)
            else:
                res[r['id']] = grade_number(it, content)
        results[label] = res
    labels = [l for l in order if l in results] + sorted(l for l in results if l not in order)
    cats = [('n', 'numbers'), ('w', 'word problems'), ('a', 'age puzzles'), ('p', 'python')]
    out = []
    out.append(f"{'model':<14} {'total':>7}  " + '  '.join(f'{name:>13}' for _, name in cats))
    for l in labels:
        r = results[l]
        tot = sum(ok for ok, _ in r.values())
        parts = []
        for c, _ in cats:
            ids = [i for i in items if i.startswith(c)]
            parts.append(f"{sum(r.get(i, (False,))[0] for i in ids):>6}/{len(ids):<6}")
        out.append(f"{l:<14} {tot:>3}/{len(items):<3}  " + '  '.join(f'{p:>13}' for p in parts))
    out.append('')
    out.append('per item (+ pass, - fail):  ' + ' '.join(labels))
    for i in items:
        marks = ' '.join(('+' if results[l].get(i, (False,))[0] else '-').center(len(l)) for l in labels)
        out.append(f'  {i:<5} {marks}')
    out.append('')
    out.append('failures:')
    for l in labels:
        for i, (ok, why) in results[l].items():
            if not ok: out.append(f'  {l:<14} {i}: {why}')
    text = '\n'.join(out)
    print(text)
    open(os.path.join(HERE, 'eval_report.txt'), 'w', encoding='utf-8').write(text + '\n')
    json.dump({l: {i: {'ok': ok, 'detail': d} for i, (ok, d) in r.items()} for l, r in results.items()},
              open(os.path.join(HERE, 'eval_scores.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
prune_gguf.py - static routed-expert pruning of a GGUF by direct byte slicing (no re-quantization).

    python prune_gguf.py --model ..\\models\\Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf --stats expert_stats.json --k 96
    python prune_gguf.py ... --k 96 128 64          # several outputs, one after another
    python prune_gguf.py ... --k 96 --dry-run       # print the plan and sizes only

For every MoE layer L with kept experts S_L (from expert_stats.json, sorted by original id):
  * blk.L.ffn_{gate,up,down}_exps.weight [ne0, ne1, E] -> [ne0, ne1, K]: copy the K expert slabs
    (row_bytes * ne1 bytes each, contiguous in any row-blocked ggml type incl. AmpInt+ AIF25_V3)
  * blk.L.ffn_gate_inp.weight [n_embd, E] -> [n_embd, K]: copy the K router rows
  * blk.L.exp_probs_b(.bias) [E] -> [K] if present
  * {arch}.expert_count: E -> K (patched in place, same u32 width)
Every other tensor is copied byte for byte. Three keys are appended: prune.k_keep, prune.source,
prune.kept_experts (JSON). Memory use stays at the copy buffer (default 64 MiB).
"""
import argparse, hashlib, json, os, random, re, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_gguf import read_gguf, annotate  # noqa: E402

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
SIZE = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1, U64: 8, I64: 8, F64: 8}


def scan_header(path):
    """Byte positions of the KV section, every value, and the tensor-info section."""
    with open(path, 'rb') as f:
        def rd(fmt): return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        def skip_value(t):
            if t in SIZE: f.seek(SIZE[t], 1)
            elif t == STR: f.seek(rd('<Q'), 1)
            elif t == ARR:
                et, n = rd('<I'), rd('<Q')
                if et in SIZE: f.seek(SIZE[et] * n, 1)
                else:
                    for _ in range(n): skip_value(et)
            else: raise ValueError(t)
        assert f.read(4) == b'GGUF'
        version, n_tensors, n_kv = rd('<I'), rd('<Q'), rd('<Q')
        values = {}
        for _ in range(n_kv):
            k = f.read(rd('<Q')).decode('utf-8'); t = rd('<I')
            values[k] = (t, f.tell())
            skip_value(t)
        kv_end = f.tell()
    return version, n_tensors, n_kv, values, kv_end


def gguf_str(s):
    b = s.encode('utf-8'); return struct.pack('<Q', len(b)) + b


def kv_u32(k, v): return gguf_str(k) + struct.pack('<I', U32) + struct.pack('<I', v)
def kv_str(k, v): return gguf_str(k) + struct.pack('<I', STR) + gguf_str(v)


def classify(t, E):
    n = t['name']
    if re.search(r'\.ffn_(gate|up|down|gate_up)_exps\.', n):
        if len(t['ne']) != 3 or t['ne'][2] != E: raise SystemExit(f'unexpected expert tensor shape {n} {t["ne"]}')
        return 'experts'
    if re.search(r'\.ffn_gate_inp\.weight$', n) and len(t['ne']) == 2 and t['ne'][1] == E: return 'router'
    if re.search(r'\.exp_probs_b(\.bias)?$', n) and t['ne'] == [E]: return 'bias'
    return 'copy'


def layer_of(name):
    m = re.match(r'blk\.(\d+)\.', name); return int(m.group(1)) if m else None


def build(model, stats, k, out_path, buf_mib=64, dry=False, verify_samples=24):
    version, n_tensors, n_kv, values, kv_end = scan_header(model)
    _, kv, _, tensors, align, header_end, data_start, file_size = read_gguf(model)
    order = annotate(tensors, align, data_start, file_size)             # data order, with sizes / row_bytes
    by_name = {t['name']: t for t in order}
    arch = kv['general.architecture']
    E = int(kv[f'{arch}.expert_count'])
    ec_type, ec_pos = values[f'{arch}.expert_count']
    if ec_type != U32: raise SystemExit(f'{arch}.expert_count is type {ec_type}, expected u32')
    used = int(kv.get(f'{arch}.expert_used_count', 0))
    if not (0 < k <= E) or k < used: raise SystemExit(f'K={k} must be in [{used}, {E}]')

    keep_all = stats['keep'].get(str(k))
    if keep_all is None: raise SystemExit(f'expert_stats.json has no keep-list for K={k} (has {sorted(stats["keep"], key=int)})')
    kinds = {t['name']: classify(t, E) for t in order}
    moe_layers = sorted({layer_of(n) for n, c in kinds.items() if c != 'copy'})
    for L in moe_layers:
        ids = keep_all.get(str(L))
        if ids is None: raise SystemExit(f'no keep-list for layer {L} (calibration did not trace it)')
        if len(ids) != k or sorted(set(ids)) != ids or ids[0] < 0 or ids[-1] >= E: raise SystemExit(f'bad keep-list for layer {L}')

    # ---- new sizes and offsets (data order unchanged)
    def new_bytes(t):
        c = kinds[t['name']]
        if c == 'experts': return t['row_bytes'] * t['ne'][1] * k
        if c == 'router':  return t['row_bytes'] * k
        if c == 'bias':    return t['bytes'] // E * k
        return t['bytes']
    off = 0; new_off = {}
    for t in order:
        new_off[t['name']] = off
        off += new_bytes(t); off = (off + align - 1) // align * align
    data_bytes = off

    # ---- header: original bytes up to the end of the KV section (n_kv and expert_count patched) + new keys
    kept_json = json.dumps({str(L): keep_all[str(L)] for L in moe_layers}, separators=(',', ':'))
    src_tag = f'{os.path.basename(model)}; stats sha256 {stats.get("_sha256", "?")[:16]}; {time.strftime("%Y-%m-%d %H:%M")}'
    extra = kv_u32('prune.k_keep', k) + kv_str('prune.source', src_tag) + kv_str('prune.kept_experts', kept_json)
    with open(model, 'rb') as f:
        head = bytearray(f.read(kv_end))
    struct.pack_into('<Q', head, 16, n_kv + 3)
    struct.pack_into('<I', head, ec_pos, k)
    info = bytearray()
    for t in tensors:                                    # tensor-info order as in the source file
        ne = list(t['ne']); c = kinds[t['name']]
        if c == 'experts': ne[2] = k
        elif c == 'router': ne[1] = k
        elif c == 'bias': ne[0] = k
        info += gguf_str(t['name']) + struct.pack('<I', len(ne)) + b''.join(struct.pack('<Q', d) for d in ne)
        info += struct.pack('<I', t['type_id']) + struct.pack('<Q', new_off[t['name']])
    header = bytes(head) + extra + bytes(info)
    new_data_start = (len(header) + align - 1) // align * align
    total = new_data_start + data_bytes
    exp_saved = sum(t['bytes'] - new_bytes(t) for t in order)
    print(f'K={k}: {len(moe_layers)} MoE layers, {sum(1 for c in kinds.values() if c == "experts")} expert tensors, '
          f'{sum(1 for c in kinds.values() if c == "router")} routers; output {total:,} B ({total / 1e9:.2f} GB, '
          f'{total / 2**30:.2f} GiB), {exp_saved / 2**20:,.0f} MiB removed')
    if dry: return None

    # ---- stream the data
    tmp = out_path + '.part'
    t0 = time.time(); copied = 0
    with open(model, 'rb') as src, open(tmp, 'wb') as dst:
        dst.write(header); dst.write(b'\0' * (new_data_start - len(header)))
        def copy(src_off, n):
            nonlocal copied
            src.seek(data_start + src_off)
            while n > 0:
                b = src.read(min(n, buf_mib << 20))
                if not b: raise SystemExit('unexpected end of the source file')
                dst.write(b); n -= len(b); copied += len(b)
        for i, t in enumerate(order):
            pos = dst.tell() - new_data_start
            if pos != new_off[t['name']]: raise SystemExit(f'offset drift at {t["name"]}: {pos} != {new_off[t["name"]]}')
            c = kinds[t['name']]
            if c == 'copy':
                copy(t['offset'], t['bytes'])
            else:
                ids = keep_all[str(layer_of(t['name']))]
                unit = {'experts': t['row_bytes'] * t['ne'][1], 'router': t['row_bytes'], 'bias': t['bytes'] // E}[c]
                run_start = prev = None                     # merge consecutive ids into one read
                for e in ids + [None]:
                    if e is not None and prev is not None and e == prev + 1:
                        prev = e; continue
                    if run_start is not None:
                        copy(t['offset'] + run_start * unit, (prev - run_start + 1) * unit)
                    run_start = prev = e
            n = new_bytes(t); pad = (-(new_off[t['name']] + n)) % align
            if pad: dst.write(b'\0' * pad)
            if i % 50 == 0 or i + 1 == len(order):
                el = time.time() - t0
                print(f'\r  {i + 1}/{len(order)} tensors, {copied / 1e9:.2f} GB copied, {copied / 1e6 / max(el, 1e-6):.0f} MB/s',
                      end='', flush=True)
    print()
    if os.path.getsize(tmp) != total:
        raise SystemExit(f'size mismatch: wrote {os.path.getsize(tmp)}, expected {total}')

    # ---- verify: re-read the header and compare sampled expert slabs / router rows with the source
    _, kv2, _, t2, align2, _, ds2, fs2 = read_gguf(tmp)
    o2 = {t['name']: t for t in annotate(t2, align2, ds2, fs2)}
    assert int(kv2[f'{arch}.expert_count']) == k and int(kv2['prune.k_keep']) == k
    rng = random.Random(k)
    pool = [n for n, c in kinds.items() if c in ('experts', 'router')]
    picks = rng.sample(pool, min(verify_samples, len(pool)))
    with open(model, 'rb') as a, open(tmp, 'rb') as b:
        for name in picks:
            t, u = by_name[name], o2[name]
            ids = keep_all[str(layer_of(name))]
            unit = t['row_bytes'] * t['ne'][1] if kinds[name] == 'experts' else t['row_bytes']
            j = rng.randrange(k)
            a.seek(data_start + t['offset'] + ids[j] * unit); b.seek(ds2 + u['offset'] + j * unit)
            if hashlib.sha256(a.read(unit)).digest() != hashlib.sha256(b.read(unit)).digest():
                raise SystemExit(f'verify failed: {name} kept expert {j} (source id {ids[j]})')
            if list(u['ne']) != [*t['ne'][:-1], k]:
                raise SystemExit(f'verify failed: {name} shape {u["ne"]}')
    os.replace(tmp, out_path)
    print(f'  verified {len(picks)} sampled experts/router rows byte-for-byte; wrote {out_path} in {time.time() - t0:.0f} s')
    return out_path


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(root, 'models', 'Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'))
    ap.add_argument('--stats', default=os.path.join(here, 'expert_stats.json'))
    ap.add_argument('--k', nargs='+', type=int, required=True)
    ap.add_argument('--out-dir', default=os.path.join(root, 'models'))
    ap.add_argument('--name', default='Qwen4-35B-A3B-ATX-EN-Only-K{k}.gguf')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--buf-mib', type=int, default=64)
    a = ap.parse_args()
    raw = open(a.stats, 'rb').read()
    stats = json.loads(raw); stats['_sha256'] = hashlib.sha256(raw).hexdigest()
    for k in a.k:
        build(a.model, stats, k, os.path.join(a.out_dir, a.name.format(k=k)), a.buf_mib, a.dry_run)


if __name__ == '__main__':
    main()

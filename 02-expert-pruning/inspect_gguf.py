#!/usr/bin/env python3
"""
inspect_gguf.py - read a GGUF header + tensor table (no weights loaded) and work out the
byte budget of static expert pruning.

    python inspect_gguf.py MODEL.gguf [--k 128 112 96 64] [--json layout.json]

Pure standard library. Handles llamAmpere's custom quant types (AmpInt+ etc.) without knowing
their block structs: each tensor's byte size comes from the gap to the next tensor's offset, and
the row size is recovered as the only value that makes  size == row_bytes * rows  once the
alignment padding is removed. For a routed-expert tensor [ne0, ne1, n_expert] one expert is then
the contiguous slab row_bytes * ne1, which is what a slicer would copy.
"""
import argparse, json, os, re, struct, sys
from collections import defaultdict

GGML_TYPES = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
    10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS',
    18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16',
    26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4',
    40: 'NVFP4', 41: 'Q1_0', 42: 'Q2_0', 43: 'TURBO2_0', 44: 'TURBO3_0', 45: 'TQ3_1S', 46: 'TQ4_1S', 47: 'TURBO4_0',
    48: 'Q8_CR', 49: 'Q5_CR', 50: 'Q6_CR', 51: 'EXL3_2', 52: 'EXL3_3', 53: 'EXL3_4', 54: 'EXL3_5', 55: 'EXL3_6',
    56: 'EXL3_7', 57: 'EXL3_8', 58: 'TQ6_0', 59: 'TQ5_0', 60: 'F8_E4M3', 110: 'AIT2', 111: 'AIT3', 112: 'AIT4',
    113: 'AIT2P', 114: 'AIT5_U', 115: 'AIT2_U', 116: 'AIT3_U', 117: 'AIT4_U', 118: 'AIF25_U', 121: 'AIT2P_U', 122: 'AIT2_U2',
    123: 'AIT3_U2', 124: 'AIT4_U2', 125: 'AIF25_U2', 126: 'AIF175_U2', 127: 'AIF25_U2_512', 128: 'AIT2_U2_512', 129: 'AIT3_U2_512', 130: 'AIT4_U2_512',
    131: 'AI65NL', 142: 'PQ2_0', 143: 'PTQ1_0', 151: 'AI8H_TEST', 155: 'AIF25_V3', 156: 'AIF25_V3_128',
}  # from llamAmpere v0.8.1.2 ggml/include/ggml.h; unknown ids print as their number

# GGUF metadata value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
SCALAR = {U8: '<B', I8: '<b', U16: '<H', I16: '<h', U32: '<I', I32: '<i', F32: '<f',
          BOOL: '<?', U64: '<Q', I64: '<q', F64: '<d'}


class Reader:
    def __init__(self, f): self.f = f
    def read(self, fmt): return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
    def str(self):       return self.f.read(self.read('<Q')).decode('utf-8', 'replace')

    def value(self, t, keep_array=64):
        if t in SCALAR: return self.read(SCALAR[t])
        if t == STR:    return self.str()
        if t == ARR:
            et, n = self.read('<I'), self.read('<Q')
            if et in SCALAR and n > keep_array:          # skip big numeric arrays quickly
                self.f.seek(n * struct.calcsize(SCALAR[et]), 1)
                return {'array_of': et, 'len': n}
            items = [self.value(et, keep_array) for _ in range(n)]
            return items if n <= keep_array else {'array_of': et, 'len': n, 'head': items[:5]}
        raise ValueError(f'unknown GGUF value type {t}')


def read_gguf(path):
    with open(path, 'rb') as f:
        r = Reader(f)
        if f.read(4) != b'GGUF': raise SystemExit(f'{path}: not a GGUF file')
        version, n_tensors, n_kv = r.read('<I'), r.read('<Q'), r.read('<Q')
        kv, kv_types = {}, {}
        for _ in range(n_kv):
            k = r.str(); t = r.read('<I')
            kv_types[k] = t
            kv[k] = r.value(t)
        tensors = []
        for _ in range(n_tensors):
            name = r.str(); nd = r.read('<I')
            ne = [r.read('<Q') for _ in range(nd)]
            tensors.append({'name': name, 'ne': ne, 'type_id': r.read('<I'), 'offset': r.read('<Q')})
        header_end = f.tell()
    align = int(kv.get('general.alignment', 32))
    data_start = (header_end + align - 1) // align * align
    file_size = os.path.getsize(path)
    return version, kv, kv_types, tensors, align, header_end, data_start, file_size


def annotate(tensors, align, data_start, file_size):
    order = sorted(tensors, key=lambda t: t['offset'])
    for i, t in enumerate(order):
        end = order[i + 1]['offset'] if i + 1 < len(order) else file_size - data_start
        gap = end - t['offset']
        rows = 1
        for d in t['ne'][1:]: rows *= d
        row_bytes = None
        for pad in range(0, align):                       # the alignment padding is < align bytes
            if gap - pad > 0 and (gap - pad) % rows == 0:
                row_bytes = (gap - pad) // rows
                break
        t['gap'] = gap
        t['bytes'] = row_bytes * rows if row_bytes else gap
        t['row_bytes'] = row_bytes
        t['type'] = GGML_TYPES.get(t['type_id'], str(t['type_id']))
        t['bpw'] = 8.0 * t['bytes'] / max(1, prod(t['ne']))
    return order


def prod(xs):
    p = 1
    for x in xs: p *= x
    return p


def category(name):
    if re.search(r'\.ffn_(gate|up|down|gate_up)_exps\.', name): return 'routed experts'
    if re.search(r'\.ffn_gate_inp\.|\.exp_probs_b|\.ffn_gate_inp_b', name): return 'router'
    if '_shexp' in name or 'shared_expert' in name:      return 'shared experts'
    if name.startswith('token_embd'):                     return 'token embedding'
    if name.startswith('output'):                         return 'output head'
    if 'norm' in name:                                    return 'norms'
    return 'attention / ssm / other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--k', type=int, nargs='*', default=None, help='K_keep values to budget')
    ap.add_argument('--json', default=None, help='write the full layout here (input for prune_gguf.py)')
    a = ap.parse_args()

    version, kv, kv_types, tensors, align, header_end, data_start, file_size = read_gguf(a.model)
    order = annotate(tensors, align, data_start, file_size)
    arch = kv.get('general.architecture', '?')
    GiB, MiB = 1024 ** 3, 1024 ** 2

    print(f'file       : {a.model}')
    print(f'size       : {file_size:,} B ({file_size / 1e9:.2f} GB, {file_size / GiB:.2f} GiB)  GGUF v{version}, '
          f'{len(tensors)} tensors, {len(kv)} keys, alignment {align}, header {header_end:,} B')
    print(f'arch       : {arch}\n')

    print('== metadata (arrays longer than 64 summarised)')
    for k, v in kv.items():
        s = json.dumps(v, ensure_ascii=True)
        print(f'  {k:<52} [{kv_types[k]:>2}] {s[:110]}{"..." if len(s) > 110 else ""}')

    print('\n== tensor groups')
    groups = defaultdict(lambda: [0, 0, defaultdict(int)])
    for t in order:
        g = groups[category(t['name'])]
        g[0] += 1; g[1] += t['bytes']; g[2][t['type']] += t['bytes']
    for name, (n, b, types) in sorted(groups.items(), key=lambda x: -x[1][1]):
        tl = ', '.join(f'{k} {v / MiB:,.0f} MiB' for k, v in sorted(types.items(), key=lambda x: -x[1]))
        print(f'  {name:<26} {n:5d} tensors {b / MiB:10,.1f} MiB  ({100 * b / file_size:5.1f}%)  {tl}')

    print('\n== layer 0 and the last layers (shape ne0 x ne1 x ne2, type, bits/weight)')
    layers = sorted({int(m.group(1)) for t in order if (m := re.match(r'blk\.(\d+)\.', t['name']))})
    show = set(layers[:1] + layers[-2:])
    for t in sorted(order, key=lambda t: t['name']):
        m = re.match(r'blk\.(\d+)\.', t['name'])
        if (m and int(m.group(1)) in show) or not m:
            print(f"  {t['name']:<44} {' x '.join(map(str, t['ne'])):<22} {t['type']:<13} {t['bpw']:6.3f} bpw "
                  f"{t['bytes'] / MiB:9.2f} MiB")

    # ---- routed experts: per-expert slab layout and K_keep budget
    exps = [t for t in order if category(t['name']) == 'routed experts']
    router = [t for t in order if category(t['name']) == 'router']
    if not exps:
        print('\nno routed expert tensors found'); return
    n_exp = sorted({t['ne'][2] for t in exps if len(t['ne']) == 3})
    exp_layers = sorted({int(re.match(r'blk\.(\d+)\.', t['name']).group(1)) for t in exps})
    print(f'\n== routed experts: {len(exps)} tensors in {len(exp_layers)} layers '
          f'({exp_layers[0]}..{exp_layers[-1]}), experts per tensor: {n_exp}')
    bad = [t['name'] for t in exps if t['row_bytes'] is None or len(t['ne']) != 3]
    print(f'  row-size recovery: {"OK for all expert tensors" if not bad else "FAILED for " + ", ".join(bad[:5])}')
    slab = {t['name']: t['row_bytes'] * t['ne'][1] for t in exps if t['row_bytes']}
    per_expert_all = sum(slab.values())
    print(f'  one expert across all layers and roles: {per_expert_all / MiB:.2f} MiB; '
          f'all experts {sum(t["bytes"] for t in exps) / MiB:,.0f} MiB')
    for k in ('expert_count', 'expert_used_count', 'expert_shared_count', 'block_count', 'nextn_predict_layers'):
        key = f'{arch}.{k}'
        if key in kv: print(f'  {key} = {kv[key]}  (value type {kv_types[key]})')

    E = n_exp[-1]
    ks = a.k or [E, 192, 160, 144, 128, 112, 96, 80, 64]
    token_embd = sum(t['bytes'] for t in order if t['name'].startswith('token_embd'))
    print(f'\n== K_keep budget (uniform per layer; token_embd {token_embd / MiB:,.0f} MiB normally stays in host RAM)')
    print(f'  {"K_keep":>7} {"pruned":>7} {"file GB":>9} {"file GiB":>9} {"on GPU MiB":>11}')
    for k in ks:
        drop = (E - k) / E
        saved = sum(t['bytes'] for t in exps) * drop + sum(t['bytes'] for t in router if t['ne'][-1] == E) * drop
        new = file_size - saved
        print(f'  {k:>7} {100 * drop:6.1f}% {new / 1e9:9.2f} {new / GiB:9.2f} {(new - token_embd) / MiB:11,.0f}')

    if a.json:
        with open(a.json, 'w') as f:
            json.dump({'file': os.path.abspath(a.model), 'file_size': file_size, 'version': version,
                       'alignment': align, 'data_start': data_start, 'arch': arch,
                       'kv_types': kv_types, 'tensors': order}, f, indent=1)
        print(f'\nlayout written to {a.json}')


if __name__ == '__main__':
    main()

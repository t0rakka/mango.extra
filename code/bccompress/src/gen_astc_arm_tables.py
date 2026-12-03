#!/usr/bin/env python3
# Regenerates the astc-arm tables embedded in astc_arm_compute.cpp.
# Usage: python3 gen_astc_arm_tables.py  (run from src/)
import re
from pathlib import Path
import os
A = Path(os.environ.get('ASTCENC_SRC',
    Path(__file__).resolve().parents[4] / 'mango/source/external/astc'))

def strip_comments(s):
    s = re.sub(r'//[^\n]*', '', s)
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    return s

def extract_decl(text, name):
    i = text.find(name)
    assert i >= 0, name
    j = text.find('{', i)
    depth = 0; k = j
    while True:
        c = text[k]
        if c == '{': depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0: break
        k += 1
    return text[j:k+1]

def ints(s):
    return [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+', s)]

def groups(block, level=2):
    out = []; depth = 0; start = None
    for idx, c in enumerate(block):
        if c == '{':
            depth += 1
            if depth == level: start = idx
        elif c == '}':
            if depth == level: out.append(block[start:idx+1])
            depth -= 1
    return out

q = strip_comments((A/'astcenc_quantization.cpp').read_text())
cu = [ints(g) for g in groups(extract_decl(q, 'color_unquant_to_uquant_tables[17][512]'))]
cs = [ints(g) for g in groups(extract_decl(q, 'color_uquant_to_scrambled_pquant_tables[17][256]'))]
assert len(cu) == 17 and all(len(r) == 512 for r in cu)
assert len(cs) == 17 and all(len(r) == 256 for r in cs)

w = strip_comments((A/'astcenc_weight_quant_xfer_tables.cpp').read_text())
w = re.sub(r'(?<![A-Za-z0-9_])_(?![A-Za-z0-9_])', '0', w)
wt = groups(extract_decl(w, 'quant_and_xfer_tables[12]'))
assert len(wt) == 12
NL = [2,3,4,5,6,8,10,12,16,20,24,32]
wunq = []; wscr = []
for entry, n in zip(wt, NL):
    sub = groups(entry, 2)
    a = ints(sub[0]); b = ints(sub[1])
    assert len(a) == n and len(b) == n
    wunq.append(a + [0]*(32-n)); wscr.append(b + [0]*(32-n))
    print('levels', n, 'sym', all(a[k]+a[n-1-k]==64 for k in range(n)), a)

s = strip_comments((A/'astcenc_integer_sequence.cpp').read_text())
tri = ints(extract_decl(s, 'integer_of_trits[3][3][3][3][3]'))
qui = ints(extract_decl(s, 'integer_of_quints[5][5][5]'))
assert len(tri) == 243 and len(qui) == 125, (len(tri), len(qui))

pt = strip_comments((A/'astcenc_percentile_tables.cpp').read_text())
SIZES = [(4,4),(5,4),(5,5),(6,5),(6,6),(8,5),(8,6),(8,8),(10,5),(10,6),(10,8),(10,10),(12,10),(12,12)]
percentiles = []
for (bx, by) in SIZES:
    hdr = ints(extract_decl(pt, f'block_pcd_{bx}x{by} '))
    # dim_x, dim_y, count0, count1, difscale0, difscale1, init0, init1, (array names carry digits)
    counts, difs, inits = hdr[2:4], hdr[4:6], hdr[6:8]
    table = [10000] * 2048
    for i in range(2):
        items = ints(extract_decl(pt, f'percentile_arr_{bx}x{by}_{i}[{counts[i]}]'))
        assert len(items) == counts[i], (bx, by, i, len(items))
        acc = inits[i]
        for it in items:
            acc += (it >> 11) & 0x1F
            table[it & 0x7FF] = round(10000 * acc / difs[i])
    percentiles += table

def arr(name, data, ctype='u8', per=16):
    lines = ['        ' + ', '.join(str(v) for v in data[i:i+per]) + ',' for i in range(0, len(data), per)]
    return f'static const {ctype} {name}[{len(data)}] =\n{{\n' + '\n'.join(lines) + '\n};\n\n'

out = '// Generated from ARM astc-encoder tables (Apache-2.0). See info/LICENSE-ASTC.md.\n// Do not edit by hand.\n\n'
out += arr('kWeightUnquant', sum(wunq, []))
out += arr('kWeightScramble', sum(wscr, []))
out += arr('kColorUnquantToUquant', sum(cu, []))
out += arr('kColorUquantToScrambled', sum(cs, []))
out += arr('kIntegerOfTrits', tri)
out += arr('kIntegerOfQuints', qui)
out += arr('kModePercentile', percentiles, 'u16')
cpp = Path('astc_arm_compute.cpp')
text = cpp.read_text()
begin = '// BEGIN astc-arm-tables\n'
end = '// END astc-arm-tables\n'
if begin not in text or end not in text:
    raise SystemExit('astc_arm_compute.cpp is missing the astc-arm-tables markers')
pre, rest = text.split(begin, 1)
_, post = rest.split(end, 1)
cpp.write_text(pre + begin + out + end + post)
print('updated', cpp, len(out))

# -*- coding: utf-8 -*-
"""p62: 二轮全量审计 — HTML 与 XML 一并跑肽级活性句段."""
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
FETCH = os.path.join(B, 'lit_fetch')
AA = set('ACDEFGHIKLMNPQRSTVWY')
KW = re.compile(r'IC50|IC\s?50|SC50|EC50|hydroxyl|superoxide|scaveng|DPPH|'
                r'ABTS|FRAP', re.I)
# 排除非肽上下文的常见大写词
STOP = {'ORAC', 'TEAC', 'DNA', 'RNA', 'SDS', 'PAGE', 'HPLC', 'LCMS', 'MSMS',
        'TIC', 'ROS', 'GSH', 'VC)', 'BHT', 'TBA', 'MDA', 'SOD', 'CAT', 'ACE',
        'DPPH', 'ABTS', 'FRAP', 'IC50', 'IC', 'SC50', 'EC50', 'ELISA',
        'PCR', 'NMR', 'FTIR', 'TFA', 'ACN', 'BHA', 'TBHQ', 'AAPH', 'PVPP',
        'DWV', 'CVD', 'MTT', 'PBS', 'EDTA', 'SD', 'SE', 'MW', 'RT', 'HR'}


def strip_tags(html):
    html = re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', html, flags=re.S)
    txt = re.sub(r'<[^>]+>', ' ', html)
    for a, b in [('&nbsp;', ' '), ('&mu;', 'u'), ('&middot;', '·'),
                 ('&#160;', ' '), ('&amp;', '&'), ('&lt;', '<'),
                 ('&gt;', '>')]:
        txt = txt.replace(a, b)
    return re.sub(r'\s+', ' ', txt)


def seqtoks(s):
    out = []
    for w in re.findall(r'[A-Za-z]{2,25}', s):
        if w.isupper() and 2 <= len(w) <= 25 and all(c in AA for c in w) \
                and w not in STOP and not w.startswith('IC'):
            out.append(w)
    return out


out = []
files = [f for f in os.listdir(FETCH)
         if f.endswith(('.html', '.xml'))
         and os.path.getsize(os.path.join(FETCH, f)) > 100000]
for fn in sorted(files):
    path = os.path.join(FETCH, fn)
    if fn.endswith('.html'):
        with open(path, encoding='utf-8', errors='ignore') as f:
            txt = strip_tags(f.read())
    else:
        try:
            root = ET.parse(path).getroot()
            txt = ' '.join(re.sub(r'\s+', ' ',
                                  ''.join(p.itertext()))
                           for p in root.findall('.//body//p'))
        except Exception:
            continue
    hits = []
    for s in re.split(r'(?<=[.;])\s+', txt):
        if len(s) < 30 or not KW.search(s):
            continue
        tk = seqtoks(s)
        if tk and re.search(r'IC\s?50|IC50|SC50|EC50', s):
            hits.append(f'  seq: {sorted(set(tk))} | {s[:380]}')
    if hits:
        out.append(f'\n{"="*90}\n## {fn}  ({len(hits)} 句)\n')
        out.extend(h + '\n' for h in hits)
with open(os.path.join(FETCH, 'round2_sentence_audit.txt'), 'w',
          encoding='utf-8') as f:
    f.writelines(out)
print(f'审计 {len(files)} 文件, 有命中 {sum(1 for l in out if l.startswith("##"))} 篇'
      f' -> round2_sentence_audit.txt')

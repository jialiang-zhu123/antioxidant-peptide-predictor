# -*- coding: utf-8 -*-
"""p53: 肽级活性句段审计 (每句独立, 便于判读单位与数值归属)."""
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
FETCH = os.path.join(B, 'lit_fetch')
SEQ_RE = re.compile(r'\b[A-Z]{3,}(?:[A-Z]{2,30})?\b')
KW = re.compile(r'IC50|SC50|EC50|hydroxyl|superoxide|scaveng|DPPH|ABTS|FRAP',
                re.I)
AA = set('ACDEFGHIKLMNPQRSTVWY')

TARGETS = ['PMC10254627', 'PMC10670339', 'PMC13273142', 'PMC9054160',
           'PMC8965237', 'PMC13800269', 'PMC13565606', 'PMC13256294',
           'PMC7533037', 'PMC6949530']


def cell(el):
    return re.sub(r'\s+', ' ', ''.join(el.itertext())).strip()


out = []
for tag in TARGETS:
    path = os.path.join(FETCH, tag + '.xml')
    if not os.path.exists(path) or os.path.getsize(path) < 50000:
        continue
    root = ET.parse(path).getroot()
    doi_el = root.find('.//article-id[@pub-id-type="doi"]')
    doi = doi_el.text if doi_el is not None else tag
    out.append(f'\n{"="*90}\n## {tag}  {doi}\n')
    for p in root.findall('.//body//p'):
        t = cell(p)
        for s in re.split(r'(?<=[.;])\s+', t):
            if not KW.search(s) or len(s) < 30:
                continue
            # 含至少一个像肽数组的token: 全大写AA且长度>=3
            seqtok = [w for w in re.findall(r'[A-Za-z]+', s)
                      if len(w) >= 3 and all(c in AA for c in w)
                      and w.isupper()]
            if not seqtok:
                continue
            out.append(f'  - {s[:500]}\n')
with open(os.path.join(FETCH, 'sentence_audit.txt'), 'w',
          encoding='utf-8') as f:
    f.writelines(out)
print('done ->', 'lit_fetch/sentence_audit.txt', len(out), '行')

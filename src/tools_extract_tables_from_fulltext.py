# -*- coding: utf-8 -*-
"""p49: 解析全文 XML 表格, 抽取肽级候选行 (半自动, 输出审计明细).

规则:
  - 序列列: ^[ACDEFGHIKLMNPQRSTVWY]{2,30}$
  - 数值列: 表头含 DPPH/ABTS/FRAP/hydroxyl/superoxide/IC50/SC50/EC50 等关键词
  - 同一行配对; 输出所有表格全文供人工判读, 候选行单独存 CSV
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
FETCH = os.path.join(B, 'lit_fetch')
SEQ_RE = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]{2,30}$')
KW = ['dpph', 'abts', 'frap', 'hydroxyl', 'superoxide', 'oh radical',
      'o2', 'scavenging', 'ic50', 'sc50', 'ec50', 'orac', 'reducing']


def cell_text(el):
    return re.sub(r'\s+', ' ', ''.join(el.itertext())).strip()


def main():
    audit_lines = []
    cand = []
    for fn in sorted(os.listdir(FETCH)):
        if not fn.endswith('.xml'):
            continue
        path = os.path.join(FETCH, fn)
        if os.path.getsize(path) < 50000:
            continue
        try:
            root = ET.parse(path).getroot()
        except Exception as e:
            audit_lines.append(f'!! {fn} XML 解析失败: {e}\n')
            continue
        doi_el = root.find('.//article-id[@pub-id-type="doi"]')
        doi = doi_el.text if doi_el is not None else fn
        audit_lines.append(f'\n{"="*90}\n## {fn}  DOI={doi}\n')
        tables = root.findall('.//table-wrap')
        audit_lines.append(f'表格数: {len(tables)}\n')
        for tw in tables:
            tid = tw.get('id', '?')
            cap = tw.find('caption')
            cap_t = cell_text(cap) if cap is not None else ''
            audit_lines.append(f'\n--- 表 {tid}: {cap_t}\n')
            tbl = tw.find('.//table')
            if tbl is None:
                audit_lines.append('  (无 table 元素)\n')
                continue
            grid = []
            for tr in tbl.findall('.//tr'):
                row = [cell_text(td) for td in tr.findall('.//td') +
                       tr.findall('.//th')]
                grid.append(row)
            # 统一列数
            ncol = max((len(r) for r in grid), default=0)
            grid = [r + [''] * (ncol - len(r)) for r in grid]
            for r in grid:
                audit_lines.append('  | ' + ' | '.join(r) + '\n')
            # 候选抽取: 找序列列与数值列
            if not grid:
                continue
            hdr_kw = [any(k in (c.lower()) for c in grid[0] for k in KW)
                      for _ in [0]]  # 表头行是否含关键词
            for ci in range(ncol):
                col = [r[ci] for r in grid[1:]]
                seq_hits = sum(1 for v in col if SEQ_RE.match(v))
                if seq_hits >= 3:
                    audit_lines.append(
                        f'  >>> 序列列 col{ci} (命中{seq_hits})\n')
            # 候选行: 每个序列行, 找同行数值
            for r in grid:
                seqs = [(i, v) for i, v in enumerate(r) if SEQ_RE.match(v)]
                if not seqs:
                    continue
                si, seq = seqs[0]
                for ci, v in enumerate(r):
                    if ci == si or not v:
                        continue
                    try:
                        fv = float(re.sub(r'[^\d.]', '', v) or 'nan')
                    except ValueError:
                        continue
                    if fv != fv or fv <= 0:
                        continue
                    cand.append({'file': fn, 'doi': doi, 'table': tid,
                                 'caption': cap_t[:120], 'row': ' | '.join(r),
                                 'sequence': seq, 'col': ci, 'raw': v,
                                 'value': fv})
    with open(os.path.join(B, 'lit_fetch', 'tables_audit.txt'), 'w',
              encoding='utf-8') as f:
        f.writelines(audit_lines)
    import csv
    with open(os.path.join(B, 'lit_fetch', 'candidate_rows.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'doi', 'table', 'caption',
                                          'row', 'sequence', 'col', 'raw',
                                          'value'])
        w.writeheader()
        w.writerows(cand)
    print(f'审计文本: lit_fetch/tables_audit.txt ({len(audit_lines)} 段)')
    print(f'候选行: lit_fetch/candidate_rows.csv ({len(cand)} 行)')


if __name__ == '__main__':
    main()

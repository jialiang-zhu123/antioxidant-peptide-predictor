# -*- coding: utf-8 -*-
"""p55: 新增肽级数据 — 人工审计确认版 (含单位换算与溯源).

单位统一:
  DPPH/ABTS/HO/O2 -> uM IC50 (lower=stronger);  FRAP 本轮无新增
换算: value[uM] = value[mg/mL] / MW[g/mol] * 1e6  (MW = 残基和 + 18.0153)
     mM -> uM *1000;  uM 直录
"""
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
MWd = {'A': 71.0788, 'R': 156.1875, 'N': 114.1038, 'D': 115.0886,
       'C': 103.1388, 'E': 129.1155, 'Q': 128.1307, 'G': 57.0519,
       'H': 137.1411, 'I': 113.1594, 'L': 113.1594, 'K': 128.1741,
       'M': 131.1926, 'F': 147.1766, 'P': 97.1167, 'S': 87.0782,
       'T': 101.1051, 'W': 186.2132, 'Y': 163.1760, 'V': 99.1326}


def mw(seq):
    return sum(MWd[c] for c in seq) + 18.0153


def mg_to_um(v_mgml, seq):
    return round(v_mgml / mw(seq) * 1e6, 2)


R = []  # endpoint, doi, sequence, value_uM, raw, unit_raw, source_note


def add(ep, doi, seq, raw, scale, note, mw_lit=None):
    """scale: 'mg/mL' | 'mM' | 'uM'; mw_lit: 文献给定分子量(可选)."""
    if scale == 'mg/mL':
        v = mg_to_um(raw, seq) if mw_lit is None else mg_to_um_lit(raw, mw_lit)
    elif scale == 'mM':
        v = round(raw * 1000, 1)
    else:
        v = raw
    R.append({'endpoint': ep, 'paper': doi, 'doi': doi, 'sequence': seq,
              'length': len(seq), 'value': v, 'raw_value': raw,
              'unit_raw': scale,
              'unit': 'uM IC50 (lower=stronger)', 'role': 'train',
              'source': note})


# --- 1) 10.3390/metabo14060298 表1 (Baijiu/酱渣寡肽, 6肽x3终点, mg/mL) ---
doi = '10.3390/metabo14060298'
tab = {  # seq: (DPPH, ABTS, HO) mg/mL
    'LPF': (2.68, 3.90, 4.05), 'LYP': (5.91, 8.56, 3.85),
    'VLPF': (3.94, 0.53, 5.45), 'VGFC': (0.51, 0.53, 0.89),
    'PLF': (9.48, 8.50, 3.99), 'FTF': (1.32, 3.17, 4.41)}
for s, (d, a, h) in tab.items():
    add('DPPH', doi, s, d, 'mg/mL', 'Table1 DPPH IC50')
    add('ABTS', doi, s, a, 'mg/mL', 'Table1 ABTS IC50')
    add('HO', doi, s, h, 'mg/mL', 'Table1 hydroxyl IC50')

# --- 2) 10.3389/fnut.2022.971419 表T4 (龙须菜, ABTS mg/mL) ---
doi = '10.3389/fnut.2022.971419'
for s, v in [('LSPGEL', 5.35), ('VYFDR', 1.21), ('PGPTY', 0.24)]:
    add('ABTS', doi, s, v, 'mg/mL', 'Table4 ABTS IC50')

# --- 3) 10.3390/antiox13030378 (藏红花, ABTS mg/mL, 正文) ---
doi = '10.3390/antiox13030378'
for s, v in [('DGGSDYLGK', 0.2930), ('VDPYFNK', 0.1657)]:
    add('ABTS', doi, s, v, 'mg/mL', 'text ABTS IC50')

# --- 4) 10.3390/antiox15111481 (黄芪籽, 2肽x4终点, mg/mL, 正文) ---
doi = '10.3390/antiox15111481'
for s, (d, a, h, o) in {'FAVGG': (0.1989, 0.7872, 0.5918, 1.665),
                        'YLGPG': (0.1809, 0.5609, 0.4693, 1.163)}.items():
    add('DPPH', doi, s, d, 'mg/mL', 'text DPPH IC50')
    add('ABTS', doi, s, a, 'mg/mL', 'text ABTS IC50')
    add('HO', doi, s, h, 'mg/mL', 'text hydroxyl IC50')
    add('O2', doi, s, o, 'mg/mL', 'text superoxide IC50')

# --- 5) 10.1039/d0ra02644a (牦牛酪蛋白 RELEEL, 羟+超氧, mg/mL, 正文) ---
doi = '10.1039/d0ra02644a'
add('HO', doi, 'RELEEL', 0.69, 'mg/mL', 'text hydroxyl IC50')
add('O2', doi, 'RELEEL', 0.52, 'mg/mL', 'text superoxide IC50')

# --- 6) 10.1016/j.fochx.2026.104070 (鲢鱼骨胶原, 7肽 DPPH mM) ---
doi = '10.1016/j.fochx.2026.104070'
for s, v in {'AEDVN': 0.89, 'EDDR': 2.59, 'AEG': 28.64, 'EDG': 6.01,
             'EEG': 9.26, 'DEY': 2.29, 'DVEL': 1.40}.items():
    add('DPPH', doi, s, v, 'mM', 'Fig6 DPPH IC50 (mM)')

# --- 7) 10.3389/fnut.2022.848289 (鸭肝, 3肽 ABTS uM 直录) ---
doi = '10.3389/fnut.2022.848289'
for s, v in {'HLDYYLGK': 29.13, 'DTYIRQPW': 36.23, 'MYPGIAD': 26.40}.items():
    add('ABTS', doi, s, v, 'uM', 'text ABTS IC50')

# --- 8) 10.3390/molecules28072952 (豌豆, 补羟/超氧; DPPH/ABTS 已在训练库勿重复) ---
doi = '10.3390/molecules28072952'
add('HO', doi, 'EEHLCFR', 2.796, 'mg/mL', 'Table hydroxyl IC50')
add('O2', doi, 'EEHLCFR', 1.247, 'mg/mL', 'Table superoxide IC50')
add('O2', doi, 'YLVN', 1.357, 'mg/mL', 'Table superoxide IC50')

# --- 9) 10.3390/foods14244220 (红毛菜, Table3, IC50 ug/mL->uM) ---
doi = '10.3390/foods14244220'


def ug_to_um(v_ugml, mwlit):
    """ug/mL + 文献给定MW -> uM."""
    return round(v_ugml * 1e-3 / mwlit * 1e6, 2)


add('ABTS', doi, 'VLPYAK', ug_to_um(7.02, 690.4182), 'uM',
    'Table3 ABTS IC50 (7.02 ug/mL, MW 690.42)')
add('DPPH', doi, 'YPCW', ug_to_um(20.95, 625.2562), 'uM',
    'Table3 DPPH IC50 (20.95 ug/mL, MW 625.26)')
add('ABTS', doi, 'YPCW', ug_to_um(2.52, 625.2562), 'uM',
    'Table3 ABTS IC50 (2.52 ug/mL, MW 625.26)')
add('ABTS', doi, 'NKLSSY', ug_to_um(5.40, 712.3862), 'uM',
    'Table3 ABTS IC50 (5.40 ug/mL, MW 712.39)')
add('ABTS', doi, 'GYPYK', ug_to_um(4.13, 669.3251), 'uM',
    'Table3 ABTS IC50 (4.13 ug/mL, MW 669.33)')

# --- 10) 10.3390/molecules23010094 (水母生殖腺 Ser-Tyr, uM 直录) ---
doi = '10.3390/molecules23010094'
add('DPPH', doi, 'SY', 84.623, 'uM', 'Table4 DPPH IC50')
add('HO', doi, 'SY', 1177.632, 'uM', 'Table4 hydroxyl IC50')
add('O2', doi, 'SY', 456.663, 'uM', 'Table4 superoxide IC50')

# --- 11) 10.3390/molecules24101946 (太平洋鲱 P1/P2, mg/mL) ---
doi = '10.3390/molecules24101946'
add('HO', doi, 'LHDELT', 4.57, 'mg/mL', 'Table4 hydroxyl IC50 (P1)')
add('DPPH', doi, 'LHDELT', 5.14, 'mg/mL', 'Table4 DPPH IC50 (P1)')
add('HO', doi, 'KEEKFE', 3.78, 'mg/mL', 'Table4 hydroxyl IC50 (P2)')
add('DPPH', doi, 'KEEKFE', 4.37, 'mg/mL', 'Table4 DPPH IC50 (P2)')

# --- 12) 10.3390/molecules24163004 (裂壶藻 PYK, DPPH mg/mL) ---
doi = '10.3390/molecules24163004'
add('DPPH', doi, 'PYK', 0.12, 'mg/mL', 'text DPPH IC50')

# --- 13) 10.3390/antiox14111314 (牛肺 GP9/FG6/WG6, DPPH+ABTS mg/mL) ---
doi = '10.3390/antiox14111314'


def mg_to_um_lit(v_mgml, mwlit):
    """1 mg/mL = 1 g/L -> uM = v / MW * 1e6 (无需 1e-3)."""
    return round(v_mgml / mwlit * 1e6, 2)


add('DPPH', doi, 'GPPPAPPLP', 3.37, 'mg/mL',
    'Fig7G DPPH IC50 (3.37 mg/mL, MW 842.0)', mw_lit=842.00)
add('ABTS', doi, 'GPPPAPPLP', 4.47, 'mg/mL',
    'Fig7G ABTS IC50 (4.47 mg/mL, MW 842.0)', mw_lit=842.00)
add('DPPH', doi, 'FYGWPG', 2.73, 'mg/mL',
    'Fig7G DPPH IC50 (2.73 mg/mL, MW 725.8)', mw_lit=725.80)
add('ABTS', doi, 'FYGWPG', 3.53, 'mg/mL',
    'Fig7G ABTS IC50 (3.53 mg/mL, MW 725.8)', mw_lit=725.80)
add('DPPH', doi, 'WGPPGG', 5.23, 'mg/mL',
    'Fig7G DPPH IC50 (5.23 mg/mL, MW 569.6)', mw_lit=569.62)
add('ABTS', doi, 'WGPPGG', 7.60, 'mg/mL',
    'Fig7G ABTS IC50 (7.60 mg/mL, MW 569.6)', mw_lit=569.62)

# --- 14) 10.3390/molecules24244562 (藜麦麸, 3肽 羟自由基 uM 直录) ---
doi = '10.3390/molecules24244562'
add('HO', doi, 'RGQVIYVL', 61.69, 'uM', 'text hydroxyl IC50')
add('HO', doi, 'ASPKPSSA', 76.47, 'uM', 'text hydroxyl IC50')
add('HO', doi, 'QFLLAGR', 117.46, 'uM', 'text hydroxyl IC50')

# --- 15) 10.1371/journal.pone.0200021 (紫苏籽, YL/FY 二肽) ---
doi = '10.1371/journal.pone.0200021'
add('ABTS', doi, 'YL', ug_to_um(3.71, mw('YL')), 'uM',
    'text ABTS IC50 (3.71 ug/mL)')
add('ABTS', doi, 'FY', ug_to_um(7.23, mw('FY')), 'uM',
    'text ABTS IC50 (7.23 ug/mL)')
add('HO', doi, 'FY', 0.41, 'mg/mL', 'text hydroxyl IC50')

# --- 16) 10.1016/j.jfda.2015.11.010 (鸵鸟蛋白 WG-9=WESLSRLLG, DPPH ug/mL; ABTS/羟/超氧仅给130-160范围不可拆分) ---
doi = '10.1016/j.jfda.2015.11.010'
add('DPPH', doi, 'WESLSRLLG', ug_to_um(15.0, 1060.22), 'uM',
    'text DPPH IC50 (15 ug/mL, MW 1060.22)')

# --- 17) 10.1002/fsn3.3058 (牡蛎, 5肽x3终点, Table2 ug/mL, 浏览器通道取得) ---
doi = '10.1002/fsn3.3058'
for s, (d, h, o) in {
        'AWVDY': (27.50, 44.00, 18.00), 'MSFRFY': (50.75, 89.75, 16.5),
        'EPLRY': (28.25, 36.50, 16.5), 'RKPPWPP': (166.75, 303.75, 84.00),
        'YAKRCFR': (21.75, 18.75, 11.00)}.items():
    add('DPPH', doi, s, ug_to_um(d, mw(s)), 'uM',
        f'Table2 DPPH IC50 ({d} ug/mL)')
    add('HO', doi, s, ug_to_um(h, mw(s)), 'uM',
        f'Table2 hydroxyl IC50 ({h} ug/mL)')
    add('O2', doi, s, ug_to_um(o, mw(s)), 'uM',
        f'Table2 superoxide IC50 ({o} ug/mL)')

# --- 18) 10.1039/c9ra04665h (鲣鱼骨胶原, 单肽 mM, 浏览器通道取得) ---
doi = '10.1039/c9ra04665h'
add('DPPH', doi, 'SSGPPVPGPMGPMGPR', 3149.0, 'uM', 'text DPPH IC50 3.149 mM')
add('O2', doi, 'SSGPPVPGPMGPMGPR', 3803.0, 'uM',
    'text superoxide IC50 3.803 mM')
add('ABTS', doi, 'SSGPPVPGPMGPMGPR', 9489.0, 'uM',
    'text ABTS IC50 9.489 mM')

# --- 19) 10.5851/kosfa.2024.e45 (牛血, 9肽 ABTS mg/mL; 其FRAP为IC50型方向相反故弃; 浏览器通道取得) ---
doi = '10.5851/kosfa.2024.e45'
for s, v in {'IAWGK': 0.28, 'VDLL': 0.46, 'MTTPNK': 0.65, 'MPLVR': 1.20,
             'KIII': 1.24, 'LPQL': 1.28, 'TVIL': 1.34, 'DFPGLQ': 2.42,
             'VEDVK': 4.21}.items():
    add('ABTS', doi, s, v, 'mg/mL', 'Table2 ABTS IC50')

# --- 20) 10.3390/antiox15111491 (珍珠 Nacrein-LP20=GENGHK HGCRVKKAKHLSRI, uM 直录) ---
doi = '10.3390/antiox15111491'
add('DPPH', doi, 'GENGHK HGCRVKKAKHLSRI'.replace(' ', ''), 25.70, 'uM',
    'Fig4 DPPH IC50 25.70 uM')
add('ABTS', doi, 'GENGHK HGCRVKKAKHLSRI'.replace(' ', ''), 52.62, 'uM',
    'Fig4 ABTS IC50 52.62 uM')
add('HO', doi, 'GENGHK HGCRVKKAKHLSRI'.replace(' ', ''), 36.79, 'uM',
    'Fig4 hydroxyl IC50 36.79 uM')

# --- 21) 10.3390/foods14071209 (鲍鱼, Table5 ABTS EC50 mg/mL, 原创研究) ---
doi = '10.3390/foods14071209'
for s, v in {'SYPPLGRF': 0.17, 'WGDHGW': 0.14, 'SSYPPLGRF': 0.16,
             'WPNRPP': 0.18, 'WSDRIPF': 0.23, 'GWDKFWPE': 0.42,
             'PDRPW': 0.12, 'FYDHIF': 1.08}.items():
    add('ABTS', doi, s, v, 'mg/mL', 'Table5 ABTS EC50')

# --- 22) 10.1038/s41598-020-78319-w (AnOxPePred平台, 10条实验验证肽, Table2 DPPH mg/mL) ---
doi = '10.1038/s41598-020-78319-w'
for s, v in {'VPFYFEHGPHI': 16.32, 'HWYD': 2.24, 'VWYA': 7.03,
             'MLWQYKPK': 6.73, 'EHHNSPGYYDG': 90.83, 'YWTMWK': 14.13,
             'ENNRPFAAANEIVPFYFEHGPHIFNS': 38.87,
             'LIYPTGCTTCCTGYKGCYYFGKNGKFVCEG': 15.37,
             'QSDSDYSSSGPLGVPDPSDLL': 37.00,
             'NNKWVPCLEFETEHGFVYREHH': 5.47}.items():
    add('DPPH', doi, s, v, 'mg/mL', 'Table2 DPPH IC50 (实验验证)')

df = pd.DataFrame(R)
out = os.path.join(B, 'lit_fetch', 'curated_new_rows.csv')
df.to_csv(out, index=False, encoding='utf-8-sig')
print(df.to_string())
print('\n行数:', len(df), ' 篇数:', df.doi.nunique())
print('各终点:', df.groupby('endpoint').size().to_dict())
print('-> ', out)

#!/usr/bin/env python3
"""
Bengaluru ward-level heat analysis, 2024-2025  (one script, start to finish)
Author: Vikhyat Rao

WHAT THIS SCRIPT DOES
  1. Reads the ward statistics exported by the Google Earth Engine script
     (Bengaluru_Heat_2024_2025_GEE.js), the 2025 ward boundaries (GeoJSON) and
     the BBMP tree census (GeoJSON of points).
  2. Cleans and derives variables (seasonal LST change, NDVI change, water change).
  3. Describes the data and measures how each variable relates to heat
     (correlation, regression).
  4. Tests for spatial clustering: Moran's I, Getis-Ord Gi*, Local Moran's I.
  5. Joins the tree census to the wards and compares it with satellite greenness.
  6. Writes: one results CSV, figures, LaTeX tables and numbers.json (every
     number quoted in the paper comes from this script).

RUN
  python3 analysis_2024_25.py --csv Bengaluru_Wards_Heat_2024_2025.csv \
      --wards 2025Wards.geojson --census bbmp_tree_census_july_2026.geojson \
      --outdir results

NOTES
  * Night-time light (VIIRS) is not used: the Earth Engine product did not
    cover 2024-25, and it added little beyond built-up area in the earlier version.
  * Spatial neighbours are "queen contiguity": two wards are neighbours if their
    boundaries touch, even at a single corner.
  * Random numbers are seeded (42), so the permutation tests repeat exactly.
"""
import argparse, json, os, collections
import numpy as np, pandas as pd
from math import erf
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm, LogNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.path import Path

ap = argparse.ArgumentParser()
ap.add_argument('--csv', default='/mnt/user-data/uploads/Bengaluru_Wards_Heat_2024_2025.csv')
ap.add_argument('--wards', default='/mnt/user-data/uploads/2025Wards.geojson')
ap.add_argument('--census', default='/mnt/user-data/uploads/bbmp_tree_census_july_2026.geojson')
ap.add_argument('--outdir', default='/mnt/user-data/outputs/analysis_2024_25')
args = ap.parse_args()
FIG = os.path.join(args.outdir, 'figs'); TAB = os.path.join(args.outdir, 'tables')
for d in (args.outdir, FIG, TAB): os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(42)
S = {}                      # every number quoted in the paper

# ---------------------------------------------------------------------------
# 1. WARDS: names, corporations, polygons, neighbours
# ---------------------------------------------------------------------------
gj = json.load(open(args.wards))
names = [f['properties']['ward_name'] for f in gj['features']]
corp = [f['properties']['Corporation'] for f in gj['features']]
polys = []
for f in gj['features']:
    g = f['geometry']
    polys.append([g['coordinates']] if g['type'] == 'Polygon' else g['coordinates'])
n = len(names); assert n == 369 and len(set(names)) == n

vmap = collections.defaultdict(set)
for i, pl in enumerate(polys):
    for poly in pl:
        for ring in poly:
            for pt in ring:
                vmap[(round(pt[0], 5), round(pt[1], 5))].add(i)
nb = [set() for _ in range(n)]
for s in vmap.values():
    if len(s) > 1:
        for i in s: nb[i] |= s - {i}
nb = [sorted(x) for x in nb]
W = np.zeros((n, n))
for i, js in enumerate(nb):
    for j in js: W[i, j] = 1
Wr = W / W.sum(1, keepdims=True)
S['n_links'] = int(W.sum() / 2); S['mean_neighbours'] = W.sum(1).mean()
S['min_neighbours'] = int(W.sum(1).min()); S['max_neighbours'] = int(W.sum(1).max())
assert W.sum(1).min() > 0, 'island ward found'

# ---------------------------------------------------------------------------
# 2. WARD TABLE FROM GOOGLE EARTH ENGINE + DERIVED VARIABLES
# ---------------------------------------------------------------------------
df = pd.read_csv(args.csv)
df = df.drop(columns=[c for c in ['Corporation', 'VIIRS_Mean_Radiance'] if c in df.columns])
order = pd.DataFrame({'ward_name': names, 'Corporation': corp})
df = order.merge(df, on='ward_name', how='left')
assert len(df) == n and df.Summer_LST_C.notna().all(), 'ward mismatch with the CSV'
df['LST_Diff_C'] = df.PostMonsoon_LST_C - df.Summer_LST_C
df['NDVI_Change'] = df.PostMonsoon_NDVI - df.Summer_NDVI
df['Water_Change_pp'] = df.PostMonsoon_Water_Pct - df.Summer_Water_Pct
df['LST_coverage'] = df.Summer_LST_npx / (df.Area_sqkm * 1e6 / 900)
S['total_area'] = df.Area_sqkm.sum(); S['cells_30m'] = df.Area_sqkm.sum() * 1e6 / 900
S['min_coverage'] = df.LST_coverage.min(); S['max_coverage'] = df.LST_coverage.max()
for c in ['West', 'North', 'South', 'Central', 'East']: S[f'nw_{c}'] = int((df.Corporation == c).sum())

# ---------------------------------------------------------------------------
# 3. TREE CENSUS -> counts per ward
# ---------------------------------------------------------------------------
def read_census(path):
    lon, lat, tid, nm = [], [], [], []
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip().rstrip(',')
            if not line.startswith('{"type": "Feature"'): continue
            o = json.loads(line); c = o['geometry']['coordinates']; p = o['properties']
            lon.append(c[0]); lat.append(c[1]); tid.append(p.get('KGISTreeID')); nm.append(p.get('TreeName'))
    if len(lon) < 1000:                       # file not one-feature-per-line: parse whole file
        g = json.load(open(path)); lon, lat, tid, nm = [], [], [], []
        for o in g['features']:
            c = o['geometry']['coordinates']; p = o['properties']
            lon.append(c[0]); lat.append(c[1]); tid.append(p.get('KGISTreeID')); nm.append(p.get('TreeName'))
    return pd.DataFrame({'lon': lon, 'lat': lat, 'KGISTreeID': tid, 'TreeName': nm})

cen = read_census(args.census); S['census_raw'] = len(cen)
dup = cen.KGISTreeID.notna() & cen.KGISTreeID.duplicated()
S['census_dup'] = int(dup.sum()); cen = cen[~dup].reset_index(drop=True)
X, Y = cen.lon.values, cen.lat.values
wid = np.full(len(cen), -1)
for i, pl in enumerate(polys):               # point-in-polygon, bounding box first
    for poly in pl:
        ring = np.array([[p[0], p[1]] for p in poly[0]]); x0, y0 = ring.min(0); x1, y1 = ring.max(0)
        idx = np.where((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1))[0]
        if len(idx):
            inside = Path(ring).contains_points(np.column_stack([X[idx], Y[idx]]))
            wid[idx[inside]] = i
S['census_in_wards'] = int((wid >= 0).sum()); S['census_outside'] = int((wid < 0).sum())
cen['ward_name'] = [names[i] if i >= 0 else None for i in wid]
cnt = cen.groupby('ward_name').size().rename('Census_Trees')
df = df.merge(cnt, on='ward_name', how='left'); df['Census_Trees'] = df.Census_Trees.fillna(0)
df['Census_Density_perkm2'] = df.Census_Trees / df.Area_sqkm
df['has_census'] = df.Census_Trees > 0
S['census_species'] = int(cen.TreeName.nunique())
S['census_others_share'] = (cen.TreeName == 'Others').mean() * 100

# ---------------------------------------------------------------------------
# 4. DESCRIPTIVE STATISTICS AND RELATIONSHIPS
# ---------------------------------------------------------------------------
def f2(x, d=2):
    s = f'{abs(x):.{d}f}'
    return ('$-$' + s) if x < 0 and float(s) != 0 else s

desc_rows = [('Summer LST (\\si{\\celsius})', 'Summer_LST_C', 2), ('Post-monsoon LST (\\si{\\celsius})', 'PostMonsoon_LST_C', 2),
             ('$\\Delta$LST, post-monsoon $-$ summer (\\si{\\celsius})', 'LST_Diff_C', 2),
             ('Summer NDVI', 'Summer_NDVI', 3), ('Post-monsoon NDVI', 'PostMonsoon_NDVI', 3), ('$\\Delta$NDVI', 'NDVI_Change', 3),
             ('Built-up, WorldCover 2021 (\\%)', 'BuiltUp_WC2021_Pct', 1), ('Built-up, Dynamic World (\\%)', 'BuiltUp_DW_Pct', 1),
             ('Tree cover, WorldCover 2021 (\\%)', 'Tree_WC2021_Pct', 1), ('Tree cover, Dynamic World (\\%)', 'Tree_DW_Pct', 1),
             ('Summer water (\\%)', 'Summer_Water_Pct', 2), ('Post-monsoon water (\\%)', 'PostMonsoon_Water_Pct', 2),
             ('Water change (percentage points)', 'Water_Change_pp', 2), ('Ward area (km$^2$)', 'Area_sqkm', 2),
             ('Census trees per km$^2$', 'Census_Density_perkm2', 0)]
L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Variable & $n$ & Mean & SD & Min & Median & Max \\\\', '\\midrule']
for lab, c, d in desc_rows:
    s = df[c]; L.append(f'{lab} & {len(s)} & {f2(s.mean(), d)} & {f2(s.std(), d)} & {f2(s.min(), d)} & {f2(s.median(), d)} & {f2(s.max(), d)} \\\\')
open(os.path.join(TAB, 'desc.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))
for k, c in [('sum', 'Summer_LST_C'), ('post', 'PostMonsoon_LST_C'), ('diff', 'LST_Diff_C'), ('sndvi', 'Summer_NDVI'), ('pndvi', 'PostMonsoon_NDVI')]:
    S[f'{k}_mean'] = df[c].mean(); S[f'{k}_sd'] = df[c].std(); S[f'{k}_min'] = df[c].min(); S[f'{k}_max'] = df[c].max()
S['lst_season_r'] = df.Summer_LST_C.corr(df.PostMonsoon_LST_C)

resp = [('Summer LST', 'Summer_LST_C'), ('Post-monsoon LST', 'PostMonsoon_LST_C'), ('$\\Delta$LST', 'LST_Diff_C')]
pred = [('Built-up, WorldCover', 'BuiltUp_WC2021_Pct'), ('Built-up, Dynamic World', 'BuiltUp_DW_Pct'),
        ('Tree cover, WorldCover', 'Tree_WC2021_Pct'), ('Tree cover, Dynamic World', 'Tree_DW_Pct'),
        ('Summer NDVI', 'Summer_NDVI'), ('Post-monsoon NDVI', 'PostMonsoon_NDVI'), ('$\\Delta$NDVI', 'NDVI_Change'),
        ('Summer water', 'Summer_Water_Pct'), ('Post-monsoon water', 'PostMonsoon_Water_Pct'),
        ('Water change', 'Water_Change_pp'), ('Ward area', 'Area_sqkm')]
L = ['\\begin{tabular}{l' + 'rr' * len(resp) + '}', '\\toprule', '& ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{r[0]}}}' for r in resp) + ' \\\\',
     ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(resp))),
     'Predictor & ' + ' & '.join('$r$ & $\\rho$' for _ in resp) + ' \\\\', '\\midrule']
for pl, pc in pred:
    cells = []
    for rl, rc in resp:
        r = stats.pearsonr(df[pc], df[rc])[0]; rho = stats.spearmanr(df[pc], df[rc])[0]
        S[f'r_{rc}_{pc}'] = r; S[f'rho_{rc}_{pc}'] = rho; cells += [f2(r), f2(rho)]
    L.append(pl + ' & ' + ' & '.join(cells) + ' \\\\')
open(os.path.join(TAB, 'corr.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))

def ols(y, xs):
    Xm = np.column_stack([np.ones(n)] + [df[c].values for c in xs]); b = np.linalg.lstsq(Xm, df[y].values, rcond=None)[0]
    r2 = 1 - ((df[y] - Xm @ b) ** 2).sum() / ((df[y] - df[y].mean()) ** 2).sum(); return r2, b
for y, xs, key in [('Summer_LST_C', ['BuiltUp_WC2021_Pct'], 'sum_built'), ('Summer_LST_C', ['BuiltUp_DW_Pct'], 'sum_builtdw'),
                   ('Summer_LST_C', ['Summer_NDVI'], 'sum_ndvi'), ('Summer_LST_C', ['BuiltUp_WC2021_Pct', 'Summer_NDVI'], 'sum_bn'),
                   ('Summer_LST_C', ['BuiltUp_WC2021_Pct', 'Summer_NDVI', 'Summer_Water_Pct'], 'sum_bnw'),
                   ('PostMonsoon_LST_C', ['BuiltUp_WC2021_Pct'], 'post_built'), ('PostMonsoon_LST_C', ['BuiltUp_DW_Pct'], 'post_builtdw'),
                   ('PostMonsoon_LST_C', ['PostMonsoon_NDVI'], 'post_ndvi'), ('PostMonsoon_LST_C', ['BuiltUp_WC2021_Pct', 'PostMonsoon_NDVI'], 'post_bn'),
                   ('PostMonsoon_LST_C', ['BuiltUp_WC2021_Pct', 'PostMonsoon_NDVI', 'PostMonsoon_Water_Pct'], 'post_bnw'),
                   ('LST_Diff_C', ['BuiltUp_WC2021_Pct'], 'diff_built'), ('LST_Diff_C', ['NDVI_Change'], 'diff_ndvi'),
                   ('LST_Diff_C', ['BuiltUp_WC2021_Pct', 'NDVI_Change'], 'diff_bn')]:
    r2, b = ols(y, xs); S[f'R2_{key}'] = r2; S[f'b_{key}'] = b.tolist()
for y, x, key in [('Summer_LST_C', 'BuiltUp_WC2021_Pct', 'sum_built'), ('PostMonsoon_LST_C', 'BuiltUp_WC2021_Pct', 'post_built'),
                  ('LST_Diff_C', 'BuiltUp_WC2021_Pct', 'diff_built'), ('LST_Diff_C', 'NDVI_Change', 'diff_ndvi'),
                  ('Summer_LST_C', 'Summer_NDVI', 'sum_ndvi'), ('PostMonsoon_LST_C', 'PostMonsoon_NDVI', 'post_ndvi')]:
    r = stats.linregress(df[x], df[y]); S[f'slope_{key}'] = r.slope; S[f'r_{key}'] = r.rvalue
    S[f'resid_sd_{key}'] = float((df[y] - (r.intercept + r.slope * df[x])).std(ddof=2))
S['r_ndvi_built'] = df.Summer_NDVI.corr(df.BuiltUp_WC2021_Pct)
S['r_area_built'] = df.Area_sqkm.corr(df.BuiltUp_WC2021_Pct)
models = [('Summer LST', [('Built-up (WorldCover)', 'sum_built'), ('Built-up (Dynamic World)', 'sum_builtdw'), ('Summer NDVI', 'sum_ndvi'),
                          ('Built-up + NDVI', 'sum_bn'), ('Built-up + NDVI + water', 'sum_bnw')]),
          ('Post-monsoon LST', [('Built-up (WorldCover)', 'post_built'), ('Built-up (Dynamic World)', 'post_builtdw'), ('Post-monsoon NDVI', 'post_ndvi'),
                                ('Built-up + NDVI', 'post_bn'), ('Built-up + NDVI + water', 'post_bnw')]),
          ('$\\Delta$LST', [('Built-up (WorldCover)', 'diff_built'), ('$\\Delta$NDVI', 'diff_ndvi'), ('Built-up + $\\Delta$NDVI', 'diff_bn')])]
L = ['\\begin{tabular}{llr}', '\\toprule', 'Response & Predictors & $R^2$ \\\\', '\\midrule']
for ri, (rname, rows) in enumerate(models):
    for j, (lab, key) in enumerate(rows): L.append(f'{rname if j == 0 else ""} & {lab} & {S["R2_" + key]:.2f} \\\\')
    if ri < len(models) - 1: L.append('\\midrule')
open(os.path.join(TAB, 'models.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))

# land-cover sources compared
S['r_built_src'] = df.BuiltUp_DW_Pct.corr(df.BuiltUp_WC2021_Pct); S['r_tree_src'] = df.Tree_DW_Pct.corr(df.Tree_WC2021_Pct)
S['r_water_src_s'] = df.Summer_Water_Pct.corr(df.Water_DW_Pct); S['r_water_src_p'] = df.PostMonsoon_Water_Pct.corr(df.Water_DW_Pct)
S['r_ndvi_treewc'] = df.Summer_NDVI.corr(df.Tree_WC2021_Pct); S['r_ndvi_treedw'] = df.Summer_NDVI.corr(df.Tree_DW_Pct)
for k, c in [('built_wc', 'BuiltUp_WC2021_Pct'), ('built_dw', 'BuiltUp_DW_Pct'), ('tree_wc', 'Tree_WC2021_Pct'), ('tree_dw', 'Tree_DW_Pct')]:
    S[f'mean_{k}'] = df[c].mean()
L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Land cover & Source & Mean (\\%) & \\shortstack{$r$ with\\\\other source} & \\shortstack{$r$ with\\\\summer NDVI} & \\shortstack{$r$ with\\\\summer LST} & \\shortstack{$r$ with\\\\post-mon.\\ LST} \\\\', '\\midrule']
for lab, a, b, rs in [('Built-up', 'BuiltUp_WC2021_Pct', 'BuiltUp_DW_Pct', S['r_built_src']), ('Tree cover', 'Tree_WC2021_Pct', 'Tree_DW_Pct', S['r_tree_src'])]:
    for src, c in [('WorldCover 2021', a), ('Dynamic World', b)]:
        L.append(f'{lab if src.startswith("World") else ""} & {src} & {df[c].mean():.1f} & {f2(rs) if src.startswith("World") else ""} & {f2(df[c].corr(df.Summer_NDVI))} & {f2(df[c].corr(df.Summer_LST_C))} & {f2(df[c].corr(df.PostMonsoon_LST_C))} \\\\')
    L.append('\\midrule') if lab == 'Built-up' else None
open(os.path.join(TAB, 'lcsrc.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))

# water
ws, wp = df.Summer_Water_Pct > 0, df.PostMonsoon_Water_Pct > 0
S['water_sum_n'] = int(ws.sum()); S['water_post_n'] = int(wp.sum()); S['water_none_n'] = int(((~ws) & (~wp)).sum())
S['water_gt1_n'] = int((df.Summer_Water_Pct > 1).sum()); S['water_median_among'] = df[ws].Summer_Water_Pct.median()
S['water_up_n'] = int((df.Water_Change_pp > 0.001).sum()); S['water_down_n'] = int((df.Water_Change_pp < -0.001).sum())
chg = df.Water_Change_pp.abs() > 0.001; S['water_chg_n'] = int(chg.sum())
for key, sub, x, y in [('ws', ws, 'Summer_Water_Pct', 'Summer_LST_C'), ('wp', wp, 'PostMonsoon_Water_Pct', 'PostMonsoon_LST_C'), ('wc', chg, 'Water_Change_pp', 'LST_Diff_C')]:
    d = df[sub]; r = stats.linregress(d[x], d[y]); S[f'{key}_r'] = r.rvalue; S[f'{key}_p'] = r.pvalue; S[f'{key}_rho'] = stats.spearmanr(d[x], d[y])[0]
    S[f'{key}_rho_p'] = stats.spearmanr(d[x], d[y])[1]; S[f'{key}_slope10'] = r.slope * 10; S[f'{key}_n'] = len(d)
top = df.nlargest(3, 'Summer_Water_Pct'); S['water_top'] = [(r.ward_name, r.Summer_Water_Pct) for r in top.itertuples()]

# ---------------------------------------------------------------------------
# 5. SPATIAL STATISTICS
# ---------------------------------------------------------------------------
def moran(x, perms=9999):
    z = x - x.mean(); I = (z @ Wr @ z) / (z @ z); sims = np.empty(perms)
    for k in range(perms):
        zp = rng.permutation(z); sims[k] = (zp @ Wr @ zp) / (z @ z)
    p = (1 + (np.abs(sims - sims.mean()) >= abs(I - sims.mean())).sum()) / (perms + 1); return I, p
mv = [('Summer LST', 'Summer_LST_C'), ('Post-monsoon LST', 'PostMonsoon_LST_C'), ('$\\Delta$LST', 'LST_Diff_C'), ('Summer NDVI', 'Summer_NDVI'),
      ('Post-monsoon NDVI', 'PostMonsoon_NDVI'), ('$\\Delta$NDVI', 'NDVI_Change'), ('Built-up (WorldCover)', 'BuiltUp_WC2021_Pct'),
      ('Tree cover (WorldCover)', 'Tree_WC2021_Pct'), ('Summer water', 'Summer_Water_Pct'), ('Census trees per km$^2$', 'Census_Density_perkm2')]
L = ['\\begin{tabular}{lrr}', '\\toprule', "Variable & Moran's $I$ & Permutation $p$ \\\\", '\\midrule']
for lab, c in mv:
    I, p = moran(df[c].values.astype(float)); S[f'moran_{c}'] = I; S[f'moran_p_{c}'] = p
    L.append(f'{lab} & {I:.3f} & {"$<$0.001" if p < 0.001 else f"{p:.3f}"} \\\\')
open(os.path.join(TAB, 'moran.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))

Ws = W + np.eye(n)
def gistar(x):
    xb = x.mean(); s = np.sqrt((x ** 2).mean() - xb ** 2); Wi = Ws.sum(1); S1 = (Ws ** 2).sum(1)
    return (Ws @ x - xb * Wi) / (s * np.sqrt((n * S1 - Wi ** 2) / (n - 1)))
def lisa(x, perms=999):
    z = (x - x.mean()) / x.std(); lag = Wr @ z; Ii = z * lag; p = np.empty(n)
    for i in range(n):
        others = np.delete(np.arange(n), i); k = len(nb[i]); sims = np.empty(perms)
        for s in range(perms):
            sims[s] = z[i] * z[rng.choice(others, k, replace=False)].mean()
        p[i] = (1 + (sims >= Ii[i]).sum()) / (perms + 1) if Ii[i] > 0 else (1 + (sims <= Ii[i]).sum()) / (perms + 1)
    q = np.where((z > 0) & (lag > 0), 'High-High', np.where((z < 0) & (lag < 0), 'Low-Low', np.where((z > 0) & (lag < 0), 'High-Low', 'Low-High')))
    return np.where(p < 0.05, q, 'Not significant')
out = df[['ward_name', 'Corporation']].copy()
for v, s in [('Summer_LST_C', 'summer'), ('PostMonsoon_LST_C', 'post'), ('LST_Diff_C', 'diff')]:
    x = df[v].values.astype(float); z = gistar(x); out[f'Gi_z_{s}'] = z
    out[f'Gi_class_{s}'] = np.where(z >= 2.576, 'Hot spot 99%', np.where(z >= 1.96, 'Hot spot 95%', np.where(z <= -2.576, 'Cold spot 99%', np.where(z <= -1.96, 'Cold spot 95%', 'Not significant'))))
    if s in ('summer', 'post'): out[f'LISA_{s}'] = lisa(x)
classes = ['Hot spot 99%', 'Hot spot 95%', 'Not significant', 'Cold spot 95%', 'Cold spot 99%']
L = ['\\begin{tabular}{lrrr}', '\\toprule', 'Gi$^*$ class & Summer LST & Post-monsoon LST & $\\Delta$LST \\\\', '\\midrule']
for c in classes:
    L.append(c.replace('%', '\\%') + ' & ' + ' & '.join(str(int((out[f'Gi_class_{s}'] == c).sum())) for s in ['summer', 'post', 'diff']) + ' \\\\')
    for s in ['summer', 'post', 'diff']: S[f'gi_{s}_{c}'] = int((out[f'Gi_class_{s}'] == c).sum())
open(os.path.join(TAB, 'gi.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))
for s in ['summer', 'post', 'diff']:
    S[f'hot_{s}'] = int((out[f'Gi_z_{s}'] >= 1.96).sum()); S[f'cold_{s}'] = int((out[f'Gi_z_{s}'] <= -1.96).sum())
lcl = ['High-High', 'High-Low', 'Low-High', 'Low-Low', 'Not significant']
L = ['\\begin{tabular}{lrr}', '\\toprule', "Local Moran's $I$ class ($p<0.05$) & Summer LST & Post-monsoon LST \\\\", '\\midrule']
for c in lcl:
    L.append(c + ' & ' + ' & '.join(str(int((out[f'LISA_{s}'] == c).sum())) for s in ['summer', 'post']) + ' \\\\')
    for s in ['summer', 'post']: S[f'lisa_{s}_{c}'] = int((out[f'LISA_{s}'] == c).sum())
open(os.path.join(TAB, 'lisa.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))
hs = (out.Gi_z_summer >= 1.96); hp = (out.Gi_z_post >= 1.96); out['persistent'] = hs & hp
S['persist_n'] = int(out.persistent.sum()); S['hot_summer_only'] = int((hs & ~hp).sum()); S['hot_post_only'] = int((hp & ~hs).sum())
m = out.merge(df[['ward_name', 'Summer_LST_C', 'PostMonsoon_LST_C', 'BuiltUp_WC2021_Pct', 'Summer_NDVI', 'Area_sqkm']], on='ward_name')
P = m[m.persistent].sort_values('Gi_z_post', ascending=False)
S['persist_corp'] = P.Corporation.value_counts().to_dict()
S['persist_built'] = P.BuiltUp_WC2021_Pct.mean(); S['persist_ndvi'] = P.Summer_NDVI.mean(); S['persist_area'] = P.Area_sqkm.mean()
S['persist_sum'] = P.Summer_LST_C.mean(); S['persist_post'] = P.PostMonsoon_LST_C.mean()
S['city_built'] = df.BuiltUp_WC2021_Pct.mean(); S['city_ndvi'] = df.Summer_NDVI.mean(); S['city_area'] = df.Area_sqkm.mean()
S['persist_top'] = P.head(8).ward_name.tolist()
tx = lambda s: s.replace('&', '\\&').replace('_', '\\_')
L = ['\\begin{longtable}{llrrrrr}', '\\toprule', 'Ward & Corp. & \\shortstack{Summer\\\\LST} & \\shortstack{Post-mon.\\\\LST} & \\shortstack{Built-up\\\\(\\%)} & \\shortstack{$z$\\\\summer} & \\shortstack{$z$\\\\post-mon.} \\\\', '\\midrule', '\\endhead']
for r in P.itertuples():
    L.append(f'{tx(r.ward_name)} & {r.Corporation} & {r.Summer_LST_C:.2f} & {r.PostMonsoon_LST_C:.2f} & {r.BuiltUp_WC2021_Pct:.1f} & {r.Gi_z_summer:.2f} & {r.Gi_z_post:.2f} \\\\')
open(os.path.join(TAB, 'persist.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{longtable}']))
cs = df.groupby('Corporation').agg(n=('ward_name', 'size'), su=('Summer_LST_C', 'mean'), po=('PostMonsoon_LST_C', 'mean'), d=('LST_Diff_C', 'mean'),
                                   b=('BuiltUp_WC2021_Pct', 'mean'), nd=('Summer_NDVI', 'mean'))
cs['hs'] = out.groupby('Corporation').apply(lambda x: (x.Gi_z_summer >= 1.96).sum()); cs['hp'] = out.groupby('Corporation').apply(lambda x: (x.Gi_z_post >= 1.96).sum())
cs['both'] = out.groupby('Corporation').persistent.sum()
L = ['\\begin{tabular}{lrrrrrrrr}', '\\toprule', 'Corporation & Wards & \\shortstack{Summer\\\\LST} & \\shortstack{Post-mon.\\\\LST} & $\\Delta$LST & \\shortstack{Built-up\\\\(\\%)} & \\shortstack{Hot\\\\summer} & \\shortstack{Hot\\\\post-mon.} & Both \\\\', '\\midrule']
for k in ['Central', 'East', 'North', 'South', 'West']:
    r = cs.loc[k]; L.append(f'{k} & {int(r.n)} & {r.su:.2f} & {r.po:.2f} & {f2(r.d)} & {r.b:.1f} & {int(r.hs)} & {int(r.hp)} & {int(r.both)} \\\\')
    S[f'corp_hs_{k}'] = int(r.hs); S[f'corp_hp_{k}'] = int(r.hp); S[f'corp_both_{k}'] = int(r.both); S[f'corp_built_{k}'] = r.b
open(os.path.join(TAB, 'corp.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))

# ---------------------------------------------------------------------------
# 6. TREE CENSUS vs SATELLITE
# ---------------------------------------------------------------------------
hc = df.has_census
S['census_wards_with'] = int(hc.sum()); S['census_wards_zero'] = int((~hc).sum())
S['census_zero_area'] = df[~hc].Area_sqkm.sum(); S['census_zero_area_share'] = S['census_zero_area'] / S['total_area'] * 100
S['census_zero_built'] = df[~hc].BuiltUp_WC2021_Pct.mean(); S['census_with_built'] = df[hc].BuiltUp_WC2021_Pct.mean()
S['census_zero_sum'] = df[~hc].Summer_LST_C.mean(); S['census_with_sum'] = df[hc].Summer_LST_C.mean()
S['census_r_treewc'] = df[hc].Census_Density_perkm2.corr(df[hc].Tree_WC2021_Pct); S['census_r_ndvi'] = df[hc].Census_Density_perkm2.corr(df[hc].Summer_NDVI)
S['census_rho_treewc'] = df[hc].Census_Density_perkm2.corr(df[hc].Tree_WC2021_Pct, method='spearman')
S['census_rho_ndvi'] = df[hc].Census_Density_perkm2.corr(df[hc].Summer_NDVI, method='spearman')
S['census_greenest_zero'] = df[~hc].nlargest(4, 'Summer_NDVI').ward_name.tolist()
gz = df[~hc].nlargest(4, 'Summer_NDVI'); S['census_greenest_zero_ndvi'] = gz.Summer_NDVI.tolist()
df['tree_area_km2'] = df.Tree_WC2021_Pct / 100 * df.Area_sqkm
S['wc_tree_area_total'] = df.tree_area_km2.sum(); S['wc_tree_area_zero'] = df[~hc].tree_area_km2.sum()
L = ['\\begin{tabular}{lrrrr}', '\\toprule', 'Corporation & Wards & With census trees & Without & Census trees \\\\', '\\midrule']
for k in ['Central', 'East', 'North', 'South', 'West']:
    d = df[df.Corporation == k]; L.append(f'{k} & {len(d)} & {int(d.has_census.sum())} & {int((~d.has_census).sum())} & {int(d.Census_Trees.sum()):,} \\\\'.replace(',', '{,}'))
    S[f'census_zero_{k}'] = int((~d.has_census).sum())
L.append(f'\\midrule All wards & {n} & {S["census_wards_with"]} & {S["census_wards_zero"]} & {int(df.Census_Trees.sum()):,} \\\\'.replace(',', '{,}'))
open(os.path.join(TAB, 'census.tex'), 'w').write('\n'.join(L + ['\\bottomrule', '\\end{tabular}']))
gp_ = df[hc].nlargest(60, 'tree_area_km2'); S['census_gap_examples'] = df[hc & (df.Tree_WC2021_Pct > 40)].sort_values('Census_Density_perkm2').head(4).ward_name.tolist()

# ---------------------------------------------------------------------------
# 7. FIGURES (ward-level maps from the CSV + boundaries)
# ---------------------------------------------------------------------------
verts = []; owner = []
for i, pl in enumerate(polys):
    for poly in pl: verts.append(np.array([[p[0], p[1]] for p in poly[0]])); owner.append(i)
owner = np.array(owner); asp = 1 / np.cos(np.radians(12.97)); allv = np.vstack(verts)
lstcm = LinearSegmentedColormap.from_list('lst', ['#313695', '#4575b4', '#74add1', '#fdae61', '#f46d43', '#d73027', '#a50026'])
plt.rcParams['font.size'] = 8
def draw(ax, colors, title):
    ax.add_collection(PolyCollection(verts, facecolors=[colors[o] for o in owner], edgecolors='white', linewidths=0.15))
    ax.set_xlim(allv[:, 0].min() - .01, allv[:, 0].max() + .01); ax.set_ylim(allv[:, 1].min() - .01, allv[:, 1].max() + .01)
    ax.set_aspect(asp); ax.axis('off'); ax.set_title(title, fontsize=8.5)
def cont(ax, vals, cmap, norm, title, label):
    draw(ax, cmap(norm(np.asarray(vals, float))), title)
    c = plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal', fraction=0.045, pad=0.02, shrink=0.85)
    c.set_label(label, fontsize=7); c.ax.tick_params(labelsize=6.5)
def panels(nc, nr=1, w=3.6, h=3.9): f, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr)); return f, np.atleast_1d(axs).ravel()
def save(f, name, bottom=None):
    f.tight_layout(); 
    if bottom: f.subplots_adjust(bottom=bottom)
    f.savefig(os.path.join(FIG, name), dpi=220, facecolor='white', bbox_inches='tight', pad_inches=0.1); plt.close(f)

f, ax = panels(3); nrm = Normalize(30, 42)
cont(ax[0], df.Summer_LST_C, lstcm, nrm, 'Summer LST (Mar–May)', '°C'); cont(ax[1], df.PostMonsoon_LST_C, lstcm, nrm, 'Post-monsoon LST (Oct–Nov)', '°C')
cont(ax[2], df.LST_Diff_C, plt.cm.PuBu_r, Normalize(-8.5, -2.5), 'LST change (post-monsoon $-$ summer)'.replace('$-$', '-'), '°C (more negative = more cooling)')
save(f, 'fig01_lst_maps.png')
f, ax = panels(3)
cont(ax[0], df.Summer_NDVI, plt.cm.YlGn, Normalize(0.05, 0.5), 'Summer NDVI', 'NDVI'); cont(ax[1], df.PostMonsoon_NDVI, plt.cm.YlGn, Normalize(0.05, 0.6), 'Post-monsoon NDVI', 'NDVI')
cont(ax[2], df.NDVI_Change, plt.cm.BrBG, TwoSlopeNorm(0, -0.06, 0.24), 'NDVI change (post-monsoon - summer)', 'NDVI change')
save(f, 'fig02_greenness_maps.png')
f, ax = panels(2, 2, 3.7, 4.0)
cont(ax[0], df.BuiltUp_WC2021_Pct, plt.cm.Greys, Normalize(20, 100), 'Built-up, WorldCover 2021', '% of ward'); cont(ax[1], df.BuiltUp_DW_Pct, plt.cm.Greys, Normalize(40, 100), 'Built-up, Dynamic World 2024-25', '% of ward')
cont(ax[2], df.Tree_WC2021_Pct, plt.cm.Greens, Normalize(0, 60), 'Tree cover, WorldCover 2021', '% of ward'); cont(ax[3], df.Tree_DW_Pct, plt.cm.Greens, Normalize(0, 40), 'Tree cover, Dynamic World 2024-25', '% of ward')
save(f, 'fig03_landcover_maps.png')
f, ax = panels(3); pn = PowerNorm(0.5, 0, 15)
cont(ax[0], df.Summer_Water_Pct, plt.cm.Blues, pn, 'Summer water (MNDWI > 0.1)', '% of ward'); cont(ax[1], df.PostMonsoon_Water_Pct, plt.cm.Blues, pn, 'Post-monsoon water (MNDWI > 0.1)', '% of ward')
cont(ax[2], df.Water_Change_pp, plt.cm.PuOr_r, TwoSlopeNorm(0, -2.5, 9), 'Water change (post-monsoon - summer)', 'percentage points')
save(f, 'fig04_water_maps.png')
gc = {'Hot spot 99%': '#b2182b', 'Hot spot 95%': '#ef8a62', 'Not significant': '#eeeeee', 'Cold spot 95%': '#67a9cf', 'Cold spot 99%': '#2166ac'}
f, ax = panels(3)
for a, k, t in zip(ax, ['Gi_class_summer', 'Gi_class_post', 'Gi_class_diff'], ['Summer LST', 'Post-monsoon LST', 'LST change']): draw(a, [gc[v] for v in out[k]], t)
f.legend(handles=[Patch(color=c, label=l) for l, c in gc.items()], loc='lower center', ncol=5, frameon=False, fontsize=7.5); save(f, 'fig05_gistar_maps.png', 0.1)
lc = {'High-High': '#d7191c', 'High-Low': '#fdae61', 'Not significant': '#eeeeee', 'Low-High': '#abd9e9', 'Low-Low': '#2c7bb6'}
f, ax = panels(2, 1, 3.9, 4.0)
for a, k, t in zip(ax, ['LISA_summer', 'LISA_post'], ['Summer LST', 'Post-monsoon LST']): draw(a, [lc[v] for v in out[k]], t)
f.legend(handles=[Patch(color=c, label=l) for l, c in lc.items()], loc='lower center', ncol=5, frameon=False, fontsize=7.5); save(f, 'fig06_local_morans_maps.png', 0.1)
lab = np.where(hs & hp, 'Both seasons', np.where(hs, 'Summer only', np.where(hp, 'Post-monsoon only', 'Neither')))
pc = {'Neither': '#eeeeee', 'Summer only': '#fdd49e', 'Post-monsoon only': '#fc8d59', 'Both seasons': '#990000'}
f, ax = panels(1, 1, 5.2, 5.2); draw(ax[0], [pc[v] for v in lab], '')
f.legend(handles=[Patch(color=c, label=f'{l} ({(lab == l).sum()})') for l, c in pc.items()], loc='lower center', ncol=4, frameon=False, fontsize=8); save(f, 'fig07_persistent_hotspots.png', 0.08)
def sc(a, x, y, xl, yl, c, sub=None):
    d = df if sub is None else df[sub]; r = stats.linregress(d[x], d[y]); a.scatter(d[x], d[y], s=9, alpha=.55, color=c, edgecolor='none')
    xs = np.array([d[x].min(), d[x].max()]); a.plot(xs, r.intercept + r.slope * xs, 'k', lw=1.5); a.set_xlabel(xl); a.set_ylabel(yl)
    a.text(0.03, 0.96, f'r = {r.rvalue:.2f}   R² = {r.rvalue ** 2:.2f}', transform=a.transAxes, va='top', fontsize=7.5, bbox=dict(fc='white', ec='#ccc')); a.spines[['top', 'right']].set_visible(False)
f, axs = plt.subplots(2, 3, figsize=(10.4, 6.4)); ax = axs.ravel()
sc(ax[0], 'BuiltUp_WC2021_Pct', 'Summer_LST_C', 'Built-up (%)', 'Summer LST (°C)', '#d95f02'); ax[0].set_title('(a) Summer LST vs built-up', fontsize=9)
sc(ax[1], 'Summer_NDVI', 'Summer_LST_C', 'Summer NDVI', 'Summer LST (°C)', '#d95f02'); ax[1].set_title('(b) Summer LST vs greenness', fontsize=9)
sc(ax[2], 'NDVI_Change', 'LST_Diff_C', 'NDVI change after monsoon', 'LST change after monsoon (°C)', '#1b7837'); ax[2].set_title('(c) Seasonal cooling vs seasonal greening', fontsize=9)
sc(ax[3], 'BuiltUp_WC2021_Pct', 'PostMonsoon_LST_C', 'Built-up (%)', 'Post-monsoon LST (°C)', '#1b7837'); ax[3].set_title('(d) Post-monsoon LST vs built-up', fontsize=9)
sc(ax[4], 'PostMonsoon_NDVI', 'PostMonsoon_LST_C', 'Post-monsoon NDVI', 'Post-monsoon LST (°C)', '#1b7837'); ax[4].set_title('(e) Post-monsoon LST vs greenness', fontsize=9)
sc(ax[5], 'BuiltUp_WC2021_Pct', 'Summer_NDVI', 'Built-up (%)', 'Summer NDVI', '#7570b3'); ax[5].set_title('(f) Greenness vs built-up', fontsize=9)
save(f, 'fig08_scatter_drivers.png')
f, ax = plt.subplots(1, 3, figsize=(10.4, 3.5))
for a, x, y, sub, t, c in [(ax[0], 'Summer_Water_Pct', 'Summer_LST_C', ws, f'(a) Summer water vs summer LST\n({int(ws.sum())} wards with water)', '#2b8cbe'),
                           (ax[1], 'PostMonsoon_Water_Pct', 'PostMonsoon_LST_C', wp, f'(b) Post-monsoon water vs LST\n({int(wp.sum())} wards)', '#2b8cbe'),
                           (ax[2], 'Water_Change_pp', 'LST_Diff_C', chg, f'(c) Water change vs LST change\n({int(chg.sum())} wards)', '#31a354')]:
    sc(a, x, y, {'Summer_Water_Pct': 'Summer water (%)', 'PostMonsoon_Water_Pct': 'Post-monsoon water (%)', 'Water_Change_pp': 'Water change (pp)'}[x],
       {'Summer_LST_C': 'Summer LST (°C)', 'PostMonsoon_LST_C': 'Post-monsoon LST (°C)', 'LST_Diff_C': 'LST change (°C)'}[y], c, sub=sub); a.set_title(t, fontsize=8.5)
save(f, 'fig09_water_scatter.png')
f, ax = panels(3, 1, 3.6, 3.9)
colors = [plt.cm.YlGnBu(LogNorm(30, 10000)(max(d, 30))) if d > 0 else (0.85, 0.85, 0.85, 1) for d in df.Census_Density_perkm2]
draw(ax[0], colors, 'Census trees per km² (log scale)\ngrey = no census trees in ward')
c = plt.colorbar(mpl.cm.ScalarMappable(norm=LogNorm(30, 10000), cmap=plt.cm.YlGnBu), ax=ax[0], orientation='horizontal', fraction=0.045, pad=0.02, shrink=0.85); c.set_label('trees per km²', fontsize=7); c.ax.tick_params(labelsize=6.5)
cont(ax[1], df.Tree_WC2021_Pct, plt.cm.Greens, Normalize(0, 60), 'Satellite tree cover (WorldCover 2021)', '% of ward')
sc(ax[2], 'Tree_WC2021_Pct', 'Census_Density_perkm2', 'Satellite tree cover (% of ward)', 'Census trees per km²', '#31a354', sub=hc); ax[2].set_title(f'Census density vs satellite tree cover\n({int(hc.sum())} wards with census trees)', fontsize=8.5)
save(f, 'fig10_tree_census_vs_satellite.png')

# ---------------------------------------------------------------------------
# 8. SAVE RESULTS
# ---------------------------------------------------------------------------
res = df.merge(out.drop(columns=['Corporation']), on='ward_name').rename(columns={'persistent': 'persistent_hotspot_summer_and_postmonsoon'})
res.drop(columns=['tree_area_km2']).to_csv(os.path.join(args.outdir, 'ward_results_2024_25.csv'), index=False)
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(clean(S), open(os.path.join(args.outdir, 'numbers.json'), 'w'), indent=1)
print('Done. Wards:', n, '| persistent hot spots:', S['persist_n'], '| outputs in', args.outdir)

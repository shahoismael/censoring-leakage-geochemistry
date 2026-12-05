"""
E0d - Does larger spatial blocking catch censoring leakage?
Paper 1, companion to 02b_simulate_spatial_blocking.py (E0c).

E0c used one block size (25, 2.5 field length scales). Its blocked split drew
whole blocks from all three surveys, so every survey sat on both sides of the
split. This experiment sweeps the block size from 10 to 75, three quarters of a
survey region (side 100). A block of 100 aligned with the regions would be one
whole survey, which is leave-one-survey-out itself, so the sweep stops below it.

Data generation is imported unchanged from 02b, with the same seeds, so the
block size 25 arm reproduces E0c's blocked score exactly (checked in the
summary when E0c_raw_runs.csv is present).

Per repetition, for each block size b:
  blocking_recovers_b = pooled random R2 - blocked R2 at size b
Censoring-attributable part per size:
  [median recovery at disparity 0.95] - [median recovery at disparity 0.00],
  compared with the inflation censoring adds over the same contrast.

Outputs (to ../05-results/, new names; nothing from E0b or E0c is touched)
  E0d_partial_runs.csv   append-only checkpoint (resume source)
  E0d_raw_runs.csv       every repetition
  E0d_by_block_size.csv  medians and bootstrap 95% intervals per disparity and size
  E0d_summary.txt        verdict

Usage (PowerShell, from 04-codes)
  python 02c_simulate_block_size_sweep.py --smoke      wiring check, about 1 min
  python 02c_simulate_block_size_sweep.py              full run, resumes if interrupted
"""

import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'sim02b', os.path.join(HERE, '02b_simulate_spatial_blocking.py'))
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)

CFG = dict(sim.CFG)
CFG.update(
    disparity=[0.0, 0.5, 0.95],
    block_sizes=[10.0, 25.0, 50.0, 75.0],    # survey region side is 100
    outdir=os.path.join(HERE, '..', '05-results'),
)

CHECKPOINT_NAME = 'E0d_partial_runs.csv'


def size_key(b):
    return f'b{int(b)}'


def columns(cfg):
    cols = ['rep', 'disparity', 'r2_pooled', 'r2_loso', 'inflation', 'censor_rate']
    for b in cfg['block_sizes']:
        cols += [f'r2_blocked_{size_key(b)}', f'recovers_{size_key(b)}',
                 f'test_rows_{size_key(b)}', f'test_surveys_{size_key(b)}']
    return cols


def one_run(rep, disparity, cfg):
    """Same random-number sequence as sim.one_run up to and including the
    E0c blocked split, so the size-25 arm reproduces E0c."""
    rng = np.random.default_rng(cfg['seed'] + rep * 1000 + int(round(disparity * 100)))
    d, k, n, L = cfg['n_elements'], cfg['n_surveys'], cfg['n_per_survey'], cfg['region_size']

    S = np.repeat(np.arange(k), n)
    coords = rng.uniform(0, L, size=(n * k, 2))
    coords[:, 0] += S * L

    pool = sim.make_population(rng, coords, d, cfg)
    X, M = [], []
    for s in range(k):
        conc = pool[S == s]
        extra = 0.0 if s == 0 else disparity * (s / max(k - 1, 1))
        lods = sim.lods_for(pool, cfg['base_censor'], extra, rng, d)
        sub, mask = sim.apply_lods(conc, lods)
        X.append(sub); M.append(mask)
    X = np.log(np.vstack(X)); M = np.vstack(M)

    t = cfg['target_element']
    feat = np.delete(X, t, axis=1)
    y = X[:, t]

    def fit_score(tr, te):
        m = HistGradientBoostingRegressor(max_iter=120, random_state=0).fit(feat[tr], y[tr])
        return r2_score(y[te], m.predict(feat[te]))

    # E0c's within-survey control draws, replayed without fitting, so the
    # random sequence matches E0c exactly
    blocks25 = sim.block_ids(coords, 25.0)
    i0 = np.where(S == 0)[0]
    n_te0 = len(i0) // 5
    rng.permutation(i0)
    sim.blocked_split(blocks25[i0], n_te0, rng)

    tr = np.where(S != k - 1)[0]; te = np.where(S == k - 1)[0]
    r2_loso = fit_score(tr, te)
    perm = rng.permutation(len(S))
    r2_pooled = fit_score(perm[:len(tr)], perm[len(tr):len(tr) + len(te)])

    row = dict(rep=rep, disparity=disparity, r2_pooled=r2_pooled, r2_loso=r2_loso,
               inflation=r2_pooled - r2_loso, censor_rate=float(M.mean()))
    for b in cfg['block_sizes']:
        if b == 25.0:
            split_rng = rng                       # the E0c draw itself
        else:
            split_rng = np.random.default_rng(
                cfg['seed'] + 7919 + rep * 1000 + int(round(disparity * 100)) * 10 + int(b))
        blocks = sim.block_ids(coords, b)
        trb, teb = sim.blocked_split(blocks, len(te), split_rng)
        r2b = fit_score(trb, teb)
        key = size_key(b)
        row[f'r2_blocked_{key}'] = r2b
        row[f'recovers_{key}'] = r2_pooled - r2b
        row[f'test_rows_{key}'] = int(len(teb))
        row[f'test_surveys_{key}'] = int(len(np.unique(S[teb])))
    return row


# ------------------------------------------------------------- checkpoint
def load_checkpoint(path, cols):
    if not os.path.exists(path):
        return [], set()
    try:
        done = pd.read_csv(path, float_precision='round_trip')
    except Exception:
        return [], set()
    if done.empty or not set(cols).issubset(done.columns):
        return [], set()
    done = done.drop_duplicates(subset=['disparity', 'rep'], keep='last')
    rows = done[cols].to_dict('records')
    return rows, {(round(float(r['disparity']), 2), int(r['rep'])) for r in rows}


def append_checkpoint(path, row, cols):
    header = not os.path.exists(path) or os.path.getsize(path) == 0
    pd.DataFrame([row], columns=cols).to_csv(
        path, mode='a', header=header, index=False, float_format='%.17g')


def format_eta(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        return '--:--'
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f'{h:d}:{m:02d}:{s:02d}' if h else f'{m:d}:{s:02d}'


# ------------------------------------------------------------- summarise
def summarise(raw, cfg):
    rng = np.random.default_rng(cfg['seed'] + 13)
    B = cfg['bootstrap_draws']

    def med_ci(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        m = np.median(rng.choice(x, size=(B, len(x))), axis=1)
        return np.median(x), np.percentile(m, 2.5), np.percentile(m, 97.5)

    def diff_ci(a0, a1):
        a0 = np.asarray(a0, float); a1 = np.asarray(a1, float)
        d = (np.median(rng.choice(a1, size=(B, len(a1))), axis=1)
             - np.median(rng.choice(a0, size=(B, len(a0))), axis=1))
        return np.median(a1) - np.median(a0), np.percentile(d, 2.5), np.percentile(d, 97.5)

    rows = []
    for disp, g in raw.groupby('disparity'):
        for b in cfg['block_sizes']:
            k = size_key(b)
            m, lo, hi = med_ci(g[f'recovers_{k}'])
            i, ilo, ihi = med_ci(g['inflation'])
            rows.append(dict(disparity=disp, block_size=b, n_reps=len(g),
                             recovers=m, recovers_lo=lo, recovers_hi=hi,
                             inflation=i, inflation_lo=ilo, inflation_hi=ihi,
                             share_of_gap_pct=100 * m / i if i > 0 else np.nan,
                             median_test_surveys=float(np.median(g[f'test_surveys_{k}'])),
                             median_test_rows=float(np.median(g[f'test_rows_{k}']))))
    table = pd.DataFrame(rows)

    lo_d, hi_d = min(cfg['disparity']), max(cfg['disparity'])
    g0 = raw[raw.disparity == lo_d]; g1 = raw[raw.disparity == hi_d]
    added, a_lo, a_hi = diff_ci(g0.inflation, g1.inflation)
    contrast = []
    for b in cfg['block_sizes']:
        k = size_key(b)
        c, c_lo, c_hi = diff_ci(g0[f'recovers_{k}'], g1[f'recovers_{k}'])
        contrast.append(dict(block_size=b, caught=c, caught_lo=c_lo, caught_hi=c_hi,
                             share_pct=100 * c / added if added > 0 else np.nan))
    return table, (added, a_lo, a_hi), pd.DataFrame(contrast)


def reproduction_check(raw, cfg):
    path = os.path.join(cfg['outdir'], 'E0c_raw_runs.csv')
    if not os.path.exists(path):
        return 'E0c_raw_runs.csv not found; reproduction of E0c not checked.'
    e0c = pd.read_csv(path, float_precision='round_trip')
    m = raw.merge(e0c[['rep', 'disparity', 'r2_blocked', 'r2_pooled', 'r2_loso']],
                  on=['rep', 'disparity'], suffixes=('', '_e0c'))
    if m.empty:
        return 'No overlapping repetitions with E0c.'
    dev = max(np.abs(m['r2_blocked_b25'] - m['r2_blocked']).max(),
              np.abs(m['r2_pooled'] - m['r2_pooled_e0c']).max(),
              np.abs(m['r2_loso'] - m['r2_loso_e0c']).max())
    return (f'Reproduction of E0c on {len(m)} shared repetitions: largest absolute '
            f'difference in pooled, LOSO and size-25 blocked R2 = {dev:.2e} '
            f'({"PASS" if dev < 1e-6 else "FAIL"}; tolerance 1e-6, multithreaded '
            f'gradient boosting differs in the last digits between runs).')


def finish(rows, cfg):
    cols = columns(cfg)
    raw = pd.DataFrame(rows, columns=cols).sort_values(['disparity', 'rep'])
    raw.to_csv(os.path.join(cfg['outdir'], 'E0d_raw_runs.csv'), index=False, float_format='%.10g')
    table, added, contrast = summarise(raw, cfg)
    table.to_csv(os.path.join(cfg['outdir'], 'E0d_by_block_size.csv'), index=False,
                 float_format='%.10g')

    lines = [f'E0d block-size sweep',
             f'generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
             'config: ' + json.dumps({k: v for k, v in cfg.items() if k != 'outdir'}),
             f'repetitions: {len(raw)}', '',
             reproduction_check(raw, cfg), '',
             'Medians over repetitions, bootstrap 95% interval on the median.', '',
             'BLOCKING RECOVERY BY DISPARITY AND BLOCK SIZE (pooled minus blocked R2)']
    for _, r in table.iterrows():
        lines.append(f'  disparity {r.disparity:.2f}  block {r.block_size:5.0f}  '
                     f'{r.recovers:+.3f} [{r.recovers_lo:+.3f}, {r.recovers_hi:+.3f}]  '
                     f'of gap {r.inflation:+.3f}  ({r.share_of_gap_pct:5.1f} %)  '
                     f'surveys in test {r.median_test_surveys:.0f}')
    a, alo, ahi = added
    lines += ['', 'CENSORING-ATTRIBUTABLE PART (max disparity minus zero disparity)',
              f'  inflation added by censoring  {a:+.3f} [{alo:+.3f}, {ahi:+.3f}]']
    for _, r in contrast.iterrows():
        lines.append(f'  block {r.block_size:5.0f}: blocking recovers {r.caught:+.3f} '
                     f'[{r.caught_lo:+.3f}, {r.caught_hi:+.3f}]  = {r.share_pct:5.1f} % of it')
    lines += ['',
              'Reading: survey regions are 100 wide. Blocks smaller than a survey leave',
              'parts of the same survey on both sides of the split; the limit of the',
              'sweep, one block per survey, is leave-one-survey-out itself.',
              '',
              'Rules and parameters were fixed before the full run; the smoke run is a',
              'wiring check only and is not used to tune anything.']
    txt = '\n'.join(lines) + '\n'
    with open(os.path.join(cfg['outdir'], 'E0d_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt)
    print('\n' + txt)


def main():
    ap = argparse.ArgumentParser(description='E0d block-size sweep')
    ap.add_argument('--smoke', action='store_true', help='tiny run, separate folder')
    ap.add_argument('--reps', type=int, default=None)
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.smoke:
        cfg.update(disparity=[0.0, 0.95], n_reps=3, bootstrap_draws=200,
                   outdir=os.path.join(cfg['outdir'], '_smoke_E0d'))
    if args.reps is not None:
        cfg['n_reps'] = args.reps
    os.makedirs(cfg['outdir'], exist_ok=True)
    cols = columns(cfg)
    checkpoint = os.path.join(cfg['outdir'], CHECKPOINT_NAME)

    rows, done = load_checkpoint(checkpoint, cols)
    planned = [(d, r) for d in cfg['disparity'] for r in range(cfg['n_reps'])]
    todo = [p for p in planned if p not in done]
    print(f'E0d: {len(planned)} repetitions planned, {len(todo)} to run')
    print(f'  checkpoint {os.path.normpath(checkpoint)}')

    started = time.time()
    for i, (disp, rep) in enumerate(todo, 1):
        append_checkpoint(checkpoint, one_run(rep, disp, cfg), cols)
        per = (time.time() - started) / i
        print(f'\r  disparity {disp:.2f} rep {rep + 1:>3}  {i}/{len(todo)}  '
              f'{per:.1f}s/rep  ETA {format_eta(per * (len(todo) - i))}   ',
              end='', flush=True)
    print()

    rows, done = load_checkpoint(checkpoint, cols)
    keep = set(planned)
    finish([r for r in rows if (round(float(r['disparity']), 2), int(r['rep'])) in keep], cfg)


if __name__ == '__main__':
    main()

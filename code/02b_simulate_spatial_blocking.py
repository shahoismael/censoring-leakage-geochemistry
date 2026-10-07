"""
E0c - Does spatially blocked validation catch censoring leakage?
Paper 1, companion to 02_simulate.py (E0b).

E0b showed that detection-limit disparity alone inflates a pooled random score
over leave-one-survey-out. It never ran spatially blocked validation, so it
could not say whether blocking removes that inflation. This experiment does.

Design
  Three synthetic surveys, each occupying its own square region. Geochemistry
  is drawn from ONE stationary process: a correlated log-normal composition
  plus a spatially autocorrelated field (random Fourier features of a Gaussian
  covariance). The field gives blocking something real to remove, so a failure
  of blocking cannot be blamed on the data having no spatial structure.
  Detection limits are set exactly as in E0b.

Protocols, all with the same training/test sizes as leave-one-survey-out
  pooled random      split ignores space and survey
  spatially blocked  whole spatial blocks held out, blocks drawn inside every
                     survey (the protocol the field recommends)
  leave-one-survey-out  the last survey held out whole

Positive control
  Inside survey 0 alone (no detection-limit disparity possible), random versus
  blocked. Blocking must lower the score there; if it does not, the field is
  too weak and the main comparison is uninformative.

Quantities per repetition
  inflation           pooled - LOSO
  blocking_recovers   pooled - blocked
  spatial_optimism    within random - within blocked (positive control)

Outputs (to ../05-results/, new names; nothing from E0b is touched)
  E0c_partial_runs.csv   append-only checkpoint (resume source)
  E0c_raw_runs.csv       every repetition
  E0c_dose_response.csv  medians with bootstrap 95% intervals per disparity
  E0c_summary.txt        verdict

Usage (PowerShell, from 04-codes)
  python 02b_simulate_spatial_blocking.py --smoke            wiring check, ~1 min
  python 02b_simulate_spatial_blocking.py --part 1 --parts 2 first half of the sweep
  python 02b_simulate_spatial_blocking.py --part 2 --parts 2 second half
  python 02b_simulate_spatial_blocking.py --summarise        build outputs once all parts are done

Each part resumes from the checkpoint if interrupted: rerun the same command.
Every repetition is seeded from (seed, rep, disparity), so a resumed run is
identical to an uninterrupted one.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

# ----------------------------------------------------------------- config
CFG = dict(
    seed            = 20261006,
    n_surveys       = 3,
    n_per_survey    = 1200,
    n_elements      = 20,
    n_reps          = 100,
    disparity       = [round(x, 2) for x in np.arange(0.0, 0.96, 0.05)],
    base_censor     = 0.05,
    target_element  = 0,
    region_size     = 100.0,   # side of each survey's square region
    field_range     = 10.0,    # length scale of the spatial field
    field_weight    = 0.5,     # share of log-variance carried by the field
    n_fourier       = 200,     # random Fourier features per field
    block_size      = 25.0,    # block side; correlation at this distance ~0.04
    bootstrap_draws = 2000,
    outdir          = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   '..', '05-results'),
)

CHECKPOINT_NAME = 'E0c_partial_runs.csv'
RESULT_COLUMNS = ['rep', 'disparity', 'r2_within_random', 'r2_within_blocked',
                  'spatial_optimism', 'r2_pooled', 'r2_blocked', 'r2_loso',
                  'inflation', 'blocking_recovers', 'censor_rate']
METRIC_COLUMNS = RESULT_COLUMNS[2:-1]


# ------------------------------------------------------- data generation
def make_population(rng, coords, d, cfg):
    """One stationary process for every survey: correlated log-normal plus a
    spatial field. Closure as in E0b."""
    n = len(coords)
    a = rng.normal(0, 1, size=(d, d))
    cov = a @ a.T / d + np.eye(d) * 0.5
    chol = np.linalg.cholesky(cov)

    noise = rng.normal(0, 1, size=(n, d))
    # random Fourier features approximate a Gaussian-covariance field
    f = cfg['n_fourier']
    omega = rng.normal(0, 1.0 / cfg['field_range'], size=(d, f, 2))
    phase = rng.uniform(0, 2 * np.pi, size=(d, f))
    field = np.empty((n, d))
    for j in range(d):
        field[:, j] = np.sqrt(2.0 / f) * np.cos(coords @ omega[j].T + phase[j]).sum(axis=1)

    w = cfg['field_weight']
    latent = np.sqrt(1 - w) * noise + np.sqrt(w) * field   # unit variance per column
    z = latent @ chol.T                                     # cross-element correlation
    conc = np.exp(z)
    return conc / conc.sum(axis=1, keepdims=True) * 100.0


def apply_lods(conc, lods):
    mask = conc < lods[None, :]
    out = conc.copy()
    out[mask] = np.tile(lods / 2.0, (conc.shape[0], 1))[mask]
    return out, mask.astype(np.int8)


def lods_for(conc_all, base_rate, extra_rate, rng, d):
    rates = np.full(d, base_rate) + extra_rate * rng.uniform(0.3, 1.0, size=d)
    rates = np.clip(rates, 0.0, 0.98)
    return np.array([np.quantile(conc_all[:, j], rates[j]) for j in range(d)])


def block_ids(coords, size):
    """Integer id of the square block each point falls in."""
    cell = np.floor(coords / size).astype(int)
    return cell[:, 0] * 100000 + cell[:, 1]


def blocked_split(blocks, n_test, rng):
    """Draw whole blocks at random until the test set reaches n_test rows."""
    unique = rng.permutation(np.unique(blocks))
    test, count = [], 0
    for b in unique:
        if count >= n_test:
            break
        test.append(b)
        count += int((blocks == b).sum())
    is_test = np.isin(blocks, test)
    return np.where(~is_test)[0], np.where(is_test)[0]


# ------------------------------------------------------------ one repeat
def one_run(rep, disparity, cfg):
    rng = np.random.default_rng(cfg['seed'] + rep * 1000 + int(round(disparity * 100)))
    d, k, n, L = cfg['n_elements'], cfg['n_surveys'], cfg['n_per_survey'], cfg['region_size']

    # each survey sits in its own region, side by side
    S = np.repeat(np.arange(k), n)
    coords = rng.uniform(0, L, size=(n * k, 2))
    coords[:, 0] += S * L

    pool = make_population(rng, coords, d, cfg)
    X, M = [], []
    for s in range(k):
        conc = pool[S == s]
        extra = 0.0 if s == 0 else disparity * (s / max(k - 1, 1))
        lods = lods_for(pool, cfg['base_censor'], extra, rng, d)
        sub, mask = apply_lods(conc, lods)
        X.append(sub); M.append(mask)
    X = np.log(np.vstack(X)); M = np.vstack(M)

    t = cfg['target_element']
    feat = np.delete(X, t, axis=1)
    y = X[:, t]
    blocks = block_ids(coords, cfg['block_size'])

    def fit_score(tr, te):
        m = HistGradientBoostingRegressor(max_iter=120, random_state=0).fit(feat[tr], y[tr])
        return r2_score(y[te], m.predict(feat[te]))

    # positive control inside survey 0: random versus blocked, 80/20
    i0 = np.where(S == 0)[0]
    n_te0 = len(i0) // 5
    p0 = rng.permutation(i0)
    r2_within_random = fit_score(p0[n_te0:], p0[:n_te0])
    tr0, te0 = blocked_split(blocks[i0], n_te0, rng)
    r2_within_blocked = fit_score(i0[tr0], i0[te0])

    # leave-one-survey-out sets the sizes for the pooled protocols
    tr = np.where(S != k - 1)[0]; te = np.where(S == k - 1)[0]
    r2_loso = fit_score(tr, te)

    perm = rng.permutation(len(S))
    r2_pooled = fit_score(perm[:len(tr)], perm[len(tr):len(tr) + len(te)])

    trb, teb = blocked_split(blocks, len(te), rng)
    r2_blocked = fit_score(trb, teb)

    return dict(rep=rep, disparity=disparity,
                r2_within_random=r2_within_random, r2_within_blocked=r2_within_blocked,
                spatial_optimism=r2_within_random - r2_within_blocked,
                r2_pooled=r2_pooled, r2_blocked=r2_blocked, r2_loso=r2_loso,
                inflation=r2_pooled - r2_loso,
                blocking_recovers=r2_pooled - r2_blocked,
                censor_rate=float(M.mean()))


# ------------------------------------------------------------- checkpoint
def load_checkpoint(path):
    if not os.path.exists(path):
        return [], set()
    try:
        done = pd.read_csv(path, float_precision='round_trip')
    except Exception:
        return [], set()
    if done.empty or not set(RESULT_COLUMNS).issubset(done.columns):
        return [], set()
    done = done.drop_duplicates(subset=['disparity', 'rep'], keep='last')
    rows = done[RESULT_COLUMNS].to_dict('records')
    return rows, {(round(float(r['disparity']), 2), int(r['rep'])) for r in rows}


def append_checkpoint(path, row):
    header = not os.path.exists(path) or os.path.getsize(path) == 0
    pd.DataFrame([row], columns=RESULT_COLUMNS).to_csv(
        path, mode='a', header=header, index=False, float_format='%.17g')


def format_eta(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        return '--:--'
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f'{h:d}:{m:02d}:{s:02d}' if h else f'{m:d}:{s:02d}'


# ------------------------------------------------------------- summarise
def summarise(raw, cfg):
    rng = np.random.default_rng(cfg['seed'] + 7)

    def stats(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        if len(x) < 2:
            return (np.nan,) * 3
        med = np.median(rng.choice(x, size=(cfg['bootstrap_draws'], len(x))), axis=1)
        return np.median(x), np.percentile(med, 2.5), np.percentile(med, 97.5)

    out = []
    for disp, g in raw.groupby('disparity'):
        row = {'disparity': disp, 'censor_rate': g.censor_rate.mean(), 'n_reps': len(g)}
        for c in METRIC_COLUMNS:
            row[c], row[c + '_lo'], row[c + '_hi'] = stats(g[c])
        row['recovered_pct'] = (100 * row['blocking_recovers'] / row['inflation']
                                if row['inflation'] > 0 else np.nan)
        out.append(row)
    return pd.DataFrame(out).sort_values('disparity').reset_index(drop=True)


def build_summary(summ, raw, cfg):
    lo, hi = summ.iloc[0], summ.iloc[-1]
    rho_i, p_i = spearmanr(raw.disparity, raw.inflation)
    rho_b, p_b = spearmanr(raw.disparity, raw.blocking_recovers)
    control_ok = summ.spatial_optimism_lo.min() > 0

    # The part of the gap that censoring adds: the change from zero to maximum
    # disparity. At zero disparity the gap is genuine domain shift plus spatial
    # optimism; censoring can only add to it. Blocking is judged on that added
    # part, with a bootstrap interval on each difference of medians.
    brng = np.random.default_rng(cfg['seed'] + 11)
    g0 = raw[raw.disparity == lo.disparity]; g1 = raw[raw.disparity == hi.disparity]

    def diff_ci(col):
        a0, a1 = g0[col].to_numpy(float), g1[col].to_numpy(float)
        b = cfg['bootstrap_draws']
        d = (np.median(brng.choice(a1, size=(b, len(a1))), axis=1)
             - np.median(brng.choice(a0, size=(b, len(a0))), axis=1))
        return np.median(a1) - np.median(a0), np.percentile(d, 2.5), np.percentile(d, 97.5)

    added, added_lo, added_hi = diff_ci('inflation')
    caught, caught_lo, caught_hi = diff_ci('blocking_recovers')
    share = 100 * caught / added if added > 0 else np.nan
    blocking_fails = added_lo > 0 and caught_hi < 0.5 * added
    cfg_public = {k: v for k, v in cfg.items() if k != 'outdir'}
    f = lambda r, c: f"{r[c]:+.3f} [{r[c + '_lo']:+.3f}, {r[c + '_hi']:+.3f}]"
    return f"""E0c spatial-blocking simulation
generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
config: {json.dumps(cfg_public)}
repetitions: {len(raw)}

Medians over repetitions, bootstrap 95% interval on the median.

POSITIVE CONTROL (survey 0 alone, no disparity possible)
  spatial optimism, random minus blocked   {f(lo, 'spatial_optimism')} at disparity {lo.disparity:.2f}
                                           {f(hi, 'spatial_optimism')} at disparity {hi.disparity:.2f}
  CONTROL: {'PASS - blocking removes real spatial optimism at every level' if control_ok else 'FAIL - blocking does not remove spatial optimism somewhere; the field is too weak to judge blocking'}

POOLED DATA
  pooled random        {f(lo, 'r2_pooled')} -> {f(hi, 'r2_pooled')}
  spatially blocked    {f(lo, 'r2_blocked')} -> {f(hi, 'r2_blocked')}
  leave-one-survey-out {f(lo, 'r2_loso')} -> {f(hi, 'r2_loso')}

  inflation (pooled - LOSO)        {f(lo, 'inflation')} -> {f(hi, 'inflation')}
                                   Spearman rho vs disparity {rho_i:+.3f} (p = {p_i:.3g})
  blocking recovers (pooled - blocked) {f(lo, 'blocking_recovers')} -> {f(hi, 'blocking_recovers')}
                                   Spearman rho vs disparity {rho_b:+.3f} (p = {p_b:.3g})
  share recovered at max disparity {hi.recovered_pct:.1f} %   (of the whole gap)

CENSORING-ATTRIBUTABLE PART (max disparity minus zero disparity)
  inflation added by censoring     {added:+.3f} [{added_lo:+.3f}, {added_hi:+.3f}]
  of which blocking recovers       {caught:+.3f} [{caught_lo:+.3f}, {caught_hi:+.3f}]
  share recovered                  {share:.1f} %

VERDICT: {'BLOCKING MISSES THE CENSORING INFLATION - the inflation censoring adds excludes zero, and blocking recovers less than half of it' if blocking_fails else 'NOT SUPPORTED - blocking recovers half or more of the inflation censoring adds, or that inflation does not exclude zero; do not claim that spatial CV misses censoring leakage'}

Rules
  control : lower bound of spatial optimism > 0 at every disparity
  verdict : lower bound of the inflation censoring adds > 0 AND upper bound
            of the blocking recovery of that added part < half of it
  Rules and parameters were fixed before the full run; the smoke run is a
  wiring check only and is not used to tune anything.
"""


def finish(rows, cfg):
    raw = pd.DataFrame(rows, columns=RESULT_COLUMNS).sort_values(['disparity', 'rep'])
    raw.to_csv(os.path.join(cfg['outdir'], 'E0c_raw_runs.csv'), index=False,
               float_format='%.10g')
    summ = summarise(raw, cfg)
    summ.to_csv(os.path.join(cfg['outdir'], 'E0c_dose_response.csv'), index=False,
                float_format='%.10g')
    txt = build_summary(summ, raw, cfg)
    with open(os.path.join(cfg['outdir'], 'E0c_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt)
    print('\n' + txt)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='E0c spatial-blocking simulation')
    ap.add_argument('--smoke', action='store_true', help='tiny run, separate folder')
    ap.add_argument('--part', type=int, default=1)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--summarise', action='store_true',
                    help='only build the outputs from a complete checkpoint')
    ap.add_argument('--reps', type=int, default=None)
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.smoke:
        cfg.update(disparity=[0.0, 0.95], n_reps=3, bootstrap_draws=200,
                   outdir=os.path.join(cfg['outdir'], '_smoke_E0c'))
    if args.reps is not None:
        cfg['n_reps'] = args.reps
    os.makedirs(cfg['outdir'], exist_ok=True)
    checkpoint = os.path.join(cfg['outdir'], CHECKPOINT_NAME)

    rows, done = load_checkpoint(checkpoint)
    planned = [(d, r) for d in cfg['disparity'] for r in range(cfg['n_reps'])]

    if args.summarise:
        missing = [p for p in planned if p not in done]
        if missing:
            print(f'{len(missing)} repetitions still missing; run every part first.')
            return
        finish([r for r in rows if (round(float(r['disparity']), 2), int(r['rep'])) in set(planned)], cfg)
        return

    mine = [d for i, d in enumerate(cfg['disparity']) if i % args.parts == args.part - 1]
    todo = [(d, r) for d in mine for r in range(cfg['n_reps']) if (d, r) not in done]
    print(f'E0c part {args.part}/{args.parts}: disparities {mine}')
    print(f'  {len(todo)} repetitions to run, checkpoint {os.path.normpath(checkpoint)}')

    started = time.time()
    for i, (disp, rep) in enumerate(todo, 1):
        append_checkpoint(checkpoint, one_run(rep, disp, cfg))
        per = (time.time() - started) / i
        print(f'\r  disparity {disp:.2f} rep {rep + 1:>3}  {i}/{len(todo)}  '
              f'{per:.1f}s/rep  ETA {format_eta(per * (len(todo) - i))}   ',
              end='', flush=True)
    print('\n  part complete.')

    rows, done = load_checkpoint(checkpoint)
    if all(p in done for p in planned):
        finish([r for r in rows if (round(float(r['disparity']), 2), int(r['rep'])) in set(planned)], cfg)
    else:
        print('  other parts still to run; then use --summarise.')


if __name__ == '__main__':
    main()

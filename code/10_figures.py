"""
Figures 2 and 3.

Reads  ../05-results/figure_data/figure_2_inflation_vs_lod_ratio.csv
       ../05-results/figure_data/figure_3_protocol_comparison.csv
       ../05-results/08_inflation_vs_lod_ratio.csv  (for the reported rho)
Writes ../06-figs/fig3_inflation_vs_detection_limit_ratio.{pdf,png}
       ../06-figs/fig2_protocol_comparison.{pdf,png}
       ../06-figs/fig2_data.csv, fig3_data.csv   (the plotted values, for captions)

FIGURE 3 (the inflation scatter) is the refutable one. Every element in the pre-registered primary arm is
drawn as its own point against its cross-survey detection-limit ratio, with the
fitted trend over them. Raw points, never binned means: binning would hide the
spread, and the spread is what lets a reader disagree. If the cloud is flat, the
mechanism does not operate on these surveys whatever the simulation showed, and
the figure must let that be seen rather than argued around.

The y-axis of panel (a) is clipped for display only, because a handful of elements
collapse to R2 far below the rest under leave-one-survey-out and would otherwise
compress the region where all the evidence sits. Clipped points are drawn as open
triangles at the boundary with their count stated, and panel (b) redraws every
point at true position, so nothing is silently removed - the alternative, a log or
symlog axis, would make an unbounded-below quantity harder to read rather than
easier. The full-range view was an inset in an earlier version; inside a rising
cloud an inset always sits on top of data, so it became its own panel.

FIGURE 2 (the protocol comparison) shows why spatial blocking is not the remedy. For each arm the three
protocols are drawn on one row, so the eye reads the distance between random and
blocked against the distance between random and leave-one-survey-out. Those two
distances ARE the result: the first is what the recommended fix recovers, the
second is what there was to recover.

Design constraints, identical to Figure 1 so the set reads as one system:
  one measure per panel, never two y-scales
  the same three validated hues in the same fixed order (blue #2a78d6,
    orange #eb6834, aqua #1baf7a), checked for colour-vision deficiency
  identity never by colour alone - every series carries its own marker and a
    direct label, so the figures survive greyscale printing
  recessive grid and axes, no chartjunk, no value printed on every point

Usage
    python 10_figures.py
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', '05-results')
FIGURE_DATA = os.path.join(RESULTS, 'figure_data')
FIGS = os.path.join(HERE, '..', '06-figs')

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_SOFT = '#52514e'
GRID = '#d9d8d4'

BLUE = '#2a78d6'      # slot 1
ORANGE = '#eb6834'    # slot 2
AQUA = '#1baf7a'      # slot 3

PRIMARY_REGIME, PRIMARY_REPRESENTATION = 'substitution', 'ilr'
PROTOCOL_STYLE = {
    'random':  (BLUE, 'o', 'pooled random'),
    'blocked': (ORANGE, 's', 'spatially blocked'),
    'loso':    (AQUA, 'D', 'leave-one-survey-out'),
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'axes.labelsize': 8.5,
    'axes.titlesize': 9,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.edgecolor': INK_SOFT,
    'axes.linewidth': 0.6,
    'xtick.color': INK_SOFT,
    'ytick.color': INK_SOFT,
    'text.color': INK,
    'axes.labelcolor': INK,
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.dpi': 600,
})


def read(path):
    if not os.path.exists(path):
        sys.exit(f'missing {path}. Run 09_report.py first.')
    return pd.read_csv(path, float_precision='round_trip')


def tidy(axis):
    axis.grid(True, color=GRID, linewidth=0.5, alpha=0.9)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)


def save(figure, stem):
    os.makedirs(FIGS, exist_ok=True)
    for extension in ('pdf', 'png'):
        figure.savefig(os.path.join(FIGS, f'{stem}.{extension}'))
    plt.close(figure)


def inflation_vs_limit_ratio():
    points = read(os.path.join(FIGURE_DATA,
                               'figure_2_inflation_vs_lod_ratio.csv'))
    primary = points[(points.regime == PRIMARY_REGIME)
                     & (points.representation == PRIMARY_REPRESENTATION)].copy()
    primary = primary[np.isfinite(primary.lod_ratio)
                      & np.isfinite(primary.inflation_random_minus_loso)]
    if primary.empty:
        sys.exit('no points on the primary arm; check 09_report.py output')

    x = primary.lod_ratio.to_numpy(dtype=float)
    y = primary.inflation_random_minus_loso.to_numpy(dtype=float)

    # Display clip only. Chosen from the data so it is not a hand-picked frame:
    # everything inside 1.5 x the interquartile range above the upper quartile is
    # shown at true position, and the rest is marked at the boundary.
    q1, q3 = np.percentile(y, [25, 75])
    ceiling = float(q3 + 1.5 * (q3 - q1))
    ceiling = max(ceiling, float(np.percentile(y, 90)))
    clipped = y > ceiling
    drawn = np.minimum(y, ceiling)

    logx = np.log10(x)
    slope, intercept = np.polyfit(logx, y, 1)
    grid = np.linspace(logx.min(), logx.max(), 100)
    fit = 10 ** grid, slope * grid + intercept
    rho = pd.Series(logx).corr(pd.Series(y), method='spearman')

    # Two panels rather than an inset. The inset had to sit somewhere inside a
    # rising cloud, and every position inside one covers data.
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(6.9, 3.4), gridspec_kw={'width_ratios': [1.55, 1],
                                               'wspace': 0.30})
    # Reserve the legend strip before drawing. A figure legend hung below the
    # axes without reserved space lands on top of the x-axis labels.
    figure.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.28)

    for axis in (left, right):
        tidy(axis)
        axis.axhline(0, color=INK_SOFT, linewidth=0.7, linestyle=(0, (4, 3)),
                     zorder=1)
        axis.plot(*fit, color=ORANGE, linewidth=1.4, zorder=4)
        axis.set_xscale('log')
        axis.set_xlabel('cross-survey detection-limit ratio (×)')

    # (a) the working view, clipped, where the evidence sits.
    left.scatter(x[~clipped], drawn[~clipped], s=26, facecolor=BLUE,
                 edgecolor='white', linewidth=0.5, zorder=3)
    if clipped.any():
        left.scatter(x[clipped], drawn[clipped], s=30, facecolor='none',
                     edgecolor=BLUE, marker='^', linewidth=0.9, zorder=3)
    left.set_ylabel('inflation:  $R^2_{\\mathrm{random}} - R^2_{\\mathrm{LOSO}}$')

    # Headroom above the clip boundary: the boundary markers carry element
    # labels, and without a reserved band those labels sit on the spine.
    floor = min(float(drawn.min()), 0.0)
    span = ceiling - floor
    left.set_ylim(floor - 0.06 * span, ceiling + 0.26 * span)
    left.set_title('(a)  clipped for display', fontsize=8, color=INK,
                   loc='left', pad=4)

    # Statistics in the reserved band, clear of both the cloud and the fit.
    left.annotate(f'Spearman $\\rho$ = {rho:+.2f}   n = {len(primary)}'
                  + (f'\n{int(clipped.sum())} above {ceiling:.1f}, at the boundary'
                     if clipped.any() else ''),
                  xy=(0.03, 0.985), xycoords='axes fraction',
                  ha='left', va='top', color=INK, fontsize=7.2, linespacing=1.45)

    # Direct labels on the extremes rather than a legend of 39 element names.
    # Placed below their marker where the marker is at the boundary, so the
    # label never runs into the reserved band or the panel title.
    for _, row in pd.concat([primary.nlargest(2, 'lod_ratio'),
                             primary.nsmallest(1, 'lod_ratio')]).iterrows():
        value = float(row.inflation_random_minus_loso)
        at_boundary = value > ceiling
        left.annotate(row.target,
                      xy=(row.lod_ratio, min(value, ceiling)),
                      xytext=(5, -9 if at_boundary else 5),
                      textcoords='offset points',
                      ha='left', va='top' if at_boundary else 'bottom',
                      color=INK_SOFT, fontsize=6.8, zorder=5)

    # (b) every point at true position, so nobody has to take the clip on trust.
    right.scatter(x, y, s=18, facecolor=BLUE, edgecolor='white',
                  linewidth=0.4, zorder=3)
    right.set_ylabel('same quantity, full range')
    right.set_title('(b)  all 39 elements', fontsize=8, color=INK,
                    loc='left', pad=4)

    # One legend strip beneath both panels: no corner of either is free.
    figure.legend(handles=[
        Line2D([], [], color=BLUE, marker='o', linestyle='none',
               markeredgecolor='white', markersize=5,
               label=f'element ({PRIMARY_REGIME}, {PRIMARY_REPRESENTATION.upper()})'),
        Line2D([], [], color=BLUE, marker='^', linestyle='none',
               markerfacecolor='none', markersize=5,
               label='clipped to the boundary in (a)'),
        Line2D([], [], color=ORANGE, linewidth=1.4, label='least-squares fit')],
        loc='lower center', bbox_to_anchor=(0.5, 0.005), frameon=False,
        ncol=3, handletextpad=0.4, columnspacing=1.8)

    save(figure, 'fig3_inflation_vs_detection_limit_ratio')
    primary.to_csv(os.path.join(FIGS, 'fig3_data.csv'), index=False)
    return len(primary), float(rho), int(clipped.sum())


def protocol_comparison():
    arms = read(os.path.join(FIGURE_DATA, 'figure_3_protocol_comparison.csv'))
    arms = arms[arms.model == 'xgb_regression'].copy()
    arms['arm'] = arms.regime.str.replace('_', ' ') + ' / ' + arms.representation.str.upper()

    order = (arms[arms.protocol == 'loso']
             .sort_values('r2_median').arm.tolist())
    positions = {arm: i for i, arm in enumerate(order)}

    figure, axis = plt.subplots(figsize=(4.6, 0.62 * len(order) + 1.2))
    tidy(axis)
    axis.axvline(0, color=INK_SOFT, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)

    for arm in order:
        row = arms[arms.arm == arm]
        y = positions[arm]
        available = row[row.protocol.isin(('random', 'loso'))]
        if len(available) == 2:
            axis.plot(sorted(available.r2_median), [y, y], color=GRID,
                      linewidth=2.4, solid_capstyle='round', zorder=2)
        for protocol, (colour, marker, _) in PROTOCOL_STYLE.items():
            point = row[row.protocol == protocol]
            if point.empty:
                continue
            value = float(point.r2_median.iloc[0])
            axis.plot([float(point.ci_low.iloc[0]), float(point.ci_high.iloc[0])],
                      [y, y], color=colour, linewidth=1.0, alpha=0.55, zorder=3)
            axis.plot(value, y, marker=marker, color=colour, markersize=5.5,
                      markeredgecolor='white', markeredgewidth=0.6, zorder=4)

    axis.set_yticks(range(len(order)))
    axis.set_yticklabels(order)
    axis.set_ylim(-0.6, len(order) - 0.4)
    # Read the element count from the data. It was hardcoded at 44 and would have
    # gone on saying 44 after any change to the rotation.
    counts = sorted(set(arms.n_elements.dropna().astype(int)))
    label = (f'{counts[0]} elements' if len(counts) == 1
             else f'{min(counts)}-{max(counts)} elements')
    axis.set_xlabel(f'$R^2$, median over {label} (95 % interval)')
    # Above the axes, not inside them: on the real data the pooled-random points
    # sit far right and the leave-one-survey-out points far left, so any in-axes
    # corner is occupied by a marker the legend would cover.
    axis.legend(handles=[Line2D([], [], color=colour, marker=marker,
                                linestyle='none', markeredgecolor='white',
                                markersize=5.5, label=name)
                         for colour, marker, name in PROTOCOL_STYLE.values()],
                loc='lower center', bbox_to_anchor=(0.5, 1.01),
                frameon=False, ncol=3, handletextpad=0.4, columnspacing=1.4)
    save(figure, 'fig2_protocol_comparison')
    arms.to_csv(os.path.join(FIGS, 'fig2_data.csv'), index=False)
    return len(order)


def main():
    n_points, rho, n_clipped = inflation_vs_limit_ratio()
    n_arms = protocol_comparison()
    print(f'fig3: {n_points} elements on the primary arm, Spearman rho {rho:+.3f}, '
          f'{n_clipped} clipped for display')
    print(f'fig2: {n_arms} arms x 3 protocols')
    print(f'written to 06-figs/: fig3_inflation_vs_detection_limit_ratio.pdf/.png, '
          f'fig3_protocol_comparison.pdf/.png, fig2_data.csv, fig3_data.csv')


if __name__ == '__main__':
    main()

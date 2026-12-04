#!/usr/bin/env python
"""
Figures S7 (Np = 1e4), S8 (Np = 10) and the sampling-rule control, from
stats/runs_<exp>.csv (run stats.py first).

    python figures.py      # -> figs/*.png (600 dpi), figs/*.pdf (vector), figs/exponents.md

Layout follows the draft (original/draft_figS7_S8.pdf); style follows the paper.
  * Points are means over runs with SEM error bars (sample SD / sqrt(runs)).
  * Lines are power laws y = A N^b fitted by least squares to log(mean) against log N.
  * An exponent beta is the slope of 1 / quantity, so beta = -(fitted slope).
  * First interval: residents before the first beneficial fixation. Second
    interval: residents from the first beneficial fixation up to, not including,
    the second (stats.py variants i1 and i2).
  * beta_i = beta of 1 / (P_i(c) P_i(b|c)) = -(slope of P_i(c)) - (slope of P_i(b|c)).
  * Exponent error bars: SD over 1000 bootstrap resamples of the runs (runs
    resampled within each N; a run's quantities stay together).
  * Sampling-rule control: medians with 95% bootstrap intervals; the legend
    gives the fitted exponent of the median.
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = os.path.join(os.path.dirname(HERE), 'stats')
FIGS = os.path.join(os.path.dirname(HERE), 'figs')
ALPHAS = ['0.3', '0.5', '0.7']
COL = {'0.3': '#B5457F', '0.5': '#E0951B', '0.7': '#16968A'}      # draft colours
BLUE, ORANGE = '#0072BD', '#D95319'                              # MATLAB, as in the paper
GREY = '#8C8C8C'
NBOOT = 1000

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.linewidth': 0.6, 'axes.edgecolor': '#262626',
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'legend.fancybox': False, 'legend.edgecolor': '#262626',
    'legend.framealpha': 1, 'legend.fontsize': 7.5, 'savefig.dpi': 600,
    'pdf.fonttype': 42})


# ── data ──────────────────────────────────────────────────────────────────────

def runs(exp):
    """{N: {column: array over runs}} (empty cell -> nan)."""
    by = {}
    with open(os.path.join(STATS, f'runs_{exp}.csv')) as fh:
        for r in csv.DictReader(fh):
            d = by.setdefault(int(r['size']), {})
            for k, v in r.items():
                if k != 'file':
                    d.setdefault(k, []).append(float(v) if v != '' else np.nan)
    return {N: {k: np.array(v) for k, v in d.items()} for N, d in sorted(by.items())}


def slope(N, y):
    return np.polyfit(np.log(N), np.log(y), 1)[0]


def fit_line(N, y):
    b, a = np.polyfit(np.log(N), np.log(y), 1)
    x = np.geomspace(min(N), max(N), 50)
    return x, np.exp(a) * x ** b


def mean_sem(d, key):
    x = d[key][~np.isnan(d[key])]
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def exponents(R, seed=0, nboot=NBOOT):
    """Point estimates and bootstrap SDs of the exponents of one experiment."""
    Ns = np.array(list(R))

    def est(sel):
        mean = lambda k: np.array([np.nanmean(R[N][k][sel[i]]) for i, N in enumerate(Ns)])
        b = {'measured': slope(Ns, mean('mut'))}
        for v in ('all', 'i1', 'i2'):
            b[v] = -slope(Ns, mean(f'pc_{v}')) - slope(Ns, mean(f'pbc_{v}'))
        b['two_stage'] = max(b['i1'], b['i2'])
        return b

    full = est([np.arange(len(R[N]['mut'])) for N in Ns])
    rng = np.random.default_rng(seed)
    boots = [est([rng.integers(0, len(R[N]['mut']), len(R[N]['mut'])) for N in Ns])
             for _ in range(nboot)]
    sd = {k: float(np.std([b[k] for b in boots])) if boots else 0.0 for k in full}
    return full, sd


# ── drawing helpers ───────────────────────────────────────────────────────────

def letter(ax, s, title=None):
    ax.text(-0.2, 1.08, s, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom')
    if title:
        ax.set_title(title, fontsize=9, loc='left', pad=8)


def logx(ax, N, ticks):
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(N) / 1.15, max(N) * 1.15)
    ax.set_xlabel('network size $N$')


def logy(ax):
    ax.set_yscale('log')
    ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())


def schematic(ax):
    """Fig S7A: the intermediate start network."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    blue, grey = '#3B8ED0', '#C8C8C8'

    def box(x, y, w, h, s, fc='white'):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                    fc=fc, ec='#404040', lw=0.8, zorder=3))
        ax.text(x, y, s, ha='center', va='center', fontsize=8, zorder=4)

    I1, I2 = (1.6, 9.2), (4.0, 9.2)
    chain = [(2.8, 7.7, '1'), (2.8, 6.5, '2'), (2.8, 5.3, '3'), (2.8, 3.2, 'L')]
    res = [(5.6, 6.2, 'L+1'), (7.0, 6.2, 'L+2'), (8.7, 6.2, 'N')]
    for x, y, _ in res:
        for (ix, iy) in (I1, I2):
            ax.plot([ix, x], [iy - 0.3, y + 0.35], color=grey, lw=0.8, zorder=1)
    for (ix, iy) in (I1, I2):
        ax.plot([ix, chain[0][0]], [iy - 0.3, chain[0][1] + 0.35], color=blue, lw=1.2, zorder=2)
    for (x0, y0, _), (x1, y1, _) in zip(chain[:3], chain[1:3]):
        for dx in (-0.12, 0.12):
            ax.plot([x0 + dx, x1 + dx], [y0 - 0.35, y1 + 0.35], color=blue, lw=1.2, zorder=2)
    ax.plot([2.8, 2.8], [4.9, 4.4], color=blue, lw=1.2, ls=':', zorder=2)
    ax.plot([2.8] * 3, [4.0, 4.15, 4.3], 'o', color='#404040', ms=1.5)
    for dx in (-0.12, 0.12):
        ax.plot([2.8 + dx, 2.8 + dx], [3.8, 3.55], color=blue, lw=1.2, zorder=2)
    ax.plot([2.8, 2.8], [2.85, 1.85], color=blue, lw=1.2, zorder=2)
    box(*I1, 1.2, 0.6, 'I$_1$', '#D0D0D0')
    box(*I2, 1.2, 0.6, 'I$_2$', '#D0D0D0')
    for x, y, s in chain:
        box(x, y, 0.8, 0.7, s)
    for x, y, s in res:
        box(x, y, 1.1, 0.7, s)
    ax.text(7.1, 5.5, '…', ha='center', fontsize=9)
    box(2.8, 1.5, 1.2, 0.6, 'O', '#D0D0D0')
    ax.plot([0.9, 0.7, 0.7, 0.9], [7.9, 7.9, 3.0, 3.0], color='#404040', lw=0.8)
    ax.text(0.35, 5.45, r'$L \approx N^{\alpha}$', rotation=90, ha='center', va='center', fontsize=8.5)
    ax.text(5.1, 4.6, '$N - L$ gates outside the module,\neach computing NAND(I$_1$, I$_2$)',
            fontsize=7, va='top')
    ax.plot([5.1, 5.7], [3.2, 3.2], color=blue, lw=1.2)
    ax.text(5.85, 3.2, 'computing edges', fontsize=7, va='center')
    ax.plot([5.1, 5.7], [2.6, 2.6], color=grey, lw=1.2)
    ax.text(5.85, 2.6, 'non-computing edges', fontsize=7, va='center')


def interval_panel(ax, data, q, ylabel):
    """P(c) or P(b|c): first interval (o, dashed fit), second interval (x, solid fit)."""
    for a in ALPHAS:
        R = data[a]
        N = np.array(list(R))
        for v, mk, ls, mfc in (('i1', 'o', '--', 'none'), ('i2', 'x', '-', COL[a])):
            ms = np.array([mean_sem(R[n], f'{q}_{v}') for n in N])
            ax.errorbar(N, ms[:, 0], ms[:, 1], fmt=mk, color=COL[a], mfc=mfc, ms=4.5, mew=1,
                        elinewidth=0.8, capsize=1.5, zorder=3)
            ax.plot(*fit_line(N, ms[:, 0]), ls=ls, color=COL[a], lw=1, zorder=2)
    logy(ax)
    logx(ax, N, [25, 100, 400, 800])
    ax.set_ylabel(ylabel)
    h = [plt.Line2D([], [], marker='o', mfc='none', color='k', ls='--', lw=1, ms=4.5),
         plt.Line2D([], [], marker='x', color='k', ls='-', lw=1, ms=4.5)]
    ax.legend(h, ['first interval', 'second interval'], loc='lower left')


def exponent_panel(ax, ex, pred_key, pred_label, ylabel):
    xs = np.arange(len(ALPHAS))
    for i, a in enumerate(ALPHAS):
        full, sd = ex[a]
        ax.errorbar(i, full[pred_key], sd[pred_key], fmt='o', color=GREY, ms=5.5, capsize=2,
                    elinewidth=0.8, label=pred_label if i == 0 else None, zorder=3)
        ax.errorbar(i, full['measured'], sd['measured'], fmt='o', color='k', ms=5.5, capsize=2,
                    elinewidth=0.8, label='measured total' if i == 0 else None, zorder=4)
    ax.set_xticks(xs, ALPHAS)
    ax.set_xlim(-0.4, len(ALPHAS) - 0.6)
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.25, 1.22)
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))
    ax.legend(loc='upper right')


def mutations_panel(ax, data):
    for a in ALPHAS:
        R = data[a]
        N = np.array(list(R))
        ms = np.array([mean_sem(R[n], 'mut') for n in N])
        ax.errorbar(N, ms[:, 0], ms[:, 1], fmt='o', color=COL[a], ms=4.5, elinewidth=0.8,
                    capsize=1.5, label=rf'$\alpha = {a}$', zorder=3)
        ax.plot(*fit_line(N, ms[:, 0]), color=COL[a], lw=1, zorder=2)
    logy(ax)
    logx(ax, N, [25, 100, 400, 800])
    ax.set_ylabel('mean mutation attempts')
    ax.legend(loc='upper left')


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + '.png'), bbox_inches='tight')
    fig.savefig(os.path.join(FIGS, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


# ── figures ───────────────────────────────────────────────────────────────────

def figS7(data, ex):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    fig.subplots_adjust(wspace=0.38, hspace=0.5)
    schematic(axs[0, 0])
    letter(axs[0, 0], 'A', 'Starting geometry')
    mutations_panel(axs[0, 1], data)
    letter(axs[0, 1], 'B', 'Total mutation attempts')
    exponent_panel(axs[0, 2], ex, 'all', r'whole-trajectory $P(c)P(b\,|\,c)$ prediction',
                   r'scaling exponent $\beta$')
    letter(axs[0, 2], 'C', 'Whole-trajectory prediction')
    interval_panel(axs[1, 0], data, 'pc', '$P(c)$')
    letter(axs[1, 0], 'D', 'Computing-edge $P(c)$')
    interval_panel(axs[1, 1], data, 'pbc', r'$P(b\,|\,c)$')
    letter(axs[1, 1], 'E', r'Conditional $P(b\,|\,c)$')
    exponent_panel(axs[1, 2], ex, 'two_stage', r'two-stage prediction max($\beta_1$, $\beta_2$)',
                   r'total exponent $\beta$')
    letter(axs[1, 2], 'F', 'Stage-wise reconstruction')
    fig.text(0.9, 0.95, r'$N_P = 10^4$', ha='right', fontsize=11)
    save(fig, 'figS7')


def figS8(data, ex):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    fig.subplots_adjust(wspace=0.38)
    interval_panel(axs[0], data, 'pc', '$P(c)$')
    leg = axs[0].get_legend()
    axs[0].add_artist(leg)
    axs[0].legend([plt.Line2D([], [], color=COL[a], marker='o', ls='-', ms=4) for a in ALPHAS],
                  [rf'$\alpha = {a}$' for a in ALPHAS], loc='upper right')
    letter(axs[0], 'A', 'Computing-edge $P(c)$')
    interval_panel(axs[1], data, 'pbc', r'$P(b\,|\,c)$')
    letter(axs[1], 'B', r'Conditional $P(b\,|\,c)$')
    exponent_panel(axs[2], ex, 'two_stage', r'two-stage prediction max($\beta_1$, $\beta_2$)',
                   r'total exponent $\beta$')
    letter(axs[2], 'C', 'Reconstructed total')
    fig.text(0.9, 1.0, r'$N_P = 10$', ha='right', fontsize=11)
    save(fig, 'figS8')


def median_ci(x, rng):
    b = [np.median(rng.choice(x, len(x))) for _ in range(NBOOT)]
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fig_rules():
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.2))
    fig.subplots_adjust(wspace=0.3, hspace=0.45)
    lines = []
    for row, (tag, Np) in enumerate((('1e4', '10^4'), ('10', '10'))):
        for col, start in enumerate(('parallel', 'chain')):
            ax = axs[row, col]
            for rule, c, mk, name in (('A', BLUE, 'o', 'redraw edge and source'),
                                      ('B', ORANGE, 's', 'keep edge, retry source')):
                R = runs(f'rule{rule}_np{tag}_{start}')
                N = np.array(list(R))
                m = np.array([median_ci(R[n]['mut'], rng) for n in N])
                b = slope(N, m[:, 0])
                mean_b = slope(N, [R[n]['mut'].mean() for n in N])
                lines.append((Np, start, rule, b, mean_b))
                ax.errorbar(N, m[:, 0], [m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt=mk, color=c,
                            mfc='none' if rule == 'B' else c, ms=4.5, elinewidth=0.8, capsize=1.5,
                            label=f'{name} (exponent {b:.2f})', zorder=3 if rule == 'A' else 4)
                ax.plot(*fit_line(N, m[:, 0]), color=c, lw=1, ls='-' if rule == 'A' else '--')
            logy(ax)
            logx(ax, N, [5, 10, 100, 1000] if start == 'parallel' else [5, 10, 100, 500])
            ax.set_ylabel('median mutation attempts')
            ax.legend(loc='upper left', fontsize=7)
            ax.set_ylim(top=ax.get_ylim()[1] * (4 if start == 'parallel' else 6))
            if start == 'chain':
                ax.set_ylim(10, 300)
                ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
                ax.yaxis.set_major_formatter(ScalarFormatter())
            letter(ax, 'ABCD'[2 * row + col], f'{start.capitalize()} start, $N_P = {Np}$')
    save(fig, 'figS_sampling_rule')
    return lines


def main():
    data, ex = {}, {}
    for tag in ('1e4', '10'):
        data[tag] = {a: runs(f'np{tag}_a{a}') for a in ALPHAS}
        ex[tag] = {a: exponents(data[tag][a], seed=i) for i, a in enumerate(ALPHAS)}
    figS7(data['1e4'], ex['1e4'])
    figS8(data['10'], ex['10'])
    rules = fig_rules()
    with open(os.path.join(FIGS, 'exponents.md'), 'w') as fh:
        fh.write('# Exponents behind Figs S7, S8 and the sampling-rule control\n\n'
                 '`python figures.py`. beta = -(least-squares slope of log mean against log N), '
                 f'N = 25-800; +- = SD over {NBOOT} bootstrap resamples of the runs.\n\n'
                 '| Np | alpha | measured | whole-trajectory | beta_1 (first interval) | '
                 'beta_2 (second interval) | two-stage max |\n|---|---|---|---|---|---|---|\n')
        for tag in ('1e4', '10'):
            for a in ALPHAS:
                f, s = ex[tag][a]
                cell = lambda k: f'{f[k]:.2f} ± {s[k]:.2f}'
                fh.write(f'| {tag} | {a} | {cell("measured")} | {cell("all")} | {cell("i1")} | '
                         f'{cell("i2")} | {cell("two_stage")} |\n')
        fh.write('\nbeta_1 always has bootstrap SD 0 at Np = 1e4: the first interval is then the start '
                 'network, the same in every run. In every case beta_2 > beta_1, so max(beta_1, beta_2) = '
                 'beta_2.\n\n'
                 '**Sensitivity to the fitted N range.** The bootstrap SD covers sampling noise only. '
                 'Fitting over N = 100-800 instead of 25-800 moves the exponents by more:\n\n'
                 '| Np | alpha | measured | whole-trajectory | beta_1 | beta_2 |\n|---|---|---|---|---|---|\n')
        for tag in ('1e4', '10'):
            for a in ALPHAS:
                R = {N: d for N, d in data[tag][a].items() if N >= 100}
                f, _ = exponents(R, nboot=0)
                fh.write(f'| {tag} | {a} | {f["measured"]:.2f} | {f["all"]:.2f} | {f["i1"]:.2f} | '
                         f'{f["i2"]:.2f} |\n')
        fh.write('\n## Sampling-rule control: exponent of the median (and of the mean)\n\n'
                 'The figure uses medians. The rule B chain means are dominated by a few very long runs '
                 '(at Np = 1e4 the top 5 of 500 runs make up most of the mean at N >= 41), so their '
                 'exponents describe the tail, not typical runs.\n\n'
                 '| Np | start | rule | median | mean |\n|---|---|---|---|---|\n')
        for Np, start, rule, b, mb in rules:
            fh.write(f'| {Np} | {start} | {rule} | {b:.2f} | {mb:.2f} |\n')
    print(open(os.path.join(FIGS, 'exponents.md')).read())


if __name__ == '__main__':
    main()

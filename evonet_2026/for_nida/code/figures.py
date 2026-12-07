#!/usr/bin/env python
"""
Figures S7 (Np = 1e4), S8 (Np = 10) and the sampling-rule control, from
stats/runs_<exp>.csv (run stats.py first).

    python figures.py   # -> figs/*.png (600 dpi), figs/*.pdf (vector), figs/exponents.md,
                        #    figs/scaling_tables.xlsx and .tex (Tables S2, S3)

Layout and wording follow Nida's Figure_updates_v5 (S7 revised preview).
  * B, D, E: means over runs with SEM error bars (sample SD / sqrt(runs)).
  * Lines are power laws y = A N^b fitted by least squares to log(mean) against log N.
  * An exponent beta is the slope of 1 / quantity, so beta = -(fitted slope).
  * First stage: residents before the first beneficial fixation. Second stage:
    residents from the first beneficial fixation up to, not including, the
    second (stats.py variants i1 and i2).
  * beta_i = -(slope of P_i(c)) - (slope of P_i(b|c)).
  * C, F: exponents fitted over all sizes, no error bars; fitting-range
    sensitivity (two non-overlapping halves of the sizes) is in the tables.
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
NBOOT = 1000                                                     # sampling-rule medians only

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


def halves(Ns):
    """The fitting ranges of the supplementary tables: all sizes and two
    non-overlapping halves (smaller, larger)."""
    Ns = sorted(Ns)
    k = len(Ns) // 2
    return {'all': Ns, 'first': Ns[:k], 'second': Ns[k:]}


def exponents(R, Ns=None):
    """Exponents of one experiment fitted over network sizes Ns (default all).
    Returns the fitted slopes of P(c) and P(b|c) per stage ('all' = whole
    trajectory, 'i1' = first stage, 'i2' = second stage), the predicted
    exponents beta = -(slope P(c)) - (slope P(b|c)), and the observed exponent."""
    Ns = np.array(sorted(R) if Ns is None else Ns)
    mean = lambda k: np.array([np.nanmean(R[N][k]) for N in Ns])
    e = {'measured': slope(Ns, mean('mut'))}
    for v in ('all', 'i1', 'i2'):
        e[f'pc_{v}'] = slope(Ns, mean(f'pc_{v}'))
        e[f'pbc_{v}'] = slope(Ns, mean(f'pbc_{v}'))
        e[v] = -e[f'pc_{v}'] - e[f'pbc_{v}']
    return e


# ── drawing helpers ───────────────────────────────────────────────────────────

def letter(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom')


def size_ticks(N):
    return [25, 100, 400, 800] if max(N) <= 800 else [25, 100, 1000, 10000]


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
    blue, grey = '#3B8ED0', 'black'   # non-computing edges black, as in the main text

    def box(x, y, w, h, s, fc='white'):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                    fc=fc, ec='#404040', lw=0.8, zorder=3))
        ax.text(x, y, s, ha='center', va='center', fontsize=8, zorder=4)

    I1, I2 = (1.6, 9.2), (4.0, 9.2)
    chain = [(2.8, 7.7, '1'), (2.8, 6.5, '2'), (2.8, 5.3, '3'), (2.8, 3.2, 'L')]
    res = [(5.6, 6.2, 'L+1'), (7.0, 6.2, 'L+2'), (8.7, 6.2, 'N')]
    for x, y, _ in res:
        for (ix, iy) in (I1, I2):
            ax.plot([ix, x], [iy - 0.3, y + 0.35], color=grey, lw=0.6, zorder=1)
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


YLAB_BETA = 'Scaling exponent of number\nof mutations, $\\beta$'
STAGES = ('First stage', 'Second stage')


def interval_panel(ax, data, q, ylabel, legend_loc='lower left'):
    """P(c) or P(b|c), mean +- SEM: first stage (o, dashed fit), second stage (x, solid fit)."""
    for a in ALPHAS:
        R = data[a]
        N = np.array(list(R))
        for v, mk, ls, mfc in (('i1', 'o', '--', 'none'), ('i2', 'x', '-', COL[a])):
            ms = np.array([mean_sem(R[n], f'{q}_{v}') for n in N])
            ax.errorbar(N, ms[:, 0], ms[:, 1], fmt=mk, color=COL[a], mfc=mfc, ms=4.5, mew=1,
                        elinewidth=0.8, capsize=1.5, zorder=3)
            ax.plot(*fit_line(N, ms[:, 0]), ls=ls, color=COL[a], lw=1, zorder=2)
    logy(ax)
    logx(ax, N, size_ticks(N))
    ax.set_ylabel(ylabel)
    h = [plt.Line2D([], [], marker='o', mfc='none', color='k', ls='--', lw=1, ms=4.5),
         plt.Line2D([], [], marker='x', color='k', ls='-', lw=1, ms=4.5)]
    ax.legend(h, STAGES, loc=legend_loc)


def beta_axes(ax, values):
    """values: every exponent in the figure, so C and F share one y range."""
    ax.set_xticks(range(len(ALPHAS)), ALPHAS)
    ax.set_xlim(-0.4, len(ALPHAS) - 0.6)
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(YLAB_BETA)
    lo = np.floor(min(values) * 10 - 0.5) / 10
    hi = np.ceil(max(values) * 10 + 0.5) / 10
    ax.set_ylim(lo, hi + 0.3)                      # room for the legend
    ax.set_yticks(np.round(np.arange(lo + 0.1, hi + 0.01, 0.1), 1))
    ax.legend(loc='upper right')


def beta_values(ex):
    return [ex[a][k] for a in ALPHAS for k in ('measured', 'all', 'i1', 'i2')]


def whole_panel(ax, ex):
    """Panel C: observed exponent and whole-trajectory prediction (no error bars)."""
    xs = range(len(ALPHAS))
    ax.plot(xs, [ex[a]['measured'] for a in ALPHAS], 'o', color='k', ms=6, label='Observed', zorder=4)
    ax.plot(xs, [ex[a]['all'] for a in ALPHAS], 'o', color=GREY, ms=6,
            label='Predicted (whole-trajectory average)', zorder=3)
    beta_axes(ax, beta_values(ex))


def stage_panel(ax, ex):
    """Panel F: observed exponent, beta_1 (open circles) and beta_2 (crosses)."""
    xs = range(len(ALPHAS))
    ax.plot(xs, [ex[a]['measured'] for a in ALPHAS], 'o', color='k', ms=6, label='Observed', zorder=4)
    ax.plot(xs, [ex[a]['i1'] for a in ALPHAS], 'o', color=GREY, mfc='none', mew=1.2, ms=6,
            label=r'Predicted, first stage ($\beta_1$)', zorder=3)
    ax.plot(xs, [ex[a]['i2'] for a in ALPHAS], 'x', color=GREY, mew=1.4, ms=7,
            label=r'Predicted, second stage ($\beta_2$)', zorder=5)      # visible over a coinciding observed dot
    beta_axes(ax, beta_values(ex))


def mutations_panel(ax, data):
    """Mean total mutations +- SEM, with power-law fits over all sizes."""
    for a in ALPHAS:
        R = data[a]
        N = np.array(list(R))
        ms = np.array([mean_sem(R[n], 'mut') for n in N])
        ax.errorbar(N, ms[:, 0], ms[:, 1], fmt='o', color=COL[a], ms=4.5, elinewidth=0.8,
                    capsize=1.5, label=rf'$\alpha = {a}$', zorder=3)
        ax.plot(*fit_line(N, ms[:, 0]), color=COL[a], lw=1, zorder=2)
    logy(ax)
    logx(ax, N, size_ticks(N))
    ax.set_ylabel('Mean total number of mutations\nto evolve AND')
    ax.legend(loc='upper left')


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + '.png'), bbox_inches='tight')
    fig.savefig(os.path.join(FIGS, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


# ── figures ───────────────────────────────────────────────────────────────────

def figS7(data, ex):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    fig.subplots_adjust(wspace=0.42, hspace=0.38)
    schematic(axs[0, 0])
    letter(axs[0, 0], 'A', x=-0.05)
    mutations_panel(axs[0, 1], data)
    letter(axs[0, 1], 'B', x=-0.3)
    whole_panel(axs[0, 2], ex)
    letter(axs[0, 2], 'C', x=-0.3)
    interval_panel(axs[1, 0], data, 'pc', '$P(c)$')
    letter(axs[1, 0], 'D', x=-0.3)
    interval_panel(axs[1, 1], data, 'pbc', r'$P(b\,|\,c)$')
    letter(axs[1, 1], 'E', x=-0.3)
    stage_panel(axs[1, 2], ex)
    letter(axs[1, 2], 'F', x=-0.3)
    fig.text(0.9, 0.95, r'$N_P = 10^4$', ha='right', fontsize=11)
    save(fig, 'figS7')


def figS8(data, ex):
    """Same panels as S7 without the schematic: A = S7B, B = S7C, C = S7D, D = S7E, E = S7F."""
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 6, wspace=2.6, hspace=0.38)
    axA = fig.add_subplot(gs[0, 1:3])
    axB = fig.add_subplot(gs[0, 3:5])
    axC, axD, axE = (fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3))
    mutations_panel(axA, data)
    whole_panel(axB, ex)
    interval_panel(axC, data, 'pc', '$P(c)$')
    interval_panel(axD, data, 'pbc', r'$P(b\,|\,c)$')
    stage_panel(axE, ex)
    for ax, s in zip((axA, axB, axC, axD, axE), 'ABCDE'):
        letter(ax, s, x=-0.3)
    fig.text(0.9, 0.95, r'$N_P = 10$', ha='right', fontsize=11)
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
            letter(ax, 'ABCD'[2 * row + col])
            ax.set_title(f'{start.capitalize()} start, $N_P = {Np}$', fontsize=9, loc='left', pad=8)
    save(fig, 'figS_sampling_rule')
    return lines


ROWS = [('measured', 'Observed exponent')] + [
    (f'{q}_{v}' if q else v, f'{stage}: {name}')
    for v, stage in (('all', 'Whole trajectory'), ('i1', 'First stage'), ('i2', 'Second stage'))
    for q, name in (('pc', 'P(c) exponent'), ('pbc', 'P(b|c) exponent'), ('', 'predicted exponent'))]
RANGES = (('all', 'All sizes'), ('first', 'First half'), ('second', 'Second half'))
NP_NAME = {'1e4': ('Np = 10000', r'$N_P = 10^4$', 'S7'), '10': ('Np = 10', r'$N_P = 10$', 'S8')}
TEX_CAPTION = (
    r'Scaling exponents for simulations initialized with the intermediate networks of '
    r'Fig.~\ref{fig:figS7}A at %s (Fig.~\ref{fig:fig%s}). Exponents are least-squares slopes of '
    r'the logarithm of the mean quantity against $\log N$, fitted over all network sizes '
    r'($N = %s$) and over two non-overlapping halves (first half: $N = %s$; second half: '
    r'$N = %s$). Observed: exponent of the mean total number of mutations. Whole trajectory: '
    r'$P(c)$ and $P(b\mid c)$ averaged over all resident networks. First and second stage: '
    r'averaged over the resident networks before the first beneficial fixation, and from the '
    r'first up to the second beneficial fixation. Predicted exponent: $-(a+b)$, where $a$ and '
    r'$b$ are the fitted exponents of $P(c)$ and $P(b\mid c)$, computed before rounding, so it can differ by 0.01 from the sum of the rounded values shown.')


def range_table(data):
    """({alpha: {range: exponents}}, {range: network sizes})."""
    rng = halves(list(data[ALPHAS[0]]))
    return {a: {r: exponents(data[a], rng[r]) for r, _ in RANGES} for a in ALPHAS}, rng


def write_xlsx(tables, path):
    """Supplementary tables in the layout of Nida's Scaling_tables_by_population.xlsx."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    wb = Workbook()
    wb.remove(wb.active)
    for tag, (T, rng) in tables.items():
        ws = wb.create_sheet(NP_NAME[tag][0])
        heads = [('All network sizes', 'all'), ('First half', 'first'), ('Second half', 'second')]
        for i, (h, r) in enumerate(heads, 1):
            ws.cell(i, 1, f'{h}: N = ' + ', '.join(map(str, rng[r])))
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=4)
        row = 5
        for a in ALPHAS:
            ws.cell(row, 1, f'α = {a}').font = Font(bold=True)
            for j, (_, h) in enumerate(RANGES, 2):
                ws.cell(row, j, h).font = Font(bold=True)
                ws.cell(row, j).alignment = Alignment(horizontal='center')
            for k, name in ROWS:
                row += 1
                ws.cell(row, 1, name)
                for j, (r, _) in enumerate(RANGES, 2):
                    ws.cell(row, j, float(T[a][r][k])).number_format = '0.00'
            row += 2
        ws.column_dimensions['A'].width = 38
        for col in 'BCD':
            ws.column_dimensions[col].width = 13
    wb.save(path)


def write_tex(tables, path):
    """One LaTeX table per population size (Tables S2, S3); plain tabular, no extra packages."""
    out = ['% Generated by code/figures.py: one table per population size.\n\n']
    for tag, (T, rng) in tables.items():
        _, math, fig = NP_NAME[tag]
        sizes = lambda r: ', '.join(map(str, rng[r]))
        out += ['\\begin{table}[htbp]\n\\centering\n\\small\n',
                '\\caption{' + TEX_CAPTION % (math, fig, sizes('all'), sizes('first'), sizes('second')) + '}\n',
                f'\\label{{tab:exponents_np{tag}}}\n\\begin{{tabular}}{{lrrr}}\n\\hline\n']
        for a in ALPHAS:
            out.append(f'$\\alpha = {a}$ & All sizes & First half & Second half \\\\\n\\hline\n')
            for k, name in ROWS:
                name = name.replace('P(b|c)', r'$P(b\mid c)$').replace('P(c)', '$P(c)$')
                vals = ' & '.join(f'{T[a][r][k]:.2f}'.replace('-', '$-$') for r, _ in RANGES)
                out.append(f'{name} & {vals} \\\\\n')
            out.append('\\hline\n')
        out.append('\\end{tabular}\n\\end{table}\n\n')
    open(path, 'w').write(''.join(out))


def main():
    data, ex, tables = {}, {}, {}
    for tag in ('1e4', '10'):
        data[tag] = {a: runs(f'np{tag}_a{a}') for a in ALPHAS}
        tables[tag] = range_table(data[tag])
        ex[tag] = {a: tables[tag][0][a]['all'] for a in ALPHAS}
    figS7(data['1e4'], ex['1e4'])
    figS8(data['10'], ex['10'])
    rules = fig_rules()
    write_xlsx(tables, os.path.join(FIGS, 'scaling_tables.xlsx'))
    write_tex(tables, os.path.join(FIGS, 'scaling_tables.tex'))
    with open(os.path.join(FIGS, 'exponents.md'), 'w') as fh:
        fh.write('# Exponents behind Figs S7, S8 and the sampling-rule control\n\n'
                 '`python figures.py`. Exponent = least-squares slope of log(mean) against log N; '
                 'predicted beta = -(P(c) exponent) - (P(b|c) exponent). Panels C and F show the '
                 '"all sizes" column. Predicted values are computed before rounding, so they can differ by 0.01 from the sum of the rounded values. The same numbers are in `scaling_tables.xlsx` (layout of '
                 "Nida's template) and `scaling_tables.tex` (Tables S2, S3).\n")
        for tag in ('1e4', '10'):
            T, rng = tables[tag]
            fh.write(f'\n## {NP_NAME[tag][0]} (Fig. {NP_NAME[tag][2]})\n\n'
                     + ''.join(f'- {h}: N = {", ".join(map(str, rng[r]))}\n' for r, h in RANGES)
                     + '\n| alpha | quantity | all sizes | first half | second half |\n'
                     '|---|---|---|---|---|\n')
            for a in ALPHAS:
                for k, name in ROWS:
                    fh.write(f'| {a} | {name} | '
                             + ' | '.join(f'{T[a][r][k]:.2f}' for r, _ in RANGES) + ' |\n')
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

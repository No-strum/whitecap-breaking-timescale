"""Figure 1: observed concave and convex whitecaps (a-d) and the three conceptual
breaking schemes (e-j).

Data (data/):
    Figure01_<example>_frame<k>.png  the four growth-phase frames shown for each
                                     example (8-bit greyscale crops, contrast-stretched)
    Figure01_outlines.csv            whitecap boundary and swept-out area outline in
                                     each frame, in pixels of the crop
    Figure01_crest_length.csv        crest length L(t) over the growth phase
Panels (e)-(j) are analytic and need no data.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 20,
    'axes.linewidth': 1.0,
    'axes.titlesize': 28,
    'axes.labelsize': 24,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
})

CMAP_T = cm.jet
STROKE = [pe.withStroke(linewidth=3.2, foreground='black', alpha=0.55)]
FRAME_RATE = 12
FRAME_TAGS = ['i', 'ii', 'iii', 'iv']
EXAMPLES = [('concave', 'Concave', 'tab:green'), ('convex', 'Convex', 'tab:red')]


def frame_panels(fig, panels, pad=0.009):
    """Thin grey frame around each group of artists (one per column)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artists in panels:
        bounds = Bbox.union([a.get_tightbbox(renderer) for a in artists]
                            ).transformed(fig.transSubfigure.inverted())
        fig.add_artist(Rectangle(
            (bounds.x0 - pad, bounds.y0 - pad), bounds.width + 2 * pad, bounds.height + 2 * pad,
            transform=fig.transSubfigure, fill=False, edgecolor='0.65',
            linewidth=0.9, clip_on=False, zorder=0))


def time_label(i, i_A0):
    if i == 0:
        return '$t = 0$'
    if i == i_A0:
        return '$t = t_{A_0}$'
    return rf'$t = {i / i_A0:.2f}\,t_{{A_0}}$'


# ----------------------------------------------------------------------------
# (a)-(d): observed examples
# ----------------------------------------------------------------------------
def draw_examples(sub):
    crest = pd.read_csv(os.path.join(DATA, 'Figure01_crest_length.csv'))
    outlines = pd.read_csv(os.path.join(DATA, 'Figure01_outlines.csv'))
    norm_s = mcolors.Normalize(vmin=0, vmax=1)
    gs = sub.add_gridspec(2, len(EXAMPLES), height_ratios=[2.0, 1.0], left=0.07, right=0.90,
                          bottom=0.15, top=0.88, hspace=0.35, wspace=0.22)
    crest_axes = [sub.add_subplot(gs[1, k]) for k in range(len(EXAMPLES))]
    frame_axes, titles, letters = [], [], []
    for k, (tag, label, color) in enumerate(EXAMPLES):
        c = crest[crest.example == tag].sort_values('frame')
        s, L_t = c.t_over_tA0.values, c.L_m.values
        t_A0 = c.t_A0_s.iloc[0]
        shown = c.frame.values[c.shown.values == 1]
        i_A0 = shown[-1]
        mean_L = np.nanmean(L_t)

        # bottom: L(t) against t / t_A0
        ax = crest_axes[k]
        ax.plot(s, L_t, color=color, lw=3.0, marker='o', ms=6, zorder=3)
        ax.axhline(mean_L, color='k', ls='--', lw=1.8)
        ax.text(0.97, mean_L, rf'$\bar L$={mean_L:.2f} m', ha='right', va='bottom', fontsize=18,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
        ax.scatter(s[shown], L_t[shown], c=CMAP_T(norm_s(s[shown])), s=170,
                   edgecolors='k', linewidths=1.2, zorder=5)
        for ftag, i in zip(FRAME_TAGS, shown):
            ax.annotate(f'({ftag})', (s[i], L_t[i]), xytext=(0, 12), textcoords='offset points',
                        ha='center', va='bottom', fontsize=18,
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
        ax.set_xlim(-0.02, 1.04)
        ax.set_xticks([0, 1 / 3, 2 / 3, 1])
        ax.set_xticklabels(['0', '1/3', '2/3', '1'])
        ax.set_ylim(0, np.nanmax(L_t) * 1.35)
        ax.set_xlabel(rf'Normalised time $t / t_{{A_0}}$  ($t_{{A_0}}$ = {t_A0:.2f} s)')
        ax.set_ylabel('$L(t)$ (m)')
        ax.spines[['top', 'right']].set_visible(False)

        # top: the four frames, 2 x 2
        inner = gs[0, k].subgridspec(2, 2, hspace=0.22, wspace=0.04)
        axes = []
        for j, (ftag, i) in enumerate(zip(FRAME_TAGS, shown)):
            fax = sub.add_subplot(inner[j // 2, j % 2])
            axes.append(fax)
            img = mpimg.imread(os.path.join(DATA, f'Figure01_{tag}_frame{j + 1}.png'))
            fax.imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            o = outlines[(outlines.example == tag) & (outlines.frame == j + 1)]
            so = o[o.outline == 'swept_out']
            fax.plot(so.x_px, so.y_px, color='white', lw=1.5, linestyle='--', path_effects=STROKE)
            bd = o[o.outline == 'boundary']
            fax.plot(bd.x_px, bd.y_px, color=CMAP_T(norm_s(i / FRAME_RATE / t_A0)), lw=1.8,
                     solid_capstyle='round', path_effects=STROKE)
            fax.set_title(f'({ftag})  {time_label(i, i_A0)}', fontsize=20, pad=5)
            fax.set_xticks([])
            fax.set_yticks([])
            for spine in fax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_edgecolor('0.35')
        frame_axes.append(axes)
        box = gs[0, k].get_position(sub)
        titles.append(sub.text((box.x0 + box.x1) / 2, 0.97, f'{label} whitecap example',
                               ha='center', va='top', fontsize=28))
        letters.append((sub.text(box.x0, 0.97, f'({"abcd"[2 * k]})', ha='left', va='top', fontsize=28),
                        ax.text(-0.12, 1.04, f'({"abcd"[2 * k + 1]})', transform=ax.transAxes,
                                ha='left', va='bottom', fontsize=28)))

    handles = [Line2D([0], [0], color='white', lw=1.5, linestyle='--', path_effects=STROKE,
                      label='Swept-out area')]
    sub.canvas.draw()
    boxes = [a.get_position() for axes in frame_axes for a in axes]
    y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
    legends = []
    for axes in frame_axes:
        b = [a.get_position() for a in axes]
        center = (min(x.x0 for x in b) + max(x.x1 for x in b)) / 2
        legends.append(sub.legend(handles=handles, loc='upper center',
                                  bbox_to_anchor=(center, y0 - 0.012), fontsize=20,
                                  frameon=False, borderaxespad=0))
    cax = sub.add_axes([0.925, y0, 0.02, y1 - y0])
    cbar = sub.colorbar(cm.ScalarMappable(cmap=CMAP_T, norm=norm_s), cax=cax, ticks=[0, 1 / 3, 2 / 3, 1])
    cbar.ax.set_yticklabels(['0', '1/3', '2/3', '1'])
    cbar.set_label(r'Normalised time $t / t_{A_0}$', fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    cbar.outline.set_linewidth(0.6)
    frame_panels(sub, [[*f, c, t, lg, *lt] for f, c, t, lg, lt in
                       zip(frame_axes, crest_axes, titles, legends, letters)])


# ----------------------------------------------------------------------------
# (e)-(j): conceptual schemes with the same mean crest length over t_A0 = 1 s
# ----------------------------------------------------------------------------
def draw_schemes(sub):
    T_MAX, MEAN_L = 1, 1.0
    t = np.linspace(0, T_MAX, 120)
    trapz = getattr(np, 'trapezoid', None) or np.trapz

    def crest_length(p):
        return MEAN_L * (p + 1) * (t / T_MAX) ** p

    schemes = [('Concave', crest_length(1.8)), ('Linear', crest_length(1.0)),
               ('Convex', crest_length(1.0 / 3.0))]
    letters = [('e', 'f'), ('g', 'h'), ('i', 'j')]
    colors = ['tab:green', 'tab:blue', 'tab:red']
    wmax_common = max(w.max() for _, w in schemes)
    gs = sub.add_gridspec(2, 3, height_ratios=[1.25, 3], left=0.07, right=0.90,
                          bottom=0.13, top=0.86, hspace=0.75, wspace=0.48)
    top_axes = [sub.add_subplot(gs[0, i]) for i in range(3)]
    bottom_axes = [sub.add_subplot(gs[1, i]) for i in range(3)]
    for ax in bottom_axes[1:]:
        ax.sharey(bottom_axes[0])
    cmap = plt.get_cmap('jet')
    for top_ax, ax, color, (title, w), (lt, lb) in zip(top_axes, bottom_axes, colors, schemes, letters):
        mean_l = trapz(w, t) / T_MAX
        top_ax.plot(t, w, color=color, lw=3.0)
        top_ax.axhline(mean_l, color='k', ls='--', lw=1.8)
        top_ax.text(T_MAX * 0.97, mean_l, rf'$\bar L$={mean_l:.2f} m', ha='right', va='bottom',
                    fontsize=18, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
        top_ax.set_title(title, pad=12)
        top_ax.set_xlim(0, T_MAX)
        top_ax.set_ylim(0, w.max() * 1.18)
        top_ax.set_xlabel('Time elapsed (s)', fontsize=24)
        top_ax.set_ylabel('$L(t)$ (m)', fontsize=24)
        top_ax.tick_params(labelsize=20)
        top_ax.spines[['top', 'right']].set_visible(False)
        top_ax.text(-0.22, 1.12, f'({lt})', transform=top_ax.transAxes, ha='left', va='bottom', fontsize=26)

        left, right = -w / 2, w / 2
        verts = list(zip(left, t)) + list(zip(right[::-1], t[::-1]))
        patch = PathPatch(Path(verts + [verts[0]]), facecolor='none', edgecolor='none')
        ax.add_patch(patch)
        wmax = w.max()
        grad = np.linspace(T_MAX, 0, 500).reshape(-1, 1) * np.ones((1, 2))
        im = ax.imshow(grad, extent=[-wmax * 0.6, wmax * 0.6, 0, T_MAX], origin='lower',
                       aspect='auto', cmap=cmap, vmin=0, vmax=T_MAX)
        im.set_clip_path(patch)
        ax.plot(left, t, color='k', lw=1.2)
        ax.plot(right, t, color='k', lw=1.2)
        ax.plot([left[-1], right[-1]], [T_MAX, T_MAX], color='k', lw=1.2)
        ax.add_patch(Rectangle((-mean_l / 2, 0), mean_l, T_MAX, fill=False, edgecolor='k',
                               linestyle='--', linewidth=2.0, zorder=6))
        y_arrow = 0.15 * T_MAX
        ax.annotate('', xy=(mean_l / 2, y_arrow), xytext=(-mean_l / 2, y_arrow),
                    arrowprops=dict(arrowstyle='<->', color='k', lw=2.0, shrinkA=0, shrinkB=0), zorder=7)
        ax.text(0, y_arrow + 0.03 * T_MAX, r'$\bar L$', ha='center', va='bottom', fontsize=22, zorder=8,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
        ax.text(0.5, 1.04, rf'$L(t_{{A_0}})$ = {w.max():.2f} m', transform=ax.transAxes,
                ha='center', fontsize=20)
        ax.text(-0.22, 1.04, f'({lb})', transform=ax.transAxes, ha='left', va='bottom', fontsize=26)
        ax.set_xlim(-wmax_common * 0.55, wmax_common * 0.55)
        ax.set_ylim(0, T_MAX * 1.05)
        ax.set_aspect('auto')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Crest length $L(t)$ (m)')
    yticks = np.linspace(0, T_MAX, 6)
    bottom_axes[0].set_yticks(yticks)
    bottom_axes[0].set_yticklabels([f'{v:g}' for v in yticks])
    bottom_axes[0].set_ylabel('Time Elapsed (s)')
    cax = sub.add_axes([0.93, 0.13, 0.02, 0.62])
    cbar = sub.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=T_MAX)), cax=cax)
    cbar.set_label('Bubble persistence time (s)', fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    cbar.ax.invert_yaxis()
    frame_panels(sub, [[a, b] for a, b in zip(top_axes, bottom_axes)])


fig = plt.figure(figsize=(20, 20))
top, bottom = fig.subfigures(2, 1, height_ratios=[10.5, 9.5])
for sub in (top, bottom):
    sub.set_facecolor('white')
draw_examples(top)
draw_schemes(bottom)
os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure01.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
print('saved figures/Figure01.pdf')

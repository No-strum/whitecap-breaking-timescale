"""Figure 5: cumulative fraction of breaking events (a, c) and of whitecap area
(b, d) against breaking speed c (a, b) and breaking duration t_A0 (c, d).

Data (data/):
    Figure05_cdfs.csv  the empirical cumulative distribution of each acquisition, as the
                       (x, cumulative fraction) corners of the step curve; panels a, c
                       step once per breaking event
    acquisitions.csv   U10 of each acquisition (colour)
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv')).sort_values('U10_m_s')
cdfs = pd.read_csv(os.path.join(DATA, 'Figure05_cdfs.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

FRAME_RATE = 12
# t_A0 is a whole number of frames; the duration axis starts half a frame in
FRAME_BIN_STARTS = np.unique(np.round(np.geomspace(1, 121, 22)).astype(int))
FRAME_BIN_EDGES = (FRAME_BIN_STARTS - 0.5) / FRAME_RATE
PANELS = [('a', 'c', 'Event'), ('b', 'c', 'Area'), ('c', 'tA0', 'Event'), ('d', 'tA0', 'Area')]


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


fig, axes = plt.subplots(2, 2, figsize=(24, 18))
for ax, (letter, kind, what) in zip(axes.flat, PANELS):
    d = cdfs[cdfs.panel == letter]
    x_range = (0, 10) if kind == 'c' else (FRAME_BIN_EDGES[0], max(FRAME_BIN_EDGES[-1], d.x.max() * 1.1))
    for name, u10 in zip(acq.acquisition, acq.U10_m_s):
        a = d[d.acquisition == name]
        x, y = a.x.values, a.cumulative_fraction.values
        if x_range[1] > x[-1]:            # continue the final plateau to the edge of the axis
            x, y = np.r_[x, x_range[1]], np.r_[y, y[-1]]
        ax.plot(x, y, drawstyle='steps-post', color=cmap(norm(u10)), linewidth=4, alpha=0.6)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label('U10 [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel('c [m/s]' if kind == 'c' else r'$t_{A_o}$ [s]', fontsize=32)
    ax.set_ylabel(f'Cumulative {what} Fraction', fontsize=32)
    if kind == 'tA0':
        ax.set_xscale('log')
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.set_xlim(x_range)
    ax.set_ylim(0, 1.02)
    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=24)
    panel_label(ax, f'({letter})')
fig.tight_layout(w_pad=4, h_pad=3)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure05.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure05.pdf')

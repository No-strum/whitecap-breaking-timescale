"""Figure S2: the cumulative distributions of Figure 5 with breaking speed
normalised by the peak phase speed c_p (a, b) and breaking duration by the peak
period T_p (c, d), coloured by wave age c_p/U10.

Data (data/):
    Figure05_cdfs.csv  the same step curves as Figure 5
    acquisitions.csv   U10, c_p and T_p of each acquisition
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
acq['wave_age'] = acq.c_p_m_s / acq.U10_m_s
cdfs = pd.read_csv(os.path.join(DATA, 'Figure05_cdfs.csv'))
norm = mcolors.Normalize(vmin=acq.wave_age.min(), vmax=acq.wave_age.max())
cmap = cm.jet

FRAME_RATE = 12
FIRST_EDGE = 0.5 / FRAME_RATE          # half a frame, as in Figure 5
PANELS = [('a', 'c', 'Event'), ('b', 'c', 'Area'), ('c', 'tA0', 'Event'), ('d', 'tA0', 'Area')]


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


fig, axes = plt.subplots(2, 2, figsize=(24, 18))
for ax, (letter, kind, what) in zip(axes.flat, PANELS):
    d = cdfs[cdfs.panel == letter]
    scale = dict(zip(acq.acquisition, acq.c_p_m_s if kind == 'c' else acq.T_p_s))
    if kind == 'c':
        x_range = (0, 1)
    else:
        x_range = (min(FIRST_EDGE / s for s in scale.values()),
                   max(d[d.acquisition == n].x.max() / s for n, s in scale.items()) * 1.1)
    for name, wave_age in zip(acq.acquisition, acq.wave_age):
        a = d[d.acquisition == name]
        x, y = a.x.values / scale[name], a.cumulative_fraction.values
        if x_range[1] > x[-1]:
            x, y = np.r_[x, x_range[1]], np.r_[y, y[-1]]
        ax.plot(x, y, drawstyle='steps-post', color=cmap(norm(wave_age)), linewidth=4, alpha=0.6)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label(r'$c_p/U_{10}$ [-]', fontsize=28)
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel('c / cp [-]' if kind == 'c' else r'$t_{A_o}/T_p$ [-]', fontsize=32)
    ax.set_ylabel(f'Cumulative {what} Fraction', fontsize=32)
    if kind == 'tA0':
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.set_xlim(x_range)
    ax.set_ylim(0, 1.02)
    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=24)
    panel_label(ax, f'({letter})')
fig.tight_layout(w_pad=4, h_pad=3)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'FigureS2.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/FigureS2.pdf')

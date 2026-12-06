"""Figure S1: bin-averaged R = sigma_Ltau - C_Ltau against breaking speed c.

Data (data/):
    FigureS1_R_bins.csv  per acquisition and 0.6 m/s speed bin: mean R of the whitecaps
                         in the bin and its standard error
    acquisitions.csv     U10 of each acquisition (colour)
"""
import os

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv')).sort_values('U10_m_s')
d = pd.read_csv(os.path.join(DATA, 'FigureS1_R_bins.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

fig, ax = plt.subplots(figsize=(12, 9))
for name, u10 in zip(acq.acquisition, acq.U10_m_s):
    a = d[d.acquisition == name]
    color = cmap(norm(u10))
    ax.plot(a.x, a['mean'], color=color, linewidth=4.0, alpha=0.6, zorder=2)
    ax.errorbar(a.x, a['mean'], yerr=[a.err_lower, a.err_upper], fmt='none', ecolor=color,
                elinewidth=2.0, capsize=5, capthick=2.0, alpha=0.78, zorder=1)
    ax.scatter(a.x, a['mean'], color=color, marker='s', s=60, alpha=0.9, edgecolors=color,
               linewidths=1.0, zorder=3)
cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
cbar.outline.set_linewidth(1.8)
ax.set_xlabel(r'$c$ (m/s)', fontsize=32)
ax.set_ylabel(r'$R=\widetilde{\sigma}_{L\tau}-\mathcal{C}_{L\tau}$', fontsize=32)
# R = 0: the shape factor equals sigma_Ltau exactly
ax.axhline(0.0, color='0.2', linewidth=2.0, linestyle=(0, (6, 3)), zorder=4)
ax.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(ticker.MaxNLocator(nbins=6, min_n_ticks=4))
    axis.set_minor_locator(ticker.AutoMinorLocator(2))
for spine in ax.spines.values():
    spine.set_linewidth(1.8)
ax.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8, direction='in', top=True, right=True)
ax.tick_params(axis='both', which='minor', length=5, width=1.3, direction='in', top=True, right=True)
fig.tight_layout()

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'FigureS1.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/FigureS1.pdf')

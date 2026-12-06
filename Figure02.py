"""Figure 2: breaking crest length distribution Lambda(c) of every acquisition,
with the published distributions it is compared against.

Data (data/):
    Figure02_Lambda.csv      Lambda(c) per acquisition, on 0.6 m/s speed bins
    Figure02_literature.csv  digitised published Lambda(c): G08 (points), K20, KM10
                             and ST14 (regions); sources are cited in the caption
    acquisitions.csv         U10 of each acquisition (colour)
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv')).sort_values('U10_m_s')
lam = pd.read_csv(os.path.join(DATA, 'Figure02_Lambda.csv'))
lit = pd.read_csv(os.path.join(DATA, 'Figure02_literature.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

# muted fills, dark boundaries and hatches keep the literature apart from the jet curves
STYLES = {
    'G08': {'face': '#f2f2f2', 'edge': '#111111', 'hatch': None},
    'K20': {'face': '#d9d9d9', 'edge': '#4d4d4d', 'hatch': '///'},
    'KM10': {'face': '#eadcf2', 'edge': '#7a5195', 'hatch': '\\\\'},
    'ST14': {'face': '#f2dfc2', 'edge': '#9c6b30', 'hatch': '...'},
}
LABEL_SIZE, TICK_SIZE = 15, 13

fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
seen = set()
for series, d in lit.groupby('series', sort=True):
    source, kind = d.source.iloc[0], d.kind.iloc[0]
    st = STYLES[source]
    label = source if source not in seen else '_nolegend_'
    seen.add(source)
    if kind == 'region':
        ax.fill(d.c_m_s, d.Lambda_m2_s, facecolor=st['face'], edgecolor=st['edge'], hatch=st['hatch'],
                alpha=0.22, label=label, linewidth=1.1, zorder=1)
    else:
        ax.scatter(d.c_m_s, d.Lambda_m2_s, marker='^', label=label, facecolors=st['face'],
                   edgecolors=st['edge'], linewidths=1.0, s=34, alpha=0.95, zorder=5)
        ax.plot(d.c_m_s, d.Lambda_m2_s, color=st['edge'], linestyle='-', linewidth=1.0, alpha=0.7, zorder=4)

for name, u10 in zip(acq.acquisition, acq.U10_m_s):
    d = lam[lam.acquisition == name]
    ax.plot(d.c_m_s, d.Lambda_m2_s, color=cmap(norm(u10)), linewidth=2.3, alpha=0.92, zorder=3)

cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
cbar.set_label(r'$U_{10}$ (m s$^{-1}$)', fontsize=14)
cbar.ax.tick_params(labelsize=12, length=5, width=1.1)

ax.set_xlabel(r'$c$ (m s$^{-1}$)', fontsize=LABEL_SIZE)
ax.set_ylabel(r'$\Lambda(c)$ (m$^{-2}$ s)', fontsize=LABEL_SIZE)
ax.set_xscale('log')
ax.set_yscale('log')
ax.grid(True, which='major', color='0.85', linewidth=0.7)
ax.grid(True, which='minor', color='0.92', linewidth=0.4)
ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, length=6, width=1.2,
               direction='in', top=True, right=True)
ax.tick_params(axis='both', which='minor', length=3.5, width=0.9, direction='in', top=True, right=True)
for spine in ax.spines.values():
    spine.set_linewidth(1.2)

# c^-6 reference from c = 2.2 m/s, anchored at the top of the axis
peak_c = 2.2
xmin, xmax = ax.get_xlim()
ymin, ymax = ax.get_ylim()
x_ref = np.logspace(np.log10(peak_c), np.log10(xmax), 300)
C = ymax * peak_c ** 6
y_ref = C * x_ref ** -6.0
mask = (y_ref >= ymin) & (y_ref <= ymax)
ax.plot(x_ref[mask], y_ref[mask], ls=(0, (9, 3.5)), color='black', lw=1.8, alpha=0.9)
xa = x_ref[mask][0] * (x_ref[mask][-1] / x_ref[mask][0]) ** 0.1
ax.annotate(r'$c^{-6}$', xy=(xa, C * xa ** -6.0), xytext=(35, 10), textcoords='offset points',
            fontsize=LABEL_SIZE, color='black', ha='left', va='bottom',
            arrowprops=dict(arrowstyle='->', color='black', lw=1.2, shrinkA=4, shrinkB=0), zorder=6)

legend = ax.legend(fontsize=12, loc='lower left', frameon=True, framealpha=0.9, ncol=1,
                   handlelength=2.4, borderpad=0.5, labelspacing=0.4)
legend.set_in_layout(False)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure02.{ext}'), dpi=600, bbox_inches='tight',
                bbox_extra_artists=(legend,))
print('saved figures/Figure02.pdf')

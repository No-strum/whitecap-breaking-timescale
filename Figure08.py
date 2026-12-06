"""Figure 8: spectrally resolved closure ratio
zeta(c) = tau*(c) Lambda(c) c dc / W_g(c) dc for the six timescales of Figure 7,
one curve per acquisition, with +- 1 propagated standard error.

Data (data/):
    Figure08_zeta.csv  per panel, acquisition and 0.6 m/s speed bin: zeta and its SE
                       (bins holding a single whitecap, whose SE is undefined, are omitted)
    acquisitions.csv   U10 of each acquisition (colour)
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
zeta = pd.read_csv(os.path.join(DATA, 'Figure08_zeta.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

V = r'\left\langle \bar{\tau}_L\right\rangle_L'
LABELS = {'a': rf'(a) $\tau^{{*}}={V}(c)$',
          'b': rf'(b) $\tau^*(c)={V}\vert_{{v2}}$',
          'c': rf'(c) $\tau^*(c)={V}\vert_{{v3}}$',
          'd': rf'(d) $\tau^*(c)={V}\vert_{{v4}}$',
          'e': r'(e) $\tau^{*}=\left\langle \frac{t_{A_0}}{2} \right\rangle(c)$',
          'f': r'(f) $\tau^{*}=\gamma\,2\pi c/g$'}

fig, axes = plt.subplots(3, 2, figsize=(24, 27))
for ax, (letter, label) in zip(axes.flat, LABELS.items()):
    d = zeta[zeta.panel == letter]
    for name, u10 in zip(acq.acquisition, acq.U10_m_s):
        a = d[d.acquisition == name]
        if a.empty:
            continue
        color = cmap(norm(u10))
        x, v, se = a.c_m_s.values, a.zeta.values, a.zeta_se.values
        # +- 1 SE, the lower bar shortened so it stays positive on the log axis
        lower = np.divide(v * se, v + se, out=np.zeros_like(se), where=(v + se) > 0)
        ax.plot(x, v, color=color, linewidth=4, alpha=0.6, zorder=2)
        ax.scatter(x, v, color=color, s=60, alpha=0.9, zorder=3)
        ax.errorbar(x, v, yerr=np.vstack([lower, se]), fmt='none', ecolor=color,
                    elinewidth=2, capsize=5, capthick=2, alpha=0.78, zorder=1)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label('U10 [m/s]', fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    ax.set_xlabel('c [m/s]', fontsize=32)
    ax.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
    ax.set_yscale('log')
    ax.set_ylim(0.02, 50)
    ax.axhline(y=1, color='black', linestyle='--', linewidth=2, label=r'$\zeta(c)=1$')
    ax.legend(loc='lower right' if letter == 'f' else 'best', fontsize=26, frameon=False,
              handlelength=2.8, borderaxespad=0.6, labelspacing=0.5)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.tick_params(axis='both', labelsize=20)
    ax.annotate(label, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)
fig.tight_layout(w_pad=4, h_pad=3)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure08.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure08.pdf')

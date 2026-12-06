"""Figure S3: share of the covariance term in the breaking timescale,
sigma / (<tau_L><L t_A0> + sigma), against breaking speed c.

Data (data/):
    FigureS3_covariance_share.csv  per acquisition and 0.6 m/s speed bin
    acquisitions.csv               U10 of each acquisition (colour)
"""
import os

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv')).sort_values('U10_m_s')
d = pd.read_csv(os.path.join(DATA, 'FigureS3_covariance_share.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

fig, ax = plt.subplots(figsize=(12, 9))
for name, u10 in zip(acq.acquisition, acq.U10_m_s):
    a = d[d.acquisition == name]
    color = cmap(norm(u10))
    ax.plot(a.c_m_s, a.covariance_share, color=color, lw=4, alpha=0.6, zorder=2)
    ax.scatter(a.c_m_s, a.covariance_share, color=color, marker='s', s=60, alpha=0.9,
               edgecolors=color, linewidths=1.0, zorder=4)
ax.axhline(0, color='black', linestyle='--', linewidth=2, zorder=1)
ax.set_ylabel(r'$\widetilde{\sigma}_{\bar{L}t_{A_0}}(c)$', fontsize=32)
cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
cbar.outline.set_linewidth(1.8)
ax.set_xlim(0, 10)
ax.set_xlabel(r'$c$ (m/s)', fontsize=32)
ax.grid(True, which='both', ls='--', lw=0.8, alpha=0.5)
for sp in ax.spines.values():
    sp.set_linewidth(1.8)
ax.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8, direction='in', top=True, right=True)
ax.tick_params(axis='both', which='minor', length=5, width=1.3, direction='in', top=True, right=True)
fig.tight_layout()

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'FigureS3.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/FigureS3.pdf')

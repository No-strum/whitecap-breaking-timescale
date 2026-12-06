"""Figure 3: probability densities of the four dimensionless covariances, one
curve per acquisition, coloured by U10.

Data (data/):
    Figure03_covariance_pdfs.csv  PDF of each quantity per acquisition, on bins of
                                  width 0.03 shared by all acquisitions (x = bin centre)
    acquisitions.csv              U10 of each acquisition (colour)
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
pdfs = pd.read_csv(os.path.join(DATA, 'Figure03_covariance_pdfs.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

PANELS = [('a', 'sigma_ctau', r'$\widetilde{\sigma}_{c\tau}$'),
          ('b', 'sigma_Ltau', r'$\widetilde{\sigma}_{L\tau}$'),
          ('c', 'sigma_cL', r'$\widetilde{\sigma}_{cL}$'),
          ('d', 'mu_cLtau', r'$\widetilde{\mu}_{cL\tau}$')]


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


fig, axes = plt.subplots(2, 2, figsize=(24, 18))
for ax, (letter, quantity, xlabel) in zip(axes.flat, PANELS):
    d = pdfs[pdfs.quantity == quantity]
    for name, u10 in zip(acq.acquisition, acq.U10_m_s):
        a = d[d.acquisition == name]
        ax.plot(a.x, a.pdf, color=cmap(norm(u10)), linewidth=4, alpha=0.6)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label('U10 [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel(xlabel, fontsize=32)
    ax.set_ylabel('PDF', fontsize=32)
    ax.set_xlim(-0.6, 0.6)
    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=24)
    panel_label(ax, f'({letter})')
fig.tight_layout(w_pad=4, h_pad=3)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure03.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure03.pdf')

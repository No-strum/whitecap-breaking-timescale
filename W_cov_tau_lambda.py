"""Share of the tau-Lambda covariance in tau_bb(c), per velocity bin, for every acquisition.

    tau_bb(c) = (<tau_L> <L t_A0> + sigma_(tau_L)(L t_A0)) / <L t_A0>
Two figures:
  tau_lambda_covariance.png        covariance share of tau_bb (no error bars),
      sigma~_(L t_A0)(c) = sigma / (<tau_L> <L t_A0> + sigma) = 1 - <tau_L> / tau_bb(c)
  tau_lambda_covariance_ratio.png  tau_bb(c) / <tau_L> = 1 + sigma / (<tau_L> <L t_A0>),
      log axis, error bars = bootstrap standard deviation of log10(ratio), drawn as x/÷ 10^s

Checks the bracket in
    W_g(c) dc = c * tau_bb * Lambda(c) * dc * [1 + cov(tau_L,w, L_w)/(tau_bb * L_bar)]
against what W_stat.py line 1476-1480 actually computes, and plots the bracket
term as a function of c.

Per-event values are recovered from the saved scatter .mat files exactly as
W_acq.py's tau_samples_and_weights does:
    LpC595.mat  y = t_A0 * crest_length_mean          = L_w  (the per-event lambda)
    tau_cb.mat  y = tau_L_w * t_A0 * crest_length_mean = tau_w * L_w
"""
import os
import glob

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from figure_panel_frames import panel_label

BASE = 'W_stat/acq_data'
BIN_WIDTH = 0.6          # 3x the 0.2 m/s grid W_stat.py bins Lambda on
EDGES = np.arange(0.4, 10 + 1e-9, BIN_WIDTH)
MIN_COUNT = 5            # a covariance from 2 events is noise
N_BOOT = 500             # bootstrap resamples for the log-space standard error
rng = np.random.default_rng(0)


def cov_ratio(t_b, l_b):
    """tau_bb / <tau> = 1 + sigma / (<tau><L t_A0>) = <tau L t_A0> / (<tau><L t_A0>), along the last axis."""
    return (t_b * l_b).mean(-1) / (t_b.mean(-1) * l_b.mean(-1))


def tau_samples_and_weights(tau_mat, lp_mat):
    """Per-event (c, tau_L_w, L_w). Same recovery as W_acq.py."""
    x = np.asarray(tau_mat['x'], dtype=float).ravel()
    weighted_tau = np.asarray(tau_mat['y'], dtype=float).ravel()
    lp_x = np.asarray(lp_mat['x'], dtype=float).ravel()
    lp_w = np.asarray(lp_mat['y'], dtype=float).ravel()
    unique_x, inverse = np.unique(lp_x, return_inverse=True)
    low = np.full(unique_x.size, np.inf)
    high = np.full(unique_x.size, -np.inf)
    np.minimum.at(low, inverse, lp_w)
    np.maximum.at(high, inverse, lp_w)
    idx = np.clip(np.searchsorted(unique_x, x), 0, unique_x.size - 1)
    matched = (unique_x[idx] == x) & np.isclose(low[idx], high[idx], rtol=1e-12, atol=0)
    if not np.all(matched):
        raise ValueError(f'{matched.size - matched.sum()} ambiguous weights')
    w = low[idx]
    return x, weighted_tau / w, w


records = []
for tau_path in sorted(glob.glob(os.path.join(BASE, '*', 'tau_cb.mat'))):
    acq = os.path.dirname(tau_path)
    lp_path = os.path.join(acq, 'LpC595.mat')
    if not os.path.exists(lp_path):
        continue
    tau_mat = sio.loadmat(tau_path, squeeze_me=True)
    lp_mat = sio.loadmat(lp_path, squeeze_me=True)
    c, tau, lam = tau_samples_and_weights(tau_mat, lp_mat)
    good = np.isfinite(c) & np.isfinite(tau) & np.isfinite(lam) & (lam > 0)
    c, tau, lam = c[good], tau[good], lam[good]

    centres, sigma, share, log_se, n_bin, w_over_u = [], [], [], [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (c >= lo) & (c < hi)
        if m.sum() < MIN_COUNT:
            continue
        t_b, l_b = tau[m], lam[m]
        tau_mean, lam_mean = t_b.mean(), l_b.mean()
        if tau_mean <= 0 or lam_mean <= 0:
            continue
        cov = np.cov(t_b, l_b, bias=True)[0, 1]        # population cov, as in W_stat
        centres.append(0.5 * (lo + hi))
        sigma.append(cov / (tau_mean * lam_mean))
        share.append(cov / (tau_mean * lam_mean + cov))
        boot = rng.integers(0, m.sum(), size=(N_BOOT, m.sum()))
        log_se.append(np.std(np.log10(cov_ratio(t_b[boot], l_b[boot])), ddof=1))
        n_bin.append(m.sum())
        # the quantity W_stat actually uses: the Lambda-weighted mean of tau
        w_over_u.append((np.sum(t_b * l_b) / np.sum(l_b)) / tau_mean)

    records.append(dict(
        name=os.path.basename(acq), u10=float(tau_mat.get('U10', np.nan)),
        c=np.array(centres), sigma=np.array(sigma), n=np.array(n_bin),
        share=np.array(share), log_se=np.array(log_se),
        ratio=np.array(w_over_u)))

print(f'{len(records)} acquisitions\n')

# --- verification: weighted mean / unweighted mean must equal 1 + sigma -------
all_sig = np.concatenate([r['sigma'] for r in records])
all_rat = np.concatenate([r['ratio'] for r in records])
err = np.abs(all_rat - (1 + all_sig))
print('identity check   tau_weighted / tau_unweighted  ==  1 + cov/(tau_bar*L_bar)')
print(f'  bins: {all_sig.size}   max |difference|: {err.max():.3e}   '
      f'(machine precision => the bracket IS the weighting)\n')

print('bracket term [1 + sigma] by acquisition:')
print(f'  {"acquisition":30s} {"U10":>5s} {"bins":>5s} {"median":>8s} {"min":>7s} {"max":>7s}')
for r in sorted(records, key=lambda d: d['u10']):
    s = 1 + r['sigma']
    print(f"  {r['name']:30s} {r['u10']:5.2f} {r['sigma'].size:5d} "
          f"{np.median(s):8.3f} {s.min():7.3f} {s.max():7.3f}")
s_all = 1 + all_sig
q1, med, q3 = np.percentile(s_all, [25, 50, 75])
print(f'\n  pooled: median {med:.3f}  IQR [{q1:.3f}, {q3:.3f}]  '
      f'range [{s_all.min():.3f}, {s_all.max():.3f}]')
all_share = np.concatenate([r['share'] for r in records])
q1, med, q3 = np.percentile(all_share, [25, 50, 75])
print(f'covariance share of tau_bb, sigma/(<tau><Lt> + sigma): median {med:.3f}  '
      f'IQR [{q1:.3f}, {q3:.3f}]  range [{all_share.min():.3f}, {all_share.max():.3f}]')

# --- plot --------------------------------------------------------------------
u10 = [r['u10'] for r in records if np.isfinite(r['u10'])]
norm = mcolors.Normalize(vmin=min(u10), vmax=max(u10))
cmap = cm.jet



def style(fig, ax):
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
    cbar.outline.set_linewidth(1.8)
    # linear speed axis with the bins at their centres, as in the other assembly figures
    ax.set_xlim(0, 10)
    ax.set_xlabel(r'$c$ (m/s)', fontsize=32)
    ax.grid(True, which='both', ls='--', lw=0.8, alpha=0.5)
    for sp in ax.spines.values():
        sp.set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8,
                   direction='in', top=True, right=True)
    ax.tick_params(axis='both', which='minor', length=5, width=1.3,
                   direction='in', top=True, right=True)


def save(fig, name):
    fig.tight_layout()
    out = os.path.join(BASE, name)
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print('saved', out)


# (1) covariance share of tau_bb, no error bars
fig, ax = plt.subplots(figsize=(12, 9))
for r in sorted(records, key=lambda d: d['u10']):
    color = cmap(norm(r['u10'])) if np.isfinite(r['u10']) else 'gray'
    ax.plot(r['c'], r['share'], color=color, lw=4, alpha=0.6, zorder=2)
    ax.scatter(r['c'], r['share'], color=color, marker='s', s=60, alpha=0.9,
               edgecolors=color, linewidths=1.0, zorder=4)
ax.axhline(0, color='black', linestyle='--', linewidth=2, zorder=1)
ax.set_ylabel(r'$\widetilde{\sigma}_{\bar{L}t_{A_0}}(c)$', fontsize=32)
style(fig, ax)
print()
save(fig, 'tau_lambda_covariance.png')

# (2) tau_bb / <tau_L> = 1 + sigma/(<tau_L><L t_A0>), log axis, log-space bootstrap SD
fig, ax = plt.subplots(figsize=(12, 9))
for r in sorted(records, key=lambda d: d['u10']):
    color = cmap(norm(r['u10'])) if np.isfinite(r['u10']) else 'gray'
    y = 1 + r['sigma']
    ax.plot(r['c'], y, color=color, lw=4, alpha=0.6, zorder=2)
    ax.errorbar(r['c'], y, yerr=[y * (1 - 10 ** -r['log_se']), y * (10 ** r['log_se'] - 1)],
                fmt='none', ecolor=color, elinewidth=2, capsize=5, capthick=2, alpha=0.8, zorder=3)
    ax.scatter(r['c'], y, color=color, marker='s', s=60, alpha=0.9,
               edgecolors=color, linewidths=1.0, zorder=4)
ax.axhline(1, color='black', linestyle='--', linewidth=2, zorder=1)
ax.set_yscale('log')
ax.set_yticks([v for v in (0.5, 1, 2, 5, 10, 20) if 0.8 <= v <= 1.3 * max(1 + all_sig.max(), 1)])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:g}'))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel(r'$1+\widetilde{\sigma}_{(\bar{\tau}_L)(\bar{L}t_{A_0})}(c)$', fontsize=32)
style(fig, ax)
panel_label(ax, '(b)')   # Figure 4b of the paper
save(fig, 'tau_lambda_covariance_ratio.png')

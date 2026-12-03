import os
import glob
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

from figure_panel_frames import panel_label

# Publication font sizes, matching W_scatter_assemble.py and W_PDF_assembly.py so
# every paper figure carries the same type size once the panels are tiled and
# reduced to the journal page (ZT 2026-12-03). Previously 28/20.
CDF_LABEL_FONTSIZE = 32
CDF_TICK_FONTSIZE = 24
CDF_COLORBAR_LABELSIZE = 28
CDF_COLORBAR_TICKSIZE = 24

base_dir = r"W_stat/acq_data"
# panel labels of the paper figures (Figure 5, ZT 2026-11-26)
PAPER_PANELS = {'cb_vs_cumN': '(a)', 'cb_vs_cumA': '(b)', 'tA0_vs_cumN': '(c)', 'tA0_vs_cumA': '(d)'}
cdf_prefix = "whitecap_stat_CDF_"
selected_ticks = [0.4, 0.8, 1, 2, 3, 4, 5, 6, 7, 8]

# Collect every saved CDF, grouped by save_label, with acquisition U10 and cp.
records_by_label = {}
for cdf_path in glob.glob(os.path.join(base_dir, '**', cdf_prefix + '*.mat'), recursive=True):
    acq_dir = os.path.dirname(cdf_path)
    fname = os.path.basename(cdf_path)
    if fname == 'whitecap_stat_CDF_A0_vs_cumE.mat':
        continue
    save_label = fname[len(cdf_prefix):-len('.mat')]

    # U10 and cp live in At_cb.mat alongside the CDF (same convention as W_acq.py)
    u10 = np.nan
    cp = np.nan
    at_path = os.path.join(acq_dir, 'At_cb.mat')
    if os.path.exists(at_path):
        try:
            at_mat = sio.loadmat(at_path, squeeze_me=True, struct_as_record=False)
            u10 = float(at_mat.get('U10', np.nan))
            cp = float(at_mat.get('cp', np.nan))
        except Exception as exc:
            print(f"Could not read U10 or cp in {acq_dir}: {exc}")

    try:
        mat = sio.loadmat(cdf_path, squeeze_me=True)
    except Exception as exc:
        print(f"Error loading {cdf_path}: {exc}")
        continue

    records_by_label.setdefault(save_label, []).append({
        'path': acq_dir,
        'u10': u10,
        'cp': cp,
        'cp_u10': cp / u10 if np.isfinite(cp) and np.isfinite(u10) and u10 > 0 else np.nan,
        'xvals': np.asarray(mat['xvals'], dtype=float).ravel(),
        'cum_energy': np.asarray(mat['cum_energy'], dtype=float).ravel(),
        'normalize': bool(np.ravel(mat['normalize'])[0]),
        'x_log': bool(np.ravel(mat['x_log'])[0]),
        'name': str(mat['name']),
        'x_name': str(mat['x_name']),
        'x_label': str(mat['x_label']),
    })

# Cumulative fraction of breaking events against breaking speed (cb_vs_cumN), from the
# per-event speeds W_stat saves with the c PDF (props), one empirical CDF per acquisition.
speed_pdf_name = 'whitecap_stat_PDF_1D_barc_i_operatornamemean_left_s_i_5text_95_right.mat'
for pdf_path in glob.glob(os.path.join(base_dir, '**', speed_pdf_name), recursive=True):
    acq_dir = os.path.dirname(pdf_path)
    at_path = os.path.join(acq_dir, 'At_cb.mat')
    if not os.path.exists(at_path):
        continue
    at_mat = sio.loadmat(at_path, squeeze_me=True, struct_as_record=False)
    u10 = float(at_mat.get('U10', np.nan))
    cp = float(at_mat.get('cp', np.nan))
    speeds = np.asarray(sio.loadmat(pdf_path, squeeze_me=True)['props'], dtype=float).ravel()
    speeds = np.sort(speeds[np.isfinite(speeds) & (speeds > 0)])
    if not speeds.size:
        continue
    records_by_label.setdefault('cb_vs_cumN', []).append({
        'path': acq_dir,
        'u10': u10,
        'cp': cp,
        'cp_u10': cp / u10 if np.isfinite(cp) and np.isfinite(u10) and u10 > 0 else np.nan,
        'xvals': np.r_[0.0, speeds],
        'cum_energy': np.r_[0.0, np.arange(1, speeds.size + 1) / speeds.size],
        'normalize': True,
        'x_log': False,
        'name': 'Event',
        'x_name': 'Breaking Velocity',
        'x_label': r'$c$ (m/s)',
    })

# Cumulative fraction of events (tA0_vs_cumN) and of whitecap area A_0 (tA0_vs_cumA)
# against breaking duration t_A0, from the per-event (A_0, t_A0) pairs W_stat exports as
# A0_vs_tA0.mat (x = A_0, y = t_A0; events with t_A0 > 0). t_A0 is a whole number of
# frames, so the empirical CDFs step at the same frame values in every acquisition.
for pair_path in glob.glob(os.path.join(base_dir, '**', 'A0_vs_tA0.mat'), recursive=True):
    acq_dir = os.path.dirname(pair_path)
    at_path = os.path.join(acq_dir, 'At_cb.mat')
    if not os.path.exists(at_path):
        continue
    at_mat = sio.loadmat(at_path, squeeze_me=True, struct_as_record=False)
    u10 = float(at_mat.get('U10', np.nan))
    cp = float(at_mat.get('cp', np.nan))
    pair = sio.loadmat(pair_path, squeeze_me=True)
    area = np.asarray(pair['x'], dtype=float).ravel()
    t_a0 = np.asarray(pair['y'], dtype=float).ravel()
    ok = np.isfinite(area) & np.isfinite(t_a0) & (area > 0) & (t_a0 > 0)
    order = np.argsort(t_a0[ok], kind='stable')
    t_sorted, area_sorted = t_a0[ok][order], area[ok][order]
    if not t_sorted.size:
        continue
    for label, name, cum in (
            ('tA0_vs_cumN', 'Event', np.arange(1, t_sorted.size + 1) / t_sorted.size),
            ('tA0_vs_cumA', 'Area', np.cumsum(area_sorted) / area_sorted.sum())):
        records_by_label.setdefault(label, []).append({
            'path': acq_dir,
            'u10': u10,
            'cp': cp,
            'cp_u10': cp / u10 if np.isfinite(cp) and np.isfinite(u10) and u10 > 0 else np.nan,
            'xvals': np.r_[0.0, t_sorted],
            'cum_energy': np.r_[0.0, cum],
            'normalize': True,
            'x_log': False,
            'name': name,
            'x_name': 'Breaking Duration',
            'x_label': r'$t_{A_0}$ (s)',
            'x_kind': 'tA0',
        })

if not records_by_label:
    raise RuntimeError(f"No {cdf_prefix}*.mat files found under {base_dir}.")

# Shared U10 colour scale for dimensional-speed figures.
all_u10 = [r['u10'] for recs in records_by_label.values() for r in recs
           if not np.isnan(r['u10'])]
norm_u10 = mcolors.Normalize(vmin=min(all_u10), vmax=max(all_u10)) if all_u10 else None
# Shared wave-age colour scale for c/cp figures.
all_cp_u10 = [r['cp_u10'] for recs in records_by_label.values() for r in recs
              if np.isfinite(r['cp_u10'])]
norm_cp_u10 = (mcolors.Normalize(vmin=min(all_cp_u10), vmax=max(all_cp_u10))
               if all_cp_u10 else None)
cmap = cm.jet

G = 9.81
FRAME_RATE = 12
# Whole-frame t_A0 bins of the Ta0cltau_l / Ta0Beta_ll scatter figures
# (W_scatter_assemble.FRAME_BIN_EDGES); the dimensional t_A0 CDFs use a log x
# axis starting at the same first edge (half a frame).
FRAME_BIN_STARTS = np.unique(np.round(np.geomspace(1, 121, 22)).astype(int))
FRAME_BIN_EDGES = (FRAME_BIN_STARTS - 0.5) / FRAME_RATE
TA0_LOG_TICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]


def draw_cdf(ax, x, y, x_right, color):
    """Step CDF continued flat at its final value out to the right edge of the axis,
    so a curve whose longest event ends early still shows its plateau ("roof")."""
    if x_right > x[-1]:
        x, y = np.r_[x, x_right], np.r_[y, y[-1]]
    ax.plot(x, y, drawstyle='steps-post', color=color, linewidth=4, alpha=0.6)


def scale_of(r, kind):
    """Normaliser of the x variable: c_p for speeds, T_p = 2 pi c_p / g for durations."""
    return r['cp'] if kind == 'c' else 2 * np.pi * r['cp'] / G


def upper_limit(records, scale=lambda r: 1.0, level=0.99):
    """x range for the duration CDFs: where the slowest curve reaches `level`, rounded up."""
    q = max(r['xvals'][np.argmax(r['cum_energy'] >= level)] / scale(r) for r in records)
    step = 1.0 if q > 5 else (0.5 if q > 1 else 0.1)
    return np.ceil(q / step) * step


for save_label, records in records_by_label.items():
    records.sort(key=lambda d: (np.isnan(d['u10']), d['u10']))
    meta = records[0]
    kind = meta.get('x_kind', 'c')

    if 'breaking velocity' in meta['x_name'].lower():
        x_range = (0, 10)
    elif kind == 'tA0':
        # log axis from half a frame (first scatter bin edge) past the longest event
        x_range = (FRAME_BIN_EDGES[0],
                   max(FRAME_BIN_EDGES[-1], max(r['xvals'][-1] for r in records) * 1.1))
    else:
        x_range = None

    fig, ax = plt.subplots(figsize=(12, 9))
    for r in records:
        if norm_u10 is not None and not np.isnan(r['u10']):
            color = cmap(norm_u10(r['u10']))
        else:
            color = 'gray'
        x, y = r['xvals'], r['cum_energy']
        if kind == 'tA0':
            x, y = x[1:], y[1:]      # drop the (0, 0) anchor, which a log axis cannot show
        draw_cdf(ax, x, y, x_range[1] if x_range else x[-1], color)
    if norm_u10 is not None:
        cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax)
        cbar.set_label('U10 [m/s]', fontsize=CDF_COLORBAR_LABELSIZE)
        cbar.ax.tick_params(labelsize=CDF_COLORBAR_TICKSIZE)
    ax.set_xlabel("c [m/s]" if kind == 'c' else r"$t_{A_o}$ [s]", fontsize=CDF_LABEL_FONTSIZE)
    ax.set_ylabel(f"Cumulative {meta['name']} Fraction" if meta['normalize']
                  else f"Cumulative {meta['name']}", fontsize=CDF_LABEL_FONTSIZE)
    # ax.set_title(f"Cumulative {meta['name']} vs {meta['x_name']} (all acquisitions)",
    #              fontsize=28)
    if meta['x_log']:
        # ax.set_xscale('log')
        # ax.set_xticks(selected_ticks)
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    if kind == 'tA0':
        ax.set_xscale('log')
        ax.set_xticks(TA0_LOG_TICKS)
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    if x_range is not None:
        ax.set_xlim(x_range)
    if meta['normalize']:
        ax.set_ylim(0, 1.02)
    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=CDF_TICK_FONTSIZE)
    if save_label in PAPER_PANELS:
        panel_label(ax, PAPER_PANELS[save_label])
    fig.tight_layout()
    output_path = os.path.join(base_dir, f'CDF_assembly_{save_label}.png')
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Saved assembly of {len(records)} CDFs to {output_path}")

    if kind == 'c':
        x_range_ = (0, 1)
    else:
        # log axis, same construction as the dimensional t_A0 CDF: from half a frame
        # (in units of each acquisition's T_p) to past the longest normalised event
        x_range_ = (min(FRAME_BIN_EDGES[0] / scale_of(r, kind) for r in records),
                    max(r['xvals'][-1] / scale_of(r, kind) for r in records) * 1.1)
    fig_, ax_ = plt.subplots(figsize=(12, 9))
    for r in records:
        if norm_cp_u10 is not None and np.isfinite(r['cp_u10']):
            color = cmap(norm_cp_u10(r['cp_u10']))
        else:
            color = 'gray'
        x, y = r['xvals'] / scale_of(r, kind), r['cum_energy']
        if kind == 'tA0':
            x, y = x[1:], y[1:]      # drop the (0, 0) anchor, which a log axis cannot show
        draw_cdf(ax_, x, y, x_range_[1], color)
    if norm_cp_u10 is not None:
        cbar = fig_.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_cp_u10), ax=ax_)
        cbar.set_label(r'$c_p/U_{10}$ [-]', fontsize=CDF_COLORBAR_LABELSIZE)
        cbar.ax.tick_params(labelsize=CDF_COLORBAR_TICKSIZE)
    ax_.set_xlabel("c / cp [-]" if kind == 'c' else r"$t_{A_o}/T_p$ [-]", fontsize=CDF_LABEL_FONTSIZE)
    ax_.set_ylabel(f"Cumulative {meta['name']} Fraction" if meta['normalize']
                  else f"Cumulative {meta['name']}", fontsize=CDF_LABEL_FONTSIZE)
    # ax.set_title(f"Cumulative {meta['name']} vs {meta['x_name']} (all acquisitions)",
    #              fontsize=28)
    if kind == 'tA0':
        ax_.set_xscale('log')
        ax_.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax_.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax_.set_xlim(x_range_)
    ax_.set_ylim(0, 1.02)
    ax_.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax_.tick_params(axis='both', labelsize=CDF_TICK_FONTSIZE)
    fig_.tight_layout()
    output_path = os.path.join(base_dir, f'CDF_assembly_{save_label}_by_{"cp" if kind == "c" else "Tp"}.png')
    fig_.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Saved assembly of {len(records)} CDFs to {output_path}")


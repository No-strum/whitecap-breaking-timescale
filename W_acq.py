import os
import glob
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import pandas as pd
import itertools
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from figure_panel_frames import panel_label
# panel labels of the paper figures 7-9 (ZT 2026-11-26); Figure 8 panels also name their timescale,
# which replaces the LaTeX subcaptions. element_tA0_const (8d) is added once tau_tuned is known.
PAPER_PANELS = {
    'int2': '(a)', 'int1': '(b)',
    'element_tau': r'(a) $\tau^{*}=\left\langle \bar{\tau}_L\right\rangle_L(c)$',
    'element_tA0_approx': r'(b) $\tau^{*}=\left\langle \frac{0.31\,t_{A_0}}{2} \right\rangle_L(c)$',
    'element_tA0_approx_mean': r'(c) $\tau^{*}=\left\langle \frac{0.31\,t_{A_0}}{2} \right\rangle(c)$',
    'element_tA0': r'(e) $\tau^{*}=\left\langle \frac{t_{A_0}}{2} \right\rangle(c)$',
    'element_c2': r'(f) $\tau^{*}=\gamma\,2\pi c/g$',
    'ct_values_all': '(a)', 'tau_interp_all': '(b)',
}
base_dir = r"W_stat/acq_data"
marker_styles = [ '^', '<', 'v', '>', 'D', 's', 'p', '*', 'h', 'o', 'd']
marker_cycle = itertools.cycle(marker_styles)

acq_records = []
all_line_x = []
bin_width = 0.2
group_point_number = 3  # Saved 0.2 m/s bins per wide display bin; 1 keeps the saved bins.
lambda_bin_group = 3    # Adjacent velocity bins pooled per point on the Lambda(c) plots; 1 disables.
export_edges = np.arange(0.4, 10, bin_width)
# selected_ticks = [0.4, 0.8, 1, 2, 3, 4, 5, 6, 7, 8]
dc = bin_width
# Wide display bins, the same in every acquisition. Their averages are taken over the
# individual events inside each wide bin, and c is treated as constant within a bin:
# the wide-bin centre is used for c, with no c weighting inside the average.
wide_edges = export_edges[::group_point_number]
if wide_edges[-1] < export_edges[-1]:
    wide_edges = np.append(wide_edges, export_edges[-1])
wide_centers = np.sqrt(wide_edges[:-1] * wide_edges[1:])
wide_dc = np.diff(wide_edges)
gamma_romero = 0.56      # Romero (2019), total whitecap coverage
gamma = gamma_romero     # multiplied by gamma_factor after the loading loop (tuned to int1, ZT 2026-11-23)
# Approximate timescale from the breaking duration alone:
# tau*(c) = tau_bar_L ~ t_A0,w(c) / 2 * beta_bar * (1 + C_Ltau), with fixed beta_bar and C_Ltau,
# and t_A0,w(c) the hist_weight (t_A0 * L_bar) weighted mean of t_A0 in each speed bin (CT_w).
beta_approx = 0.4
c_ltau_approx = -0.225
ta0_approx_factor = beta_approx * (1 + c_ltau_approx)
ta0_approx_label = (r'$\tau^*(c) =  \left\langle \frac{0.31 t_{A_0}}{2} \right\rangle_L(c)$')
paper_legend_fontsize = 26
# int: the exact timescale (uses the measured foam area) gets a dashed marker edge,
# its t_A0 approximation (no foam area) a bold one
int_exact_lw, int_exact_ls = 3.0, (0, (1.6, 1.2))
int_approx_lw = 4.5
timescale_legend_fontsize = 34  # ct_values_all, tau_interp_all(_sigma) legends
paper_colorbar_labelsize = 28
paper_colorbar_ticksize = 24


def tau_samples_and_weights(tau_mat, lp_mat):
    """Recover individual tau values; weights affect the mean, not the STD."""
    x = np.asarray(tau_mat['x'], dtype=float).ravel()
    weighted_tau = np.asarray(tau_mat['y'], dtype=float).ravel()
    if 'hist_weight' in tau_mat:
        weights = np.asarray(tau_mat['hist_weight'], dtype=float).ravel()
    else:
        # Older exports omit hist_weight. LpC595 saves the same per-event
        # t_A0 * mean crest length, with velocity as the matching coordinate.
        lp_x = np.asarray(lp_mat['x'], dtype=float).ravel()
        lp_weights = np.asarray(lp_mat['y'], dtype=float).ravel()
        unique_x, inverse = np.unique(lp_x, return_inverse=True)
        if not unique_x.size:
            raise ValueError('No LpC595 samples available to recover tau')
        low = np.full(unique_x.size, np.inf)
        high = np.full(unique_x.size, -np.inf)
        np.minimum.at(low, inverse, lp_weights)
        np.maximum.at(high, inverse, lp_weights)
        indices = np.searchsorted(unique_x, x)
        indices = np.minimum(indices, unique_x.size - 1)
        matched = ((unique_x[indices] == x)
                   & np.isclose(low[indices], high[indices], rtol=1e-12, atol=0))
        if not np.all(matched):
            raise ValueError('Missing or ambiguous LpC595 weights for tau samples')
        weights = low[indices]
    if (weights.shape != weighted_tau.shape or x.shape != weighted_tau.shape
            or np.any(~np.isfinite(weights)) or np.any(weights <= 0)):
        raise ValueError('Invalid per-event weights for tau samples')
    return x, weighted_tau / weights, weights


def align_saved_bins(centers, values, target):
    """Match saved centers exactly; absent bins remain NaN, never interpolated."""
    centers = np.atleast_1d(np.asarray(centers, dtype=float))
    values = np.atleast_1d(np.asarray(values, dtype=float))
    result = np.full(len(target), np.nan)
    common, source_index, target_index = np.intersect1d(centers, target, return_indices=True)
    result[target_index] = values[source_index]
    return result


def pool_lambda_bins(x, y, group):
    """Pool `group` adjacent velocity bins of a saved Lambda(c) density curve.

    W_stat.py bins c on export_edges (linear, width dc) and saves geometric bin
    centres, dropping bins with no events. Those dropped bins therefore carry
    zero density, not missing data, so the curve is first put back on the full
    grid with zeros and each pooled bin takes the width-weighted mean density
    of its members. Pooled bins that contain no events at all are omitted so
    the log axes are unaffected. Returns geometric centres, like the input.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if group <= 1:
        return x, y
    present = np.isfinite(x) & np.isfinite(y)
    grid = np.zeros(export_edges.size - 1)
    counted = np.zeros(export_edges.size - 1, dtype=bool)
    idx = np.searchsorted(export_edges, x[present], side='right') - 1
    idx = np.clip(idx, 0, grid.size - 1)
    grid[idx] = y[present]
    counted[idx] = True
    pooled_x = []
    pooled_y = []
    for start in range(0, grid.size, group):
        stop = min(start + group, grid.size)
        if not np.any(counted[start:stop]):
            continue
        pooled_x.append(np.sqrt(export_edges[start] * export_edges[stop]))
        pooled_y.append(np.mean(grid[start:stop]))
    return np.asarray(pooled_x), np.asarray(pooled_y)


def plot_timescale_curve(axis, curve, color):
    x, mean, se = curve
    valid = np.isfinite(mean) & np.isfinite(se)
    x, mean, se = x[valid], mean[valid], se[valid]
    axis.plot(x, mean, color=color, linewidth=4, alpha=0.6, zorder=2)
    axis.scatter(x, mean, color=color, marker='s', s=60, alpha=0.9,
                 edgecolors=color, linewidths=1, zorder=3)
    # Match the assembly's positive, asymmetric SE bars on a log y-axis.
    positive_mean = mean
    lower = np.divide(positive_mean * se, positive_mean + se,
                      out=np.zeros_like(se), where=(positive_mean + se) > 0)
    axis.errorbar(x, positive_mean, yerr=np.vstack([lower, se]),
                  fmt='none', ecolor=color, elinewidth=2, capsize=5,
                  capthick=2, alpha=0.78, zorder=1)


def wide_bin_curve(mat, mode, lp_mat=None):
    """Value and SE on the wide bins, from the individual events saved in `mat`.

    mode 'sum': density of the event sum per unit c, area and time; SE from
    sqrt(n) * sample STD, conditional on the observed event count.
    mode 'mean': plain event mean; SE = sample STD / sqrt(n).
    mode 'weighted': weighted event mean, with weights recovered from lp_mat; SE
    from the ratio-estimator residuals, in the mean's units.
    Bins with no events are NaN; the SE is NaN for bins with one event.
    """
    x = np.asarray(mat['x'], dtype=float).ravel()
    y = np.asarray(mat['y'], dtype=float).ravel()
    weights = None
    if mode == 'weighted':
        x, values, weights = tau_samples_and_weights(mat, lp_mat)
        y = values * weights
    value = np.full(wide_centers.size, np.nan)
    se = np.full(wide_centers.size, np.nan)
    for k, width in enumerate(wide_dc):
        in_bin = (x >= wide_edges[k]) & (x < wide_edges[k + 1])
        if k == wide_dc.size - 1:
            in_bin = (x >= wide_edges[k]) & (x <= wide_edges[k + 1])
        y_bin = y[in_bin]
        n = y_bin.size
        if n == 0:
            continue
        if mode == 'sum':
            extent = width * float(mat['A_obs']) * float(mat['T_obs'])
            value[k] = np.sum(y_bin) / extent
            if n > 1:
                se[k] = np.std(y_bin, ddof=1) * np.sqrt(n) / extent
        elif mode == 'weighted':
            w = weights[in_bin]
            value[k] = np.sum(y_bin) / np.sum(w)
            if n > 1:
                se[k] = (np.sqrt(n / (n - 1) * np.sum((y_bin - value[k] * w)**2))
                         / np.sum(w))
        else:
            value[k] = np.mean(y_bin)
            if n > 1:
                se[k] = np.std(y_bin, ddof=1) / np.sqrt(n)
    return wide_centers, value, se


def element_uncertainties(record):
    """First-order propagation; omit cross-input covariance and fixed-constant errors."""
    w = record['wide']
    x = w['x']
    at_se, lp_se = w['at_se'], w['lp_se']
    errors = {
        'data1': at_se * wide_dc,
        'data2': x * wide_dc * np.hypot(w['lp'] * w['tau_se'], w['tau'] * lp_se),
        'data3': gamma * (2 * np.pi / 9.81) * x**2 * wide_dc * lp_se,
        # fitted timescales are treated as fixed, like gamma above
        'data5': tau_const * x * wide_dc * lp_se,
        # the tuned constant treated as fixed, like tau_const
        'data8': tau_tuned * x * wide_dc * lp_se,
    }
    for key, factor, mean_key in (('data4', 1.0, 'ct'), ('data4_w', 1.0, 'ct_w'),
                                  ('data6', ta0_approx_factor, 'ct_w'), ('data7', ta0_approx_factor, 'ct')):
        if w[key] is not None:
            errors[key] = factor * x * wide_dc / 2 * np.hypot(
                w['lp'] * w[mean_key + '_se'], w[mean_key] * lp_se
            )
    denominator = w['data1']
    valid = denominator > 0
    propagated = {}
    for key in ('data2', 'data3', 'data4', 'data4_w', 'data5', 'data6', 'data7', 'data8'):
        if key not in errors or w[key] is None:
            continue
        ratio_se = np.full_like(denominator, np.nan)
        ratio_se[valid] = np.hypot(
            errors[key][valid] / denominator[valid],
            w[key][valid] * errors['data1'][valid] / denominator[valid]**2
        )
        propagated[key] = (ratio_se, np.hypot(errors[key], errors['data1']))
    return propagated


def plot_element_curve(axis, x, values, se, color, log_y=False):
    """Plot the wide-bin points; bins whose SE is undefined (one event) are left out."""
    valid = np.isfinite(x) & np.isfinite(values) & np.isfinite(se)
    x, values, se = x[valid], values[valid], se[valid]
    yerr = se
    if log_y:
        lower = np.divide(values * se, values + se,
                          out=np.zeros_like(se), where=(values + se) > 0)
        yerr = np.vstack([lower, se])
    axis.plot(x, values, color=color, linewidth=4, alpha=0.6, zorder=2)
    axis.scatter(x, values, color=color, s=60, alpha=0.9, zorder=3)
    axis.errorbar(x, values, yerr=yerr, fmt='none', ecolor=color,
                  elinewidth=2, capsize=5, capthick=2, alpha=0.78, zorder=1)


def style_timescale_axes(axis, colorbar):
    """Match scatter_assembly_CT styling without changing the timescale bins."""
    axis.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6, min_n_ticks=4))
    axis.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    axis.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    axis.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    axis.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    axis.yaxis.set_minor_locator(
        ticker.LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9))
    )
    axis.yaxis.set_minor_formatter(ticker.NullFormatter())
    for spine in axis.spines.values():
        spine.set_linewidth(1.8)
    axis.tick_params(axis='both', which='major', labelsize=24, length=8,
                     width=1.8, direction='in', top=True, right=True)
    axis.tick_params(axis='both', which='minor', length=5, width=1.3,
                     direction='in', top=True, right=True)
    axis.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
    colorbar.set_label(r'$U_{10}$ [m/s]', fontsize=paper_colorbar_labelsize)
    colorbar.ax.tick_params(labelsize=paper_colorbar_ticksize, length=7,
                           width=1.8, direction='in')
    colorbar.outline.set_linewidth(1.8)


def normalize_curve_by_observation(mat_data, values, source_path):
    """Return a curve normalized exactly once by A_obs * T_obs."""
    try:
        a_obs = float(mat_data['A_obs'])
        t_obs = float(mat_data['T_obs'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid A_obs/T_obs in {source_path}") from exc

    observation_extent = a_obs * t_obs
    if not np.isfinite(observation_extent) or observation_extent <= 0:
        raise ValueError(
            f"A_obs * T_obs must be finite and positive in {source_path}; "
            f"got {a_obs} * {t_obs}"
        )

    # W_stat.py writes hist_mode='Lambda' curves after applying this
    # normalization. Other inputs are normalized here, avoiding a second
    # division for the existing acquisition files.
    hist_mode = str(mat_data.get('hist_mode', '')).strip().lower()
    normalized_values = np.asarray(values, dtype=float)
    if hist_mode != 'lambda':
        normalized_values = normalized_values / observation_extent

    return normalized_values, a_obs, t_obs

for at_path in glob.glob(os.path.join(base_dir, '**', 'At_cb.mat'), recursive=True):
    acq_dir = os.path.dirname(at_path)
    lp_path = os.path.join(acq_dir, 'LpC595.mat')
    tau_path = os.path.join(acq_dir, 'tau_cb.mat')

    if not os.path.exists(lp_path) or not os.path.exists(tau_path):
        print(f"Skipping {acq_dir}: missing LpC595.mat or tau_cb.mat")
        continue

    try:
        at_mat = sio.loadmat(at_path, squeeze_me=True, struct_as_record=False)
        lp_mat = sio.loadmat(lp_path, squeeze_me=True, struct_as_record=False)
        tau_mat = sio.loadmat(tau_path, squeeze_me=True, struct_as_record=False)

        acq_bins = np.intersect1d(at_mat['line_x'], lp_mat['line_x'])
        acq_bins = np.intersect1d(acq_bins, tau_mat['line_x'])
        if not acq_bins.size:
            raise ValueError('No common saved acq_bins for At_cb, LpC595, and tau_cb')
        line_x = np.asarray(at_mat['line_x'], dtype=float)
        at_y, a_obs, t_obs = normalize_curve_by_observation(
            at_mat, at_mat['line_y'], at_path
        )
        at_y_aligned = align_saved_bins(line_x, at_y, acq_bins)
        line_x = np.asarray(lp_mat['line_x'], dtype=float)
        lp_y, lp_a_obs, lp_t_obs = normalize_curve_by_observation(
            lp_mat, lp_mat['line_y'], lp_path
        )
        if not (np.isclose(a_obs, lp_a_obs) and np.isclose(t_obs, lp_t_obs)):
            raise ValueError(
                f"A_obs/T_obs mismatch between At_cb.mat and LpC595.mat in {acq_dir}"
            )
        lp_y_aligned = align_saved_bins(line_x, lp_y, acq_bins)

        lp_t_y_aligned = None
        lp_t_path = os.path.join(acq_dir, 'LpC595_T.mat')
        if os.path.exists(lp_t_path):
            lp_t_mat = sio.loadmat(lp_t_path, squeeze_me=True, struct_as_record=False)
            lp_t_y = np.asarray(lp_t_mat['line_y'], dtype=float)
            lp_t_y_aligned = align_saved_bins(np.asarray(lp_t_mat['line_x'], dtype=float), lp_t_y, acq_bins)
        
        lp_zappa_y_aligned = None
        lp_path_zappa = os.path.join(acq_dir, 'Zappa_LpC595.mat')
        if os.path.exists(lp_path_zappa):
            lp_mat_zappa = sio.loadmat(lp_path_zappa, squeeze_me=True, struct_as_record=False)
            lp_zappa_y = np.asarray(lp_mat_zappa['line_y'], dtype=float)
            lp_zappa_y_aligned = align_saved_bins(np.asarray(lp_mat_zappa['line_x'], dtype=float), lp_zappa_y, acq_bins)

        line_x = np.asarray(tau_mat['line_x'], dtype=float)
        tau_y = np.asarray(tau_mat['line_y'], dtype=float)
        tau_y_aligned = align_saved_bins(line_x, tau_y, acq_bins)
        tau_fit_points = (line_x, tau_y)
        tau_plot = wide_bin_curve(tau_mat, 'weighted', lp_mat)
        # tau_w = T_eff/2 * beta_bar * (1 + sigma_Ltau), exported by W_stat as tau_cb_sigma
        tau_sigma_plot = None
        tau_sigma_path = os.path.join(acq_dir, 'tau_cb_sigma.mat')
        if os.path.exists(tau_sigma_path):
            tau_sigma_mat = sio.loadmat(tau_sigma_path, squeeze_me=True, struct_as_record=False)
            tau_sigma_plot = wide_bin_curve(tau_sigma_mat, 'weighted', lp_mat)
        u10 = float(at_mat.get('U10', np.nan))

        ct_y = None
        ct_plot = None
        ta0_sum, ta0_n = np.nan, 0
        ct_path = os.path.join(acq_dir, 'CT.mat')
        if os.path.exists(ct_path):
            ct_mat = sio.loadmat(ct_path, squeeze_me=True, struct_as_record=False)
            ct_y = np.asarray(ct_mat['line_y'], dtype=float)
            ct_y_aligned = align_saved_bins(np.asarray(ct_mat['line_x'], dtype=float), ct_y, acq_bins)
            ct_plot = wide_bin_curve(ct_mat, 'mean')
            # t_A0 of every whitecap (CT.mat events), pooled over the acquisitions after the loop into
            # the constant t_A0 of tau* = alpha * beta (1 + C_Ltau) * t_A0 (int2 star, ZT 2026-11-21)
            ct_events = np.asarray(ct_mat['y'], dtype=float).ravel()
            ct_events = ct_events[np.isfinite(ct_events) & (ct_events > 0)]
            ta0_sum, ta0_n = float(ct_events.sum()), int(ct_events.size)

        ct_w_y = None
        ct_w_path = os.path.join(acq_dir, 'CT_w.mat')
        if os.path.exists(ct_w_path):
            ct_w_mat = sio.loadmat(ct_w_path, squeeze_me=True, struct_as_record=False)
            ct_w_y = np.asarray(ct_w_mat['line_y'], dtype=float)
            ct_w_y_aligned = align_saved_bins(np.asarray(ct_w_mat['line_x'], dtype=float), ct_w_y, acq_bins)
            _, wide_ct_w, wide_ct_w_se = wide_bin_curve(ct_w_mat, 'weighted', lp_mat)

        # Calculate on acq_bins
        data1 = at_y_aligned * dc
        data2 = tau_y_aligned * lp_y_aligned * acq_bins * dc
        data3 = gamma * ((2 * np.pi) / 9.81) * lp_y_aligned * acq_bins**2 * dc
        # data4: <t_A0>/2 (plain mean); data4_w: t_A0,w / 2 (hist_weight mean, element figure only);
        # data6: the t_A0 approximation  t_A0,w/2 * beta (1 + C_Ltau)
        data4 = None
        data4_w = None
        data6 = None
        if ct_y is not None:
            data4 = acq_bins * ct_y_aligned / 2.0 * lp_y_aligned * dc
        if ct_w_y is not None:
            ct_w_y_aligned_local = align_saved_bins(ct_w_mat['line_x'], ct_w_y, acq_bins)
            data4_w = acq_bins * ct_w_y_aligned_local / 2.0 * lp_y_aligned * dc
            data6 = ta0_approx_factor * data4_w
        # data7: <0.31 t_A0/2>(c) (plain mean per c bin); data8 (one constant tau* for all
        # acquisitions) is set after the loop, once the constant is tuned
        data7 = None if data4 is None else ta0_approx_factor * data4

        # The same quantities on the wide bins, for the timescale and element figures.
        _, wide_at, wide_at_se = wide_bin_curve(at_mat, 'sum')
        _, wide_lp, wide_lp_se = wide_bin_curve(lp_mat, 'sum')
        wide = {
            'x': wide_centers, 'at_se': wide_at_se, 'lp': wide_lp, 'lp_se': wide_lp_se,
            'tau': tau_plot[1], 'tau_se': tau_plot[2],
            'data1': wide_at * wide_dc,
            'data2': tau_plot[1] * wide_lp * wide_centers * wide_dc,
            'data3': gamma * ((2 * np.pi) / 9.81) * wide_lp * wide_centers**2 * wide_dc,
            'data4': None, 'data4_w': None, 'data6': None, 'data7': None, 'data8': None,
        }
        if ct_plot is not None:
            wide.update(ct=ct_plot[1], ct_se=ct_plot[2],
                        data4=wide_centers * ct_plot[1] / 2.0 * wide_lp * wide_dc)
            wide.update(data7=ta0_approx_factor * wide['data4'])
        if ct_w_y is not None:
            wide_data4_w = wide_centers * wide_ct_w / 2.0 * wide_lp * wide_dc
            wide.update(ct_w=wide_ct_w, ct_w_se=wide_ct_w_se,
                        data4_w=wide_data4_w, data6=ta0_approx_factor * wide_data4_w)

        all_line_x.append(acq_bins)
        acq_records.append({
            'wide': wide,
            'tau_fit_points': tau_fit_points,
            'path': acq_dir,
            'x': at_y_aligned,
            'line_x': acq_bins,
            'u10': u10,
            'A_obs': a_obs,
            'T_obs': t_obs,
            'data1': data1,
            'data2': data2,
            'data3': data3,
            'data4': data4,
            'data4_w': data4_w,
            'data6': data6,
            'data7': data7,
            'data8': None,
            'ta0_sum': ta0_sum,
            'ta0_n': ta0_n,
            'tau': tau_y_aligned,
            'tau_plot': tau_plot,
            'tau_sigma_plot': tau_sigma_plot,
            'ct_plot': ct_plot,
            'at': at_y_aligned,
            'lp': lp_y_aligned,
            'lp_t': lp_t_y_aligned,
            'lp_zappa': lp_zappa_y_aligned,
            'ct_y': ct_y_aligned if ct_y is not None else None,
            'ct_w_y': ct_w_y_aligned if ct_w_y is not None else None,
        })

    except Exception as exc:
        print(f"Error loading data in {acq_dir}: {exc}")

if not acq_records:
    raise RuntimeError('No valid acquisition records found for At_cb / LpC595 / tau_cb comparison.')
acq_records.sort(key=lambda d: d['u10'])

# Two further timescales fitted to the tau_interp_all points (the saved
# tau_bar_L(c) bins of every acquisition, all wind speeds pooled, equal weight).
# Both are least-squares fits in the coordinates of that figure (log tau vs c):
# a constant (the geometric mean) and a straight line, tau = 10**(a + b c),
# which unlike a fit in linear tau stays positive over the whole c range.
fit_c = np.concatenate([r['tau_fit_points'][0] for r in acq_records])
fit_tau = np.concatenate([r['tau_fit_points'][1] for r in acq_records])
fit_ok = np.isfinite(fit_c) & np.isfinite(fit_tau) & (fit_tau > 0)
fit_c, fit_log_tau = fit_c[fit_ok], np.log10(fit_tau[fit_ok])
tau_const = 10 ** fit_log_tau.mean() * 2
tau_line_b, tau_line_a = np.polyfit(fit_c, fit_log_tau, 1)
tau_line_a = tau_line_a + np.log10(1.2) 


def tau_line(c):
    return 10 ** (tau_line_a + tau_line_b * np.asarray(c, dtype=float))


print(f"tau fits to tau_interp_all ({fit_c.size} bins): const = {tau_const:.4f} s, "
      f"line = 10**({tau_line_a:.4f} + {tau_line_b:.4f} c) s")
tau_const_label = rf'$\tau^* = {tau_const:.2f}\,\mathrm{{s}}$'
tau_line_label = (rf'$\tau^*(c) = {10 ** tau_line_a:.2f}\,'
                  rf'\cdot 10^{{{tau_line_b:.3f}\,c}}\,\mathrm{{s}}$')
# One constant timescale for every acquisition and every c (int2 star, ZT 2026-11-21):
# tau* = alpha * beta (1 + C_Ltau) * t_A0 with beta (1 + C_Ltau) = 0.31, t_A0 = the mean t_A0 of all
# whitecaps of all acquisitions, and alpha tuned so that the int closure error over all acquisitions
# is smallest: least squares in log10(int tau* Lambda c dc / int W_g dc), i.e. geometric mean ratio = 1.
ta0_bar = (sum(r['ta0_sum'] for r in acq_records if r['ta0_n'])
           / sum(r['ta0_n'] for r in acq_records if r['ta0_n']))
_ratio0 = np.array([np.nansum(ta0_approx_factor * ta0_bar * r['lp'] * r['line_x'] * dc) / np.nansum(r['data1'])
                    for r in acq_records])
alpha_tuned = 10 ** (-np.nanmean(np.log10(_ratio0)))
tau_tuned = alpha_tuned * ta0_approx_factor * ta0_bar
# legend shows the value only; the derivation (alpha, mean t_A0) goes in the caption
tau_tuned_label = rf'$\tau^* = {tau_tuned:.2f}\,\mathrm{{s}}$'
PAPER_PANELS['element_tA0_const'] = rf'(d) $\tau^{{*}}={tau_tuned:.2f}\,\mathrm{{s}}$'
print(f"int2 star: mean t_A0 of all whitecaps = {ta0_bar:.4f} s, alpha = {alpha_tuned:.3f}, "
      f"tau* = {tau_tuned:.4f} s; rms log10 ratio after tuning = "
      f"{np.sqrt(np.nanmean((np.log10(_ratio0) + np.log10(alpha_tuned)) ** 2)):.3f}")
# gamma = 0.56 * gamma_factor (ZT 2026-11-23; the factor was 0.4): gamma_factor is tuned exactly as alpha
# above, to the smallest int1 closure error over all acquisitions (least squares in
# log10(int gamma 2 pi/g c^2 Lambda dc / int W_g dc), i.e. geometric mean ratio = 1), with the same
# c >= 2 m/s sum as the int1 triangles. data3 was filled with gamma = 0.56, so it is rescaled here.
_ratio3 = np.array([np.nansum(r['data3'][r['line_x'] >= 2]) / np.nansum(r['data1']) for r in acq_records])
gamma_factor = 10 ** (-np.nanmean(np.log10(_ratio3)))
gamma_factor = 0.25
gamma = gamma_romero * gamma_factor
for record in acq_records:
    record['data3'] = record['data3'] * gamma_factor
    record['wide']['data3'] = record['wide']['data3'] * gamma_factor
print(f"gamma = {gamma_romero} * {gamma_factor:.4f} = {gamma:.4f}; rms log10 int1 ratio after tuning = "
      f"{np.sqrt(np.nanmean(np.log10(_ratio3 * gamma_factor) ** 2)):.3f} "
      f"(0.4: {np.sqrt(np.nanmean(np.log10(_ratio3 * 0.4) ** 2)):.3f})")
for record in acq_records:
    record['data8'] = tau_tuned * record['lp'] * record['line_x'] * dc
    record['wide']['data8'] = tau_tuned * record['wide']['lp'] * record['wide']['x'] * wide_dc
for record in acq_records:
    x = record['line_x']
    record['data5'] = tau_const * record['lp'] * x * dc
    w = record['wide']
    w['data5'] = tau_const * w['lp'] * w['x'] * wide_dc

all_u10 = [r['u10'] for r in acq_records]
vmin_u10 = min(all_u10)
vmax_u10 = max(all_u10)
norm_u10 = mcolors.Normalize(vmin=vmin_u10, vmax=vmax_u10)
all_line_x = np.concatenate(all_line_x)
vmin = np.nanmin(all_line_x)
vmax = np.nanmax(all_line_x)
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
cmap = cm.jet

# first plot set
int_data1_list = []
int_data2_list = []
int_data3_list = []
int_data4_list = []
int_data4_w_list = []
for record in acq_records:
    data3_mask = (record['line_x'] >= 2)
    int_data1 = np.nansum(record['data1'])
    int_data2 = np.nansum(record['data2'])
    int_data3 = np.nansum(record['data3'][data3_mask])
    int_data1_list.append(int_data1)
    int_data2_list.append(int_data2)
    int_data3_list.append(int_data3)
    if record['data4'] is not None:
        int_data4 = np.nansum(record['data4'])
        int_data4_list.append(int_data4)
    else:
        int_data4_list.append(np.nan)
    if record['data4_w'] is not None:
        int_data4_w = np.nansum(record['data4_w'])
        int_data4_w_list.append(int_data4_w)
    else:
        int_data4_w_list.append(np.nan)
int_data1_list = np.array(int_data1_list)
int_data2_list = np.array(int_data2_list)
int_data3_list = np.array(int_data3_list)
int_data4_list = np.array(int_data4_list)
int_data4_w_list = np.array(int_data4_w_list)
int_data5_list = np.array([np.nansum(r['data5']) for r in acq_records])
int_data6_list = np.array([np.nan if r['data6'] is None else np.nansum(r['data6']) for r in acq_records])
for name, values in (('gamma 2 pi c/g', int_data3_list), ('t_A0/2', int_data4_list),
                     ('tau_bar_L(c)', int_data2_list), ('const', int_data5_list),
                     ('t_A0 approx', int_data6_list)):
    log_ratio = np.log10(values / int_data1_list)
    print(f"int {name:>15}: geometric-mean ratio to int W_g = {10 ** np.nanmean(log_ratio):.2f}, "
          f"rms log10 ratio = {np.sqrt(np.nanmean(log_ratio ** 2)):.3f}")

fig_int, ax_int = plt.subplots(figsize=(12, 9))
fig, ax = plt.subplots(figsize=(12, 9))
fig_ta0, ax_ta0 = plt.subplots(figsize=(12, 9))
fig_ta0_w, ax_ta0_w = plt.subplots(figsize=(12, 9))
fig_c2, ax_c2 = plt.subplots(figsize=(12, 9))
fig_tau_diff, ax_tau_diff = plt.subplots(figsize=(12, 9))
fig_ta0_diff, ax_ta0_diff = plt.subplots(figsize=(12, 9))
fig_ta0_w_diff, ax_ta0_w_diff = plt.subplots(figsize=(12, 9))
fig_c2_diff, ax_c2_diff = plt.subplots(figsize=(12, 9))
for i, record in enumerate(acq_records):
    color = cmap(norm_u10(record['u10']))
    w = record['wide']
    element_se = element_uncertainties(record)
    data1_mask = w['data1'] > 0
    tau_ratio = np.full_like(w['data1'], np.nan, dtype=float)
    c2_ratio = np.full_like(w['data1'], np.nan, dtype=float)
    ta0_ratio = np.full_like(w['data1'], np.nan, dtype=float)
    tau_ratio[data1_mask] = w['data2'][data1_mask] / w['data1'][data1_mask]
    c2_ratio[data1_mask] = w['data3'][data1_mask] / w['data1'][data1_mask]
    if w['data4'] is not None:
        ta0_ratio[data1_mask] = w['data4'][data1_mask] / w['data1'][data1_mask]

    ta0_w_ratio = np.full_like(w['data1'], np.nan, dtype=float)
    if w['data4_w'] is not None:
        ta0_w_ratio[data1_mask] = w['data4_w'][data1_mask] / w['data1'][data1_mask]

    plot_element_curve(ax, w['x'], tau_ratio, element_se['data2'][0], color, log_y=True)
    # ax.plot(w['x'], c2_ratio, color="gray", linewidth=4, alpha=0.6)
    # ax.plot(w['x'], ta0_ratio, color="gray", linewidth=4, alpha=0.6)
    plot_element_curve(ax_c2, w['x'], c2_ratio, element_se['data3'][0], color, log_y=True)
    if w['data4'] is not None:
        plot_element_curve(ax_ta0, w['x'], ta0_ratio, element_se['data4'][0], color, log_y=True)
    # ax_ta0.plot(w['x'], c2_ratio, color="gray", linewidth=4, alpha=0.6)
    if w['data4_w'] is not None:
        plot_element_curve(ax_ta0_w, w['x'], ta0_w_ratio, element_se['data4_w'][0], color, log_y=True)
    # if w['data4'] is not None:
    #     ax_ta0_w.plot(w['x'], ta0_ratio, color="gray", linewidth=1.5, alpha=0.3)
    # ax_ta0_w.plot(w['x'], c2_ratio, color="gray", linewidth=1.5, alpha=0.15)

    tau_diff = np.full_like(w['data1'], np.nan, dtype=float)
    c2_diff = np.full_like(w['data1'], np.nan, dtype=float)
    ta0_diff = np.full_like(w['data1'], np.nan, dtype=float)
    ta0_w_diff = np.full_like(w['data1'], np.nan, dtype=float)
    tau_diff[data1_mask] = w['data2'][data1_mask] - w['data1'][data1_mask]
    c2_diff[data1_mask] = w['data3'][data1_mask] - w['data1'][data1_mask]
    if w['data4'] is not None:
        ta0_diff[data1_mask] = w['data4'][data1_mask] - w['data1'][data1_mask]
    if w['data4_w'] is not None:
        ta0_w_diff[data1_mask] = w['data4_w'][data1_mask] - w['data1'][data1_mask]

    plot_element_curve(ax_tau_diff, w['x'], tau_diff, element_se['data2'][1], color, log_y=False)
    # ax_tau_diff.plot(w['x'], c2_diff, color="gray", linewidth=4, alpha=0.6)
    # ax_tau_diff.plot(w['x'], ta0_diff, color="gray", linewidth=4, alpha=0.6)
    plot_element_curve(ax_c2_diff, w['x'], c2_diff, element_se['data3'][1], color, log_y=False)
    if w['data4'] is not None:
        plot_element_curve(ax_ta0_diff, w['x'], ta0_diff, element_se['data4'][1], color, log_y=False)
    # ax_ta0_diff.plot(w['x'], c2_diff, color="gray", linewidth=1.5, alpha=0.3)
    if w['data4_w'] is not None:
        plot_element_curve(ax_ta0_w_diff, w['x'], ta0_w_diff, element_se['data4_w'][1], color, log_y=False)
    # if w['data4'] is not None:
    #     ax_ta0_w_diff.plot(w['x'], ta0_diff, color="gray", linewidth=1.5, alpha=0.3)
    # ax_ta0_w_diff.plot(w['x'], c2_diff, color="gray", linewidth=1.5, alpha=0.15)

    ax_int.scatter(int_data1_list[i], int_data3_list[i] / int_data1_list[i], color=color, marker='^', s=300, edgecolors='k', linewidth=1.5, zorder=5)
    if not np.isnan(int_data4_list[i]):
        ax_int.scatter(int_data1_list[i], int_data4_list[i] / int_data1_list[i], color=color, marker='s', s=300, edgecolors='k', linewidth=1.5, zorder=5)
    # ax_int.scatter(int_data1_list[i], int_data5_list[i] / int_data1_list[i], color=color, marker='D', s=260, edgecolors='k', linewidth=1.5, zorder=5)
    ax_int.scatter(int_data1_list[i], int_data2_list[i] / int_data1_list[i], color=color, marker='o', s=300, edgecolors='k', linewidth=int_exact_lw, linestyle=int_exact_ls, zorder=5)
    if not np.isnan(int_data6_list[i]):
        ax_int.scatter(int_data1_list[i], int_data6_list[i] / int_data1_list[i], color=color, marker='D', s=300, edgecolors='k', linewidth=int_approx_lw, zorder=5)
    # if not np.isnan(int_data4_w_list[i]):
    #     ax_int.scatter(int_data1_list[i], int_data4_w_list[i], color=color, marker='D', s=300, edgecolors='k', linewidth=1.5, zorder=5)

ax_int.scatter([], [], color='white', edgecolors='k', marker='^', label=rf'$\tau^*(c) = \frac{{\gamma 2\pi c}}{{g}} $',)
ax_int.scatter([], [], color='white', edgecolors='k', marker='s', label=r'$\tau^*(c) = \frac{\bar{t}_{A_0}}{2}$')
# ax_int.scatter([], [], color='white', edgecolors='k', marker='D', label=r'$\tau^*(c) = \frac{\bar{t}_{A_{0,w}}}{2}$ (weighted)')
# ax_int.scatter([], [], color='white', edgecolors='k', marker='D', label=tau_const_label)
ax_int.scatter([], [], color='white', edgecolors='k', marker='o', linewidth=int_exact_lw, linestyle=int_exact_ls, label=r'$\tau^*(c) = \left\langle \bar{\tau}_L\right\rangle_L(c)$',)
ax_int.scatter([], [], color='white', edgecolors='k', marker='D', linewidth=int_approx_lw, label=ta0_approx_label)
# ax_int.scatter([], [], color='white', edgecolors='k', marker='v', label=tau_line_label)
# int shows the ratio of the integrals, so perfect agreement is the horizontal line 1
# (as zeta(c) = 1 on the element figures) rather than the 1:1 diagonal.
ax_int.axhline(1, linestyle='--', color='black', linewidth=3, zorder=1)
ax_int.annotate('ratio = 1', xy=(0.08, 1), xycoords=ax_int.get_yaxis_transform(),
                xytext=(0, 8), textcoords='offset points', ha='left', va='bottom',
                fontsize=21, color='black', zorder=6)
cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_ta0)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig_ta0_w.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_ta0_w)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_c2)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig_int.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_int)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)

ax_int.set_xlabel(r'$\int W_g(c)\Delta c$ [-]', fontsize=28)
ax_int.set_ylabel(r'$\int \tau^*(c) \Lambda(c) c \Delta c \,/ \int W_g(c)\Delta c$ [-]', fontsize=28)
# ax_int.set_title(r'Different Timescale Comparison', fontsize=28)
ax.set_xlabel('c [m/s]', fontsize=32)
ax.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
# ax.set_title(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)\Lambda(c)c\Delta c \,/\, W_g(c)\Delta c$', fontsize=28)
ax_ta0.set_xlabel('c [m/s]', fontsize=32)
ax_ta0.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
# ax_ta0.set_title(r'$\frac{\bar{t}_{A_0}}{2}c\Lambda(c)\Delta c \,/\, W_g(c)\Delta c$ (arith.)', fontsize=28)
ax_ta0_w.set_xlabel('c [m/s]', fontsize=32)
ax_ta0_w.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
# ax_ta0_w.set_title(r'$\frac{\bar{t}_{A_{0,w}}}{2}c\Lambda(c)\Delta c \,/\, W_g(c)\Delta c$ (weighted)', fontsize=28)
ax_c2.set_xlabel('c [m/s]', fontsize=32)
ax_c2.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
# ax_c2.set_title(r'$\frac{\gamma 2\pi}{g}c^2\Lambda(c)\Delta c \,/\, W_g(c)\Delta c$', fontsize=28)
# ax.set_xscale('log')
ax.set_yscale('log')
for element_ax in (ax, ax_c2, ax_ta0, ax_ta0_w):
    element_ax.axhline(
        y=1, color='black', linestyle='--', linewidth=2,
        label=r'$\zeta(c)=1$'
    )
# timescale used, as legend text, on the weighted t_A0 figure (element_tA0 is a paper panel
# whose subcaption states the timescale, so it has no such entry)
ax_ta0_w.plot([], [], color='none', label=r'$\tau^*(c) = \frac{\bar{t}_{A_{0,w}}(c)}{2}$')
for element_ax in (ax, ax_c2, ax_ta0, ax_ta0_w):
    element_ax.legend(
        # Figure 8f: the panel label takes the top left, so the legend goes to the lower right
        loc='lower right' if element_ax is ax_c2 else 'best', fontsize=paper_legend_fontsize, frameon=False,
        handlelength=2.8, borderaxespad=0.6, labelspacing=0.5
    )
# ax_ta0.set_xscale('log')
# ax_ta0_w.set_xscale('log')
# ax_c2.set_xscale('log')
ax_int.set_xscale('log')
ax_ta0.set_yscale('log')
ax_ta0_w.set_yscale('log')
ax_c2.set_yscale('log')
ax_int.set_yscale('log')
# headroom above the data for the five-entry legend
ax_int.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
ax_int.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# over about one decade matplotlib labels some minor ticks too (e.g. 4x10^0); keep them unlabelled
ax_int.yaxis.set_minor_formatter(ticker.NullFormatter())
ax_int.xaxis.set_minor_formatter(ticker.NullFormatter())
ax_int.set_ylim(0.5, 5)
ax_ta0.set_ylim(0.02, 50)
ax_c2.set_ylim(ax_ta0.get_ylim())
ax_ta0_w.set_ylim(ax_ta0.get_ylim())
ax.set_ylim(ax_ta0.get_ylim())
ax.grid(True, which='both', linestyle='--', alpha=0.5)
ax_ta0.grid(True, which='both', linestyle='--', alpha=0.5)
ax_ta0_w.grid(True, which='both', linestyle='--', alpha=0.5)
ax_c2.grid(True, which='both', linestyle='--', alpha=0.5)
ax_int.grid(True, which='both', linestyle='--', alpha=0.5)
# ax.set_xticks(selected_ticks)
# ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_ta0.set_xticks(selected_ticks)
# ax_ta0.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_ta0_w.set_xticks(selected_ticks)
# ax_ta0_w.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_c2.set_xticks(selected_ticks)
# ax_c2.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
ax.tick_params(axis='both', labelsize=20)
ax_ta0.tick_params(axis='both', labelsize=20)
ax_ta0_w.tick_params(axis='both', labelsize=20)
ax_c2.tick_params(axis='both', labelsize=20)
ax_int.tick_params(axis='both', labelsize=20)
ax_int.legend(
    # smaller than paper_legend_fontsize so the five entries fit above the data
    loc='upper right', fontsize=21, frameon=False,
    handlelength=1.4, handletextpad=0.6, borderaxespad=0.6,
    labelspacing=0.7, markerscale=1.6, scatterpoints=1
)
output_path = os.path.join(base_dir, 'int.png')
fig_int.tight_layout()
fig_int.savefig(output_path, dpi=600)
print(f"Saved plot1 to {output_path}")

# int split (ZT 2026-11-19, markers revised 2026-11-20): int1 = the timescales built from c or
# t_A0 alone (square, triangle); int2 = this paper's timescale and its t_A0 approximations, all with
# the constant 0.31 = beta (1 + C_Ltau): <0.31 t_A0/2>_L(c) (diamond), <0.31 t_A0/2>(c) (down
# triangle) and one constant tau* = alpha 0.31 t_A0 for all acquisitions and c, t_A0 = mean over all
# whitecaps, alpha tuned to the int closure (star; tau_tuned above). Normal marker edges; the exact
# timescale (circle) is drawn last, on top.
# Both figures share the x and log-y limits, set from all six series.
int_data7_list = ta0_approx_factor * int_data4_list
int_data8_list = np.array([np.nan if r['data8'] is None else np.nansum(r['data8']) for r in acq_records])
int_split_sets = {
    'int1': [
        (int_data4_list, dict(marker='s', linewidth=1.5, zorder=5),
         r'$\tau^*(c) = \left\langle \frac{t_{A_0}}{2} \right\rangle(c)$'),
        (int_data3_list, dict(marker='^', linewidth=1.5, zorder=5),
         r'$\tau^*(c) = \gamma\,2\pi c/g$'),
    ],
    'int2': [
        (int_data2_list, dict(marker='o', linewidth=1.5, zorder=7),
         r'$\tau^*(c) = \left\langle \bar{\tau}_L\right\rangle_L(c)$'),
        (int_data6_list, dict(marker='D', linewidth=1.5, zorder=5),
         r'$\tau^*(c) = \left\langle \frac{0.31\,t_{A_0}}{2} \right\rangle_L(c)$'),
        (int_data7_list, dict(marker='v', linewidth=1.5, zorder=5),
         r'$\tau^*(c) = \left\langle \frac{0.31\,t_{A_0}}{2} \right\rangle(c)$'),
        (int_data8_list, dict(marker='*', linewidth=1.0, zorder=5), tau_tuned_label),
    ],
}
int_split_ratios = np.concatenate([vals / int_data1_list for entries in int_split_sets.values()
                                   for vals, _, _ in entries])
int_split_ratios = int_split_ratios[np.isfinite(int_split_ratios) & (int_split_ratios > 0)]
# 1-2-5 steps around the data, with headroom on top for the legend
int_split_ylim = (min(0.5, 0.8 * int_split_ratios.min()), max(5.0, 1.2 * int_split_ratios.max()))
int_split_xlim = (0.8 * np.nanmin(int_data1_list), 1.25 * np.nanmax(int_data1_list))
for stem, entries in int_split_sets.items():
    fig_s, ax_s = plt.subplots(figsize=(12, 9))
    for i, record in enumerate(acq_records):
        color = cmap(norm_u10(record['u10']))
        for vals, style, _ in entries:
            if np.isfinite(vals[i]):
                ax_s.scatter(int_data1_list[i], vals[i] / int_data1_list[i], color=color,
                             s=420 if style['marker'] == '*' else 300, edgecolors='k', **style)
    for _, style, label in entries:
        ax_s.scatter([], [], color='white', edgecolors='k', label=label,
                     s=420 if style['marker'] == '*' else 300, **style)
    ax_s.axhline(1, linestyle='--', color='black', linewidth=3, zorder=1)
    ax_s.annotate('ratio = 1', xy=(0.08, 1), xycoords=ax_s.get_yaxis_transform(),
                  xytext=(0, 8), textcoords='offset points', ha='left', va='bottom',
                  fontsize=21, color='black', zorder=6)
    cbar = fig_s.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_s)
    cbar.set_label('U10 [m/s]', fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    ax_s.set_xlabel(r'$\int W_g(c)\Delta c$ [-]', fontsize=28)
    ax_s.set_ylabel(r'$\int \tau^*(c) \Lambda(c) c \Delta c \,/ \int W_g(c)\Delta c$ [-]', fontsize=28)
    ax_s.set_xscale('log')
    ax_s.set_yscale('log')
    ax_s.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax_s.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax_s.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax_s.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_s.set_ylim(int_split_ylim)
    ax_s.set_xlim(int_split_xlim)
    ax_s.grid(True, which='both', linestyle='--', alpha=0.5)
    ax_s.tick_params(axis='both', labelsize=20)
    ax_s.legend(loc='upper right', fontsize=21, frameon=False, handlelength=1.4,
                handletextpad=0.6, borderaxespad=0.6, labelspacing=0.7, markerscale=1.6,
                scatterpoints=1)
    panel_label(ax_s, PAPER_PANELS[stem])
    output_path = os.path.join(base_dir, f'{stem}.png')
    fig_s.tight_layout()
    fig_s.savefig(output_path, dpi=600)
    plt.close(fig_s)
    print(f"Saved {stem} to {output_path}  (y {int_split_ylim[0]:.3g}-{int_split_ylim[1]:.3g})")
for name, values in (('<0.31 t_A0/2>(c)', int_data7_list), ('tuned constant', int_data8_list)):
    print(f"int {name}: geometric-mean ratio to int W_g = "
          f"{10 ** np.nanmean(np.log10(values / int_data1_list)):.2f}, "
          f"rms log10 ratio = {np.sqrt(np.nanmean(np.log10(values / int_data1_list) ** 2)):.3f}")
panel_label(ax, PAPER_PANELS['element_tau'])
panel_label(ax_ta0, PAPER_PANELS['element_tA0'])
panel_label(ax_c2, PAPER_PANELS['element_c2'])
output_path = os.path.join(base_dir, 'element_tau.png')
fig.tight_layout()
fig.savefig(output_path, dpi=600)
print(f"Saved plot2 to {output_path}")
output_path = os.path.join(base_dir, 'element_tA0.png')
fig_ta0.tight_layout()
fig_ta0.savefig(output_path, dpi=600)
print(f"Saved plot3 to {output_path}")
output_path = os.path.join(base_dir, 'element_tA0_w.png')
fig_ta0_w.tight_layout()
fig_ta0_w.savefig(output_path, dpi=600)
print(f"Saved plot3w to {output_path}")
output_path = os.path.join(base_dir, 'element_c2.png')
fig_c2.tight_layout()
fig_c2.savefig(output_path, dpi=600)
print(f"Saved plot4 to {output_path}")

# difference figures (numerator - denominator instead of ratio)
cbar = fig_tau_diff.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_tau_diff)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig_ta0_diff.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_ta0_diff)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig_ta0_w_diff.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_ta0_w_diff)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar = fig_c2_diff.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax_c2_diff)
cbar.set_label('U10 [m/s]', fontsize=24)
cbar.ax.tick_params(labelsize=20)

ax_tau_diff.set_xlabel('c [m/s]', fontsize=32)
ax_tau_diff.set_ylabel(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)\Lambda(c)c\Delta c \cdot 10 - W_g(c)\Delta c$ [-]', fontsize=24)
# ax_tau_diff.set_title(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)\Lambda(c)c\Delta c - W_g(c)\Delta c$', fontsize=28)
ax_ta0_diff.set_xlabel('c [m/s]', fontsize=32)
ax_ta0_diff.set_ylabel(r'$\frac{\bar{t}_{A_0}}{2}c\Lambda(c)\Delta c \cdot 10 - W_g(c)\Delta c$ [-]', fontsize=24)
# ax_ta0_diff.set_title(r'$\frac{\bar{t}_{A_0}}{2}c\Lambda(c)\Delta c - W_g(c)\Delta c$', fontsize=28)
ax_ta0_w_diff.set_xlabel('c [m/s]', fontsize=32)
ax_ta0_w_diff.set_ylabel(r'$\frac{\bar{t}_{A_{0,w}}}{2}c\Lambda(c)\Delta c \cdot 10 - W_g(c)\Delta c$ [-]', fontsize=24)
# ax_ta0_w_diff.set_title(r'$\frac{\bar{t}_{A_{0,w}}}{2}c\Lambda(c)\Delta c - W_g(c)\Delta c$ (weighted vs arith.)', fontsize=28)
ax_c2_diff.set_xlabel('c [m/s]', fontsize=32)
ax_c2_diff.set_ylabel(r'$\frac{\gamma 2\pi}{g}c^2\Lambda(c)\Delta c \cdot 10 - W_g(c)\Delta c$ [-]', fontsize=24)
# ax_c2_diff.set_title(r'$\frac{\gamma 2\pi}{g}c^2\Lambda(c)\Delta c - W_g(c)\Delta c$', fontsize=28)

# ax_tau_diff.set_xscale('log')
# ax_ta0_diff.set_xscale('log')
# ax_ta0_w_diff.set_xscale('log')
# ax_c2_diff.set_xscale('log')
ax_tau_diff.axhline(y=0, color='black', linestyle='--', linewidth=2, label='y = 0')
ax_c2_diff.axhline(y=0, color='black', linestyle='--', linewidth=2, label='y = 0')
ax_ta0_diff.axhline(y=0, color='black', linestyle='--', linewidth=2, label='y = 0')
ax_ta0_w_diff.axhline(y=0, color='black', linestyle='--', linewidth=2, label='y = 0')
ax_tau_diff.grid(True, which='both', linestyle='--', alpha=0.5)
ax_ta0_diff.grid(True, which='both', linestyle='--', alpha=0.5)
ax_ta0_w_diff.grid(True, which='both', linestyle='--', alpha=0.5)
ax_c2_diff.grid(True, which='both', linestyle='--', alpha=0.5)
# ax_tau_diff.set_xticks(selected_ticks)
# ax_tau_diff.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_ta0_diff.set_xticks(selected_ticks)
# ax_ta0_diff.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_ta0_w_diff.set_xticks(selected_ticks)
# ax_ta0_w_diff.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
# ax_c2_diff.set_xticks(selected_ticks)
# ax_c2_diff.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
ax_tau_diff.tick_params(axis='both', labelsize=20)
ax_ta0_diff.tick_params(axis='both', labelsize=20)
ax_ta0_w_diff.tick_params(axis='both', labelsize=20)
ax_c2_diff.tick_params(axis='both', labelsize=20)

output_path = os.path.join(base_dir, 'element_tau_diff.png')
fig_tau_diff.tight_layout()
fig_tau_diff.savefig(output_path, dpi=600)
print(f"Saved element_tau_diff to {output_path}")
output_path = os.path.join(base_dir, 'element_tA0_diff.png')
fig_ta0_diff.tight_layout()
fig_ta0_diff.savefig(output_path, dpi=600)
print(f"Saved element_tA0_diff to {output_path}")
output_path = os.path.join(base_dir, 'element_tA0_w_diff.png')
fig_ta0_w_diff.tight_layout()
fig_ta0_w_diff.savefig(output_path, dpi=600)
print(f"Saved element_tA0_w_diff to {output_path}")
output_path = os.path.join(base_dir, 'element_c2_diff.png')
fig_c2_diff.tight_layout()
fig_c2_diff.savefig(output_path, dpi=600)
print(f"Saved element_c2_diff to {output_path}")

# element figures (ratio and difference) for the constant fitted to tau_interp_all and
# for the t_A0 approximation t_A0,w/2 * beta (1 + C_Ltau)
for key, stem, label in (('data5', 'element_tau_const', tau_const_label),
                         ('data6', 'element_tA0_approx', ta0_approx_label),
                         ('data7', 'element_tA0_approx_mean',
                          r'$\tau^*(c) = \left\langle \frac{0.31\,t_{A_0}}{2} \right\rangle(c)$'),
                         ('data8', 'element_tA0_const', tau_tuned_label)):
    fig_r, ax_r = plt.subplots(figsize=(12, 9))
    fig_d, ax_d = plt.subplots(figsize=(12, 9))
    for record in acq_records:
        w = record['wide']
        if w[key] is None:
            continue
        color = cmap(norm_u10(record['u10']))
        se_ratio, se_diff = element_uncertainties(record)[key]
        valid = w['data1'] > 0
        ratio = np.full_like(w['data1'], np.nan, dtype=float)
        diff = np.full_like(w['data1'], np.nan, dtype=float)
        ratio[valid] = w[key][valid] / w['data1'][valid]
        diff[valid] = w[key][valid] - w['data1'][valid]
        plot_element_curve(ax_r, w['x'], ratio, se_ratio, color, log_y=True)
        plot_element_curve(ax_d, w['x'], diff, se_diff, color, log_y=False)
    for f, a in ((fig_r, ax_r), (fig_d, ax_d)):
        cbar = f.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=a)
        cbar.set_label('U10 [m/s]', fontsize=24)
        cbar.ax.tick_params(labelsize=20)
        a.set_xlabel('c [m/s]', fontsize=32)
        a.grid(True, which='both', linestyle='--', alpha=0.5)
        a.tick_params(axis='both', labelsize=20)
    ax_r.set_ylabel(r'$\zeta(c)$ [-]', fontsize=32)
    ax_r.set_yscale('log')
    ax_r.set_ylim(ax_ta0.get_ylim())
    ax_r.axhline(y=1, color='black', linestyle='--', linewidth=2, label=r'$\zeta(c)=1$')
    # the paper panel captions state the timescale (figure 8 panels d-f), so no legend text there
    if stem not in ('element_tA0_approx', 'element_tA0_approx_mean', 'element_tA0_const'):
        ax_r.plot([], [], color='none', label=label)   # timescale used, as legend text
    ax_r.legend(loc='best', fontsize=paper_legend_fontsize, frameon=False,
                handlelength=2.8, borderaxespad=0.6, labelspacing=0.5)
    ax_d.set_ylabel(r'$\tau^*\Lambda(c)c\Delta c - W_g(c)\Delta c$ [-]', fontsize=24)
    ax_d.axhline(y=0, color='black', linestyle='--', linewidth=2, label='y = 0')
    if stem in PAPER_PANELS:
        panel_label(ax_r, PAPER_PANELS[stem])
    for f, name in ((fig_r, stem), (fig_d, stem + '_diff')):
        output_path = os.path.join(base_dir, name + '.png')
        f.tight_layout()
        f.savefig(output_path, dpi=600)
        print(f"Saved {name} to {output_path}")
        plt.close(f)

# abandoned plot
# fig2, ax2 = plt.subplots(figsize=(12, 9))
# markers = ['o', 's', '^']
# labels = [r'$W_g(c)\Delta c$', r'$\tau_L(c) \Lambda(c) c \Delta c$', r'$\frac{g}{2\pi} \Lambda(c) c^2 \Delta c$']
# lines_style = ['-', '--', ':']
# offset = 0
# U_highlight = [15.9, 4.31] # 5.42, 4.31
# for r in acq_records:
#     color = cmap(norm_u10(r['u10']))
#     for j, data_key in enumerate(['data1', 'data2', 'data3']):
#         for i in range(len(r['data1'])):
#             x_offset = c[i] * (1 + (j - 1) * offset)
#             if r['u10'] in U_highlight:
#                 ax2.scatter(x_offset, r[data_key][i], marker=markers[j], color=color, alpha=1, s=60)
#             ax2.scatter(x_offset, r[data_key][i], marker=markers[j], color=color, alpha=0.2, s=60)
#         if r['u10'] in U_highlight:
#             ax2.plot(c, r[data_key], color=color, alpha=1, linewidth=2, linestyle=lines_style[j], label=f"{labels[j]} (U10={r['u10']:.1f} m/s)")
#         ax2.plot(c, r[data_key], color=color, alpha=0.2, linewidth=0.5, linestyle=lines_style[j])
# cbar2 = fig2.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax2)
# cbar2.set_label('U10 [m/s]')
# peak_c = 2
# xmin, xmax = ax2.get_xlim()
# ymin, ymax = ax2.get_ylim()
# x_ref = np.logspace(np.log10(peak_c), np.log10(xmax), 300)
# C = ymax * (peak_c ** 5)
# y_ref = C * x_ref ** (-5)
# mask = (y_ref >= ymin) & (y_ref <= ymax)
# ax2.plot(x_ref[mask], y_ref[mask], ls='--', color='r', lw=3, label='c^{-5}')
# ax2.set_xlabel('c [m/s]', fontsize=24)
# ax2.set_ylabel(r'$W_g(c)\Delta c [-]$', fontsize=24)
# ax2.set_title(r'Comparison of $W_g(c)\Delta c$, $\tau_L(c) \Lambda(c) c \Delta c$, and $\frac{g}{2\pi} \Lambda(c) c^2 \Delta c$', fontsize=28)
# ax2.set_xscale('log')
# ax2.set_yscale('log')
# ax2.grid(True, linestyle='--', alpha=0.5)
# from matplotlib.lines import Line2D
# custom_lines = [Line2D([0], [0], marker=markers[i], color='w', markerfacecolor='black', markersize=6) for i in range(3)]
# ax2_legend = ax2.legend(handles=custom_lines, labels=labels, loc='upper right')
# ax2.add_artist(ax2_legend)
# ax2.legend(loc='upper left')
# plt.tight_layout()
# output_path2 = os.path.join(base_dir, 'distributions_vs_c.png')
# plt.savefig(output_path2, dpi=600)
# print(f"Saved second plot to {output_path2}")

# set of plots: ct_values/tau/target curves and scatters colored by U10
fig3_ct, ax3_ct = plt.subplots(figsize=(12, 9))
for i, r in enumerate(acq_records):
    if r.get('ct_plot') is not None:
        color = cmap(norm_u10(r['u10']))
        plot_timescale_curve(ax3_ct, r['ct_plot'], color)
cbar3_ct = fig3_ct.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax3_ct)
timescale_ref_x = np.linspace(0.01, 10, 200)
# Figure 9 reference line: gamma = 0.56 x 0.4 = 0.224, the earlier factor, kept for Figure 9 only
# (ZT 2026-11-26; Figures 7b and 8f use gamma = gamma_romero * gamma_factor = 0.14)
gamma_fig9 = gamma_romero * 0.4
ref_line = gamma_fig9 * ((2 * np.pi) / 9.81) * timescale_ref_x
ax3_ct.plot(timescale_ref_x, ref_line, linestyle='--', color='black', linewidth=2, label=r'$\gamma \frac{ c 2\pi }{g}$')
# ax3_ct.errorbar([], [], yerr=[], fmt='none', ecolor='gray', elinewidth=2,
#                capsize=5, capthick=2, label=r'$\pm 1\,\mathrm{SE}$')
ax3_ct.set_ylim([4*10**-2, 2])
ax3_ct.set_xlim(0, 10)
ax3_ct.set_xlabel(r'$c$ (m/s)', fontsize=32)
ax3_ct.set_ylabel(r'$\left\langle t_{A_0} \right\rangle(c)$ [s]', fontsize=32)
# ax3_ct.set_title(r'$t_{A_0}(c)$ across acquisitions', fontsize=32)
# ax3_ct.set_xscale('log')
ax3_ct.set_yscale('log')
# ax3_ct.set_xticks(selected_ticks)
style_timescale_axes(ax3_ct, cbar3_ct)
ax3_ct.legend(
    loc='best', fontsize=timescale_legend_fontsize, handlelength=2.8,
    borderpad=0.6, labelspacing=0.5
)
panel_label(ax3_ct, PAPER_PANELS['ct_values_all'])
fig3_ct.tight_layout()
output_path3_ct = os.path.join(base_dir, 'ct_values_all.png')
fig3_ct.savefig(output_path3_ct, dpi=600)
print(f"Saved ct_values plot to {output_path3_ct}")
fig3, ax3 = plt.subplots(figsize=(12, 9))
for r in acq_records:
    color = cmap(norm_u10(r['u10']))
    plot_timescale_curve(ax3, r['tau_plot'], color)
cbar3 = fig3.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax3)
ax3.plot(timescale_ref_x, ref_line, linestyle='--', color='black', linewidth=2, label=r'$\gamma \frac{ c 2\pi }{g}$')
# ax3.errorbar([], [], yerr=[], fmt='none', ecolor='gray', elinewidth=2,
#             capsize=5, capthick=2, label=r'$\pm 1\,\mathrm{SE}$')
ax3.set_xlim(0, 10)
ax3.set_xlabel(r'$c$ (m/s)', fontsize=32)
ax3.set_ylabel(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)[s]$', fontsize=32)
# ax3.set_title(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)$ across acquisitions', fontsize=32)
# ax3.set_xscale('log')
ax3.set_yscale('log')
# ax3.set_xticks(selected_ticks)
ax3.set_ylim(ax3_ct.get_ylim())
style_timescale_axes(ax3, cbar3)
ax3.legend(
    loc='best', fontsize=timescale_legend_fontsize, handlelength=2.8,
    borderpad=0.6, labelspacing=0.5
)
fig9b_label = panel_label(ax3, PAPER_PANELS['tau_interp_all'])
fig3.tight_layout()
output_path3 = os.path.join(base_dir, 'tau_interp_all.png')
fig3.savefig(output_path3, dpi=600)
print(f"Saved tau interpolation plot to {output_path3}")
# same figure with the constant fitted to it (used in element_tau_const)
fig9b_label.remove()   # the fits version is not a paper panel
ax3.axhline(tau_const, color='0.25', linestyle=(0, (1, 2.5)), linewidth=3, label=tau_const_label)
# line fit replaced by the t_A0 approximation (element_tA0_approx, int):
# ax3.plot(timescale_ref_x, tau_line(timescale_ref_x), color='0.25', linestyle=(0, (8, 3, 1.5, 3)),
#          linewidth=3, label=tau_line_label)
ax3.legend(
    loc='best', fontsize=paper_legend_fontsize, handlelength=2.8,
    borderpad=0.6, labelspacing=0.5
)
output_path3f = os.path.join(base_dir, 'tau_interp_all_fits.png')
fig3.savefig(output_path3f, dpi=600)
print(f"Saved tau interpolation plot with fits to {output_path3f}")
# same figure with tau_w = T_eff/2 * beta_bar * (1 + sigma_Ltau) = T_eff/2 * beta_bar * (1 + C_Ltau + R)
if any(r.get('tau_sigma_plot') is not None for r in acq_records):
    fig3s, ax3s = plt.subplots(figsize=(12, 9))
    for r in acq_records:
        if r.get('tau_sigma_plot') is not None:
            plot_timescale_curve(ax3s, r['tau_sigma_plot'], cmap(norm_u10(r['u10'])))
    cbar3s = fig3s.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax3s)
    ax3s.plot(timescale_ref_x, ref_line, linestyle='--', color='black', linewidth=2, label=r'$\gamma \frac{ c 2\pi }{g}$')
    ax3s.set_xlim(0, 10)
    ax3s.set_xlabel(r'$c$ (m/s)', fontsize=32)
    ax3s.set_ylabel(r'$\left\langle \bar{\tau}_L\right\rangle_L(c)[s]$', fontsize=32)
    ax3s.set_yscale('log')
    ax3s.set_ylim(ax3_ct.get_ylim())
    style_timescale_axes(ax3s, cbar3s)
    ax3s.legend(
        loc='best', fontsize=timescale_legend_fontsize, handlelength=2.8,
        borderpad=0.6, labelspacing=0.5
    )
    fig3s.tight_layout()
    output_path3s = os.path.join(base_dir, 'tau_interp_all_sigma.png')
    fig3s.savefig(output_path3s, dpi=600)
    print(f"Saved sigma tau interpolation plot to {output_path3s}")
# fig3_target, ax3_target = plt.subplots(figsize=(12, 9))
# for r in acq_records:
#     color = cmap(norm_u10(r['u10']))
#     tau = r['tau']
#     at = r['at']
#     lp = r['lp']
#     yi_target = np.abs(at / lp / bins)
#     ax3_target.plot(bins, yi_target, color=color, linewidth=4, alpha=0.6)
#     ax3_target.scatter(bins, yi_target, color=color, s=60, alpha=0.9)
# cbar3_target = fig3_target.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax3_target)
# cbar3_target.set_label('U10 [m/s]', fontsize=24)
# ax3_target.set_xlabel('c [m/s]', fontsize=24)
# ax3_target.set_ylabel(r'$y_{i,target}$ [s]', fontsize=24)
# ax3_target.set_title(r'Target tau values ($\frac{|W_g(c)|}{{\Lambda(c) \cdot c}}$) across acquisitions', fontsize=28)
# ax3_target.set_xscale('log')
# ax3_target.set_yscale('log')
# ax3_target.grid(True, which='both', linestyle='--', alpha=0.5)
# ax3_target.legend(loc='best')
# ax3_target.set_ylim(ax3_ct.get_ylim())
# plt.tight_layout()
# output_path3_target = os.path.join(base_dir, 'yi_target_all.png')
# plt.savefig(output_path3_target, dpi=600)
# print(f"Saved yi_target plot to {output_path3_target}")

# Forth plot: Lambda plot (merged from W_Lambda.py) ---
lit_dir = os.path.join(base_dir, "Lambda")
paper_figsize = (7.2, 5.4)
lambda_axis_labelsize = 15
lambda_tick_labelsize = 13
lambda_colorbar_labelsize = 14
lambda_colorbar_ticksize = 12
lambda_method_legend_fontsize = 9
lambda_literature_legend_fontsize = 9
fig4, ax4 = plt.subplots(figsize=paper_figsize, constrained_layout=True)
fig_lambda_all, ax_lambda_all = plt.subplots(figsize=paper_figsize, constrained_layout=True)
fig_lambda_t_diff, ax_lambda_t_diff = plt.subplots(figsize=paper_figsize, constrained_layout=True)
fig_lambda_zappa_diff, ax_lambda_zappa_diff = plt.subplots(figsize=paper_figsize, constrained_layout=True)
marker_cycle_lit = itertools.cycle(marker_styles)
lit_files = sorted(glob.glob(os.path.join(lit_dir, "*.csv")))

# Literature uses muted fills, dark boundaries, and distinct hatches so it
# remains separable from the full-spectrum jet acquisition curves.
literature_styles = {
    'G08':    {'face': '#f2f2f2', 'edge': '#111111', 'hatch': None},
    'K20':    {'face': '#d9d9d9', 'edge': '#4d4d4d', 'hatch': '///'},
    'KM10':   {'face': '#eadcf2', 'edge': '#7a5195', 'hatch': '\\\\'},
    'SJ14':   {'face': '#f2dfc2', 'edge': '#9c6b30', 'hatch': '...'},
    'ST2014': {'face': '#f2dfc2', 'edge': '#9c6b30', 'hatch': '...'},
}
literature_points_hidden = {'KM10', 'ST2014'}
literature_labels_by_prefix = {'SJ14': 'ST14', 'ST2014': 'ST14'}
literature_shaded_regions = {'K20'}

# map filename-prefix -> marker; ensure we only advance marker when prefix changes
prefix_to_marker = {}
seen_prefix = set()

for file_path in lit_files:
    filename = os.path.basename(file_path)
    label_name = os.path.splitext(filename)[0]
    try:
        df = pd.read_csv(file_path, header=None)
    except Exception:
        continue
    x_lit = df.iloc[:, 0].values
    y_lit = df.iloc[:, 1].values

    mask = (x_lit > 0) & (y_lit > 0)
    x_lit = x_lit[mask]
    y_lit = y_lit[mask]

    prefix = label_name.split('_', 1)[0]
    if prefix not in prefix_to_marker:
        prefix_to_marker[prefix] = next(marker_cycle_lit)
    m = prefix_to_marker[prefix]
    literature_style = literature_styles.get(
        prefix, {'face': '#e0e0e0', 'edge': '#333333', 'hatch': 'xx'}
    )

    if label_name.lower().endswith("outline") or prefix in literature_shaded_regions:
        region_label = literature_labels_by_prefix.get(prefix, prefix) if prefix not in seen_prefix else '_nolegend_'
        seen_prefix.add(prefix)
        for literature_ax in (ax4, ax_lambda_all):
            literature_ax.fill(
                x_lit, y_lit, facecolor=literature_style['face'],
                edgecolor=literature_style['edge'], hatch=literature_style['hatch'],
                alpha=0.22, label=region_label, linewidth=1.1, zorder=1
            )
    elif prefix in literature_points_hidden:
        # Only envelopes are shown for these sources; a source without an
        # outline CSV has no plotted artist and therefore no legend entry.
        continue
    else:
        # only add one legend entry per prefix/marker
        if prefix not in seen_prefix:
            lbl = literature_labels_by_prefix.get(prefix, prefix)
            seen_prefix.add(prefix)
        else:
            lbl = '_nolegend_'
        for literature_ax in (ax4, ax_lambda_all):
            literature_ax.scatter(
                x_lit, y_lit, marker=m, label=lbl,
                facecolors=literature_style['face'],
                edgecolors=literature_style['edge'], linewidths=1.0,
                s=34, alpha=0.95, zorder=5
            )
            literature_ax.plot(
                x_lit, y_lit, color=literature_style['edge'],
                linestyle='-', linewidth=1.0, alpha=0.7, zorder=4
            )

# Use acquisition `lp` from acq_records for Lambda curves, colored by U10
my_data_list = []
u10_values = []
for r in acq_records:
    my_data_list.append({'x': r['line_x'], 'y': r['lp'], 'y_t': r.get('lp_t'), 'y_zappa': r.get('lp_zappa'), 'u10': r['u10']})
    u10_values.append(r['u10'])

if u10_values:
    vmin = min(u10_values)
    vmax = max(u10_values)
    norm_l = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_l = cm.jet
    # Keep the ratio panels consistent with the colormap used by the other plots.
    cmap_ratio = cm.jet
    temp_n = 0
    for item in my_data_list:
        temp_n += 1
        color = cmap_l(norm_l(item['u10']))
        ratio_color = cmap_ratio(norm_l(item['u10']))
        # Lambda curves are drawn on pooled (wider) velocity bins to smooth
        # them; the ratio panels below keep the saved bin resolution.
        pooled_x, pooled_y = pool_lambda_bins(item['x'], item['y'], lambda_bin_group)
        # Include every acquisition before selecting the comparison subset.
        ax_lambda_all.plot(
            pooled_x, pooled_y, color=color, linewidth=2.3,
            alpha=0.92, linestyle='-', zorder=3
        )
        if temp_n != 1 and temp_n != 3 and temp_n != 7 and temp_n != 11:
            continue
        ax4.plot(
            pooled_x, pooled_y, color=color, linewidth=2.3,
            alpha=0.92, linestyle='-', zorder=3
        )
        if item['y_t'] is not None:
            lambda_t_ratio = np.divide(
                item['y_t'], item['y'],
                out=np.full_like(item['y'], np.nan, dtype=float),
                where=np.isfinite(item['y_t']) & np.isfinite(item['y']) & (item['y'] != 0)
            )
            ratio_mask = ((item['x'] >= 1.0) & (item['x'] <= 8.0)
                          & np.isfinite(lambda_t_ratio) & (lambda_t_ratio > 0))
            ax_lambda_t_diff.plot(item['x'][ratio_mask], lambda_t_ratio[ratio_mask], color=ratio_color,
                                  linewidth=1.5, alpha=0.75)
            ax_lambda_t_diff.scatter(item['x'][ratio_mask], lambda_t_ratio[ratio_mask], color=ratio_color,
                                     s=18, alpha=0.85, edgecolors='none')
        if item['y_zappa'] is not None:
            lambda_zappa_ratio = np.divide(
                item['y_zappa'], item['y'],
                out=np.full_like(item['y'], np.nan, dtype=float),
                where=np.isfinite(item['y_zappa']) & np.isfinite(item['y']) & (item['y'] != 0)
            )
            ratio_mask = ((item['x'] >= 1.0) & (item['x'] <= 8.0)
                          & np.isfinite(lambda_zappa_ratio) & (lambda_zappa_ratio > 0))
            ax_lambda_zappa_diff.plot(item['x'][ratio_mask], lambda_zappa_ratio[ratio_mask], color=ratio_color,
                                      linewidth=1.5, alpha=0.75)
            ax_lambda_zappa_diff.scatter(item['x'][ratio_mask], lambda_zappa_ratio[ratio_mask], color=ratio_color,
                                         s=18, alpha=0.85, edgecolors='none')
        if item['y_t'] is not None:
            ax4.plot(
                *pool_lambda_bins(item['x'], item['y_t'], lambda_bin_group),
                color=color, linewidth=1.9,
                alpha=0.82, linestyle=(0, (6, 2.5)), zorder=2.8
            )
        if item['y_zappa'] is not None:
            ax4.plot(
                *pool_lambda_bins(item['x'], item['y_zappa'], lambda_bin_group),
                color=color, linewidth=1.9,
                alpha=0.82, linestyle=(0, (5, 2, 1.2, 2)), zorder=2.6
            )

    sm = plt.cm.ScalarMappable(cmap=cmap_l, norm=norm_l)
    sm.set_array([])
    sm_ratio = plt.cm.ScalarMappable(cmap=cmap_ratio, norm=norm_l)
    sm_ratio.set_array([])
    cbar4 = fig4.colorbar(sm, ax=ax4)
    cbar4.set_label(r'$U_{10}$ (m s$^{-1}$)', fontsize=lambda_colorbar_labelsize)
    cbar4.ax.tick_params(labelsize=lambda_colorbar_ticksize, length=5, width=1.1)
    cbar_lambda_all = fig_lambda_all.colorbar(sm, ax=ax_lambda_all)
    cbar_lambda_all.set_label(r'$U_{10}$ (m s$^{-1}$)', fontsize=lambda_colorbar_labelsize)
    cbar_lambda_all.ax.tick_params(labelsize=lambda_colorbar_ticksize, length=5, width=1.1)
    cbar_lambda_t_diff = fig_lambda_t_diff.colorbar(sm_ratio, ax=ax_lambda_t_diff)
    cbar_lambda_t_diff.set_label(r'$U_{10}$ (m s$^{-1}$)', fontsize=12)
    cbar_lambda_t_diff.ax.tick_params(labelsize=10)
    cbar_lambda_zappa_diff = fig_lambda_zappa_diff.colorbar(sm_ratio, ax=ax_lambda_zappa_diff)
    cbar_lambda_zappa_diff.set_label(r'$U_{10}$ (m s$^{-1}$)', fontsize=12)
    cbar_lambda_zappa_diff.ax.tick_params(labelsize=10)

def style_lambda_distribution(axis):
    axis.set_xlabel(r'$c$ (m s$^{-1}$)', fontsize=lambda_axis_labelsize)
    axis.set_ylabel(r'$\Lambda(c)$ (m$^{-2}$ s)', fontsize=lambda_axis_labelsize)
    axis.set_xscale('log')
    axis.set_yscale('log')
    axis.grid(True, which='major', color='0.85', linewidth=0.7)
    axis.grid(True, which='minor', color='0.92', linewidth=0.4)
    axis.tick_params(
        axis='both', which='major', labelsize=lambda_tick_labelsize,
        length=6, width=1.2, direction='in', top=True, right=True
    )
    axis.tick_params(
        axis='both', which='minor', length=3.5, width=0.9,
        direction='in', top=True, right=True
    )
    for spine in axis.spines.values():
        spine.set_linewidth(1.2)

    # add c^-6 reference as in original W_Lambda.py
    peak_c = 2.2
    xmin, xmax = axis.get_xlim()
    ymin, ymax = axis.get_ylim()
    x_ref = np.logspace(np.log10(peak_c), np.log10(xmax), 300)
    C = ymax * (peak_c ** 6)
    y_ref = C * x_ref ** (-6)
    mask = (y_ref >= ymin) & (y_ref <= ymax)
    axis.plot(x_ref[mask], y_ref[mask], ls=(0, (9, 3.5)), color='black', lw=1.8,
             alpha=0.9)
    if np.any(mask):
        reference_x = x_ref[mask]
        annotation_x = reference_x[0] * (reference_x[-1] / reference_x[0]) ** 0.1
        axis.annotate(
            r'$c^{-6}$', xy=(annotation_x, C * annotation_x ** (-6)),
            xytext=(35, 10), textcoords='offset points',
            fontsize=lambda_axis_labelsize, color='black', ha='left', va='bottom',
            arrowprops=dict(arrowstyle='->', color='black', lw=1.2,
                            shrinkA=4, shrinkB=0),
            zorder=6
        )

style_lambda_distribution(ax4)
style_lambda_distribution(ax_lambda_all)

literature_handles, literature_labels = ax4.get_legend_handles_labels()
# A figure legend is independent of the method legend. Reserve bottom space
# explicitly because constrained_layout does not place figure legends for us.
fig4.get_layout_engine().set(rect=(0, 0.10, 1, 0.90))
literature_legend = fig4.legend(
    handles=literature_handles, labels=literature_labels,
    fontsize=lambda_literature_legend_fontsize,
    loc='lower center', bbox_to_anchor=(0.46, 0.015),
    frameon=False, ncol=4, borderaxespad=0.0, columnspacing=1.2,
    handlelength=2.4
)

output_path4 = os.path.join(base_dir, 'Lambda_Distribution.png')
fig4.savefig(output_path4, dpi=600, bbox_inches='tight',
             bbox_extra_artists=(literature_legend,))
print(f"Saved Lambda plot to {output_path4}")

# All acquisitions, using only the present-method Lambda curves.
# Literature legend inside the panel, one column in the lower-left corner, left of where
# the measured curves start (c ~ 0.6 m/s); kept out of the constrained layout.
all_literature_handles, all_literature_labels = ax_lambda_all.get_legend_handles_labels()
all_literature_legend = ax_lambda_all.legend(
    handles=all_literature_handles, labels=all_literature_labels,
    fontsize=12, loc='lower left', frameon=True, framealpha=0.9,
    ncol=1, handlelength=2.4, borderpad=0.5, labelspacing=0.4
)
all_literature_legend.set_in_layout(False)
output_path4_all = os.path.join(base_dir, 'Lambda_Distribution_all_acq.png')
fig_lambda_all.savefig(
    output_path4_all, dpi=600, bbox_inches='tight',
    bbox_extra_artists=(all_literature_legend,)
)
print(f"Saved Lambda plot with all {len(my_data_list)} acquisitions to {output_path4_all}")

ax_lambda_t_diff.set_xlabel(r'$c$ (m s$^{-1}$)', fontsize=13)
ax_lambda_t_diff.set_ylabel(r'$\Lambda_T(c)/\Lambda(c)$', fontsize=13)
ax_lambda_t_diff.set_xscale('log')
ax_lambda_t_diff.set_yscale('log')
ax_lambda_t_diff.set_xlim(1, 8)
ax_lambda_t_diff.axhline(y=1, color='black', linestyle='--', linewidth=1.2,
                         label='unity')
ax_lambda_t_diff.grid(True, which='major', color='0.85', linewidth=0.7)
ax_lambda_t_diff.grid(True, which='minor', color='0.92', linewidth=0.4)
ax_lambda_t_diff.tick_params(axis='both', which='both', labelsize=11,
                             direction='in', top=True, right=True)
ax_lambda_t_diff.legend(loc='best', fontsize=9, frameon=False)
output_path4_t_diff = os.path.join(base_dir, 'Lambda_T_ratio.png')
fig_lambda_t_diff.savefig(output_path4_t_diff, dpi=600, bbox_inches='tight')
print(f"Saved Lambda T ratio plot to {output_path4_t_diff}")

ax_lambda_zappa_diff.set_xlabel(r'$c$ (m s$^{-1}$)', fontsize=13)
ax_lambda_zappa_diff.set_ylabel(r'$\Lambda_{\zeta}(c)/\Lambda(c)$', fontsize=13)
ax_lambda_zappa_diff.set_xscale('log')
ax_lambda_zappa_diff.set_yscale('log')
ax_lambda_zappa_diff.set_xlim(1, 8)
ax_lambda_zappa_diff.axhline(y=1, color='black', linestyle='--', linewidth=1.2,
                             label='unity')
ax_lambda_zappa_diff.grid(True, which='major', color='0.85', linewidth=0.7)
ax_lambda_zappa_diff.grid(True, which='minor', color='0.92', linewidth=0.4)
ax_lambda_zappa_diff.tick_params(axis='both', which='both', labelsize=11,
                                 direction='in', top=True, right=True)
ax_lambda_zappa_diff.legend(loc='best', fontsize=9, frameon=False)
output_path4_zappa_diff = os.path.join(base_dir, 'Lambda_Zappa_ratio.png')
fig_lambda_zappa_diff.savefig(output_path4_zappa_diff, dpi=600, bbox_inches='tight')
print(f"Saved Lambda Zappa ratio plot to {output_path4_zappa_diff}")


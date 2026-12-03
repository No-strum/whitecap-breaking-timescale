
import pickle

import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.ndimage import gaussian_filter
from matplotlib import cm
from matplotlib.colors import ListedColormap, is_color_like
import sys
import os
import re

sys.path.append(os.path.abspath(os.path.dirname(__file__)))  
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from load_mat import read_mat_file, read_label_file
import functions
from tqdm import tqdm
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d
from matplotlib.colors import LogNorm, SymLogNorm

g=9.81  # m/s^2
f = 12 # Hz

# Global font sizes: axis labels 24, ticks 20, titles 28.
plt.rcParams.update({
    "axes.labelsize": 24,
    "axes.titlesize": 28,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})

def safe_filename(s):
    s = s.replace('\\', '')
    s = s.replace('$', '')
    s = s.replace('{', '').replace('}', '')
    s = s.replace('/', '_')
    s = s.replace("'", '')
    s = re.sub(r'[^a-zA-Z0-9_]+', '_', s)
    return s.strip('_')
def weighted_percentile(values, weights, percentile):
    """
    Compute a weighted percentile of `values` with weights `weights`.
    
    Parameters:
        values (array-like): data values
        weights (array-like): non-negative weights (same shape as values)
        percentile (float): desired percentile (0–100)
    """
    sorter = np.argsort(values)
    values, weights = values[sorter], weights[sorter]
    cumulative_weight = np.cumsum(weights)
    cumulative_weight /= cumulative_weight[-1]
    return np.interp(percentile / 100.0, cumulative_weight, values)
def plot_whitecap_D(mean_directions, std_directions, save_label="D"):
    """
    plot the scatter of the mean and the standard deviation of optical flow direction for all the whitecap events
    """
    mean_directions = np.array(mean_directions)
    std_directions = np.array(std_directions)
    nan_mask = ~np.isnan(mean_directions) & ~np.isnan(std_directions)
    mean_directions = mean_directions[nan_mask]
    std_directions = std_directions[nan_mask]

    # fig = plt.figure(figsize=(16, 12))
    # ax = fig.add_subplot(111, polar=True)
    # x = np.radians(mean_directions)
    # y = std_directions
    # xy = np.vstack([mean_directions, std_directions])

    # # z = time_bins # uncomment it to change the color to time when the whitecap emerge
    # z = gaussian_kde(xy)(xy)
    # idx = z.argsort()
    # x, y, z = x[idx], y[idx], z[idx]

    # sc = ax.scatter(x, y, c=z, s=10, cmap='viridis')
    # ax.set_theta_zero_location('N')  # 0 degree at North
    # ax.set_theta_direction(-1)       # Clockwise direction

    # # Add compass labels
    # label_args = {"fontsize": 15, "ha": "center", "va": "center", "fontweight": 'bold'}
    # ax.text(0.50, 0.95, "N", transform=ax.transAxes, **label_args)
    # ax.text(0.95, 0.50, "E", transform=ax.transAxes, **label_args)
    # ax.text(0.50, 0.05, "S", transform=ax.transAxes, **label_args)
    # ax.text(0.05, 0.50, "W", transform=ax.transAxes, **label_args)
    # ax.set_title("Polar Scatter of Mean and Std of Direction of Each Whitecap", va='bottom')
    # ax.set_ylim(0, 20)
    # plt.colorbar(sc, ax=ax, label='Density')
    # plt.tight_layout()
    # plt.savefig('whitecap_stat_D.png', dpi=600, bbox_inches='tight')

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, polar=False)
    x = np.radians(np.array(mean_directions))
    y = np.array(std_directions)
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]
    sc = plt.scatter(x, y, c=z, s=10, cmap='viridis')
    plt.xlabel("Mean Direction (degrees)", fontsize=24)
    plt.ylabel("Standard Deviation of Direction (degrees)", fontsize=24)
    plt.title("Scatter of Mean and Standard Deviation of Optical Flow Direction", fontsize=28)
    xticks = np.radians([0, 90, 180, 270, 360])
    ax.set_xticks(xticks)
    
    ax.axvline(np.radians(mean_wave_dir), color='magenta', linestyle='--', linewidth=2, alpha=0.9, label='Mean wave direction')
    ax.axvline(np.radians(mean_wind_dir), color='cyan', linestyle='--', linewidth=2, alpha=0.9, label='Mean wind direction')
    if mean_wave_dir_diwasp is not None:
        ax.axvline(np.radians(mean_wave_dir_diwasp), color='red', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (DIWASP)')
        ax.axvline(np.radians(mean_wave_dir_ewdm), color='orange', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (EMDM)')

    # optional legend to show the line label
    ax.legend(frameon=False, fontsize=20)
    ax.set_xticklabels(['N', 'E', 'S', 'W', 'N'])
    plt.ylim(0, 40)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    cbar = plt.colorbar(sc, ax=ax, label='Density')
    cbar.ax.tick_params(labelsize=20)        # tick label font size
    cbar.set_label('Density', fontsize=24)
    plt.tight_layout()
    plt.savefig(f'{root_dir}/whitecap_stat_{save_label}.png', dpi=600, bbox_inches='tight')
    # plt.show()
def plot_whitecap_DE(mean_directions, props, y_label="Energy (J)", y_log=True, dstep=3, energy_bin_num = 50, smoothing_sigma=1.0, save_label="DE"):
    """
    Draw a 2D polar heatmap of energy in different directions.
    Also prints the direction and energy scale with the most number of breakings.
    """
    # Bin edges for direction (0-360 degrees)

    # Plan A (Planar)
    mean_directions = np.array(mean_directions)
    props = np.array(props)
    nan_mask = ~np.isnan(mean_directions) & ~np.isnan(props)
    mean_directions = mean_directions[nan_mask]
    props = props[nan_mask]
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, polar=False)
    x = np.radians(np.array(mean_directions))
    y = np.array(props)

    # z = time_bins # uncomment it to change the color to time when the whitecap emerge
    if y_log:
        e_ =  np.log(props)
    else:
        e_ = props
    inf_mask = ~np.isinf(x) & ~np.isinf(e_)
    xy = np.vstack([x[inf_mask], e_[inf_mask]])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    sc = ax.scatter(x, y, c=z, s=10, cmap='viridis')
    # plt.colorbar(sc, ax=ax, label='Density')
    ax.set_xlabel("Mean Direction (radians)", fontsize=24)
    ax.set_ylabel(y_label, fontsize=24)
    # Set x-ticks at common compass directions (in radians)
    xticks = np.radians([0, 90, 180, 270, 360])
    ax.set_xticks(xticks)
    ax.set_xticklabels(['N', 'E', 'S', 'W', 'N'])
    if y_log:
        ax.set_yscale('log')
    if mean_wave_dir is not None:
        ax.axvline(np.radians(mean_wave_dir), color='magenta', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave direction')
    ax.axvline(np.radians(mean_wind_dir), color='cyan', linestyle='--', linewidth=4, alpha=0.9, label='Mean wind direction')
    if mean_wave_dir_diwasp is not None:
        ax.axvline(np.radians(mean_wave_dir_diwasp), color='red', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (DIWASP)')
        ax.axvline(np.radians(mean_wave_dir_ewdm), color='orange', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (EMDM)')

    if y_label == "Energy (J)":
        ax.set_ylim(10**-2, 10**4.5)
        yticks = [1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3,1e4]
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{int(tick):d} J" if tick >= 1 else f"{tick:.2e} J" for tick in yticks])
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.set_title(f"Scatter of Mean Direction vs {y_label} of Each Whitecap", fontsize=28)
    ax.tick_params(axis='both', labelsize=20)
    ax.legend(fontsize=20)

    # Plan B (Polar)
    # dir_edges = np.arange(0, 361, dstep)
    # # Bin edges for energy (log scale for better visualization)
    # energy_min = max(np.min(props), 1e-6)
    # energy_max = np.max(props)
    # # energy_max = 100000
    # energy_bins = np.logspace(np.log10(energy_min), np.log10(energy_max), energy_bin_num)
    # # 2D histogram: counts of breakings per direction and energy bin
    # hist2d, dir_edges, energy_edges = np.histogram2d(
    #     mean_directions, props, bins=[dir_edges, energy_bins]
    # )
    # # Smooth the histogram for better visualization
    # hist2d_smoothed = gaussian_filter(hist2d, sigma=smoothing_sigma)
    # # hist2d_smoothed = hist2d
    # # Prepare meshgrid for plotting
    # dir_centers = np.radians((dir_edges[:-1] + dir_edges[1:]) / 2)
    # energy_centers = (energy_edges[:-1] + energy_edges[1:]) / 2
    # DIR, ENERGY = np.meshgrid(dir_centers, energy_centers, indexing='ij')
    # fig, ax = plt.subplots(subplot_kw={'polar': True}, figsize=(12, 9))
    # pcm = ax.pcolormesh(DIR, ENERGY, hist2d_smoothed, cmap='viridis')
    # ax.grid(True, color='white', linestyle='--', linewidth=0.5)
    # plt.colorbar(pcm, ax=ax, label='Number of Breakings')
    # ax.set_theta_zero_location('N')
    # ax.set_theta_direction(-1)
    # ax.set_title('2D Polar Heatmap of Breaking Energy vs Direction')
    # label_args = {"fontsize": 15, "ha": "center", "va": "center", "color": "white", "fontweight": "bold"}
    # ax.text(0.50, 0.95, "N", transform=ax.transAxes, **label_args)
    # ax.text(0.95, 0.50, "E", transform=ax.transAxes, **label_args)
    # ax.text(0.50, 0.05, "S", transform=ax.transAxes, **label_args)
    # ax.text(0.05, 0.50, "W", transform=ax.transAxes, **label_args)
    # r_ticks = ax.get_yticks()
    # r_ticklabels = [f"10^{int(np.log10(tick))} J" if tick > 0 else "" for tick in r_ticks]
    # ax.set_yticklabels(r_ticklabels, color='white', fontsize=12)

    plt.savefig(f'{root_dir}/whitecap_stat_{save_label}.png', dpi=600, bbox_inches='tight')

    return ax
def plot_whitecap_DFE(
    mean_directions, freqs, energies,
    kind="polar",                 # "polar" (compass map) or "planar" (relative-to-wind)
    hist_weight=None,             # per-event weight for the AVERAGE denominator (e.g. lambda_i)
    hist_mode="average",              # "density" (divided by c\delta c \delta theta) or "average" (weighted/unweighted mean)
    dstep=None,                   # degree step; default 20 (polar) / 10 (planar)
    smoothing_sigma=0, angle=45, color="k", vmin=1, # percentile vmin for color bar
    y_label="Frequency [Hz]", z_label="Energy Dissipation [J]", save_label="DFE",
    ax=None, cmap="viridis", rmax=None, rmin=None, freq_edges=None,
    colorbar=True, cbar_kw={}, center_wind_dir=None, if_return_curve=False,
):
    """
    Directional map of a per-whitecap quantity, in polar (compass) or planar
    (direction-relative-to-wind) projection.
 
    Histogram semantics
    --------------------
    Each bin is built from three pieces:
        energies     : the quantity summed in the NUMERATOR of each bin.
        hist_weight  : the weight summed in the DENOMINATOR (average mode only).
        divide_by_c  : whether to apply the polar Jacobian 1/c (= 1/freqs).
 
    hist_mode="sum"      -> bin = sum_i ( energies_i [/ c_i] )
        Use for DENSITIES, Lambda(c,theta) and W_g(c,theta). Keep
        divide_by_c=True: the 1/c is the polar (velocity-vector) Jacobian.
 
    hist_mode="average"  -> bin = sum_i ( energies_i [/ c_i] ) / sum_i ( hist_weight_i )
        Use for RATIO / INTENSIVE quantities such as the lambda-weighted
        timescale tau_LL(c,theta) = sum_i(tau_L,i lambda_i) / sum_i(lambda_i).
        For these set divide_by_c=False, pass
            energies    = tau_L,i * lambda_i      (= value_i * weight_i)
            hist_weight = lambda_i                (= weight_i)
        The 1/(A T) and bin-area/Jacobian factors cancel between numerator and
        denominator, so NO 1/c is applied.
 
    normalize_radial : reproduces the old polar per-Hz scaling (energies/rstep).
        Only meaningful for density ("sum") plots; never use it for averages
        (it would rescale an intensive ratio). Default False.
 
    Required globals (from the caller's environment): mean_wind_dir,
    mean_wave_dir, root_dir, acq_dir, T_obs, A_obs, cp, U10, and (optionally)
    weighted_percentile.
    """
    kind = kind.lower()
    if dstep is None:
        dstep = 20 if kind == "polar" else 10
 
    mean_directions = np.asarray(mean_directions, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if hist_weight is not None:
        hist_weight = np.asarray(hist_weight, dtype=float).ravel()
 
    mask = (~np.isnan(mean_directions) & ~np.isnan(freqs)
            & ~np.isnan(energies) & ~np.isinf(energies))
    dirs_f = mean_directions[mask]
    freqs_f = freqs[mask]
    energies_f = energies[mask]
    if hist_weight is not None:
        hist_weight = hist_weight[mask]
 
    # ---- center (wind) direction -------------------------------------------
    if center_wind_dir is None:
        try:
            center = float(mean_wind_dir)
        except Exception:
            center = 0.0
    else:
        center = float(center_wind_dir)
 
    # ---- direction coordinate / edges --------------------------------------
    if kind == "planar":
        dir_coord = ((dirs_f - center + 180) % 360) - 180          # relative
        dir_edges = np.arange(-180, 180 + dstep, dstep)
    else:                                                          # polar (absolute compass)
        dir_coord = dirs_f % 360
        dir_edges = np.arange(0, 360 + dstep, dstep)
 
    # ---- radial (frequency / phase-speed) edges ----------------------------
    if rmin is None:
        rmin = 0.0 if kind == "planar" else float(np.min(freqs_f))
    if freq_edges is None:
        if rmax is None:
            try:
                rmax = float(weighted_percentile(freqs_f, energies_f, 90)) * 1.1
            except Exception:
                rmax = float(np.percentile(freqs_f, 99)) * 1.05
        n_rbins = 100.0 if kind == "polar" else 20.0
        rstep = (rmax - rmin) / n_rbins if rmax > rmin else 1.0
        freq_edges = np.arange(rmin, rmax + rstep, rstep)
    else:
        freq_edges = np.asarray(freq_edges, dtype=float)
        rmin, rmax = float(freq_edges[0]), float(freq_edges[-1])
        rstep = float(np.median(np.diff(freq_edges)))
 
    # ---- numerator weights -------------------------------------------------
    num_vals = energies_f.copy()
 
    if hist_mode == "average":
        hist2d, xedges, yedges = np.histogram2d(
            dir_coord, freqs_f, bins=[dir_edges, freq_edges], weights=num_vals
        )
        if hist_weight is not None:
            counts, _, _ = np.histogram2d(
                dir_coord, freqs_f, bins=[dir_edges, freq_edges], weights=hist_weight
            )
        else:
            counts, _, _ = np.histogram2d(
                dir_coord, freqs_f, bins=[dir_edges, freq_edges]
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            hist2d = np.nan_to_num(hist2d / counts)
    elif hist_mode == "density":
        hist2d, xedges, yedges = np.histogram2d(
            dir_coord, freqs_f, bins=[dir_edges, freq_edges], weights=num_vals / freqs_f / rstep / (dstep / 360 * 2 * np.pi)
        )
 
    # ---- optional smoothing (operates on the [dir, freq] array) ------------
    field = np.nan_to_num(hist2d)
    if smoothing_sigma:
        field = gaussian_filter(field, sigma=[smoothing_sigma, smoothing_sigma / 5])
 
    # ---- colormap with transparent low tail --------------------------------
    base_cmap = cm.get_cmap(cmap)
    cmap_arr = base_cmap(np.linspace(0, 1, 1024))
    cmap_arr[:128, -1] = np.linspace(0, 1, 128)
    cmap_arr[:4, -1] = 0.0
    cmap_custom = ListedColormap(cmap_arr)
    cmap_custom.set_bad((0, 0, 0, 0))
 
    non_zero = field[field > 0]
    if non_zero.size > 0:
        vmin = float(np.percentile(non_zero, vmin))
        vmax = float(np.percentile(non_zero, 99))
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = None
 
    if ax is None:
        fig, ax = plt.subplots(1, figsize=(11, 11) if kind == "polar" else (17, 11))
 
    # ========================================================================
    #  POLAR (compass) rendering
    # ========================================================================
    if kind == "polar":
        ax.set_aspect("equal")
        for radii in np.arange(rmin, rmax + rstep, rstep * 10):
            ax.add_artist(plt.Circle((0, 0), radii, color=color, alpha=0.3,
                                     linestyle="dashed", fill=False, zorder=2))
            if radii <= rmax:
                ax.text(radii * np.cos(np.radians(angle)),
                        radii * np.sin(np.radians(angle)),
                        f"{radii:.2f}", fontsize="small",
                        ha="center", va="center", zorder=3)
 
        ax.axhline(0, color=color, ls="dashed", alpha=0.5)
        ax.axvline(0, color=color, ls="dashed", alpha=0.5)
        ax.plot([0, 1], [0, 1], "--", c=color, alpha=0.5, transform=ax.transAxes)
        ax.plot([0, 1], [1, 0], "--", c=color, alpha=0.5, transform=ax.transAxes)
 
        label_args = {"fontsize": 15, "ha": "center", "va": "center",
                      "color": "black", "fontweight": "bold"}
        ax.text(0.50, 0.95, "N", transform=ax.transAxes, **label_args)
        ax.text(0.95, 0.50, "E", transform=ax.transAxes, **label_args)
        ax.text(0.50, 0.05, "S", transform=ax.transAxes, **label_args)
        ax.text(0.05, 0.50, "W", transform=ax.transAxes, **label_args)
 
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.set_xlim([-rmax + rstep, rmax - rstep])
        ax.set_ylim([-rmax + rstep, rmax - rstep])
        ax.set_ylabel(y_label)
        ax.set_title(f"Directional Map of {z_label}", fontsize=28)
 
        try:
            th = np.radians(mean_wave_dir)
            ax.plot([0, rmax * np.cos(th)], [0, rmax * np.sin(th)],
                    color="magenta", ls="--", lw=2, alpha=0.9, label="Mean wave direction")
        except Exception:
            pass
        try:
            th = np.radians(mean_wind_dir)
            ax.plot([0, rmax * np.cos(th)], [0, rmax * np.sin(th)],
                    color="cyan", ls="--", lw=2, alpha=0.9, label="Mean wind direction")
        except Exception:
            pass
 
        dir_centers = np.radians((dir_edges[:-1] + dir_edges[1:]) / 2)
        freq_centers = (freq_edges[:-1] + freq_edges[1:]) / 2
        DIR, FREQ = np.meshgrid(dir_centers, freq_centers, indexing="ij")
        A, B = FREQ * np.cos(DIR), FREQ * np.sin(DIR)          # X, Y
        Z = np.ma.masked_where(np.isclose(field, 0.0), field)
        pcm = ax.pcolormesh(A, B, Z, cmap=cmap_custom, shading="auto", norm=norm)
 
    # ========================================================================
    #  PLANAR (relative-to-wind) rendering
    # ========================================================================
    else:
        A, B = np.meshgrid(xedges, yedges, indexing="ij")                     # DIR, FREQ (edges)
        Z = np.ma.masked_where(np.isclose(field, 0.0), field)
        pcm = ax.pcolormesh(A, B, Z, cmap=cmap_custom, shading="auto", norm=norm)
 
        ax.set_xlabel(f"Direction relative to wind (deg) [{center:.0f}\u00B0]")
        ax.set_ylabel(y_label)
        ax.set_title(f"Directional Map of {z_label}")
        rel_ticks = np.arange(-180, 181, 30)
        ax.set_xticks(rel_ticks)
        ax.set_xticklabels([f"{t}\u00B0" for t in rel_ticks])
 
        try:
            wave_rel = ((mean_wave_dir - center + 180) % 360) - 180
            if abs(wave_rel) <= 180:
                ax.axvline(wave_rel, color="magenta", ls="--", lw=4, alpha=0.9, label="Mean wave dir")
            wave_rel_diwasp = ((mean_wave_dir_diwasp - center + 180) % 360) - 180
            wave_rel_ewdm = ((mean_wave_dir_ewdm - center + 180) % 360) - 180
            ax.axvline(wave_rel_diwasp, color='red', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (DIWASP)')
            ax.axvline(wave_rel_ewdm, color='orange', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (EMDM)')

        except Exception:
            pass
        try:
            wind_rel = ((mean_wind_dir - center + 180) % 360) - 180
            if abs(wind_rel) <= 180:
                ax.axvline(wind_rel, color="cyan", ls="--", lw=4, alpha=0.9, label="Mean wind dir")
        except Exception:
            pass
        ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.7)
 
    if colorbar:
        cbar = plt.colorbar(pcm, ax=ax, **cbar_kw)
        cbar.set_label(z_label, fontsize=24)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=20)
    plt.tight_layout()
 
    # ---- save --------------------------------------------------------------
    if save_label is not None:
        suffix = "" if kind == "polar" else "_planar"
        ax.figure.savefig(f"{root_dir}/whitecap_stat_{save_label}{suffix}.png",
                           dpi=600, bbox_inches="tight")
        data = {
            "A": A, "B": B, "Z": hist2d, "kind": kind,
            "y_label": y_label, "z_label": z_label,
            "acq_dir": acq_dir, "mean_wind_dir": mean_wind_dir,
            "mean_wave_dir": mean_wave_dir, "T_obs": T_obs, "A_obs": A_obs,
            "cp": cp, "U10": U10,
        }
        scipy.io.savemat(f"{root_dir}/whitecap_stat_{save_label}.mat", data)
 
    if if_return_curve:
        return ax, hist2d, A, B
    return ax
 
def plot_log_ratio_planar(R, DIR, C, title, cbar_label, save_name,
                          center_wind_dir=None, cmap="bwr", vmin=-3, vmax=3, auto_scale=False,
                          diff_mode=False):
    """
    Plot log10 of a (direction, velocity) ratio field `R` as a pcolormesh,
    centered at 0 (ratio == 1). NaN and non-positive values are clipped to 0
    before taking the log. Overlays mean wind/wave direction guide lines and
    saves to '{root_dir}/2D ratio of {save_name}.png'.
    Set auto_scale=True to derive symmetric vmin/vmax from the 95th percentile
    of the data (useful for difference plots where the range is much smaller than ±3).

    Set diff_mode=True for a signed-difference colorbar: the plotted field is the
    signed value log10(R) (recovering the difference, since callers pass R=10**diff),
    displayed with a symmetric-log norm. It is absolute white at 0, near-white within
    +/-`linthresh` (default 1e-6), then deepens to red for positive and blue for
    negative differences out to +/-`diff_lim` (default 1e-2). Invalid cells (R==0)
    are masked out.
    """
    R = np.array(R, dtype=float)

    if diff_mode:
        # Signed difference recovered from R = 10**diff. Mask invalid cells (R==0).
        with np.errstate(divide='ignore', invalid='ignore'):
            diff = np.log10(R)
        diff = np.ma.masked_where(~np.isfinite(diff) | (R == 0), diff)
        norm = SymLogNorm(linthresh=vmax*0.001, vmin=vmin, vmax=vmax, base=10)
        center = float(mean_wind_dir) if center_wind_dir is None else float(center_wind_dir)

        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111)
        im = ax.pcolormesh(DIR, C, diff, cmap=cmap, shading='auto', norm=norm)
        _finish_log_ratio_planar(fig, ax, im, title, cbar_label, center, save_name)
        return ax

    # avoid zeros / nans, then clip small/negative and set mask
    R[np.isnan(R)] = 0
    R[R <= 0] = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        # log10 ratio, center at 0 (ratio==1)
        logR = np.log10(R)

    if auto_scale:
        finite = logR[np.isfinite(logR)]
        if len(finite) > 0:
            lim = np.percentile(np.abs(finite), 95)
            vmin, vmax = -lim, lim

    center = float(mean_wind_dir) if center_wind_dir is None else float(center_wind_dir)

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111)
    im = ax.pcolormesh(DIR, C, logR, cmap=cmap, shading='auto', vmin=vmin, vmax=vmax)
    _finish_log_ratio_planar(fig, ax, im, title, cbar_label, center, save_name)
    return ax

def _finish_log_ratio_planar(fig, ax, im, title, cbar_label, center, save_name):
    """Shared decoration (title, colorbar, guide lines, save) for the planar
    ratio/difference plots. `center` is the wind direction the x-axis is relative to."""
    ax.set_title(title, fontsize=28)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label, fontsize=24)
    ax.set_xlabel(f"Direction relative to wind (deg) [{center:.0f}°]")
    ax.set_ylabel(f"Velocity (m/s)", fontsize=24)
    rel_ticks = np.array([-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150, 180])
    tick_labels = [f"{t}°" for t in rel_ticks]
    ax.set_xticks(rel_ticks)
    ax.set_xticklabels(tick_labels)
    try:
        if mean_wave_dir is not None:
            wave_rel = ((mean_wave_dir - center + 180) % 360) - 180
            if np.abs(wave_rel) <= 90:
                ax.axvline(wave_rel, color='magenta', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir')
        if mean_wave_dir_diwasp is not None:
            wave_rel_diwasp = ((mean_wave_dir_diwasp - center + 180) % 360) - 180
            wave_rel_ewdm = ((mean_wave_dir_ewdm - center + 180) % 360) - 180
            ax.axvline(wave_rel_diwasp, color='red', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (DIWASP)')
            ax.axvline(wave_rel_ewdm, color='orange', linestyle='--', linewidth=4, alpha=0.9, label='Mean wave dir (EMDM)')

        wind_rel = ((mean_wind_dir - center + 180) % 360) - 180
        if np.abs(wind_rel) <= 90:
            ax.axvline(wind_rel, color='cyan', linestyle='--', linewidth=4, alpha=0.9, label='Mean wind dir')
    except Exception:
        pass
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=20)
    plt.tight_layout()
    fig.savefig(f'{root_dir}/2D ratio of {save_name}.png', dpi=300, bbox_inches='tight')

def plot_whitecap_scatter(x, y, x_label, y_label, color=None, color_label=None, save_label=None, x_log=False, y_log=False, if_fit=False, hist_mode=None, hist_weight=None, alpha=0.5, axis=None, if_return_curve=False, line_color="red", bins=None, save_fig=True, y_lim=None):
    """
    plot the scatter of a b
    """
    if 'breaking velocity' in str(x_label).lower():
        x_label = r'$c$ (m/s)'

    line_x = None
    line_y = None
    line_yerr = None
    x = np.array(x).ravel()
    y = np.array(y).ravel()
    single_color = color is not None and is_color_like(color)
    color_is_array = color is not None and not single_color
    if color_is_array:
        color = np.array(color).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if x_log:
        mask &= x > 0
    if y_log:
        mask &= y > 0
    if color_is_array:
        mask &= np.isfinite(color)

    x = x[mask]
    y = y[mask]
    if color_is_array:
        z = color[mask]
    if hist_weight is not None:
        hist_weight = np.array(hist_weight).ravel()[mask]

    if axis is None:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, polar=False)
        ax.set_xlabel(x_label, fontsize=24)
        ax.set_title(f"Scatter of {y_label} and {x_label}", fontsize=28)
        if x_log and ax.xaxis.get_scale() != 'log':
            ax.set_xscale('log')
        if y_log and ax.yaxis.get_scale() != 'log':
            ax.set_yscale('log')
        if alpha == 0:
            ax.yaxis.set_visible(False)
        elif alpha != 0:
            ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
            ax.set_ylabel(y_label, fontsize=24)
        plt.tight_layout()
    else:
        ax = axis
    if color is None:
        # density coloring: KDE over (optionally log-transformed) coordinates.
        # x/y are already finite & positive-on-log from the mask above.
        x_ = np.log10(x) if x_log else x
        y_ = np.log10(y) if y_log else y
        xy = np.vstack([x_, y_])
        z = gaussian_kde(xy)(xy)
        idx = z.argsort()  # draw densest points last (on top)
        x, y, z = x[idx], y[idx], z[idx]
        if hist_weight is not None:
            hist_weight = hist_weight[idx]
    if single_color:
        # solid dots in the requested color; use color_label as the legend entry
        sc = ax.scatter(x, y, s=10, color=color, alpha=alpha,
                        label=color_label, edgecolors='none')
    else:
        sc = ax.scatter(x, y, c=z, s=10, cmap='viridis', alpha=alpha)

    if alpha != 0 and not single_color:
        if color_label is not None:
            cbar = plt.colorbar(sc, ax=ax, label=color_label)
        else:
            cbar = plt.colorbar(sc, ax=ax, label='Density')
        cbar.ax.tick_params(labelsize=20)
    elif single_color and color_label is not None:
        ax.legend(frameon=False, fontsize=20, loc='upper right')
    if hist_mode is not None:
        # if no bins are provided, auto-compute them from the x data range
        if bins is None:
            if x_log:
                bins = np.logspace(np.log10(np.nanmin(x)), np.log10(np.nanmax(x)), 50)
            else:
                bins = np.linspace(np.nanmin(x), np.nanmax(x), 50)
        # compute summed y per x-bin and plot on a secondary y-axis
        sum_y, edges = np.histogram(x, bins=bins, weights=y)
        counts, _ = np.histogram(x, bins=bins)
        if hist_mode == "average":
            if hist_weight is None:
                sum_y = np.divide(sum_y, counts, out=np.zeros_like(sum_y), where=counts != 0)
            else:
                sum_weight, _ = np.histogram(x, bins=bins, weights=hist_weight)
                sum_y = np.divide(sum_y, sum_weight, out=np.zeros_like(sum_y), where=sum_weight != 0)
        if hist_mode == "Lambda":
            sum_y = sum_y / (edges[1] - edges[0])  # normalize by bin width
            sum_y = sum_y / A_obs / T_obs
        # keep only bins that actually contain data; sum_y itself can legitimately be negative or zero
        mask = counts > 0
        sum_y = sum_y[mask]
        # smooth the summed line
        # sum_y = gaussian_filter(sum_y, sigma=n_bins/50)
        if x_log:
            centers = np.sqrt(edges[:-1] * edges[1:])[mask]
        else:
            centers = 0.5 * (edges[:-1] + edges[1:])[mask]
        if axis is None:
            ax2 = ax.twinx()
            ax2.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
        else:
            fig = ax.figure
            ax2 = None
            for a in fig.axes:
                if a is ax:
                    continue
                if a.get_shared_x_axes().joined(ax, a):
                    ax2 = a
            # no twin exists yet (e.g. first acquisition in an overlay): create one
            if ax2 is None:
                ax2 = ax.twinx()
                ax2.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
        if y_log:
            ax2.set_yscale('log')
        if hist_mode != "average":
            ax2.plot(centers, sum_y, color=line_color, lw=2, alpha=0.7)
        if hist_mode == "average":
            ax.plot([], [], color=line_color, marker='s', ls='none', label=f'{save_label} Binned Average')
            if y_log:
                ax.set_ylim(min(sum_y) * 0.5, max(sum_y) * 2)
            else:
                y_min, y_max = np.min(sum_y), np.max(sum_y)
                pad = 0.1 * (y_max - y_min) if y_max > y_min else max(abs(y_max), 1) * 0.1
                ax.set_ylim(y_min - pad, y_max + pad)
            ax2.set_ylim(ax.get_ylim())
            std_y = np.zeros(len(bins) - 1)
            for i in range(len(bins) - 1):
                inner_mask = (x >= bins[i]) & (x < bins[i + 1])
                n = np.count_nonzero(inner_mask)
                if n > 1:
                    std_y[i] = np.std(y[inner_mask], ddof=1) / np.sqrt(n)
                else:
                    std_y[i] = np.nan
            std_y = std_y[mask]
            if y_log:
                factor = std_y / sum_y
                upper_err = sum_y * (1 + factor) - sum_y
                lower_err = sum_y - sum_y / (1 + factor)
                yerr = np.vstack([lower_err, upper_err])
            else:
                yerr = std_y
            ax2.errorbar(centers, sum_y, yerr=yerr, fmt='s', color=line_color,
                         markersize=6, capsize=3, elinewidth=1, alpha=0.7, label=r'$\pm 1\,\mathrm{SE}$')
            # persist the error bars so W_scatter_assemble.py can redraw them
            # (1-D symmetric SE for linear axes, 2xN asymmetric for log axes)
            line_yerr = yerr
            ax2.set_ylabel(None)
            ax2.set_yticklabels([])
            ax2.tick_params(axis='y', which='both', left=False, right=False)
        if hist_mode == "Lambda":
            ax2.set_ylabel(f'Lambda Distribution [m^-2 s]')
            ax.plot([], [], color=line_color, lw=2, alpha=0.7, label=rf'{y_label}(c))')
        
            ax.set_xlim(0.1, 20)
            ax2.set_xlim(ax.get_xlim())
            # draw a c-6 reference line on the existing log-log axes
            if axis is None:
                peak_c = 3.5 # peak velocity is around 3 m/s
                xmin, xmax = ax2.get_xlim()
                ymin, ymax = ax2.get_ylim()
                x_ref = np.logspace(np.log10(peak_c), np.log10(xmax), 300) 
                y_target = ymax
                C = y_target * (peak_c ** (6))  # y = C * x^-6
                y_ref = C * x_ref ** (-6)
                cutoff_mask = (y_ref >= ymin) & (y_ref <= ymax)
                ax2.plot(x_ref[cutoff_mask], y_ref[cutoff_mask], ls='--', color='r', lw=1.5, label='c^{-6}')
                ax.legend(frameon=False, fontsize=20, loc='upper right')
                fig = ax.figure
                fig.tight_layout()
                ax2.yaxis.grid(True, linestyle=':', linewidth=0.8, color='r', alpha=0.5)
            ax2.tick_params(axis='y')
        ax.legend(frameon=False, fontsize=20, loc='upper right')
        
        line_x = centers
        line_y = sum_y

    if if_fit:
        cov_xy = np.cov(x, y)[0, 1]
        if x_log:
            x = np.log10(x)
        if y_log:
            y = np.log10(y)
        # print indices of infinite values in the original arrays before filterin
        inf_mask = ~np.isinf(x) & ~np.isinf(y)
        x = x[inf_mask]
        y = y[inf_mask]
        m, b = np.polyfit(x, y, 1)  # log10(y) = m*log10(x) + b
        # compute R^2
        y_pred_log = m * x + b
        ss_res = np.sum((y - y_pred_log) ** 2)
        ss_tot = np.sum((y - np.nanmean(y)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if x_log and y_log:
            x_ref = np.logspace(x.min() - 0.01, x.max() + 0.01, 200)
            y_ref = (10 ** b) * (x_ref ** m)
            ax.plot(x_ref, y_ref, color=line_color, lw=2, ls='-', label=f'fit: y={10**b:.2f} x^{m:.2f}')
            ax.text(0.05, 0.95, f'slope={m:.2f}, $R^2$={r2:.2f}', transform=ax.transAxes, va='top', fontsize=20)
        else: # x_log and y_log must be both true or both false, so the other case is linear
            x_ref = np.linspace(x.min() - 0.01, x.max() + 0.01, 200)
            y_ref = m * x_ref + b
            ax.plot(x_ref, y_ref, color=line_color, lw=2, ls='-', label=f'fit: y={m:.2f} x + {b:.2f}')
            ax.text(0.05, 0.95, f'slope={m:.2f}, $R^2$={r2:.2f}', transform=ax.transAxes, va='top', fontsize=20)
        ax.text(0.95, 0.05,f'Cov={cov_xy:.2f}',transform=ax.transAxes, ha='right', va='bottom',fontsize=20)
        # draw a c-5 reference line on the existing log-log axes
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        x_ref1 = np.logspace(np.log10(xmin), np.log10(xmax), 300)
        y_target = ymin * 1.5
        C = y_target * (xmin ** (-1.00))  # y = C * x^1.00
        # y_ref = C * x_ref ** 1.00
        y_ref1 = 1 * x_ref1 ** 1.00
        cutoff_mask = (y_ref1 >= ymin) & (y_ref1 <= ymax)
        ax.plot(x_ref1[cutoff_mask], y_ref1[cutoff_mask], ls='--', color='k', lw=1.5, label=r'x^{1.00}')
        ax.legend(frameon=False, fontsize=20, loc='upper right')
        fig = ax.figure
        fig.tight_layout()       

        line_x = x_ref
        line_y = y_ref
    if y_lim is not None:
        # fixed y range (e.g. the 1e-5..1e-1 b axis shared by every b figure).
        # The binned average lives on a twinx axis that copied ax's OLD limits;
        # it must get the same range, or the markers are drawn at the wrong height.
        ax.set_ylim(*y_lim)
        fig = ax.figure
        for a in fig.axes:
            if a is not ax and a.get_shared_x_axes().joined(ax, a):
                a.set_ylim(*y_lim)
    if save_label is not None and save_fig:
        fig.savefig(f'{root_dir}/scatter_{save_label}.png', dpi=600, bbox_inches='tight')
        data = {
            'x': x,
            'y': y,
            'x_label': x_label,
            'y_label': y_label,
            'x_log': x_log,
            'y_log': y_log,
            'hist_mode': hist_mode if hist_mode is not None else '',
            'acq_dir': acq_dir,
            'mean_wind_dir': mean_wind_dir,
            'mean_wave_dir': mean_wave_dir_diwasp,
            'T_obs': T_obs,
            'A_obs': A_obs,
            'cp': cp,
            'U10': U10,
        }
        if line_y is not None:
            data['line_y'] = line_y
            data['line_x'] = line_x
        if line_yerr is not None:
            data['line_yerr'] = line_yerr
        scipy.io.savemat(f'{root_dir}/{save_label}.mat', data)
    if if_return_curve:
        return ax, line_x, line_y
    return ax

def plot_whitecap_TS(x, y, y_label, color=None, x_log=False, y_log=False, if_x_norm=False, if_y_norm=False, save_label=None):
    """
    Plot time series data with lines colored by viridis colormap based on mean y value.
    """
    
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111)
    # Calculate color based on series index (number space) rather than y value
    num_series = len(y)
    norm = plt.Normalize(vmin=0, vmax=num_series - 1)
    cmap = plt.get_cmap('viridis')
    mean_y_values = np.array([np.nanmean(y_i) if isinstance(y_i, (list, np.ndarray)) else y_i for y_i in y])
    ranked_indices = np.argsort(np.argsort(mean_y_values))  # Get rank (0 to num_series-1)

    # Plot each time series
    for i, (x_i, y_i) in enumerate(zip(x, y)):
        if color is not None:
            line_color = color[i]
        else:
            line_color = cmap(norm(ranked_indices[i]))
        # check if any of the y_i values are inf or nan or 0, if so, skip the line plot for this series
        if np.any(np.isinf(y_i)) or np.any(y_i == 0):
            continue

        if if_x_norm:
            x_i = x_i / np.nanmax(x_i)
        if if_y_norm:
            y_i = y_i / np.nanmean(y_i)
        ax.plot(x_i, y_i, color=line_color, alpha=0.7)
    
    ax.set_xlabel("Time (s)", fontsize=24)
    ax.set_ylabel(y_label, fontsize=24)
    ax.set_title(f"Time Series of {y_label}", fontsize=28)
    if y_log:
        ax.set_yscale('log')
    if x_log:
        ax.set_xscale('log')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    
    plt.tight_layout()
    if save_label is not None:
        fig.savefig(f'{root_dir}/whitecap_TS_{save_label}.png', dpi=600, bbox_inches='tight')
    
    return ax

def plot_whitecap_PDF_1D(ax, props, name="default", color=None, if_save=False, if_save_mat=True, if_x_log=False, if_y_log=False, x_lim=None, if_log_density=False):
    """
    Plot the PDF (Probability Density Function) of the selected properties for all whitecap events.

    if_log_density (log x only): give the density per unit log10(x) instead of
    per unit x. Needed for quantities spanning decades (e.g. the breaking
    strength b): the per-unit-x density keeps rising towards small x on a log
    axis, so it cannot be read against published per-decade compilations.
    """
    # Plot PDF using gaussian_kde
    # kde = gaussian_kde(props)
    # x_grid = np.linspace(np.min(props), np.max(props), 200)
    # pdf = kde(x_grid)

    props = np.array(props)
    nan_mask = ~np.isnan(props) & ~np.isinf(props)
    props = props[nan_mask]
    if if_x_log:
        # Bins are log-spaced; only positive values can be placed on a log axis.
        props = props[props > 0]
        bin_edges = np.logspace(np.log10(np.min(props)), np.log10(np.max(props)), 101)
    else:
        bin_edges = 100
    if if_x_log and if_log_density:
        pdf, log_bins = np.histogram(np.log10(props), bins=np.log10(bin_edges), density=True)
        bins = 10 ** log_bins
    else:
        pdf, bins = np.histogram(props, bins=bin_edges, density=True) # ps: if density:
                                                                # db = np.array(np.diff(bin_edges), float)
                                                                # return n/db/n.sum(), bin_edges
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 9))
    else:
        fig = ax.figure

    if if_x_log:
        # Geometric centers match the log-spaced bins.
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
    peak_x = bin_centers[np.argmax(pdf)]
    std_dev = np.std(props)
    if x_lim is None:
        x_min = peak_x - (3 * std_dev)
        x_max = peak_x + (3 * std_dev)
        x_lim = (max(x_min, np.min(props)), min(x_max, np.max(props)))

    ax.plot(bin_centers, pdf, label=rf"{name} PDF", color=color)
    ax.set_ylim(0, max(pdf) * 1.2 if pdf.size else 1)
    ax.set_xlim(x_lim)
    # ax.axvline(peak_x, color='red', linestyle='--', linewidth=1.5, alpha=0.7)   
    # ax.text(peak_x, max(pdf) * 1.1, f'{peak_x:.2f}', ha='center', fontsize=10, color='red')
    if ax.xaxis.get_scale() != 'log' and if_x_log: # first plot
        ax.set_xscale('log')
    if ax.yaxis.get_scale() != 'log' and if_y_log:
        ax.set_yscale('log')
    if len(ax.lines) and if_save == 1:
        ax.set_xlabel(rf"Value", fontsize=24)
        ax.set_ylabel("PDF", fontsize=24)
        ax.set_title(rf"PDF of Whitecap {name}", fontsize=28)
    ax.grid(which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.legend(fontsize=20)
    fig.tight_layout()
    if if_save:
        fig.savefig(rf'{root_dir}/whitecap_stat_PDF_1D_{safe_filename(name)}.png', dpi=600, bbox_inches='tight')
    if if_save_mat:
        data = {
            "props": props,
            "bin_edges": bins,
            "bin_centers": bin_centers,
            "pdf": pdf,
            "peak_x": peak_x,
            "std_dev": std_dev,
            "name": name,
            "if_x_log": if_x_log,
            "if_log_density": if_log_density,
            "if_y_log": if_y_log,
            "x_lim": x_lim,
        }
        scipy.io.savemat(rf'{root_dir}/whitecap_stat_PDF_1D_{safe_filename(name)}.mat', data)

# ---------------------------------------------------------------------------
# Breaking strength b (Phillips 1985) and the local wave-front slope.
# Both are inherent per-whitecap properties and live in load_mat, so W_stat,
# the GIF scripts and the notebook all use one copy:
#     load_mat.Whitecap.b          b = E g / (rho c^5 L t_A0)
#     load_mat.Whitecap.S_wf_parts(L_p) S_wf at the onset frame by every definition
#     load_mat.Whitecap.S_wf(L_p)       the one picked by functions.WAVEFRONT_SLOPE_CHOICE
# Current choice 'max': on each elevation line the larger of the crest-to-trough
# slope (pi a_b / lambda_b) and the mwl slope (pi a' / (2 L')), then averaged
# over the lines. See functions.wavefront_slope_from_profile.
# ---------------------------------------------------------------------------
SLOPE_MAX_N = None         # whitecaps measured for S_wf (None = all; one xyz read each, slow)
SLOPE_BOUNDARY_INDEX = 0   # frame used for S_wf; 0 = breaking onset
SLOPE_KEYS = ('trough', 'mwl', 'max', 'n_lines', 'n_trough', 'n_mwl', 'n_max')


def whitecap_wavefront_slopes(whitecaps, xyz_folder, L_p, cache_path=None, max_n=SLOPE_MAX_N, seed=0):
    """S_wf of `whitecaps` by every definition, cached to `cache_path`.

    L_p = 2*pi*cp^2/g of this acquisition (m): sets the S_wf line length and
    search window, and is stored in the cache so a cache made with another
    L_p is refused.

    Returns a dict of arrays aligned with `whitecaps`: 'trough', 'mwl', 'max'
    and the line counts. The cache (S_wf_cache.npz, normally filled by the
    sweep script) stores S_trough, S_mwl, S_max, n_*; whitecaps missing from it
    are measured here (one xyz read each; at most `max_n`, None = all) and
    added. NaN where no line gives a slope or the event was not measured.
    """
    ids = np.array([int(w.id) for w in whitecaps])
    name = lambda k: k if k.startswith('n_') else 'S_' + k
    cached = {}
    if cache_path and os.path.exists(cache_path):
        with np.load(cache_path) as d:   # closed again, so the cache can be rewritten
            if 'S_trough' not in d.files:
                raise RuntimeError(f'{cache_path} predates the 2026-11-13 slope definition; rename it')
            if 'L_p' not in d.files:
                print(f'WARNING: {cache_path} does not record its L_p (made before 2026-11-18 '
                      f'with the fixed 31.3 m); this acquisition has L_p = {L_p:.2f} m')
            elif abs(float(d['L_p']) - L_p) > 0.05:
                raise RuntimeError(f'{cache_path} was swept with L_p = {float(d["L_p"]):.2f} m, '
                                   f'this acquisition has {L_p:.2f} m')
            arr = {k: d[name(k)] for k in SLOPE_KEYS}
            for i, wid in enumerate(d['id'].tolist()):
                cached[wid] = {k: arr[k][i] for k in SLOPE_KEYS}
    todo = [i for i in range(len(whitecaps)) if ids[i] not in cached]
    if max_n is not None and len(todo) > max_n:
        todo = np.random.default_rng(seed).choice(todo, size=max_n, replace=False).tolist()
    for i in tqdm(todo, desc='S_wf'):
        cached[ids[i]] = dict(whitecaps[i].S_wf_parts(L_p))
    if cache_path and todo:
        keep = list(cached)
        out = {'id': np.array(keep), 'n_total': np.array(len(whitecaps)), 'L_p': np.array(float(L_p)),
               'S_wf': np.array([cached[i][functions.WAVEFRONT_SLOPE_CHOICE] for i in keep], dtype=float)}
        for k in SLOPE_KEYS:
            out[name(k)] = np.array([cached[i][k] for i in keep])
        np.savez(cache_path, **out)
    miss = {k: (0 if k.startswith('n_') else np.nan) for k in SLOPE_KEYS}
    return {k: np.array([cached.get(i, miss)[k] for i in ids], dtype=float) for k in SLOPE_KEYS}


def plot_whitecap_energy_CDF(xvals, energies, ax=None, name="Energy",
                             x_log=True, normalize=True, color=None,
                             label=None, save_label=None, save_mat=True,
                             x_name="Area", x_label=r"Maximum Area (m$^2$)"):
    """
    Cumulative distribution of `energies` with increasing `xvals` on the x-axis.

    Whitecaps are sorted by the x quantity (ascending) and the running sum of
    energy is plotted against it. This shows what fraction of the total energy
    is contributed by whitecaps up to a given x value (i.e. an energy-weighted
    CDF over that quantity). The x quantity defaults to area but any per-whitecap
    scalar (e.g. velocity) can be passed.

    Parameters
    ----------
    xvals, energies : array-like
        Per-whitecap x quantity (e.g. w.A0 for area or w.V for velocity) and
        energy (w.E).
    ax : matplotlib Axes or None
        Axes to draw on; created if None.
    normalize : bool
        If True (default) the y-axis is the cumulative energy fraction in
        [0, 1]; if False it is the cumulative energy in absolute units (J).
    x_log : bool
        Use a logarithmic x axis (only valid for strictly positive x values).
    x_name : str
        Short name of the x quantity, used in the title (e.g. "Area",
        "Velocity").
    x_label : str
        Full axis label for the x quantity, including units.
    save_mat : bool
        If True (and `save_label` is given) also dump the plotted data
        (sorted `xvals`, cumulative energy, total, and flags) to a
        `.mat` file alongside the figure.
    """
    if 'breaking velocity' in str(x_label).lower():
        x_label = r'$c$ (m/s)'

    xvals = np.array(xvals, dtype=float).ravel()
    energies = np.array(energies, dtype=float).ravel()

    mask = (~np.isnan(xvals) & ~np.isnan(energies)
            & ~np.isinf(xvals) & ~np.isinf(energies))
    if x_log:
        mask &= xvals > 0
    xvals = xvals[mask]
    energies = energies[mask]
    if xvals.size == 0:
        raise ValueError("Empty input after filtering NaN/Inf")

    order = np.argsort(xvals)
    xvals = xvals[order]
    cum_energy = np.cumsum(energies[order])
    total = cum_energy[-1]
    if normalize and total != 0:
        cum_energy = cum_energy / total

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 9))
    else:
        fig = ax.figure

    if label is None:
        label = f"{name} CDF"
    ax.plot(xvals, cum_energy, drawstyle="steps-post", color=color, label=label)

    if x_log and ax.xaxis.get_scale() != 'log':
        ax.set_xscale('log')
    ax.set_xlabel(x_label, fontsize=24)
    ax.set_ylabel(f"Cumulative {name} Fraction" if normalize
                  else f"Cumulative {name}", fontsize=24)
    ax.set_title(f"Cumulative {name} vs {x_name}", fontsize=28)
    if normalize:
        ax.set_ylim(0, 1.02)
    ax.grid(which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.legend(fontsize=20)
    fig.tight_layout()

    if save_label is not None:
        fig.savefig(rf'{root_dir}/whitecap_stat_CDF_{safe_filename(save_label)}.png',
                    dpi=600, bbox_inches='tight')
        if save_mat:
            data = {
                "xvals": xvals,
                "cum_energy": cum_energy,
                "total_energy": total,
                "normalize": normalize,
                "x_log": x_log,
                "name": name,
                "x_name": x_name,
                "x_label": x_label,
            }
            scipy.io.savemat(
                rf'{root_dir}/whitecap_stat_CDF_{safe_filename(save_label)}.mat', data)
    return ax

def plot_whitecap_PDF_2D(
    ax, x, y,
    x_label="x", y_label="y",
    color=None,
    if_save=False,
    if_x_log=False,
    if_y_log=False,
    x_lim=None,
    y_lim=None,
    x_margin=False,
    y_margin=False,
    bins=50,
    cbar=True,
    show_max_curve=True,
):
    x = np.array(x).ravel()
    y = np.array(y).ravel()

    valid = ~np.isnan(x) & ~np.isnan(y) & ~np.isinf(x) & ~np.isinf(y)
    x = x[valid]
    y = y[valid]
    if x.size == 0 or y.size == 0:
        raise ValueError("Empty input after filtering NaN/Inf")

    if x_margin or y_margin:
        fig = plt.figure(figsize=(10, 10))
        gs = plt.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                            hspace=0.05, wspace=0.05)
        ax_main = fig.add_subplot(gs[1, 0])
        ax_xm = fig.add_subplot(gs[0, 0], sharex=ax_main) if x_margin else None
        ax_ym = fig.add_subplot(gs[1, 1], sharey=ax_main) if y_margin else None
    else:
        if ax is None:
            fig, ax_main = plt.subplots(figsize=(12, 9))
        else:
            ax_main = ax
            fig = ax_main.figure

        ax_xm = None
        ax_ym = None

    hist2d, xedges, yedges = np.histogram2d(x, y, bins=bins, density=True)

    X, Y = np.meshgrid(xedges, yedges)
    pcm = ax_main.pcolormesh(X, Y, hist2d.T, cmap='viridis', shading='auto')
    if cbar:
        cbar_obj = fig.colorbar(pcm, ax=ax_main, label='Joint PDF density')
        cbar_obj.ax.tick_params(labelsize=20)

    # Add curve showing maximum PDF position within each x bin
    if show_max_curve:
        x_centers = 0.5 * (xedges[:-1] + xedges[1:])
        y_max_per_bin = []
        for i in range(len(xedges) - 1):
            if hist2d[i].max() > 0:
                y_max_idx = np.argmax(hist2d[i])
                y_max = yedges[y_max_idx]
            else:
                y_max = np.nan
            y_max_per_bin.append(y_max)
        y_max_per_bin = np.array(y_max_per_bin)
        valid_mask = ~np.isnan(y_max_per_bin)
        ax_main.plot(x_centers[valid_mask], y_max_per_bin[valid_mask], 
                     color='red', linewidth=2, label='Max PDF per x bin')
        ax_main.legend(fontsize=20)

    ax_main.set_xlabel(x_label, fontsize=24)
    ax_main.set_ylabel(y_label, fontsize=24)
    ax_main.set_title(f"2D PDF of {x_label} vs {y_label}", fontsize=28)

    if if_x_log:
        ax_main.set_xscale('log')
    if if_y_log:
        ax_main.set_yscale('log')
    if x_lim is not None:
        ax_main.set_xlim(x_lim)
    if y_lim is not None:
        ax_main.set_ylim(y_lim)
    ax_main.grid(True, linestyle='--', alpha=0.4)

    if x_margin and ax_xm is not None:
        ax_xm.hist(x, bins=xedges, density=True,
                    color=color or 'tab:blue', alpha=0.7)
        ax_xm.set_ylabel("PDF", fontsize=24)
        ax_xm.set_title("Marginal X", fontsize=28)
        ax_xm.tick_params(labelbottom=False)
        ax_xm.grid(True, linestyle='--', alpha=0.3)

    if y_margin and ax_ym is not None:
        ax_ym.hist(y, bins=yedges, density=True, orientation='horizontal',
                    color=color or 'tab:blue', alpha=0.7)
        ax_ym.set_xlabel("PDF", fontsize=24)
        ax_ym.set_title("Marginal Y", fontsize=28)
        ax_ym.tick_params(labelleft=False)
        ax_ym.grid(True, linestyle='--', alpha=0.3)

    fig.tight_layout()

    if if_save:
        fig.savefig(
            rf'{root_dir}/whitecap_stat_PDF_2D_{safe_filename(y_label)}.png',
            dpi=600, bbox_inches='tight'
        )

    return ax_main

def plot_whitecap_joint_c_tA0(c, t_A0, A0, beta, c_ltau, f=12, title=None, save_label="joint_c_tA0"):
    """
    Joint distribution of breaking speed c and breaking duration t_A0 (ZT 2026-11-19). Four panels on the
    same (c, t_A0) bins:
      (a) joint PDF of the breakings      p_N(c, t_A0) = N / (N_tot dc dt)
      (b) area-weighted joint PDF         p_A(c, t_A0) = sum A0 / (A_tot dc dt)
      (c) bin mean of beta_bar, (d) bin mean of C_Ltau
    N_tot and A_tot are the number and the summed A0 of the binned breakings, so each PDF integrates to 1.
    The bins are fixed so that W_2DPDF_assembly.py can combine the acquisitions bin by bin: c uses the velocity
    bins of W_scatter_assemble.VELOCITY_EDGES, t_A0 whole-frame bins (W_scatter_assemble.FRAME_BIN_STARTS
    extended to 40 s, edges half a frame below each start). t_A0 = 0 (area peak in the first frame) is counted
    (n_tA0_zero) but not binned. Axes as CDF_assembly_cb_vs_cumN (c) and CDF_assembly_tA0_vs_cumN (t_A0).
    Saves {save_label}.png and {save_label}.mat (bin sums, PDFs and bin means).
    """
    c_edges = np.append(np.arange(0.4, 10, 0.2)[::3], np.arange(0.4, 10, 0.2)[-1])
    cdf_starts = np.unique(np.round(np.geomspace(1, 121, 22)).astype(int))   # W_CDF_assembly
    starts = cdf_starts.copy()
    while (starts[-1] - 0.5) / f <= 40:
        starts = np.append(starts, int(np.ceil(starts[-1] * starts[-1] / starts[-2])))
    t_edges = (starts - 0.5) / f
    cdf_t_edges = (cdf_starts - 0.5) / f

    # bin sums
    c, t, A0, beta, cl = (np.asarray(v, dtype=float) for v in (c, t_A0, A0, beta, c_ltau))
    ok = np.isfinite(c) & np.isfinite(t) & (c > 0) & (t > 0)
    def hist(mask, weights=None):
        return np.histogram2d(c[mask], t[mask], bins=[c_edges, t_edges],
                              weights=None if weights is None else weights[mask])[0]
    okA, okb, okc = ok & np.isfinite(A0), ok & np.isfinite(beta), ok & np.isfinite(cl)
    N = hist(ok)
    d = dict(c_edges=c_edges, t_edges=t_edges, N=N, A_sum=hist(okA, A0),
             beta_sum=hist(okb, beta), beta_n=hist(okb), C_sum=hist(okc, cl), C_n=hist(okc),
             n_events=int(c.size), n_tA0_zero=int(np.sum(np.isfinite(c) & (t == 0))),
             n_outside=int(ok.sum() - N.sum()), t_max=float(t[ok].max()) if ok.any() else 0.0, min_count=1)
    # PDFs and bin means (every bin with a value is shown)
    dA = np.outer(np.diff(c_edges), np.diff(t_edges))
    with np.errstate(invalid='ignore', divide='ignore'):
        d.update(p_N=N / (N.sum() * dA) if N.sum() > 0 else np.zeros_like(N),
                 p_A=d['A_sum'] / (d['A_sum'].sum() * dA) if d['A_sum'].sum() > 0 else np.zeros_like(N),
                 beta_mean=np.where(d['beta_n'] > 0, d['beta_sum'] / d['beta_n'], np.nan),
                 C_mean=np.where(d['C_n'] > 0, d['C_sum'] / d['C_n'], np.nan),
                 N_tot=float(N.sum()), A_tot=float(d['A_sum'].sum()))
    scipy.io.savemat(f'{root_dir}/{save_label}.mat', dict(d, A_obs=A_obs, T_obs=T_obs, U10=U10, cp=cp, acq_dir=acq_dir))

    # figure
    def pos(Z):
        return np.where(Z > 0, Z, np.nan)
    def lognorm(Z):
        Z = pos(Z)
        return LogNorm(np.nanmin(Z), np.nanmax(Z)) if np.isfinite(Z).any() else LogNorm(1e-3, 1)
    pdf_unit = r'((m/s)$^{-1}$ s$^{-1}$)'
    panels = [('(a) joint PDF of breakings', pos(d['p_N']), lognorm(d['p_N']), r'$p_N(c,\,t_{A_0})$ ' + pdf_unit),
              (r'(b) $A_0$-weighted joint PDF', pos(d['p_A']), lognorm(d['p_A']), r'$p_A(c,\,t_{A_0})$ ' + pdf_unit),
              (r'(c) bin mean of $\bar{\beta}$', d['beta_mean'], plt.Normalize(0.2, 0.8), r'$\bar{\beta}$'),
              (r'(d) bin mean of $\mathcal{C}_{L\tau}$', d['C_mean'], plt.Normalize(-0.4, 0.0), r'$\mathcal{C}_{L\tau}$')]
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), sharex=True, sharey=True)
    for ax, (ttl, Z, norm, cl_label) in zip(axes.ravel(), panels):
        pcm = ax.pcolormesh(c_edges, t_edges, Z.T, norm=norm, cmap='viridis', shading='flat')
        cb = fig.colorbar(pcm, ax=ax)
        cb.set_label(cl_label, fontsize=22)
        cb.ax.tick_params(labelsize=18)
        ax.set_title(ttl, fontsize=24)
        ax.set_xlim(0, 10)
        ax.set_yscale('log')
        ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])     # W_CDF_assembly.TA0_LOG_TICKS
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%g'))
        ax.set_ylim(cdf_t_edges[0], max(cdf_t_edges[-1], 1.1 * d['t_max']))
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%g'))
        ax.tick_params(axis='both', labelsize=18)
        ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.4)
    for ax in axes[1]:
        ax.set_xlabel(r'breaking speed $c$ (m/s)', fontsize=24)
    for ax in axes[:, 0]:
        ax.set_ylabel(r'breaking duration $t_{A_0}$ (s)', fontsize=24)
    note = (f"{int(N.sum())} of {d['n_events']} breakings binned; t_A0 = 0: {d['n_tA0_zero']}, outside the bins: "
            f"{d['n_outside']}; (c), (d): bin means of the breakings that have a value")
    fig.suptitle((title + '\n' if title else '') + note, fontsize=18)
    fig.tight_layout()
    fig.savefig(f'{root_dir}/{save_label}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return d

bin_width = 0.2 # when calculating Lambda distribution, the bin width of c (velocity) bins
bins = np.arange(0.4, 10, bin_width)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
# colors = cm.viridis(np.linspace(0, 1, 5))
colors = [
    (1, 0, 0.5),   # pink
    (0, 1, 0),   # green
    (0, 0, 1),   # blue
    (1, 0.5, 0), # orange
    (0.5, 0, 0.5), # purple
    (1, 1, 0),  # yellow
    (0, 1, 1)   # cyan
]


# # LABELED
# root_dir = f"W_stat/acq_data/PURE"
# os.makedirs(root_dir, exist_ok=True)
# with open(r"C:\Users\zt1624\OneDrive - Imperial College London\Documents\Python Scripts\AWDATScripts\SVM\collections\whitecap_samples.pkl", 'rb') as f:
#     whitecap_all_foam = pickle.load(f)
# labels_1 = scipy.io.loadmat(r"C:\Users\zt1624\OneDrive - Imperial College London\Documents\Python Scripts\AWDATScripts\SVM\collections\all_labels.mat")
# mean_wind_dir = (np.nan - 180) % 360  
# mean_wave_dir = (-(-np.nan - 45) - 180) % 360 # 45 is w.Angle_camera2north
# A_obs = np.nan # m2
# T_obs = np.nan / 12 # s
# cp = np.nan # m/s
# U10 = np.nan
# all_labels = labels_1['all_labels'].ravel()                  # 1D array, one label per whitecap
# w_number_cum = np.cumsum([len(w_list) for w_list in whitecap_all_foam])   # cumulative end index per acq
# w_start = np.concatenate(([0], w_number_cum[:-1]))           # start index per acq
# # scatter axes must be configured here: plot_whitecap_scatter only sets scale/
# # labels when it creates its own figure (axis is None), not on overlay.
# ax_A0_tA0 = plt.figure(figsize=(12, 9)).add_subplot(111)
# ax_A0_tA0.set_xscale('log'); ax_A0_tA0.set_yscale('log')
# ax_A0_tA0.set_xlabel(r"Maximum Area (m$^2$)", fontsize=16)
# ax_A0_tA0.set_ylabel(r"Duration Time (s)", fontsize=16)
# ax_A0_tA0.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
# ax_VT     = plt.figure(figsize=(12, 9)).add_subplot(111)
# ax_VT.set_xscale('log'); ax_VT.set_yscale('log')
# ax_VT.set_xlabel("Breaking Velocity (m/s)", fontsize=16)
# ax_VT.set_ylabel(r"Duration Time (s)", fontsize=16)
# ax_VT.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
# ax_VA     = plt.figure(figsize=(12, 9)).add_subplot(111)
# ax_VA.set_xscale('log'); ax_VA.set_yscale('log')
# ax_VA.set_xlabel("Breaking Velocity (m/s)", fontsize=16)
# ax_VA.set_ylabel(r"Maximum Area (m$^2$)", fontsize=16)
# ax_VA.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
# ax_VTau   = plt.figure(figsize=(12, 9)).add_subplot(111)
# ax_VTau.set_xscale('log'); ax_VTau.set_yscale('log')
# ax_VTau.set_xlabel("Breaking Velocity (m/s)", fontsize=16)
# ax_VTau.set_ylabel(r"Duration Time (s)", fontsize=16)
# ax_VTau.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
# ax_A0_E   = None
# ax_cb_E   = None
# ax_cb_A  = None
# U10_PURE = [12.44, 10.2, 11.5, 10.18, 6.27, 9.18, 7.1, np.nan]
# for i, w_list in tqdm(enumerate(whitecap_all_foam), desc="Processing acquisitions"):
#     if i >= 7:  # limit to first 7 acquisitions (Joe's)
#         break
#     color = colors[i % len(colors)]
#     label_list = all_labels[w_start[i]:w_number_cum[i]]                  # this acq's labels
#     w_list_good = [w for w, lab in zip(w_list, label_list) if lab == 1]  # keep good whitecaps
#     if not w_list_good:
#         continue
#     plot_whitecap_scatter([w.A0 for w in w_list_good], [w.t_A0 for w in w_list_good],
#                           x_label=r"Maximum Area (m$^2$)", y_label=r"Duration Time (s)",
#                           x_log=True, y_log=True, hist_mode="average",
#                           axis=ax_A0_tA0, color=color, color_label=f"acq {i} U10={U10_PURE[i]}", line_color=color)
#     plot_whitecap_scatter([w.velocity_modified for w in w_list_good], [w.t_A0 for w in w_list_good],
#                         x_label="Breaking Velocity (m/s)", y_label=r"Duration Time (s)",
#                         x_log=True, y_log=True, hist_mode="average",
#                         axis=ax_VT,  color=color, color_label=f"acq {i} U10={U10_PURE[i]}", line_color=color, bins=bins)
#     plot_whitecap_scatter([w.velocity_modified for w in w_list_good], [w.A0 for w in w_list_good],
#                         x_label="Breaking Velocity (m/s)", y_label=r"Duration Time (s)",
#                         x_log=True, y_log=True, hist_mode="average",
#                         axis=ax_VA,  color=color, color_label=f"acq {i} U10={U10_PURE[i]}", line_color=color, bins=bins)
#     try:
#         plot_whitecap_scatter([w.velocity_modified for w in w_list_good], [w.tau_L_w * w.t_A0 * np.nanmean(w.crest_length) for w in w_list_good], hist_weight=[w.t_A0 * np.nanmean(w.crest_length) for w in w_list_good],
#                             x_label="Breaking Velocity (m/s)", y_label=r"Duration Time (s)",
#                             x_log=True, y_log=True, hist_mode="average",
#                             axis=ax_VTau,  color=color, color_label=f"acq {i} U10={U10_PURE[i]}", line_color=color, bins=bins)
#     except Exception as e:
#         print(f"Error occurred while plotting for acquisition {i}: {e}")
#     ax_A0_E = plot_whitecap_energy_CDF([w.A0 for w in w_list_good], [w.E for w in w_list_good],
#                                        ax=ax_A0_E, color=color, label=f"acq {i} U10={U10_PURE[i]}", name="Energy",
#                                        x_log=True, normalize=True, x_name="Area",
#                                        x_label=r"Maximum Area (m$^2$)")
#     ax_cb_E = plot_whitecap_energy_CDF([w.velocity_modified for w in w_list_good], [w.E for w in w_list_good],
#                                        ax=ax_cb_E, color=color, label=f"acq {i} U10={U10_PURE[i]}", name="Energy",
#                                        x_log=True, normalize=True, x_name="Breaking Velocity",
#                                        x_label=r"Breaking Velocity (m s$^{-1}$)")
#     ax_cb_A = plot_whitecap_energy_CDF([w.velocity_modified for w in w_list_good], [w.A0 for w in w_list_good],
#                                        ax=ax_cb_A, color=color, label=f"acq {i} U10={U10_PURE[i]}", name="Area",
#                                        x_log=True, normalize=True, x_name="Breaking Velocity",
#                                        x_label=r"Breaking Velocity (m s$^{-1}$)")                                       
# ax_A0_tA0.figure.savefig(f'{root_dir}/scatter_A0_vs_tA0.png', dpi=600, bbox_inches='tight')
# ax_A0_E.figure.savefig(f'{root_dir}/whitecap_stat_CDF_A0_vs_cumE.png', dpi=600, bbox_inches='tight')
# ax_VT.figure.savefig(f'{root_dir}/scatter_VT_vs_tA0.png', dpi=600, bbox_inches='tight')
# ax_VA.figure.savefig(f'{root_dir}/scatter_VA_vs_A0.png', dpi=600, bbox_inches='tight')
# ax_VTau.figure.savefig(f'{root_dir}/scatter_VTau_vs_tA0.png', dpi=600, bbox_inches='tight')
# ax_cb_E.figure.savefig(f'{root_dir}/whitecap_stat_CDF_cb_vs_cumE.png', dpi=600, bbox_inches='tight')
# ax_cb_A.figure.savefig(f'{root_dir}/whitecap_stat_CDF_cb_vs_cumA.png', dpi=600, bbox_inches='tight')


# # # # # # # # # # # # # # # # # # # # # # # # # # AA_2021-11-23_10-39-04_12Hz
# post_folder = 'W:/WASS/IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-11-23_10-39-04_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (66 - 180) % 360  # degrees
# mean_wave_dir = (-(-36 - 45) - 180) % 360
# mean_wave_dir_diwasp = (74 + 180) % 360
# mean_wave_dir_ewdm = (74 + 180) % 360
# A_obs = 4933 # m2
# T_obs = 7200 / 12 # s
# cp = 9.03 # m/s, steroe measurement
# U10 = 15.9 # m/s

# # # # # # # # # # # # # # # # # # # # # # # AA_2021-11-23_10-08-27_12Hz
# post_folder = 'W:/WASS\IC_WASS_AAT/3rd_Drive_20211115-to-20220105\AA_2021-11-23_10-08-27_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (66 - 180) % 360  
# mean_wave_dir = (-(-36 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (69 + 180) % 360
# mean_wave_dir_ewdm = (73 + 180) % 360
# A_obs = 4097 # m2
# T_obs = 17200 / 12 # s
# cp = 8.60 # m/s
# U10 = 15.3

# # # # # # # # # # # # # # # # # # # # AA_2022-03-18_10-18-35_12Hz
# post_folder = 'W:/WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_10-18-35_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (68 - 180) % 360  
# mean_wave_dir = (-(-39 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (63 + 180) % 360
# mean_wave_dir_ewdm = (66 + 180) % 360
# A_obs = 5264 # m2
# T_obs = 21501 / 12 # s
# cp = 8.16 # m/s
# U10 = 8.23

# # # # # # # # # # # # # # # # # # # # AA_2022-03-18_10-48-52_12Hz
# post_folder = 'W:/WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_10-48-52_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (90 - 180) % 360  
# mean_wave_dir = (-(-27 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (62 + 180) % 360
# mean_wave_dir_ewdm = (67 + 180) % 360
# A_obs = 4658 # m2
# T_obs = 1802.4 # s
# cp = 8.16 # m/s
# U10 = 8.95

# # # # # # # # # # # # # # # # # # # # AA_2022-12-01_13-42-25_12Hz
# post_folder = 'W:/WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-12-01_13-42-25_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (58 - 180) % 360  
# mean_wave_dir = (-(-30 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (65 + 180) % 360
# mean_wave_dir_ewdm = (69 + 180) % 360
# A_obs = 4626 # m2
# T_obs = 18070 / 12 # s
# cp = 7.36 # m/s
# U10 = 10.01

# # # # # # # # # # # # # # # AA_2022-06-14_09-08-34_12Hz
post_folder = 'W:\WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_09-08-34_12Hz/AWDAT/post_processing_Z/'
mean_wind_dir = (67.5 - 180) % 360  
mean_wave_dir = (-(-np.nan - 45) - 180) % 360 # 45 is w.Angle_camera2north
mean_wave_dir_diwasp = (90 + 180) % 360
mean_wave_dir_ewdm = (116 + 180) % 360
A_obs = 4369 # m2
T_obs = 19800 / 12 # s
cp = 6.99 # m/s
U10 = 6.5

# # # # # # # # # # # # # # # # # AA_2021-12-08_07-00-00_12Hz
# post_folder = 'W:\WASS\IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-12-08_07-00-00_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (35 - 180) % 360  
# mean_wave_dir = (-(-24 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (61 + 180) % 360
# mean_wave_dir_ewdm = (181 + 180) % 360
# A_obs = 3682 # m2
# T_obs = 22250 / 12 # s
# cp = 5.56 # m/s
# U10 = 9.71

# # # # # # # # # # # # # # # # # # # # # AA_2022-03-18_09-47-17_12Hz
# post_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_09-47-17_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (67.5 - 180) % 360  
# mean_wave_dir = (-(-21 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (61 + 180) % 360
# mean_wave_dir_ewdm = (63 + 180) % 360
# A_obs = 5031 # m2
# T_obs = 22154 / 12 # s
# cp = 8.16 # m/s
# U10 = 7.92

# # # # # # # # # # # # # # # # # # AA_2021-12-08_08-00-00_12Hz
# post_folder = 'W:\WASS\IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-12-08_08-00-00_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (38 - 180) % 360  
# mean_wave_dir = (-(-24 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (64 + 180) % 360
# mean_wave_dir_ewdm = (189 + 180) % 360
# A_obs = 3202 # m2
# T_obs = 22247 / 12 # s
# cp = 6.33 # m/s
# U10 = 10.18

# # # # # # # # # # # # # # # # # # # # # # # # # AA_2022-02-15_09-48-02_12Hz
# post_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-02-15_09-48-02_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (202.5 - 180) % 360  
# mean_wave_dir = (-(np.nan - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (132 + 180) % 360
# mean_wave_dir_ewdm = (132 + 180) % 360
# A_obs = 4848 # m2
# T_obs = 21600 / 12 # s
# cp = 6.99 # m/s
# U10 = 5.09

# # # # # # # # # # # # # # # # # # # # # AA_2022-03-18_09-14-30_12Hz
# post_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_09-14-30_12Hz/AWDAT/post_processing_Z/'
# mean_wind_dir = (68 - 180) % 360  
# mean_wave_dir = (-(-27 - 45) - 180) % 360 # 45 is w.Angle_camera2north
# mean_wave_dir_diwasp = (63 + 180) % 360
# mean_wave_dir_ewdm = (67 + 180) % 360
# A_obs = 3661 # m2
# T_obs = 23332 / 12 # s
# cp = 7.75 # m/s
# U10 = 8.87

# Problematic acq
# # # # # # # # AA_2022-06-14_10-09-27_12Hz
# # post_folder = 'W:\WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_10-09-27_12Hz/AWDAT/post_processing_Z/'
# # mean_wind_dir = (70.71 - 180) % 360  
# # mean_wave_dir = (-(-np.nan - 45) - 180) % 360 # 45 is w.Angle_camera2north
# # A_obs = 4718 # m2
# # T_obs = 19748 / 12 # s
# # cp = 7.75 # m/s
# # U10 = 4.31
# # # # # # # AA_2022-06-14_09-37-45_12Hz
# # post_folder = 'W:\WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_09-37-45_12Hz/AWDAT/post_processing_Z/'
# # mean_wind_dir = (67.5 - 180) % 360  
# # mean_wave_dir = (-(-np.nan - 45) - 180) % 360 # 45 is w.Angle_camera2north
# # A_obs = 4297 # m2
# # T_obs = 21491 / 12 # s
# # cp = 7.36 # m/s
# # U10 = 5.42

acq_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(post_folder))))
root_dir = f"W_stat/acq_data/{acq_dir}"
os.makedirs(root_dir, exist_ok=True)
# Dominant wavelength of THIS acquisition, L_p = 2*pi*cp^2/g, from the cp of the
# config block above. Passed to the S_wf functions (L_p=...), which use L_p/2 as
# the search window and have no default; the S_wf cache stores it too.
L_p = 2 * np.pi * cp ** 2 / g
print(f'{acq_dir}: cp = {cp:.2f} m/s -> L_p = {L_p:.1f} m')
labels_1 = read_label_file(post_folder + 'labels.mat')
# labels_1 = dict(list(labels_1.items())[:3000])
# labels_1 = dict([item for item in list(labels_1.items()) if item[0] == 88])
# ZT 2026-11-19: skip_crest_length_gaps=True removed (added 2026-09-14); NaN results are
# already left out where the statistics are computed.
whitecap_all_foam = read_mat_file(post_folder + 'WC_vars_all_foam_reattached.mat', labels_1)

# for w in whitecap_all_foam:
#     # test of tau_l tau_l_w and beta 
#     print(f"tau_l: {w.tau_L}, tau_l_w: {w.tau_L_w}, t_A0: {w.t_A0}") 
#     print(f"beta_bar: {w.beta}, beta: {w.compute_beta(mode='physical')}") 
#     try:
#         print(f'GT:{w.A0*w.tau_growth/w.t_A0/w.crest_length_mean/w.velocity_modified:.3f}')
#     except Exception as e:
#         print(f"Error occurred while calculating GT for whitecap {w.id}: {e}")

# ----------(1)N1-N5 comparison-----------
# whitecaps_ori = read_mat_file(post_folder + 'WC_vars_ori.mat')
# whitecap_NN_QC = read_mat_file(post_folder + 'WC_vars_QCd.mat', labels_1)
# whitecaps_look_back = read_mat_file(post_folder + 'WC_lookback_applied.mat') 
# whitecap_major_foam = read_mat_file(post_folder + 'WC_vars_major_foam_reattached.mat')
# whitecap_all_foam = read_mat_file(post_folder + 'WC_vars_all_foam_reattached.mat', labels_1)
# print(
#     f"Total area from original whitecap data: {np.nansum([w.A0 for w in whitecaps_ori]):.2f}, m2.\n"
#       f"Total area from QC whitecap data: {np.nansum([w.A0 for w in whitecap_NN_QC]):.2f}, m2.\n"
#       f"Total area from lookback applied whitecap data: {np.nansum([w.A0 for w in whitecaps_look_back]):.2f}, m2.\n"
#       f"Total area from major foam reattached whitecap data: {np.nansum([w.A0 for w in whitecap_major_foam]):.2f}, m2.\n"
#       f"Total area from all foam reattached whitecap data: {np.nansum([w.A0 for w in whitecap_all_foam]):.2f}, m2.\n"
#         )
# print(
#     f"Total energy from original whitecap data: {np.nansum([w.E for w in whitecaps_ori]):.2f}, J.\n"
#       f"Total energy from QC whitecap data: {np.nansum([w.E for w in whitecap_NN_QC]):.2f}, J.\n"
#       f"Total energy from lookback applied whitecap data: {np.nansum([w.E for w in whitecaps_look_back]):.2f}, J.\n"
#       f"Total energy from major foam reattached whitecap data: {np.nansum([w.E for w in whitecap_major_foam]):.2f}, J.\n"
#       f"Total energy from all foam reattached whitecap data: {np.nansum([w.E for w in whitecap_all_foam]):.2f}, J.\n"
#         )
# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecaps_ori], name="Raw", color=colors[0])
# plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecap_NN_QC], name="QC", color=colors[1])
# plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecaps_look_back], name="Look Back Applied", color=colors[2])
# plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecap_major_foam], name="Major Foam Reattached", color=colors[3])
# plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecap_all_foam], name="Velocity-All Foam Reattached", color=colors[4], if_save=True)
# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_1D(ax, [w.THETA for w in tqdm(whitecaps_ori)], name="Raw", color=colors[0])
# plot_whitecap_PDF_1D(ax, [w.THETA for w in tqdm(whitecap_NN_QC)], name="QC", color=colors[1])
# plot_whitecap_PDF_1D(ax, [w.THETA for w in tqdm(whitecaps_look_back)], name="Look Back Applied", color=colors[2])
# plot_whitecap_PDF_1D(ax, [w.THETA for w in tqdm(whitecap_major_foam)], name="Major Foam Reattached", color=colors[3])
# plot_whitecap_PDF_1D(ax, [w.THETA for w in tqdm(whitecap_all_foam)], name="THETA-All Foam Reattached", color=colors[4], if_save=True)
# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecaps_ori)], name="Raw", color=colors[0])
# plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecap_NN_QC)], name="QC", color=colors[1])
# plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecaps_look_back)], name="Look Back Applied", color=colors[2])
# plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecap_major_foam)], name="Major Foam Reattached", color=colors[3])
# plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecap_all_foam)], name="Tau_degas-All Foam Reattached", color=colors[4], if_save=True)

# ----------(2)c67/c595/cori comparison & arc/proj/feret comparison-----------
ax_lambda = plot_whitecap_scatter([w.cb_OF_mag_EV for w in whitecap_all_foam], [w.crest_length_mean_old * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$L_{Feret}(m)(\bar{c}_i = \frac{\int_0^{t_{A_0}} c(t)dt}{t_{A_0}})$", save_label="LCori", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, bins=bins, line_color=colors[0], save_fig=False)
ax_lambda = plot_whitecap_scatter([w.pixelwise_v(cal_mean_range=[67, 100]) for w in whitecap_all_foam], [np.nanmean(w.crest_length_proj) * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$L_{proj}(m)(\bar{c}_i = s_i^{(67\text{--}100\%)})$", save_label="LpC67", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, axis=ax_lambda, bins=bins, line_color=colors[4], save_fig=False)
ax_lambda = plot_whitecap_scatter([w.pixelwise_v(cal_mean_range=[5, 95]) for w in whitecap_all_foam], [w.crest_length_mean_old * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$L_{Feret}(m)(\bar{c}_i = s_i^{(5\text{--}95\%)})$", save_label="LC595", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, axis=ax_lambda, bins=bins, line_color=colors[1], save_fig=False)
ax_lambda = plot_whitecap_scatter([w.pixelwise_v(cal_mean_range=[5, 95]) for w in whitecap_all_foam], [np.nanmean(w.crest_length_arc) * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$L_{Arc}(m)(\bar{c}_i = s_i^{(5\text{--}95\%)})$", save_label="LaC595", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, axis=ax_lambda, bins=bins, line_color=colors[2], save_fig=False)
ax_lambda = plot_whitecap_scatter([w.pixelwise_v(cal_mean_range=[5, 95]) for w in whitecap_all_foam], [np.nanmean(w.crest_length_proj) * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$L_{proj}(m)(\bar{c}_i = s_i^{(5\text{--}95\%)})$", save_label="LpC595", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, axis=ax_lambda, bins=bins, line_color=colors[3], save_fig=False)
ax_lambda = plot_whitecap_scatter(np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] / w.f for w in tqdm(whitecap_all_foam)]), x_label="Breaking Velocity (m/s)", y_label=r"$L_{proj}(m)(c_i(t) = s_i^{(5\text{--}95\%)})$", save_label="LpC595T", x_log=True, y_log=True, hist_mode="Lambda", alpha=0, axis=ax_lambda, bins=bins, line_color=colors[5])
# ax = plot_whitecap_scatter([np.nanmean(w.crest_length_arc) for w in whitecap_all_foam], [np.nanmean(w.crest_length_proj) for w in whitecap_all_foam], x_label="Arc Crest Length (m)", y_label="Projected Crest Length (m)", save_label="LaLp", x_log=True, y_log=True, if_fit=True)
# ax = plot_whitecap_scatter([np.nanmean(w.crest_length_arc) for w in whitecap_all_foam], [w.crest_length_mean for w in whitecap_all_foam], x_label="Arc Crest Length (m)", y_label="Feret Crest Length (m)", save_label="LaLf", x_log=True, y_log=True, if_fit=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [np.nanmean(w.crest_length_arc) for w in whitecap_all_foam], name="crest_length_arc", if_x_log=True, x_lim=[0, 10], color=colors[0])
plot_whitecap_PDF_1D(ax, [w.crest_length_mean_old for w in whitecap_all_foam], name="crest_length_feret", if_x_log=True, x_lim=[0, 10], color=colors[1])
plot_whitecap_PDF_1D(ax, [np.nanmean(w.crest_length_proj) for w in whitecap_all_foam], name="crest_length_proj", if_x_log=True, if_save=False, x_lim=[0, 10], color=colors[2])
ax.set_xlabel("Crest Length (m)", fontsize=24)
ax.set_ylabel("PDF", fontsize=24)
ax.set_title("Crest Length Comparison", fontsize=28)
fig = ax.figure
fig.savefig(f'{root_dir}/whitecap_stat_PDF_1D_crest_length.png', dpi=600, bbox_inches='tight')
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), name=r"$\bar{c}_i = s_i^{(5\text{--}95\%)}$", if_x_log=False, x_lim=[0, 10], color=colors[3])
plot_whitecap_PDF_1D(ax, [w.pixelwise_v(cal_mean_range=[67, 100]) for w in whitecap_all_foam], name=r"$\bar{c}_i = \operatorname{mean}\!\left(s_i^{(67\text{--}100\%)}\right)$", if_x_log=False, x_lim=[0, 10], color=colors[1])
plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV for w in whitecap_all_foam], name=r"$\bar{c}_i = \frac{\int_0^{t_{A_0}} c(t)dt}{t_{A_0}}$", if_x_log=False, if_save=False, x_lim=[0, 10], color=colors[2])
plot_whitecap_PDF_1D(ax, [w.pixelwise_v(cal_mean_range=[5, 95])  for w in whitecap_all_foam], name=r"$\bar{c}_i = \operatorname{mean}\!\left(s_i^{(5\text{--}95\%)}\right)$", if_x_log=False, x_lim=[0, 10], if_save=True, color=colors[0])
ax.set_xlabel(r'$c$ (m/s)', fontsize=24)
ax.set_ylabel("PDF", fontsize=24)
ax.set_title("Breaking Velocity Comparison", fontsize=28)
fig = ax.figure
fig.savefig(f'{root_dir}/whitecap_stat_PDF_1D_breaking_velocity.png', dpi=600, bbox_inches='tight')
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] / cp for w in tqdm(whitecap_all_foam)]), name=r"$\bar{c}_i = s_i^{(5\text{--}95\%)} / c_p$", if_x_log=False, x_lim=[0, 1], color=colors[3])
plot_whitecap_PDF_1D(ax, [w.pixelwise_v(cal_mean_range=[67, 100])/cp for w in whitecap_all_foam], name=r"$\bar{c}_i = \operatorname{mean}\!\left(s_i^{(67\text{--}100\%)}\right) / c_p$", if_x_log=False, x_lim=[0, 1], color=colors[1])
plot_whitecap_PDF_1D(ax, [w.cb_OF_mag_EV/cp for w in whitecap_all_foam], name=r"$\bar{c}_i = \frac{\int_0^{t_{A_0}} c(t)dt}{t_{A_0}} / c_p$", if_x_log=False, if_save=False, x_lim=[0, 1], color=colors[2])
plot_whitecap_PDF_1D(ax, [w.pixelwise_v(cal_mean_range=[5, 95])/cp   for w in whitecap_all_foam], name=r"$\bar{c}_i = \operatorname{mean}\!\left(s_i^{(5\text{--}95\%)}\right) / c_p$", if_x_log=False, x_lim=[0, 1], if_save=True, color=colors[0])
ax.set_xlabel(r"Normalized Breaking Velocity $\bar{c}/c_p$", fontsize=24)
ax.set_ylabel("PDF", fontsize=24)
ax.set_title("Normalized Breaking Velocity Comparison", fontsize=28)
fig = ax.figure
fig.savefig(f'{root_dir}/whitecap_stat_PDF_1D_breaking_velocity_norm.png', dpi=600, bbox_inches='tight')

# # ----------(4) Tau comparison-----------
ax_lambda, c3, Lambda_c = plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.crest_length_mean * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label="Projected Crest Length (m) * Duration Time (s)", save_label="LpC595", x_log=True, y_log=True, hist_mode="Lambda",  alpha=0, if_return_curve=True, line_color=colors[3], bins=bins)
ax_A, c4, A_c = plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.A0 * w.tau_growth for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$A_0 \tau_{growth} (c)$ [s/m]", save_label="At_cb", x_log=True, y_log=True, hist_mode="Lambda", if_return_curve=True, bins=bins)
ax_tb, c7, Tau = plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.tau_L_w * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$\tau$ (s)", save_label="tau_cb", x_log=True, y_log=True, hist_mode="average", if_return_curve=True, alpha=1, line_color=colors[4], bins=bins)
# normalised covariance of tau_L and L_proj over the growth frames (np.cov, plain means); sigma_Ltau = C_Ltau + R
# ZT 2026-11-19: a 0 / NaN gap in the growth-phase crest length (Whitecap.growth_crest_length_valid)
# makes the shape-factor quantities invalid: c_Ltau (and tau_L_w) are NaN in load_mat, and the
# covariances below use L_growth, which is all NaN then, so these whitecaps drop out of the
# shape-factor figures only (the plot functions skip NaN) and stay in every other statistic.
def L_growth(w):
    L = np.asarray(w.crest_length_proj[:round(w.t_A0 * w.f + 1)], dtype=float)
    L = np.where(L > 0, L, np.nan)   # ZT 2026-11-20: a zero crest length is not a measurement
    return L if w.growth_crest_length_valid() else np.full(L.shape, np.nan)

def sigma_Ltau(w):
    n = round(w.t_A0 * w.f + 1)
    tau, L = w.tau_L[:n], L_growth(w)
    return np.cov(tau, L, bias=True)[0, 1] / (np.mean(tau) * np.nanmean(L))
# tau_w with sigma_Ltau in place of C_Ltau: T_eff/2 * beta_bar * (1 + C_Ltau + R), same weights and bins as tau_cb
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [(w.t_A0 + 1/w.f) / 2 * w.beta * (1 + sigma_Ltau(w)) * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label=r"$\tau$ (s)", save_label="tau_cb_sigma", x_log=True, y_log=True, hist_mode="average", alpha=1, line_color=colors[4], bins=bins)
# Plot Lambda * Tb * c (corresponding c bin) on the twinned axis of ax_A
interp_Tau = interp1d(c7, Tau, kind='linear', bounds_error=False, fill_value="extrapolate")
Tau_interp = interp_Tau(c3)
L_Tau = Lambda_c * Tau_interp * c3
L2 = Lambda_c * c3 ** 2  * 2 * np.pi / g
ax2_A = [a for a in ax_A.figure.axes if a is not ax_A and a.get_shared_x_axes().joined(ax_A, a)][0]
ax2_A.plot(c3, L_Tau, color=colors[4], lw=2, alpha=0.7, label=r'$\tau_L \Lambda c$')
ax2_A.plot(c3, L2, color=colors[0], lw=2, alpha=0.7, label=r'$\frac{2\pi}{g} \Lambda  c^2$')
ax2_A.set_ylabel(r'$\Lambda \tau_\beta c$')
ax2_A.set_xscale('log')
ax2_A.set_yscale('log')
ax2_A.legend(frameon=False, fontsize=20, loc='upper left')
ax2_A.set_xlim([c3.min() * 0.9, c3.max() * 1.1])
ax2_A.set_ylim([A_c.min() * 0.9, A_c.max() * 1.1])
fig = ax2_A.figure
fig.savefig(f'{root_dir}/RvsL.png', dpi=600, bbox_inches='tight')
interp_At = interp1d(c4, A_c, kind='linear', bounds_error=False, fill_value="extrapolate")
At_interp = interp_At(c3)
tb = At_interp / c3 / Lambda_c
ax2_tb = [a for a in ax_tb.figure.axes if a is not ax_tb and a.get_shared_x_axes().joined(ax_tb, a)][0]
ax2_tb.plot(c3, tb, color=colors[0], lw=2, alpha=0.7, label=r'$\tau \beta (c)$')
ax2_tb.set_ylabel(r'$\tau \beta (c)$ per frame')
ax2_tb.set_xscale('log')
ax2_tb.set_yscale('log')
ax2_tb.legend(frameon=False, fontsize=20, loc='upper left')
ax2_tb.set_xlim([c3.min() * 0.9, c3.max() * 1.1])
ax2_tb.set_ylim([tb.min() * 0.7, tb.max() * 1.5])
temp=tb.min() * 0.9, tb.max() * 1.1
fig = ax2_tb.figure
fig.savefig(f'{root_dir}/tb_c.png', dpi=600, bbox_inches='tight')

# Tau_T Comparison
_, c0, Lambdat_c = plot_whitecap_scatter(np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] / w.f for w in tqdm(whitecap_all_foam)]), color=np.concatenate([np.logspace(np.log10(1), np.log10(w.t_A0 + 1), len(w.A_t[:round(w.t_A0 * w.f+1)])) for w in whitecap_all_foam]), y_label="Crest Length (m) per frame (m/fps)", x_label="Breaking Velocity (m/s)", color_label='Log Time (s)',  save_label="LpC595_T", x_log=True, y_log=True, axis=ax_lambda, hist_mode="Lambda", if_return_curve=True, bins=bins)
ax_tb_T, c10, Tau_T = plot_whitecap_scatter(np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), np.concatenate([w.tau_L[:round(w.t_A0 * w.f+1)] * w.crest_length_proj[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]),  hist_weight=np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), color=np.concatenate([np.logspace(np.log10(1), np.log10(w.t_A0 + 1), len(w.A_t[:round(w.t_A0 * w.f+1)])) for w in whitecap_all_foam]), x_label="Breaking Velocity (m/s)", y_label=r"$\tau_L$", color_label='Log Time (s)', save_label="Tau_cb_T", alpha=0, x_log=True, y_log=True, hist_mode="average", line_color=colors[4], if_return_curve=True, bins=bins)
ax_At, c2, At_c = plot_whitecap_scatter(np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), np.concatenate([w.A_t[:round(w.t_A0 * w.f+1)] / w.f for w in tqdm(whitecap_all_foam)]), color=np.concatenate([np.logspace(np.log10(1), np.log10(w.t_A0 + 1), len(w.A_t[:round(w.t_A0 * w.f+1)])) for w in whitecap_all_foam]), x_label="Breaking Velocity (m/s)", y_label=r"$A_t$ (m) per frame (m2/fps)", color_label='Log Time (s)', save_label="At_cb_T", x_log=True, y_log=True, if_return_curve=True, hist_mode="Lambda", bins=bins)
# # Plot Lambda * Tb_T * c (corresponding c bin) on the twinned axis of ax_At
interp_Tau_T = interp1d(c10, Tau_T, kind='linear', bounds_error=False, fill_value="extrapolate")
Tau_T_interp = interp_Tau_T(c2)
L_Tau = Lambdat_c * Tau_T_interp * c2
L2 = Lambdat_c * c2 ** 2  * 2 * np.pi / g
ax2_At = [a for a in ax_At.figure.axes if a is not ax_At and a.get_shared_x_axes().joined(ax_At, a)][0]
ax2_At.plot(c2, L_Tau, color=colors[4], lw=2, alpha=0.7, label=r'$\Lambda(c) \langle \tau_L\rangle_c c$')
ax2_At.plot(c2, L2, color=colors[0], lw=2, alpha=0.7, label=r'$\frac{2\pi}{g} \Lambda(c)  c^2$')
ax2_At.set_ylabel(r'$\Lambda \tau_\beta c$')
ax2_At.set_xscale('log')
ax2_At.set_yscale('log')
ax2_At.legend(frameon=False, fontsize=20, loc='upper left')
ax2_At.set_xlim([c2.min() * 0.9, c2.max() * 1.1])
ax2_At.set_ylim([At_c.min() * 0.9, At_c.max() * 1.1])
fig = ax2_At.figure
fig.savefig(f'{root_dir}/RvsL_T.png', dpi=600, bbox_inches='tight')
interp_At_c = interp1d(c2, At_c, kind='linear', bounds_error=False, fill_value="extrapolate")
At_c_interp = interp_At_c(c2)
tb_T = At_c_interp / c2 / Lambdat_c
ax2_tb_T = [a for a in ax_tb_T.figure.axes if a is not ax_tb_T and a.get_shared_x_axes().joined(ax_tb_T, a)][0]
ax2_tb_T.plot(c2, tb_T, color=colors[0], lw=2, alpha=0.7, label=r'$\tau \beta (c)$')
ax2_tb_T.set_ylabel(r'$\tau \beta (c)$ per frame')
ax2_tb_T.set_xscale('log')
ax2_tb_T.set_yscale('log')
ax2_tb_T.legend(frameon=False, fontsize=20, loc='upper left')
ax2_tb_T.set_xlim([c2.min() * 0.9, c2.max() * 1.1])
temp=tb_T.min() * 0.9, tb_T.max() * 1.1
ax2_tb_T.set_ylim([tb_T.min() * 0.7, tb_T.max() * 1.5])
fig = ax2_tb_T.figure
fig.savefig(f'{root_dir}/tb_c_T.png', dpi=600, bbox_inches='tight')
# --- Compare At_c and A_c ---
fig_cmp, ax_cmp = plt.subplots(figsize=(12, 9))
ax_cmp.plot(c2, At_c, color=colors[0], lw=2, label=r'$\langle A_t \rangle_c$ (instantaneous)')
ax_cmp.plot(c4, A_c, color=colors[1], lw=2, label=r'$\langle A_0 \tau_{growth} \rangle_c$ (total)')
ax_cmp.set_xlabel(r'$c$ (m/s)')
ax_cmp.set_ylabel('Area (m² / fps)')
ax_cmp.set_xscale('log')
ax_cmp.set_yscale('log')
ax_cmp.grid(True, which='both', ls='--', lw=0.5)
ax_cmp.legend(frameon=False, fontsize=20)
fig_cmp.tight_layout()
fig_cmp.savefig(f'{root_dir}/At_c_vs_A_c.png', dpi=600, bbox_inches='tight')


_, _, ax_lambda = plot_whitecap_scatter([w.pixelwise_v(cal_mean_range=[5, 95]) for w in whitecap_all_foam], [w.crest_length_max * w.t_A0 for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label="Max Projected Crest Length (m) * Duration Time (s)", save_label="Zappa_LpC595", x_log=True, y_log=True, hist_mode="Lambda",  alpha=0, if_return_curve=True, line_color=colors[4], bins=bins, axis=ax_lambda)

# # ----------(5) Energy and Others -----------
# Callaghan 2017
# ax = plot_whitecap_scatter([w.tau_growth for w in tqdm(whitecap_all_foam)], [w.tau_degas for w in tqdm(whitecap_all_foam)], x_label="tau_growth", y_label="tau_degas", save_label="tau_growth_tau_degas", x_log=True, y_log=True, if_fit=True)
# ax = plot_whitecap_scatter([w.tau_decay for w in tqdm(whitecap_all_foam)], [w.tau_degas for w in tqdm(whitecap_all_foam)], x_label="tau_decay", y_label="tau_degas", save_label="tau_decay_tau_degas", x_log=True, y_log=True, if_fit=True)
# ax = plot_whitecap_scatter([w.tau_growth for w in tqdm(whitecap_all_foam)], [w.t_A0 for w in tqdm(whitecap_all_foam)], x_label="tau_growth", y_label="t_A0", save_label="tau_growth_t_A0", x_log=True, y_log=True, if_fit=True)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.z_plume_modified for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"Bubble Plume Depth (m)", x_log=True, y_log=True, save_label="ZC", hist_mode="average", bins=bins)
ax_BetaZ = plot_whitecap_scatter(
    [w.z_plume_modified for w in whitecap_all_foam],
    [w.beta for w in whitecap_all_foam],
    x_label=r"$z_{\mathrm{plume,modified}}$ (m)", y_label=r"$\bar{\beta}$",
    x_log=True, y_log=False, save_label="BetaZ", hist_mode="average",
)
ax_BetaZ.figure.savefig(f'{root_dir}/scatter_BetaZ.pdf', bbox_inches='tight')

# energy and crest length
# ax = plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.E for w in whitecap_all_foam], x_label="Crest Length (m)", y_label="Energy Dissipation (J)", save_label="LE", x_log=True, y_log=True, if_fit=True)
# ax = plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.E for w in whitecap_all_foam], color=[np.log10(w.velocity_modified) for w in whitecap_all_foam], color_label='Breaking Velocity (m/s)', x_label="Crest Length (m)", y_label="Energy Dissipation (J)", save_label="LEC", x_log=True, y_log=True, if_fit=True)
# ax = plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.E for w in whitecap_all_foam], color=[w.dir_modified for w in whitecap_all_foam], color_label='Breaking Direction (degree)', x_label="Crest Length (m)", y_label="Energy Dissipation (J)", save_label="LED", x_log=True, y_log=True, if_fit=True)

# # DFE: energy
# plot_whitecap_D([w.dir_modified for w in whitecap_all_foam], [w.dir_std for w in whitecap_all_foam], save_label="D")
plot_whitecap_DE([w.dir_modified for w in whitecap_all_foam], [w.E for w in tqdm(whitecap_all_foam)], save_label="DE")
# plot_whitecap_DE([w.dir_modified for w in whitecap_all_foam], [w.crest_length_mean for w in whitecap_all_foam], y_label="Crest Length (m)", save_label="DL")
# plot_whitecap_DE([w.dir_modified for w in whitecap_all_foam], [w.crest_length_mean * w.velocity_modified ** 5  * w.t_A0 for w in whitecap_all_foam], y_label = r"$c^5 * L$", save_label="DLc5")
# plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.crest_length_mean * w.t_A0 * w.velocity_modified ** 5 for w in whitecap_all_foam],dstep=1, smoothing_sigma=0,  y_label="c [m/s]", z_label=r"$\Lambda(c, \theta) \, c^5 $:$\bar{L}t_{A0} *c^5$ per $\,c\, dc\, d\theta$[m^2 s^-3]",save_label="DCLc5")
# b(c, theta), two averages of the same per-event b = E g / (rho c^5 L t_A0):
#   DCb   unweighted mean over the events of the bin (as before, but with the
#         rho = 1030 of w.E instead of the 1024 that used to be hard-coded here).
#   DCb_L Lambda-weighted, i.e. sum_i E_i g/(rho c^5) / sum_i (L_i t_A0,i), which
#         is the average that reproduces the Phillips budget of the bin. It is
#         the formally correct one BUT it is extremely top-heavy: in
#         AA_2022-06-14_09-08-34 a single event (A_0 = 160 m2, L = 16 m,
#         t_A0 = 9.4 s, c = 2.0 m/s, b = 0.55) carries 66 % of sum(b*Lambda) and
#         ten events carry 94 %. Those are merged / persistent foam patches whose
#         leading-edge speed is a spreading rate, not a crest speed, so their b
#         lands one to two decades above the laboratory ceiling. Read the two
#         maps together, and cap b (b < ~0.05) before using DCb_L quantitatively.
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.b for w in whitecap_all_foam], dstep=10, smoothing_sigma=0,  y_label="c [m/s]", z_label=r"$b$", save_label="DCb", hist_mode="average")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.E * g / (w.rho * w.velocity_modified ** 5) for w in whitecap_all_foam], hist_weight=[w.crest_length_mean * w.t_A0 for w in whitecap_all_foam], dstep=10, smoothing_sigma=0,  y_label="c [m/s]", z_label=r"$\langle b \rangle_\Lambda$", save_label="DCb_L", hist_mode="average")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.tau_L_w for w in whitecap_all_foam],dstep=10, smoothing_sigma=0, y_label="c [m/s]", z_label=r"$\tau_{L}$ Distribution [s^2/m]", save_label="Taus", hist_mode="average")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.tau_L_w for w in whitecap_all_foam], smoothing_sigma=0, y_label="c [m/s]", z_label=r"$\tau_{L}$ Distribution [s^2/m]",  dstep=10, save_label="Taus", hist_mode="average", freq_edges=bins, kind="planar")

plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.E for w in tqdm(whitecap_all_foam)],dstep=10, y_label="f [Hz]", z_label=r"E per $\,f\, df\, d\theta [J s^2]$ ",save_label="DFE", hist_mode="density")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.crest_length_mean * w.t_A0 /A_obs/T_obs for w in whitecap_all_foam], dstep=10, smoothing_sigma=0, y_label="c [m/s]", freq_edges=bins, z_label=r"$\Lambda(c, \theta)$: $\frac{\bar{L}t_{A0}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-3} s^2]$", save_label="DCL", hist_mode="density", vmin=10)
plot_whitecap_DFE(np.concatenate([w.dir_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] / w.f/A_obs/T_obs for w in whitecap_all_foam]), freq_edges=bins, dstep=10, y_label="c [m/s]", z_label=r"$\Lambda(c, \theta)$: $\frac{L}{A_{obs}}$ per $\,c\, dc\, d\theta [m^{-3} s^2]$", save_label="DCL_T", hist_mode="density")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.A0 * w.tau_growth/A_obs/T_obs for w in whitecap_all_foam],dstep=10, smoothing_sigma=0,  y_label="c [m/s]", z_label=r"$W_g(c, \theta)$: $\frac{A_0 \tau_{growth}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-2} s^2]$ ", freq_edges=bins,  save_label="DCA", hist_mode="density", vmin=10)
plot_whitecap_DFE(np.concatenate([w.dir_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.A_t[:round(w.t_A0 * w.f+1)] / w.f/A_obs/T_obs for w in whitecap_all_foam]), freq_edges=bins, dstep=10, y_label="c [m/s]", z_label=r"$W_g(c, \theta)$: $\frac{A_0 \tau_{growth}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-2} s^2]$ ", save_label="DCA_T", hist_mode="density")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.tau_L_w * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$\tau_{L}$ Distribution [s]", save_label="Taus_w", hist_mode="average")
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.t_A0 * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$t_{A_0}$ Distribution [s]", save_label="Ta0_w", hist_mode="average") 
plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$t_{A_0}$ Distribution [s]", save_label="Ta0", if_return_curve=True, hist_mode="average") 

plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.E for w in tqdm(whitecap_all_foam)],dstep=10, y_label="f [Hz]", z_label=r"E per $\,f\, df\, d\theta [J s^2]$ ",save_label="DFE", hist_mode="density")
_, Lambda_D, DIR, C = plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.crest_length_mean * w.t_A0 /A_obs/T_obs for w in whitecap_all_foam], dstep=10, smoothing_sigma=0, y_label="c [m/s]", freq_edges=bins, z_label=r"$\Lambda(c, \theta)$: $\frac{\bar{L}t_{A0}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-3} s^2]$", save_label="DCL", if_return_curve=True, hist_mode="density", kind="planar", vmin=10)
_, Lambda_DT, DIR_T, C_T = plot_whitecap_DFE(np.concatenate([w.dir_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] / w.f/A_obs/T_obs for w in whitecap_all_foam]), freq_edges=bins, dstep=10, y_label="c [m/s]", z_label=r"$\Lambda(c, \theta)$: $\frac{L}{A_{obs}}$ per $\,c\, dc\, d\theta [m^{-3} s^2]$", save_label="DCL_T", if_return_curve=True, hist_mode="density", kind="planar")
_, Wg_D, _, _ = plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.A0 * w.tau_growth/A_obs/T_obs for w in whitecap_all_foam],dstep=10, smoothing_sigma=0,  y_label="c [m/s]", z_label=r"$W_g(c, \theta)$: $\frac{A_0 \tau_{growth}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-2} s^2]$ ", freq_edges=bins,  save_label="DCA", if_return_curve=True, hist_mode="density", kind="planar", vmin=10)
_, Wg_DT, _, _ = plot_whitecap_DFE(np.concatenate([w.dir_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam]), np.concatenate([w.A_t[:round(w.t_A0 * w.f+1)] / w.f/A_obs/T_obs for w in whitecap_all_foam]), freq_edges=bins, dstep=10, y_label="c [m/s]", z_label=r"$W_g(c, \theta)$: $\frac{A_0 \tau_{growth}}{A_{obs}T_{obs}}$ per $\,c\, dc\, d\theta [m^{-2} s^2]$ ", save_label="DCA_T", if_return_curve=True, hist_mode="density", kind="planar")
_, tau_w, _, _ = plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.tau_L_w * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$\tau_{L}$ Distribution [s]", save_label="Taus_w", if_return_curve=True, hist_mode="average", kind="planar")
_, ta0_w, _, _ = plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.t_A0 * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$t_{A_0}$ Distribution [s]", save_label="Ta0_w", if_return_curve=True, hist_mode="average", kind="planar") 
_, ta0, _, _ = plot_whitecap_DFE([w.dir_modified for w in whitecap_all_foam], [w.velocity_modified for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam], dstep=10, y_label="c [m/s]", freq_edges=bins, z_label=r"$t_{A_0}$ Distribution [s]", save_label="Ta0", if_return_curve=True, hist_mode="average", kind="planar") 
_ratio_title = r'$\tau(c, \theta)\Lambda(c, \theta)c\Delta c \Delta \theta\,/\, W_g(c, \theta)\Delta c\Delta \theta$'
_ratio_cbar = r'$log(\frac{\tau(c, \theta)\Lambda(c, \theta)c\Delta c}{W_g(c, \theta)\Delta c})$ [-]'
with np.errstate(divide='ignore', invalid='ignore'):
    R = (Lambda_D * tau_w * bin_centers[None, :]) / Wg_D
plot_log_ratio_planar(R, DIR, C, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_tau_C')
plot_log_ratio_planar(R, DIR, C, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_tau_C_s', vmin=-1.5, vmax=1.5)
with np.errstate(divide='ignore', invalid='ignore'):
    R = (Lambda_D * bin_centers[None, :] * bin_centers[None, :] / g * 2 * np.pi * 0.56) / Wg_D
plot_log_ratio_planar(R, DIR, C, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_C2')
with np.errstate(divide='ignore', invalid='ignore'):
    R = (Lambda_DT * bin_centers[None, :] * bin_centers[None, :] / g * 2 * np.pi * 0.56) / Wg_DT
plot_log_ratio_planar(R, DIR_T, C_T, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_C2T')
with np.errstate(divide='ignore', invalid='ignore'):
    R = (Lambda_D * ta0_w * bin_centers[None, :]) / Wg_D
plot_log_ratio_planar(R, DIR, C, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_ta0_w')
with np.errstate(divide='ignore', invalid='ignore'):
    R = (Lambda_D * ta0 * bin_centers[None, :]) / Wg_D
plot_log_ratio_planar(R, DIR, C, _ratio_title, _ratio_cbar, save_name='Wg_Lambda_ta0')

_diff_title = r'$\tau(c, \theta)\Lambda(c, \theta)c\Delta c \Delta \theta - W_g(c, \theta)\Delta c\Delta \theta$'
_diff_cbar = r'$\tau(c, \theta)\Lambda(c, \theta)c\Delta c-W_g(c, \theta)\Delta c$ [-]'
_invalid_D = (Lambda_D == 0) & (Wg_D == 0)
_invalid_DT = (Lambda_DT == 0) & (Wg_DT == 0)
with np.errstate(divide='ignore', invalid='ignore'):
    R = 10**((Lambda_D * bin_centers[None, :] * bin_centers[None, :] / g * 2 * np.pi * 0.56) - Wg_D)
R[_invalid_D] = 0
plot_log_ratio_planar(R, DIR, C, _diff_title, _diff_cbar, save_name='Wg_Lambda_C2_diff', diff_mode=True, vmin=-1e-2, vmax=1e-2)
with np.errstate(divide='ignore', invalid='ignore'):
    R = 10**((Lambda_D * tau_w * bin_centers[None, :]) - Wg_D)
R[_invalid_D] = 0
plot_log_ratio_planar(R, DIR, C, _diff_title, _diff_cbar, save_name='Wg_Lambda_tau_C_diff', diff_mode=True, vmin=-1e-2, vmax=1e-2)
plot_log_ratio_planar(R, DIR, C, _diff_title, _diff_cbar, save_name='Wg_Lambda_tau_C_diff_s', diff_mode=True, vmin=-1e-4, vmax=1e-4)
with np.errstate(divide='ignore', invalid='ignore'):
    R = 10**((Lambda_DT * bin_centers[None, :] * bin_centers[None, :] / g * 2 * np.pi * 0.56) - Wg_DT)
R[_invalid_DT] = 0
plot_log_ratio_planar(R, DIR_T, C_T, _diff_title, _diff_cbar, save_name='Wg_Lambda_C2T_diff', diff_mode=True, vmin=-1e-2, vmax=1e-2)
with np.errstate(divide='ignore', invalid='ignore'):
    R = 10**((Lambda_D * ta0_w * bin_centers[None, :]) - Wg_D)
R[_invalid_D] = 0
plot_log_ratio_planar(R, DIR, C, _diff_title, _diff_cbar, save_name='Wg_Lambda_ta0_w_diff', diff_mode=True, vmin=-1e-2, vmax=1e-2)
with np.errstate(divide='ignore', invalid='ignore'):
    R = 10**((Lambda_D * ta0 * bin_centers[None, :]) - Wg_D)
R[_invalid_D] = 0
plot_log_ratio_planar(R, DIR, C, _diff_title, _diff_cbar, save_name='Wg_Lambda_ta0_diff', diff_mode=True, vmin=-1e-2, vmax=1e-2)

# c(t)L(t)t
# plot_whitecap_TS([np.linspace(0, w.t_A0, round(w.t_A0 * w.f+1)) for w in whitecap_all_foam], [w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam], y_label="Breaking Velocity (m/s)", x_log=True, y_log=True, save_label="V_t")
# plot_whitecap_TS([np.linspace(0, w.t_A0, round(w.t_A0 * w.f+1)) for w in whitecap_all_foam], [w.crest_length_proj[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam], y_label="Crest Length (m)", x_log=True, y_log=True, save_label="L_t")
# plot_whitecap_TS([np.linspace(0, w.t_A0, round(w.t_A0 * w.f+1)) for w in whitecap_all_foam], [w.crest_length_proj[:round(w.t_A0 * w.f+1)] * w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in whitecap_all_foam], y_label="Crest Length (m) * Breaking Velocity (m/s)", x_log=False, y_log=False, if_x_norm=True, if_y_norm=True, save_label="LV_t")
# plot_whitecap_TS([np.linspace(0, w.t_A0, round(w.t_A0 * w.f+1)) for w in whitecap_all_foam], [w.crest_length_proj[:round(w.t_A0 * w.f+1)] * w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] * np.linspace(0, w.t_A0, round(w.t_A0 * w.f+1)) for w in whitecap_all_foam], y_label="Crest Length (m) * Breaking Velocity (m/s) * Time (s)", x_log=False, y_log=False, if_x_norm=True, if_y_norm=True, save_label="LVT_t")

# # Sullivan 2007
ax = plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.crest_length_mean*w.t_A0 for w in whitecap_all_foam], y_label="Crest Length (m)",x_label="Breaking Velocity (m/s)", save_label="LC", x_log=True, y_log=True, hist_mode="average", bins=bins)
ax = plot_whitecap_scatter(np.concatenate([w.velocity_modified_TS[:round(w.t_A0 * w.f+1)] for w in tqdm(whitecap_all_foam)]), np.concatenate([w.crest_length_proj[:round(w.t_A0 * w.f+1)] / w.f for w in tqdm(whitecap_all_foam)]), y_label="Crest Length (m)", x_label="Breaking Velocity (m/s)", save_label="LC_T", x_log=True, y_log=True, hist_mode="average", bins=bins)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.t_A0  * w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], hist_weight=[w.t_A0 * w.crest_length_mean for w in whitecap_all_foam], x_label="Breaking Velocity (m/s)", y_label="Breaking Duration (s)", save_label="CT_w", x_log=True, y_log=True, hist_mode="average", bins=bins)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.t_A0 for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"Breaking Duration (s)", x_log=True, y_log=True, save_label="CT", hist_mode="average", bins=bins)
plot_whitecap_scatter([w.velocity_modified_TS[0] if len(w.velocity_modified_TS) > 0 else np.nan for w in whitecap_all_foam], [w.t_A0 for w in tqdm(whitecap_all_foam)], x_label=r"$c_{w,in}$ (m/s)", y_label=r"$t_{A_0}$ (s)", x_log=True, y_log=True, save_label="CwinT", hist_mode="average", bins=bins)
# joint distribution of breaking speed and breaking duration (ZT 2026-11-19); the saved bin sums are combined
# over the acquisitions by W_2DPDF_assembly.py
plot_whitecap_joint_c_tA0([w.velocity_modified for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam],
                          [w.A0 for w in whitecap_all_foam], [w.beta for w in whitecap_all_foam],
                          [w.c_Ltau for w in whitecap_all_foam], f=whitecap_all_foam[0].f,
                          title=f'{acq_dir}   U10 = {U10:.2f} m/s')

# # covariance & shape factor
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [np.cov(w.tau_L[:round(w.t_A0 * w.f+1)], L_growth(w), bias=True)[0,1] / (np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) * np.nanmean(L_growth(w))) for w in tqdm(whitecap_all_foam)], name=r"$\int_0^1 \frac{\tau'L'}{\bar{\tau}\bar{L}} d(t/t_{A_0})$",color=colors[1])
plot_whitecap_PDF_1D(ax, [np.cov(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)], w.tau_L[:round(w.t_A0 * w.f+1)], bias=True)[0,1] / (np.nanmean(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)]) * np.mean(w.tau_L[:round(w.t_A0 * w.f+1)])) for w in tqdm(whitecap_all_foam)], name=r"$\int_0^1 \frac{c'\tau'}{\bar{c}\bar{\tau}} d(t/t_{A_0})$",color=colors[2])
plot_whitecap_PDF_1D(ax, [np.cov(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)], L_growth(w), bias=True)[0,1] / (np.nanmean(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)]) * np.nanmean(L_growth(w))) for w in tqdm(whitecap_all_foam)], name=r"$\int_0^1 \frac{c'L'}{\bar{c}\bar{L}} d(t/t_{A_0})$", color=colors[0], x_lim=[-0.6, 0.6])
ax.set_xlabel("Normalized Covariance", fontsize=24)
ax.set_ylabel("PDF", fontsize=24)
ax.set_title("Covariance Between Breaking Parameters", fontsize=28)
ax.legend(fontsize=20)
fig = ax.figure
fig.savefig(f'{root_dir}/whitecap_stat_PDF_1D_covariance.png', dpi=600, bbox_inches='tight')
plot_whitecap_PDF_1D(ax, [w.c_Ltau for w in tqdm(whitecap_all_foam)], name=r"$\mathcal{C}_{L\tau}$", color=colors[3])
ax.set_ylim([0, 18])
fig = ax.figure
ax.legend(fontsize=20)
fig.savefig(f'{root_dir}/whitecap_stat_PDF_1D_shape_factor.png', dpi=600, bbox_inches='tight')
# PDF of beta_bar (ZT 2026-11-19); saved as whitecap_stat_PDF_1D_barbeta.mat, assembled by W_PDF_assembly.py
ax_beta = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax_beta, [w.beta for w in tqdm(whitecap_all_foam)], name=r"$\bar{\beta}$", color=colors[0], x_lim=[0, 1.2])
ax_beta.set_xlabel(r"$\bar{\beta}$", fontsize=24)
ax_beta.set_ylabel("PDF", fontsize=24)
ax_beta.figure.savefig(f'{root_dir}/whitecap_stat_PDF_1D_beta_bar.png', dpi=600, bbox_inches='tight')
plt.close(ax_beta.figure)
# normalised triple covariance mu_cLtau = mean(c' L' tau') / (cbar Lbar taubar), same means as the sigma terms above
def triple_cov_cLtau(w):
    n = round(w.t_A0 * w.f + 1)
    c, L, tau = w.velocity_modified_TS[:n], L_growth(w), w.tau_L[:n]
    num = np.mean((c - np.mean(c)) * (L - np.mean(L)) * (tau - np.mean(tau)))
    return num / (np.nanmean(c) * np.nanmean(L) * np.mean(tau))
ax_mu = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax_mu, [triple_cov_cLtau(w) for w in tqdm(whitecap_all_foam)], name=r"$\int_0^1 \frac{c'L'\tau'}{\bar{c}\bar{L}\bar{\tau}} d(t/t_{A_0})$", color=colors[4], x_lim=[-0.6, 0.6])
ax_mu.set_xlabel("Normalized Triple Covariance", fontsize=24)
ax_mu.set_ylabel("PDF", fontsize=24)
ax_mu.figure.savefig(f'{root_dir}/whitecap_stat_PDF_1D_triple_covariance.png', dpi=600, bbox_inches='tight')
# flocculence against bubble plume depth z_p (z_plume_modified, as in the ZC scatter)
plot_whitecap_scatter([w.z_plume_modified for w in tqdm(whitecap_all_foam)], [w.beta for w in whitecap_all_foam], x_label=r"$z_p$ (m)", y_label=r"$\bar{\beta}$", x_log=True, y_log=False, save_label="BetaZp", hist_mode="average")
# difference between the shape factor and the normalized covariance, C_Ltau - sigma_Ltau = -R (sigma_Ltau as for tau_cb_sigma).
# safe_filename gives the same .mat name as the former ratio C_Ltau / sigma_Ltau, which this replaces.
ax_cs = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax_cs, [w.c_Ltau - sigma_Ltau(w) for w in tqdm(whitecap_all_foam)], name=r"$\mathcal{C}_{L\tau}-\widetilde{\sigma}_{L\tau}$", color=colors[4], x_lim=[-0.3, 0.3])
ax_cs.axvline(0, color='black', linestyle='--', linewidth=1.5)
ax_cs.set_xlabel(r"$\mathcal{C}_{L\tau}-\widetilde{\sigma}_{L\tau}$", fontsize=24)
ax_cs.set_ylabel("PDF", fontsize=24)
ax_cs.figure.savefig(f'{root_dir}/whitecap_stat_PDF_1D_C_minus_sigma.png', dpi=600, bbox_inches='tight')
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"$\mathcal{C}_{L\tau}$", x_log=True, y_log=False, save_label="cltauC", hist_mode="average", bins=bins)
plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"Crest Length (m)", y_label=r"$\mathcal{C}_{L\tau}$", x_log=True, y_log=False, save_label="cltauL", hist_mode="average")
plot_whitecap_scatter([w.c_Ltau for w in tqdm(whitecap_all_foam)], [np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) for w in tqdm(whitecap_all_foam)], x_label=r"$\mathcal{C}_{L\tau}$", y_label=r"$\bar{\tau}$ (s)", x_log=False, y_log=True, save_label="cltauTau", hist_mode="average")
plot_whitecap_scatter([np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) for w in tqdm(whitecap_all_foam)], [w.c_Ltau for w in tqdm(whitecap_all_foam)], y_label=r"$\mathcal{C}_{L\tau}$", x_label=r"$\bar{\tau}$ (s)", x_log=True, y_log=True, save_label="Taucltau", hist_mode="average")
plot_whitecap_scatter([np.cov(w.tau_L[:round(w.t_A0 * w.f+1)], L_growth(w), bias=True)[0,1] / (np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) * np.nanmean(L_growth(w))) for w in tqdm(whitecap_all_foam)], [w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"$\widetilde{\sigma}_{L\tau}$", y_label=r"$\mathcal{C}_{L\tau}$", x_log=False, y_log=False, save_label="cltauCov", hist_mode="average")
# residual of the shape factor, sigma_Ltau = C_Ltau + R (sigma_Ltau defined with tau_cb_sigma above, same as the cltauCov line)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [sigma_Ltau(w) - w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"$R_{L\tau}$", x_log=True, y_log=False, save_label="cltauR", hist_mode="average", bins=bins)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.beta for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"$\bar{\beta}$", x_log=True, y_log=False, save_label="BetaC", hist_mode="average", bins=bins)
plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.beta for w in tqdm(whitecap_all_foam)], x_label=r"Crest Length (m)", y_label=r"$\bar{\beta}$", x_log=True, y_log=False, save_label="BetaL", hist_mode="average")
plot_whitecap_scatter([w.beta for w in tqdm(whitecap_all_foam)], [np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) for w in tqdm(whitecap_all_foam)], x_label=r"$\bar{\beta}$", y_label=r"$\bar{\tau}$ (s)", x_log=True, y_log=True, save_label="BetaTau", hist_mode="average")
plot_whitecap_scatter([np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) for w in tqdm(whitecap_all_foam)], [w.beta for w in tqdm(whitecap_all_foam)], y_label=r"$\bar{\beta}$", x_label=r"$\bar{\tau}$ (s)", x_log=True, y_log=True, save_label="TauBeta", hist_mode="average")
plot_whitecap_scatter([w.c_Ltau for w in tqdm(whitecap_all_foam)], [w.beta for w in tqdm(whitecap_all_foam)], x_label=r"$\mathcal{C}_{L\tau}$", y_label=r"$\bar{\beta}$", x_log=False, y_log=False, save_label="Betacltau", hist_mode="average")

plot_whitecap_scatter([w.t_A0 for w in tqdm(whitecap_all_foam)], [w.beta for w in tqdm(whitecap_all_foam)], x_label=r"$t_{A_0}$ [s]", y_label=r"$\bar{\beta}$", x_log=False, y_log=False, save_label="Ta0Beta", hist_mode="average")
plot_whitecap_scatter([w.t_A0 for w in tqdm(whitecap_all_foam)], [w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"$t_{A_0}$ [s]", y_label=r"$\mathcal{C}_{L\tau}$", x_log=False, y_log=False, save_label="Ta0cltau", hist_mode="average")
plot_whitecap_scatter([w.t_A0 for w in tqdm(whitecap_all_foam)], [w.beta for w in tqdm(whitecap_all_foam)], x_label=r"$t_{A_0}$ [s]", y_label=r"$\bar{\beta}$", x_log=True, y_log=True, save_label="Ta0Beta_ll", hist_mode="average")
plot_whitecap_scatter([w.t_A0 for w in tqdm(whitecap_all_foam)], [w.c_Ltau for w in tqdm(whitecap_all_foam)], x_label=r"$t_{A_0}$ [s]", y_label=r"Shape Factor $\mathcal{C}_{L\tau}$", x_log=True, y_log=False, save_label="Ta0cltau_l", hist_mode="average")
plot_whitecap_scatter([w.beta for w in tqdm(whitecap_all_foam)], [w.t_A0 for w in tqdm(whitecap_all_foam)], y_label=r"$t_{A_0}$ [s]", x_label=r"$\bar{\beta}$", x_log=False, y_log=False, save_label="BetaTa0", hist_mode="average")
plot_whitecap_scatter([w.c_Ltau for w in tqdm(whitecap_all_foam)], [w.t_A0 for w in tqdm(whitecap_all_foam)], y_label=r"$t_{A_0}$ [s]", x_label=r"$\mathcal{C}_{L\tau}$", x_log=False, y_log=False, save_label="cltauTa0", hist_mode="average")
plot_whitecap_scatter([w.beta for w in tqdm(whitecap_all_foam)], [w.t_A0 for w in tqdm(whitecap_all_foam)], y_label=r"$t_{A_0}$ [s]", x_label=r"$\bar{\beta}$", x_log=True, y_log=True, save_label="BetaTa0_ll", hist_mode="average")
plot_whitecap_scatter([w.c_Ltau for w in tqdm(whitecap_all_foam)], [w.t_A0 for w in tqdm(whitecap_all_foam)], y_label=r"$t_{A_0}$ [s]", x_label=r"$\mathcal{C}_{L\tau}$", x_log=False, y_log=True, save_label="cltauTa0_l", hist_mode="average")

# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_2D(ax, [w.velocity_modified for w in whitecap_all_foam], [np.cov(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)], w.crest_length_proj[:round(w.t_A0 * w.f+1)], bias=True)[0,1] / (np.nanmean(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)]) * np.nanmean(w.crest_length_proj[:round(w.t_A0 * w.f+1)])) for w in tqdm(whitecap_all_foam)], x_label="Breaking Velocity (m/s)", y_label=r"$\int_0^1 \frac{c'L'}{\bar{c}\bar{L}} d(t/t_{A_0})$",color=colors[0], x_margin=True, y_margin=True, if_save=True)
# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_2D(ax, [w.velocity_modified for w in whitecap_all_foam], [np.cov(w.tau_L[:round(w.t_A0 * w.f+1)], w.crest_length_proj[:round(w.t_A0 * w.f+1)], bias=True)[0,1] / (np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) * np.nanmean(w.crest_length_proj[:round(w.t_A0 * w.f+1)])) for w in tqdm(whitecap_all_foam)], x_label="Breaking Velocity (m/s)", y_label=r"$\int_0^1 \frac{\tau'L'}{\bar{\tau}\bar{L}} d(t/t_{A_0})$", x_margin=True, y_margin=True, color=colors[0], if_save=True)
# ax = plt.figure(figsize=(12, 9)).add_subplot(111)
# plot_whitecap_PDF_2D(ax, [w.velocity_modified for w in whitecap_all_foam], [np.cov(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)], w.tau_L[:round(w.t_A0 * w.f+1)], bias=True)[0,1] / (np.nanmean(w.velocity_modified_TS[:round(w.t_A0 * w.f+1)]) * np.mean(w.tau_L[:round(w.t_A0 * w.f+1)])) for w in tqdm(whitecap_all_foam)], x_label="Breaking Velocity (m/s)", y_label=r"$\int_0^1 \frac{c'\tau'}{\bar{c}\bar{\tau}} d(t/t_{A_0})$", x_margin=True, y_margin=True, color=colors[0], if_save=True)
# plot_whitecap_scatter([w.crest_length_mean * w.t_A0 for w in whitecap_all_foam], [np.mean(w.tau_L[:round(w.t_A0 * w.f+1)]) for w in tqdm(whitecap_all_foam)], x_label="Crest Length (m) * Duration Time (s)", y_label=r"Mean $\tau$ (s)", x_log=True, y_log=True, if_fit=True, save_label="Ltau")

# # ----------(6) Sanity Check -----------
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.t_A0 for w in tqdm(whitecap_all_foam)], name=r"Breaking Duration (s)", color=colors[2], if_save=True, if_x_log=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.tau_growth for w in tqdm(whitecap_all_foam)], name=r"Tau Growth (s)", color=colors[2], if_save=True, if_x_log=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.A0 for w in tqdm(whitecap_all_foam)], name=r"Maximum Area (m^2)", color=colors[2], if_save=True, if_x_log=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.tau_decay for w in tqdm(whitecap_all_foam)], name=r"Tau Decay (s)", color=colors[2], if_save=True, if_x_log=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.tau_degas for w in tqdm(whitecap_all_foam)], name=r"Tau Degas (s)", color=colors[2], if_save=True, if_x_log=True)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, [w.E for w in tqdm(whitecap_all_foam)], name=r"Energy (J)", color=colors[2], if_save=True, if_x_log=True)
plot_whitecap_scatter([w.tau_L_w for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam], x_label=r"Mean $\tau$ (s)", y_label=r"Duration Time (s)", x_log=True, y_log=True, if_fit=True, save_label="tau_vs_tA0")
plot_whitecap_scatter([w.A0 for w in whitecap_all_foam], [w.tau_growth for w in whitecap_all_foam], x_label=r"Maximum Area (m^2)", y_label=r"Tau Growth (s)", x_log=True, y_log=True, hist_mode="average", save_label="A0_vs_Tg")
plot_whitecap_scatter([w.A0 for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam], x_label=r"Maximum Area (m^2)", y_label=r"Duration Time (s)", x_log=True, y_log=True, hist_mode="average", save_label="A0_vs_tA0")
plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], [w.t_A0 for w in whitecap_all_foam], x_label="Crest Length (m)", y_label=r"Duration Time (s)", x_log=True, y_log=True, hist_mode="average", save_label="LT")
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], [w.A0 for w in whitecap_all_foam], color=[np.log10(w.t_A0 + 1) for w in tqdm(whitecap_all_foam)], x_label=r"Breaking Velocity (m/s)", y_label=r"Maximum Area (m^2)", color_label=r"$\log_{10}(t_{A_0} + 1)$", x_log=True, y_log=True, hist_mode="average", save_label="A0_vs_v", bins=bins)
plot_whitecap_energy_CDF([w.A0 for w in whitecap_all_foam],[w.E for w in whitecap_all_foam], name="Energy", x_log=True, normalize=True, x_name="Area", x_label=r"Maximum Area (m$^2$)", save_label="A0_vs_cumE")
plot_whitecap_energy_CDF([w.velocity_modified for w in whitecap_all_foam],[w.E for w in whitecap_all_foam], name="Energy", x_log=True, normalize=True, x_name="Breaking Velocity", x_label=r"Breaking Velocity (m s$^{-1}$)", save_label="cb_vs_cumE")
plot_whitecap_energy_CDF([w.velocity_modified for w in whitecap_all_foam],[w.A0 for w in whitecap_all_foam], name="Area", x_log=True, normalize=True, x_name="Breaking Velocity", x_label=r"Breaking Velocity (m s$^{-1}$)", save_label="cb_vs_cumA")

# # ----------(7) Breaking strength b -----------
B_YLIM = (1e-5, 1e-1)   # common y range of every figure with b on the y axis
# b = E g / (rho c^5 L t_A0), see breaking_strength(). The scatter clouds are the
# per-event b; the line on the right-hand axis is the mean b per x-bin.
# The b PDF is saved per acquisition (if_save=True writes
# {root_dir}/whitecap_stat_PDF_1D_Breaking_Strength_b.mat); W_PDF_assembly.py
# already registers 'Breaking_Strength_b', so running W_stat once per
# acquisition gives the per-acquisition overlay of the b PDF.
b_all = np.array([w.b for w in tqdm(whitecap_all_foam)])
print(f"b: n={np.isfinite(b_all).sum()}, median={np.nanmedian(b_all):.2e}, "
      f"Lambda-weighted mean={np.nansum([bi * w.crest_length_mean * w.t_A0 for bi, w in zip(b_all, whitecap_all_foam)]) / np.nansum([w.crest_length_mean * w.t_A0 for w in whitecap_all_foam]):.2e}")
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, b_all, name=r"Breaking Strength b [-]", color=colors[2], if_save=True, if_x_log=True, x_lim=(1e-5, 1e-1), if_log_density=True)
plot_whitecap_scatter([w.A0 for w in whitecap_all_foam], b_all, x_label=r"Maximum Area (m$^2$)", y_label=r"$b$ [-]", x_log=True, y_log=True, hist_mode="average", save_label="A0_vs_b", y_lim=B_YLIM)
plot_whitecap_scatter([w.t_A0 for w in whitecap_all_foam], b_all, x_label=r"$t_{A_0}$ (s)", y_label=r"$b$ [-]", x_log=True, y_log=True, hist_mode="average", save_label="tA0_vs_b", y_lim=B_YLIM)
plot_whitecap_scatter([w.crest_length_mean for w in whitecap_all_foam], b_all, x_label=r"Crest Length (m)", y_label=r"$b$ [-]", x_log=True, y_log=True, hist_mode="average", save_label="L_vs_b", y_lim=B_YLIM)
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], b_all, x_label=r"Breaking Velocity (m/s)", y_label=r"$b$ [-]", x_log=True, y_log=True, hist_mode="average", save_label="c_vs_b", bins=bins, y_lim=B_YLIM)

# ----------(8) Wave-front slope S_wf -----------
# raw elevation profile at breaking onset, NOT the HHT steepness. S_wf = per line
# max(crest-to-trough, mwl), averaged over lines; the cache holds both methods.
SWF = whitecap_wavefront_slopes(whitecap_all_foam, post_folder.replace('AWDAT/post_processing_Z/', 'wassncplot'),
                                L_p, cache_path=f'{root_dir}/S_wf_cache.npz')
S_wf = SWF['max']
c_win = np.array([w.velocity_modified_TS[0] if len(w.velocity_modified_TS) > 0 else np.nan for w in whitecap_all_foam], dtype=float)
print(f"S_wf: measured {np.isfinite(S_wf).sum()}/{len(S_wf)} whitecaps; median max {np.nanmedian(S_wf):.3f}, "
      f"trough {np.nanmedian(SWF['trough']):.3f}, mwl {np.nanmedian(SWF['mwl']):.3f}; "
      f"lines: {int(np.nansum(SWF['n_max']))} usable of {int(np.nansum(SWF['n_lines']))}")
SWF_LABEL = r"$S_{wf} = \max(\pi a_b/\lambda_b,\ \pi a'/2L')$ [-]"
plot_whitecap_scatter(S_wf, b_all, x_label=SWF_LABEL, y_label=r"$b$ [-]", x_log=True, y_log=True, hist_mode="average", save_label="Swf_vs_b", y_lim=B_YLIM)
plot_whitecap_scatter(c_win, S_wf, x_label=r"$c_{w,in}$ (m/s)", y_label=SWF_LABEL, x_log=True, y_log=True, hist_mode="average", save_label="CwinSwf", bins=bins)
# S_wf vs the breaking speed c used in c_vs_b (velocity_modified); CwinSwf above uses the onset speed
plot_whitecap_scatter([w.velocity_modified for w in whitecap_all_foam], S_wf, x_label=r"Breaking Velocity (m/s)", y_label=SWF_LABEL, x_log=True, y_log=True, hist_mode="average", save_label="c_vs_Swf", bins=bins)
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
plot_whitecap_PDF_1D(ax, S_wf, name=r"Wave-front Slope S_wf [-]", color=colors[0], if_save=True, if_x_log=True, if_log_density=True)
# the two methods and their per-line max on one axis
ax = plt.figure(figsize=(12, 9)).add_subplot(111)
for key, lab, col in (('trough', 'crest-to-trough', colors[1]), ('mwl', 'mwl', colors[2]), ('max', 'max', colors[0])):
    plot_whitecap_PDF_1D(ax, SWF[key], name=rf"S_wf {lab}", color=col, if_save=False, if_save_mat=(key != 'max'), if_x_log=True, if_log_density=True, x_lim=(1e-2, 1))
ax.set_xlabel(r"$S_{wf}$ [-]", fontsize=24); ax.set_ylabel("PDF per decade", fontsize=24)
ax.figure.savefig(f'{root_dir}/whitecap_stat_PDF_1D_Swf_methods.png', dpi=600, bbox_inches='tight')

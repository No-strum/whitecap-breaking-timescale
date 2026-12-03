"""
Real-whitecap counterpart to breaking_shape.py (concave vs convex examples).

The layout mirrors the schematic figure so the two can be stacked in the
paper: one column per example, the four selected growth-phase frames in a
2x2 block on top, in their original image orientation, and the measured
crest length L(t) underneath (with the time-averaged crest length
annotated). Frame times
and boundary colours use normalised time t/t_A0 with the same jet colormap as
the schematic, and a single colourbar is shared by both examples.
"""

import os
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from figure_panel_frames import frame_panels

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import load_mat


########### Configuration ###########
USE_PAPER_EXAMPLES = True
output_folder = 'W_stat/acq_data/breaking_shape_examples'
if USE_PAPER_EXAMPLES:
    root_folder = (
        'W:/WASS/IC_WASS_AAT/4th_Drive_20220207-to-20220318/'
        'AA_2022-03-18_10-18-35_12Hz/'
    )
    EXAMPLES = [
        (7268, 'a', 'Concave', 'tab:green'),
        (24060, 'b', 'Convex', 'tab:red'),
    ]
    output_stem = os.path.join(output_folder, 'breaking_shape_examples')
else:
    # Diagnostic pair behind the isolated (0.59, 0.61) C_Ltau bin.
    root_folder = (
        'W:/WASS/IC_WASS_AAT/3rd_Drive_20211115-to-20220105/'
        'AA_2021-12-08_08-00-00_12Hz/'
    )
    EXAMPLES = [
        (3048, 'a', 'Isolated-bin', 'tab:green'),
        (23500, 'b', 'Isolated-bin', 'tab:red'),
    ]
    output_stem = os.path.join(output_folder, 'cltauCov_isolated_bin_examples')

mat1 = root_folder + 'AWDAT/post_processing_Z/WC_vars_all_foam_reattached.mat'
display_image_folder = root_folder + 'undistorted'

EDGE = 12
CROP_ASPECT = 1.8          # width / height shared by every crop so frames line up
FRAME_GRID = (2, 2)        # (rows, cols) of the frame block above each L(t) panel
# None:          keep the original image orientation
# 'propagation': rotate so the centroid displacement over the growth phase
#                points up (crest horizontal, as in the schematic)
# 'crest':       rotate so the principal axis of the final boundary is vertical
ORIENT_BY = None
STRETCH = (1, 99.5)
GAMMA = 0.6
FRAME_RATE = 12
N_FRAMES = 4
FRAME_TAGS = ['i', 'ii', 'iii', 'iv']
SOA_COLOR = 'white'
CMAP_T = cm.jet
STROKE = [pe.withStroke(linewidth=3.2, foreground='black', alpha=0.55)]

# Same typography as breaking_shape.py so the two figures match in the paper.
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 20,
    'axes.linewidth': 1.0,
    'axes.titlesize': 28,
    'axes.labelsize': 24,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
})


def fit_box_to_aspect(min_c, min_r, max_c, max_r, aspect):
    """Grow a [min_c:max_c] x [min_r:max_r] box to the target aspect.

    Only the shorter side is extended (never cropped) and the box stays
    centred on the original footprint.
    """
    width = max_c - min_c
    height = max_r - min_r
    if width / height < aspect:
        new_width = int(np.ceil(height * aspect))
        min_c -= (new_width - width) // 2
        max_c = min_c + new_width
    else:
        new_height = int(np.ceil(width / aspect))
        min_r -= (new_height - height) // 2
        max_r = min_r + new_height
    return min_c, min_r, max_c, max_r


def rotation_to_vertical(whitecap, i_A0):
    """2x2 matrix (image coords, y down) that turns the whitecap upright."""
    first = np.asarray(whitecap.pos[1], dtype=float)
    last = np.asarray(whitecap.pos[i_A0 + 1], dtype=float)
    if ORIENT_BY is None:
        return np.eye(2)
    if ORIENT_BY == 'propagation':
        v = np.nanmean(last, axis=0) - np.nanmean(first, axis=0)
        if not np.all(np.isfinite(v)) or np.hypot(*v) < 1e-6:
            raise ValueError('Cannot determine propagation direction')
        phi = np.arctan2(v[1], v[0])
        alpha = -np.pi / 2 - phi          # map v onto (0, -1): upward on screen
    elif ORIENT_BY == 'crest':
        pts = last[np.all(np.isfinite(last), axis=1)]
        _, vecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
        u = vecs[:, -1]                    # principal axis
        alpha = -np.pi / 2 - np.arctan2(u[1], u[0])
    else:
        raise ValueError(f'Unknown ORIENT_BY: {ORIENT_BY}')
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s], [s, c]])


def time_label(i, i_A0):
    """Frame time as a multiple of t_A0, e.g. 't = 0.33 t_A0'."""
    if i == 0:
        return '$t = 0$'
    if i == i_A0:
        return '$t = t_{A_0}$'
    return rf'$t = {i / i_A0:.2f}\,t_{{A_0}}$'


def transform_points(points, rot, shift):
    """Apply the crop transform to an Nx2 array (nan dividers preserved)."""
    return np.asarray(points, dtype=float) @ rot.T + shift


def prepare_example(whitecap, letter, shape_label, color):
    """Load the crops, crest-length series and geometry for one example."""
    ID = int(whitecap.id)
    if not np.isclose(whitecap.f, FRAME_RATE):
        raise ValueError(f'Expected {FRAME_RATE} Hz, got {whitecap.f}')

    i_A0 = round(whitecap.t_A0 * whitecap.f)
    if i_A0 < N_FRAMES - 1:
        raise ValueError(f'At least {N_FRAMES} growth-phase frames are required')

    growth_idx = np.arange(i_A0 + 1)
    frame_indices = np.rint(np.linspace(0, i_A0, N_FRAMES)).astype(int)
    beta = float(whitecap.beta)
    C_Ltau = float(whitecap.c_Ltau)

    # crest length L(t) over the growth phase, same series used by c_Ltau
    cl = (whitecap.crest_length_proj if len(whitecap.crest_length_proj) > 0
          else whitecap.crest_length)
    L_t = np.asarray(cl[:i_A0 + 1], dtype=float)
    t = growth_idx / FRAME_RATE
    mean_L = np.nanmean(L_t)

    print(
        f'Whitecap {ID} ({shape_label}): '
        f't_A0={whitecap.t_A0:.3f} s, beta={beta:.3f}, '
        f'C_Ltau={C_Ltau:.3f}, mean_L={mean_L:.3f} m'
    )

    # Optionally rotate the scene (ORIENT_BY), then take a rectangular crop
    # around the footprint (boundaries + sweep-out) padded to CROP_ASPECT.
    rot = rotation_to_vertical(whitecap, i_A0)
    footprint = np.vstack(
        [np.asarray(whitecap.pos[i + 1], dtype=float) for i in growth_idx]
        + [np.asarray(whitecap.SOA_px[i], dtype=float) for i in frame_indices]
    ) @ rot.T
    min_c, min_r = np.floor(np.nanmin(footprint, axis=0)).astype(int) - EDGE
    max_c, max_r = np.ceil(np.nanmax(footprint, axis=0)).astype(int) + EDGE
    min_c, min_r, max_c, max_r = fit_box_to_aspect(
        min_c, min_r, max_c, max_r, CROP_ASPECT
    )
    shift = -np.array([min_c, min_r], dtype=float)   # crop origin -> (0, 0)
    warp = np.hstack([rot, shift[:, None]])
    crop_size = (max_c - min_c, max_r - min_r)       # (width, height)

    crops = []
    for i in growth_idx:
        path = os.path.join(
            display_image_folder,
            f'{i + whitecap.start_frame - 1:08d}.png'
        )
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f'Could not read image: {path}')
        crops.append(cv2.warpAffine(
            image, warp, crop_size,
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=int(np.median(image)),
        ))

    lo, hi = np.percentile(np.stack(crops), STRETCH)
    if hi <= lo:
        raise ValueError('Crop has no usable intensity range')

    return {
        'id': ID,
        'letter': letter,
        'label': shape_label,
        'color': color,
        'whitecap': whitecap,
        'frame_indices': frame_indices,
        'crops': crops,
        'rot': rot,
        'shift': shift,
        'lo': lo,
        'hi': hi,
        't': t,
        'L_t': L_t,
        'mean_L': mean_L,
        't_A0': float(whitecap.t_A0),
        'beta': beta,
        'C_Ltau': C_Ltau,
    }


def draw_crest_length(ax, data, norm_s):
    """Bottom row: measured L(t) against normalised time t/t_A0."""
    L_t = data['L_t']
    t_A0 = data['t_A0']
    s = data['t'] / t_A0                     # normalised time, 0 .. 1
    frame_indices = data['frame_indices']

    ax.plot(s, L_t, color=data['color'], lw=3.0, marker='o', ms=6, zorder=3)
    ax.axhline(data['mean_L'], color='k', ls='--', lw=1.8)
    ax.text(
        0.97, data['mean_L'], rf"$\bar L$={data['mean_L']:.2f} m",
        ha='right', va='bottom', fontsize=18,
        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85),
    )
    # Mark the four frames shown above, coloured like their boundaries.
    ax.scatter(
        s[frame_indices], L_t[frame_indices],
        c=CMAP_T(norm_s(s[frame_indices])),
        s=170, edgecolors='k', linewidths=1.2, zorder=5,
    )
    for tag, i in zip(FRAME_TAGS, frame_indices):
        ax.annotate(
            f'({tag})', (s[i], L_t[i]),
            xytext=(0, 12), textcoords='offset points',
            ha='center', va='bottom', fontsize=18,
            bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85),
        )

    ax.set_xlim(-0.02, 1.04)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1])
    ax.set_xticklabels(['0', '1/3', '2/3', '1'])
    ax.set_ylim(0, np.nanmax(L_t) * 1.35)
    ax.set_xlabel(rf'Normalised time $t / t_{{A_0}}$  ($t_{{A_0}}$ = {t_A0:.2f} s)')
    ax.set_ylabel('$L(t)$ (m)')
    ax.spines[['top', 'right']].set_visible(False)


def draw_frames(fig, outer_slot, data, norm_s):
    """Top row: the four selected frames laid out on FRAME_GRID."""
    n_rows, n_cols = FRAME_GRID
    inner = outer_slot.subgridspec(n_rows, n_cols, hspace=0.22, wspace=0.04)
    whitecap = data['whitecap']
    rot, shift = data['rot'], data['shift']
    i_A0 = data['frame_indices'][-1]
    lo = data['lo']
    hi = data['hi']
    t_A0 = data['t_A0']

    axes = []
    for k, (tag, i) in enumerate(zip(FRAME_TAGS, data['frame_indices'])):
        ax = fig.add_subplot(inner[k // n_cols, k % n_cols])
        axes.append(ax)

        crop = data['crops'][i]
        shown = np.clip((crop.astype(float) - lo) / (hi - lo), 0, 1) ** GAMMA
        ax.imshow(shown, cmap='gray', vmin=0, vmax=1, interpolation='nearest')

        sweep_out = transform_points(whitecap.SOA_px[i], rot, shift)
        ax.plot(
            sweep_out[:, 0], sweep_out[:, 1], color=SOA_COLOR, lw=1.5,
            linestyle='--', path_effects=STROKE
        )
        boundary = transform_points(whitecap.pos[i + 1], rot, shift)
        ax.plot(
            boundary[:, 0], boundary[:, 1],
            color=CMAP_T(norm_s(i / FRAME_RATE / t_A0)), lw=1.8,
            solid_capstyle='round', path_effects=STROKE
        )

        ax.set_title(f'({tag})  {time_label(i, i_A0)}', fontsize=20, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_edgecolor('0.35')
    return axes


########### Load requested whitecaps ###########
os.makedirs(output_folder, exist_ok=True)
requested_ids = {ID for ID, *_ in EXAMPLES}
whitecaps = load_mat.read_mat_file(
    mat1,
    labels={ID: 1 for ID in requested_ids},
)
whitecaps_by_id = {int(whitecap.id): whitecap for whitecap in whitecaps}

missing_ids = requested_ids - set(whitecaps_by_id)
if missing_ids:
    raise RuntimeError(f'Could not find requested whitecap IDs: {sorted(missing_ids)}')

examples = [
    prepare_example(whitecaps_by_id[ID], letter, shape_label, color)
    for ID, letter, shape_label, color in EXAMPLES
]

########### Figure: frames on top, L(t) below, shared colourbar ###########
norm_s = mcolors.Normalize(vmin=0, vmax=1)   # normalised time t / t_A0

fig = plt.figure(figsize=(20, 10.5))
gs = fig.add_gridspec(
    2, len(examples), height_ratios=[2.0, 1.0],
    left=0.07, right=0.90, bottom=0.15, top=0.88,
    hspace=0.35, wspace=0.22,
)
crest_axes = [fig.add_subplot(gs[1, k]) for k in range(len(examples))]
frame_axes = []
panel_titles = []
panel_letters = []
# panel letters column by column: frames then L(t), (a)-(d); the schematic continues with (e)-(j)
letters = 'abcdefgh'
for k, data in enumerate(examples):
    draw_crest_length(crest_axes[k], data, norm_s)
    frame_axes.append(draw_frames(fig, gs[0, k], data, norm_s))
    column_box = gs[0, k].get_position(fig)
    panel_titles.append(fig.text(
        (column_box.x0 + column_box.x1) / 2, 0.97,
        f"{data['label']} whitecap example",
        ha='center', va='top', fontsize=28,
    ))
    panel_letters.append((
        fig.text(column_box.x0, 0.97, f'({letters[2 * k]})', ha='left', va='top', fontsize=28),
        crest_axes[k].text(-0.12, 1.04, f'({letters[2 * k + 1]})', transform=crest_axes[k].transAxes,
                           ha='left', va='bottom', fontsize=28),
    ))

legend_handles = [
    Line2D([0], [0], color=SOA_COLOR, lw=1.5, linestyle='--',
           path_effects=STROKE, label='Swept-out area'),
]

# colourbar spanning the frame block, like the schematic. The frame axes are
# aspect-locked, so draw first to get their final extent.
fig.canvas.draw()
frame_boxes = [ax.get_position() for axes in frame_axes for ax in axes]
y0 = min(box.y0 for box in frame_boxes)
y1 = max(box.y1 for box in frame_boxes)
panel_legends = []
for axes in frame_axes:
    boxes = [ax.get_position() for ax in axes]
    center = (min(box.x0 for box in boxes) + max(box.x1 for box in boxes)) / 2
    panel_legends.append(fig.legend(
        handles=legend_handles, loc='upper center',
        bbox_to_anchor=(center, y0 - 0.012), fontsize=20,
        frameon=False, borderaxespad=0,
    ))
cbar_ax = fig.add_axes([0.925, y0, 0.02, y1 - y0])
sm = cm.ScalarMappable(cmap=CMAP_T, norm=norm_s)
cbar = fig.colorbar(sm, cax=cbar_ax, ticks=[0, 1 / 3, 2 / 3, 1])
cbar.ax.set_yticklabels(['0', '1/3', '2/3', '1'])
cbar.set_label(r'Normalised time $t / t_{A_0}$', fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar.outline.set_linewidth(0.6)

frame_panels(fig, [
    [*frames, crest, title, legend, *letter_texts]
    for frames, crest, title, legend, letter_texts in
    zip(frame_axes, crest_axes, panel_titles, panel_legends, panel_letters)
])

try:
    fig.savefig(output_stem + '.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(output_stem + '.pdf', bbox_inches='tight', facecolor='white')
finally:
    plt.close(fig)

print(f'Saved figure to {output_stem}.png / .pdf')

import os
import warnings
import numpy as np
import cv2
import math
import h5py
from functools import lru_cache
from tqdm import tqdm
from scipy.io import loadmat
from scipy.stats import gaussian_kde
from scipy.signal import hilbert as sp_hilbert
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

_kde_cache_v = {}
_kde_cache_z = {}

def calculate_dire(whitecap, boundary_index, mode="ij"):
    if mode == "ij": # based on the ij coordinate--using vel
        v = whitecap.leading_edge_velocity[boundary_index + 1]
        leading_edge_velocity = np.array(v)
        # remove nan values
        leading_edge_velocity = leading_edge_velocity[~np.isnan(leading_edge_velocity).any(axis=1)]
    if mode == "xyz": # based on the xyz coordinate--using cb_OF_xyz
        leading_edge_indice = whitecap.leading_edge_indice[boundary_index + 1]
        leading_edge_indice = np.array(leading_edge_indice)
        # check if indice is all nan
        if np.all(np.isnan(leading_edge_indice)):
            return np.array([]), np.array([])
        v = whitecap.cb_OF_xyz[boundary_index + 1]
        leading_edge_velocity = np.array(v)[leading_edge_indice == 1]
        # remove all 0 row because leading_edge_indice is pixel-based but now we are in true world coordinates
        leading_edge_velocity = leading_edge_velocity[~np.all(leading_edge_velocity == 0, axis=1)]
    
    # Original leading edge result
    check = v[whitecap.cb_OF_ori[boundary_index + 1] == 1]
    magnitudes_ori = np.linalg.norm(check, axis=1)
    # angles_deg_ori = np.degrees(np.arctan2(check[:, 1], check[:, 0]))  # range: [-180, 180]
    # mean_v_ori = np.mean(check[:, 0]), np.mean(check[:, 1])
    # mean_v_direction_ori = np.degrees(np.arctan2(mean_v_ori[1], mean_v_ori[0]))  # range: [-180, 180]

    # mean velocity direction -- only 1-2 degrees difference
    # mean_v = np.mean(leading_edge_velocity[:, 0]), np.mean(leading_edge_velocity[:, 1])
    # mean_v_direction = np.degrees(np.arctan2(mean_v[1], mean_v[0]))  # range: [-180, 180]
    
    angles_rad = np.arctan2(leading_edge_velocity[:, 1], leading_edge_velocity[:, 0])  # range: [-π, π], use 1,0 to keep consistent with the ori method
    magnitudes = np.linalg.norm(leading_edge_velocity, axis=1)
    angles_deg = np.degrees(angles_rad)  # range: [-180, 180]
    if len(magnitudes) == 0 or len(angles_deg) == 0:
        magnitudes = magnitudes_ori
        angles_deg = np.degrees(np.arctan2(check[:, 1], check[:, 0]))  # range: [-180, 180]
    if mode == "xyz": 
        angles_deg_world = angles_deg + whitecap.Angle_camera2north  # range: [-135, 225], notice that (-1%360)-180=179, but we want -1 to be -1 or 359, so trying to avoid -180 here
        angles_deg_world = np.where(angles_deg_world > 180, angles_deg_world - 360, angles_deg_world)# range: [-180, 180]
    else:
        angles_deg_world = angles_deg
    
    return angles_deg_world, magnitudes
def calculate_hist_inside_boundry(image_folder, whitecap, boundary_index, mask_vis=False):
    image_path = os.path.join(image_folder, f'{boundary_index + whitecap.start_frame - 1:08d}.png')
    image = cached_imread(image_path)
    mask = np.zeros_like(image, dtype=np.uint8)
    blobs = split_blobs(whitecap.boundary[boundary_index])
    for i, blob in enumerate(blobs):
        blob = np.array(blob).reshape((-1, 1, 2))
        blob = np.asarray(blob, dtype=np.int32)
        cv2.fillPoly(mask, [blob], 255)
    hole_blobs = split_blobs(whitecap.hole_boundary[boundary_index])
    for i, blob in enumerate(hole_blobs):
        blob = np.array(blob).reshape((-1, 1, 2))
        blob = np.asarray(blob, dtype=np.int32)
        cv2.fillPoly(mask, [blob], 0)
    if mask_vis:
        cv2.imshow("Mask", cv2.resize(mask, None, fx=0.5, fy=0.5))
        cv2.waitKey(1)
    masked_pixels = image[mask == 255]
    hist = cv2.calcHist([masked_pixels], [0], None, [256], [0, 256]).flatten()
    return hist
def calculate_elevations_temporal(xyz_folder, whitecap):
    zs = []
    for i in tqdm(range(whitecap.end_frame - whitecap.start_frame - 2), position=1, leave=False):
        file_path = os.path.join(xyz_folder, f'{i + whitecap.start_frame - 1:08d}.mat')
        xyz = load_mat_file(file_path)
        mask = xyz_mask(xyz)
        xyz[:, ~mask] = np.nan  # set invalid points to NaN
        leading_edge_indice = np.array(whitecap.leading_edge_indice[i + 1])
        if np.all(np.isnan(leading_edge_indice)): # usually encounter the first 2 nans
            zs.append([])
            continue
        pos = whitecap.pos[i + 1]
        points_shift = np.array(pos)
        leading_edge = np.array(points_shift[leading_edge_indice == 1])
        leading_edge = leading_edge[~np.isnan(leading_edge).any(axis=1)]
        z = xyz[2, leading_edge[:, 0].astype(np.int32), leading_edge[:, 1].astype(np.int32)]
        zs.append(z)
    return zs
def calculate_elevations_spatial(xyz_folder, whitecap, dilate_range_factor=0.25):
    # Calculate mean elevation in the first frame and t_A0 frame
    # the larger the dilate_range_factor is, the more sensitive the spatial detection is
    # SUGEEST: 0.1 <= dilate_range_factor <= 1
    zs = []
    for idx in tqdm(range(0, len(whitecap.boundary))):
        file_path = os.path.join(xyz_folder, f'{idx + whitecap.start_frame - 1:08d}.mat')
        xyz = load_mat_file(file_path)
        mask = xyz_mask(xyz)
        xyz[:, ~mask] = np.nan  # set invalid points to NaN
        
        mask = np.zeros((xyz.shape[1], xyz.shape[2]), dtype=np.uint8)
        blobs = split_blobs(whitecap.boundary[idx])
        for blob in blobs:
            blob_switched = blob[:, [1, 0]] # cv coordinates, which is (y, x)
            blob_switched = np.array(blob_switched).reshape((-1, 1, 2))
            blob_switched = np.asarray(blob_switched, dtype=np.int32)
            cv2.fillPoly(mask, [blob_switched], 1) 
            
        area = np.sum(mask)
        kernel_size = round(np.clip(round(np.sqrt(area) * dilate_range_factor) * 2 + 1, 5, 51))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)
        z = xyz[2]
        z_blob = z[mask == 1]
        mean_z = np.nanmean(z[mask_dilated == 1])

        zs.append(np.nanmean(z_blob - mean_z)) 
    return zs
def _calculate_elevations_line_pixel_legacy(xyz_folder, whitecap, boundary_index=0, samples_per_line=1000):
    """
    LEGACY (before 2026-11-17), kept only to compare with calculate_elevations_line.
    It takes the WORLD angle of the first centroid step but draws the line with
    that angle in PIXEL space (+-samples_per_line px), so the world direction of
    the line is off (median 16 deg, p90 41 deg over AA_2021-11-23) and its length
    in metres depends on the distance from the cameras.

    Return elevations for multiple equal-length lines that pass through the whitecap front
    and are aligned with the whitecap mean velocity direction. All calculations use the
    initial frame of the whitecap (whitecap.start_frame).

    Returns:
        elevations: ndarray of shape (n_lines, samples_per_line) with interpolated Z values.
                    Out-of-bounds samples are NaN.
        xs_lines, ys_lines: coordinate arrays of shape (n_lines, samples_per_line) for debug/plotting.
    """
    pos_idx = boundary_index + 1 if (hasattr(whitecap, "pos") and len(whitecap.pos) > 1) else 0
    velo_idx = boundary_index + 1 if (hasattr(whitecap, "cb_OF_xyz") and len(whitecap.cb_OF_xyz) > 1) else 0
    ori_idx = boundary_index + 1 if (hasattr(whitecap, "cb_OF_ori") and len(whitecap.cb_OF_ori) > 1) else 0
    lead_idx = boundary_index + 1 if (hasattr(whitecap, "leading_edge_indice") and len(whitecap.leading_edge_indice) > 1) else 0

    # load initial xyz (initial frame)
    file_path = os.path.join(xyz_folder, f'{whitecap.start_frame + boundary_index - 1:08d}.mat')
    xyz = load_mat_file(file_path)
    mask = xyz_mask(xyz)
    xyz[:, ~mask] = np.nan  # set invalid points to NaN
    x_grid = xyz[0] 
    y_grid = xyz[1] 
    z_grid = xyz[2] 
    H, W = z_grid.shape

    # get a set of front points (in pixel coordinates [x, y]) - try a few fallbacks
    front_pts = None
    if hasattr(whitecap, "leading_edge_indice") and len(whitecap.leading_edge_indice) > lead_idx and hasattr(whitecap, "pos"):
        try:
            mask = np.array(whitecap.leading_edge_indice[lead_idx]) == 1
            pts = np.array(whitecap.pos[pos_idx])
            front_pts = pts[mask][:, :2]
        except Exception:
            front_pts = None

    # No usable front in this frame: leading_edge_indice is a 1-element NaN
    # placeholder and/or every pos row is NaN (typically a whitecap at the image
    # edge with no valid reconstruction). Return zero lines instead of failing
    # (ids 105911, 148474 used to raise on the mask/pos size mismatch).
    front_pts = np.empty((0, 2)) if front_pts is None else np.array(front_pts, dtype=float).reshape(-1, 2)
    front_pts = front_pts[np.isfinite(front_pts).all(axis=1)]
    if front_pts.shape[0] == 0:
        empty = np.empty((0, samples_per_line + 1))
        return empty, empty.copy(), empty.copy()

    try:
        # fallback: use centroid motion if available
        if hasattr(whitecap, "centroid_xy") and len(whitecap.centroid_xy) > 1:
            cent = np.array(whitecap.centroid_xy)
            mv = cent[1] - cent[0]
            mean_angle_deg = np.degrees(np.arctan2(mv[1], mv[0]))
        else:
            # last resort: principal axis of front points (PCA) to infer direction
            pts_centered = front_pts - np.nanmean(front_pts, axis=0)
            U, S, Vt = np.linalg.svd(pts_centered[np.isfinite(pts_centered).all(axis=1)])
            principal = Vt[0]
            mean_angle_deg = np.degrees(np.arctan2(principal[1], principal[0]))
    except Exception:
        mean_angle_deg = whitecap.cb_OF_dir_EV

    angle_rad = np.deg2rad(mean_angle_deg)
    dir_vec = np.array([np.cos(angle_rad), np.sin(angle_rad)])  # (dx, dy)
    perp_vec = np.array([-dir_vec[1], dir_vec[0]])  # perpendicular across the front
    center_point = np.nanmean(front_pts, axis=0)

    # project front points onto perp to get sampling span
    projs = (front_pts - center_point).dot(perp_vec)
    idx = np.argsort(projs)
    projs = projs[idx]
    front_pts = front_pts[idx]
    n_lines = len(projs)

    half_len = samples_per_line
    # sample coordinates along each line
    t = np.linspace(-half_len, half_len, samples_per_line + 1)

    xs_lines = np.full((n_lines, samples_per_line + 1), np.nan, dtype=float)
    ys_lines = np.full((n_lines, samples_per_line + 1), np.nan, dtype=float)

    for i, p in enumerate(projs):
        # center = center_point + perp_vec * p  # x,y
        center = front_pts[i] 
        # parametric line: center + dir_vec * t
        xs = center[0] + dir_vec[0] * t
        ys = center[1] + dir_vec[1] * t
        xs_lines[i, :] = xs
        ys_lines[i, :] = ys

    # bilinear interpolation with NaN-aware weighting
    def bilinear_interp(z, xs, ys):
        # z: (H, W), xs, ys: 1D arrays (float) -> return 1D array
        xs = np.array(xs)
        ys = np.array(ys)
        out = np.full(xs.shape, np.nan, dtype=float)
        # valid index range for sampling neighbors
        valid = (xs >= 0) & (xs <= H - 1) & (ys >= 0) & (ys <= W - 1)
        if not np.any(valid):
            return out
        xs_v = xs[valid]
        ys_v = ys[valid]
        x0 = np.floor(xs_v).astype(int)
        y0 = np.floor(ys_v).astype(int)
        x1 = x0 + 1
        y1 = y0 + 1
        # clamp neighbors to inside grid
        x1 = np.clip(x1, 0, H - 1)
        y1 = np.clip(y1, 0, W - 1)
        x0 = np.clip(x0, 0, H - 1)
        y0 = np.clip(y0, 0, W - 1)
        dx = xs_v - x0
        dy = ys_v - y0

        z00 = z[x0, y0]
        z10 = z[x1, y0]
        z01 = z[x0, y1]
        z11 = z[x1, y1]

        w00 = (1 - dx) * (1 - dy)
        w10 = dx * (1 - dy)
        w01 = (1 - dx) * dy
        w11 = dx * dy

        # stack and handle NaNs by zeroing weight for NaN neighbors then renormalizing
        vals = np.vstack([z00, z10, z01, z11])  # (4, M)
        wts = np.vstack([w00, w10, w01, w11])  # (4, M)

        nan_mask = ~np.isfinite(vals)
        wts[nan_mask] = 0.0

        w_sum = np.sum(wts, axis=0)
        # where w_sum == 0 -> result stays NaN; else compute weighted average
        with np.errstate(invalid='ignore', divide='ignore'):
            interp = np.sum(vals * wts, axis=0) / w_sum
        out_vals = np.full(xs_v.shape, np.nan)
        good = w_sum > 0
        out_vals[good] = interp[good]
        out[valid] = out_vals
        return out

    elevations = np.full((n_lines, samples_per_line + 1), np.nan, dtype=float)
    x_line = np.full((n_lines, samples_per_line + 1), np.nan, dtype=float)
    y_line = np.full((n_lines, samples_per_line + 1), np.nan, dtype=float)
    for i in range(n_lines):
        elevations[i, :] = bilinear_interp(z_grid, xs_lines[i, :], ys_lines[i, :])
        x_line[i, :] = bilinear_interp(x_grid, xs_lines[i, :], ys_lines[i, :])
        y_line[i, :] = bilinear_interp(y_grid, xs_lines[i, :], ys_lines[i, :])

    return elevations, x_line, y_line


# --------------------------------------------------------------------------- #
#  Elevation lines in world coordinates (2026-11-17)
# --------------------------------------------------------------------------- #
# px_2_3D is the gridding/gridded_filtered.nc surface projected into the image
# (corr 1.00000 at equal frame; raw gridded.nc differs by 63 mm rms), so the
# lines sample that grid directly: same surface, one interpolation, metres.
ELEV_GRID_FILE = 'gridded_filtered.nc'
ELEV_LINE_STEP_M = 0.05      # sample spacing along a line (grid spacing is 0.1017 m)
ELEV_LINE_SPACING_M = 0.5    # one line per this much front length (across the line)


def _elev_grid_path(xyz_folder):
    """<acq>/wassncplot -> <acq>/gridding/gridded_filtered.nc"""
    root = os.path.dirname(os.path.normpath(xyz_folder))
    return os.path.join(root, 'gridding', ELEV_GRID_FILE)


@lru_cache(maxsize=8)
def _elev_grid_axes(grid_path):
    """x (columns) and y (rows) of Z[k, i, j], metres (file stores mm)."""
    with h5py.File(grid_path, 'r') as f:
        xg = np.asarray(f['X_grid'][0, :], float) / 1000.0
        yg = np.asarray(f['Y_grid'][:, 0], float) / 1000.0
    return xg, yg


def _px2world_points(xyz_folder, frame, px):
    """World (x, y) in metres of pixel points px (n, 2) [x, y] at one frame,
    reading only their bounding box of px_2_3D. Invalid pixels -> NaN."""
    px = np.asarray(px, float).reshape(-1, 2)
    out = np.full((len(px), 2), np.nan)
    ok = np.isfinite(px).all(axis=1)
    if not ok.any():
        return out
    path = os.path.join(xyz_folder, f'{frame:08d}.mat')

    def read(P):                                           # (3, W, H), index [:, x, y]
        W, H = P.shape[1], P.shape[2]
        xi = np.clip(np.round(px[ok, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(px[ok, 1]).astype(int), 0, H - 1)
        x0, x1, y0, y1 = xi.min(), xi.max() + 1, yi.min(), yi.max() + 1
        box = np.asarray(P[:, x0:x1, y0:y1], float)
        corners = [float(P[2, 0, 0]), float(P[2, -1, 0]), float(P[2, 0, -1]), float(P[2, -1, -1])]
        return xi, yi, x0, y0, box, corners

    try:
        with h5py.File(path, 'r') as f:                    # v7.3: read only the bounding box
            xi, yi, x0, y0, box, corners = read(f['px_2_3D'])
    except OSError:
        # pre-v7.3 MAT file (AA_2022-06-14_09-08-34_12Hz): no partial read, so
        # load it whole, uncached (one frame is 120 MB), in the same (3, W, H)
        # layout that load_mat_file gives.
        xi, yi, x0, y0, box, corners = read(load_mat_file.__wrapped__(path))
    xyz = box[:, xi - x0, yi - y0].T
    bad = ~np.isfinite(xyz).all(axis=1)
    if corners[0] == corners[1] == corners[2] == corners[3]:  # non-NaN filler (see xyz_mask)
        bad |= xyz[:, 2] == corners[0]
    xyz[bad] = np.nan
    out[ok] = xyz[:, :2]
    return out


def _bilinear_grid(Z, xg, yg, x, y):
    """Bilinear interpolation of Z[i, j] (at x = xg[j], y = yg[i], uniform
    spacing) at points (x, y); NaN neighbours get zero weight and the rest are
    renormalised (same rule as the legacy pixel-space interpolation)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.full(x.shape, np.nan)
    fx = (x - xg[0]) / (xg[1] - xg[0])
    fy = (y - yg[0]) / (yg[1] - yg[0])
    ny, nx = Z.shape
    valid = np.isfinite(fx) & np.isfinite(fy) & (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
    if not valid.any():
        return out
    fx, fy = fx[valid], fy[valid]
    j0 = np.floor(fx).astype(int)
    i0 = np.floor(fy).astype(int)
    j1 = np.minimum(j0 + 1, nx - 1)
    i1 = np.minimum(i0 + 1, ny - 1)
    ax, ay = fx - j0, fy - i0
    vals = np.vstack([Z[i0, j0], Z[i0, j1], Z[i1, j0], Z[i1, j1]])
    wts = np.vstack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay])
    wts[~np.isfinite(vals)] = 0.0
    wsum = wts.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        res = np.nansum(np.where(np.isfinite(vals), vals, 0.0) * wts, axis=0) / wsum
    res[wsum <= 0] = np.nan
    out[valid] = res
    return out


def line_direction_xyz(whitecap, boundary_index=0):
    """Direction (deg, GRID frame = atan2(dy, dx), no Angle_camera2north) of the
    elevation lines of boundary[boundary_index]: the whitecap direction of that
    timestep, dir_modified_TS[boundary_index] (Whitecap.pixelwise_v, world frame)
    minus Angle_camera2north. Falls back to dir_modified when that timestep has
    no value; None if neither exists."""
    d = np.nan
    try:
        ts = np.asarray(whitecap.dir_modified_TS, float).ravel()
        if 0 <= boundary_index < ts.size:
            d = float(ts[boundary_index])
    except Exception:
        pass
    if not np.isfinite(d):
        try:
            d = float(whitecap.dir_modified)
        except Exception:
            d = np.nan
    return d - whitecap.Angle_camera2north if np.isfinite(d) else None


def calculate_elevations_line(xyz_folder, whitecap, boundary_index=0, *, L_p, step_m=None,
                              spacing_m=None):
    """
    Elevation profiles through the whitecap front, built entirely in world
    coordinates (2026-11-17; the pixel-space version is
    _calculate_elevations_line_pixel_legacy).

    1. frame k = start_frame + boundary_index - 1 (the image of boundary[boundary_index]);
    2. front = leading-edge pixels of that boundary (pos[boundary_index + 1] where
       leading_edge_indice == 1), mapped to metres with px_2_3D of frame k;
    3. direction u = line_direction_xyz = dir_modified_TS[boundary_index] (the
       whitecap direction of that timestep) in the grid frame;
    4. one line per spacing_m (ELEV_LINE_SPACING_M) of front, through the median
       front point of each bin across u;
    5. each line p + s u, s = -h .. +h every step_m (0.05 m), h = L_p/2 +
       CREST_AHEAD_TOL, elevation by NaN-aware bilinear interpolation of Z[k]
       of gridding/gridded_filtered.nc.

    L_p (keyword, required): dominant wavelength of the acquisition, 2*pi*cp^2/g (m).

    Returns (elevations, x_line, y_line), each (n_lines, n_samples), metres, the
    sample n_samples // 2 being the front point (s = 0); signed distance along
    the line = s, increasing in the breaking direction. Same layout as before,
    so mean_wavefront_slope / plot_zl are unchanged.
    """
    step_m = ELEV_LINE_STEP_M if step_m is None else float(step_m)
    spacing_m = ELEV_LINE_SPACING_M if spacing_m is None else float(spacing_m)
    half_length_m = _half_window(L_p) + CREST_AHEAD_TOL
    n_half = int(np.ceil(half_length_m / step_m))
    s = np.arange(-n_half, n_half + 1) * step_m
    empty = np.empty((0, s.size))

    k = whitecap.start_frame + boundary_index - 1
    lead_idx = boundary_index + 1
    try:
        flags = np.asarray(whitecap.leading_edge_indice[lead_idx])
        pts = np.asarray(whitecap.pos[lead_idx], float).reshape(-1, 2)
        front_px = pts[flags == 1] if flags.size == len(pts) else np.empty((0, 2))
    except Exception:
        front_px = np.empty((0, 2))
    front_px = front_px[np.isfinite(front_px).all(axis=1)]
    if front_px.shape[0] == 0:
        return empty, empty.copy(), empty.copy()

    front = _px2world_points(xyz_folder, k, front_px)
    front = front[np.isfinite(front).all(axis=1)]
    th = line_direction_xyz(whitecap, boundary_index)
    if front.shape[0] == 0 or th is None or not np.isfinite(th):
        return empty, empty.copy(), empty.copy()
    u = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
    t = np.array([-u[1], u[0]])

    # one line per spacing_m of front, through the median point of each bin across u
    proj = (front - front.mean(axis=0)) @ t
    b = np.floor((proj - proj.min()) / spacing_m).astype(int)
    centres = []
    for bb in np.unique(b):
        m = np.flatnonzero(b == bb)
        centres.append(front[m[np.argmin(np.abs(proj[m] - np.median(proj[m])))]])
    centres = np.array(centres)
    centres = centres[np.argsort((centres - front.mean(axis=0)) @ t)]

    x_line = centres[:, 0:1] + s[None, :] * u[0]
    y_line = centres[:, 1:2] + s[None, :] * u[1]

    grid_path = _elev_grid_path(xyz_folder)
    xg, yg = _elev_grid_axes(grid_path)
    dxg, dyg = xg[1] - xg[0], yg[1] - yg[0]
    jj = (x_line - xg[0]) / dxg
    ii = (y_line - yg[0]) / dyg
    j0 = int(np.clip(np.floor(np.nanmin(jj)) - 1, 0, len(xg) - 1))
    j1 = int(np.clip(np.ceil(np.nanmax(jj)) + 2, 1, len(xg)))
    i0 = int(np.clip(np.floor(np.nanmin(ii)) - 1, 0, len(yg) - 1))
    i1 = int(np.clip(np.ceil(np.nanmax(ii)) + 2, 1, len(yg)))
    if j1 - j0 < 2 or i1 - i0 < 2:
        return empty, empty.copy(), empty.copy()
    with h5py.File(grid_path, 'r') as f:
        Z = np.asarray(f['Z'][k, i0:i1, j0:j1], float) / 1000.0
    elevations = _bilinear_grid(Z, xg[j0:j1], yg[i0:i1], x_line, y_line)
    return elevations, x_line, y_line


def calculate_NED(whitecap):
    centroids = np.array(whitecap.centroid_xy)
    moving = centroids[1:] - centroids[:-1]
    distance = np.linalg.norm(moving, axis=1)
    NED = [np.linalg.norm(np.sum(moving[:i], axis=0))/np.sum(distance[:i]) for i in range(1, len(moving) + 1)]
    return np.array(NED)

def plot_img(ax, display_image_folder, whitecap, boundary_index, color="Green", SOA_vis=False):
    ori_image_path = os.path.join(display_image_folder, f'{boundary_index + whitecap.start_frame - 1:08d}.png')
    ori_image = cv2.imread(ori_image_path)
    boundary_all = np.concatenate(whitecap.boundary, axis=0)
    min_y, min_x, max_y, max_x = get_min_max_with_edge(boundary_all, edge_size=50, image_shape=ori_image.shape)
    # Crop the image to the computed region
    cropped_image = ori_image[min_x:max_x, min_y:max_y, :]
    ax.imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
    boundary = whitecap.boundary[boundary_index]
    points_boundary = np.array(boundary)
    # Shift boundary points to cropped coordinates
    points_boundary_cropped = points_boundary - np.array([min_y, min_x])
    line, = ax.plot(points_boundary_cropped[:, 0], points_boundary_cropped[:, 1], color=color, lw=0.5)
    if boundary_index < len(whitecap.boundary) - 1:
        pos = whitecap.pos[boundary_index + 1]
        if pos.size == 0 or np.all(np.isnan(pos)):
            return
        points_shift = np.array(pos)
        # Shift to cropped coordinates
        points_shift_cropped = points_shift - np.array([min_y, min_x])
        line, = ax.plot(points_shift_cropped[:, 0], points_shift_cropped[:, 1], color=color, lw=0.5)

        if SOA_vis:
            try:
                SOA_cropped = whitecap.SOA_px[boundary_index] - np.array([min_y, min_x])
                line, = ax.plot(SOA_cropped[:, 0], SOA_cropped[:, 1], color="cyan", lw=2)
            except:
                print("SOA is not available, please turn off the SOA_vis")

        optical_flow = whitecap.vel[boundary_index + 1] # match the vector to the boundary
        flow_points = np.array(optical_flow)
        # check if points size is equal to flow_points size
        if points_shift.shape[0] != flow_points.shape[0]:
            points_shift_cropped = points_shift_cropped[:flow_points.shape[0]]
        ax.quiver(points_shift_cropped[:, 0], points_shift_cropped[:, 1], flow_points[:, 0], flow_points[:, 1], color=color, angles='xy', scale_units='xy', scale=1, width=0.0015)
    
        # highlight the leading edge of the whitecap
        leading_edge_indice_ori = [whitecap.cb_OF_ori[boundary_index + 1] == 1][0]
        leading_edge_ori = np.array(points_shift_cropped[leading_edge_indice_ori])
        # ax.scatter(leading_edge_ori[:, 0], leading_edge_ori[:, 1], color='red', s=1, label='Leading Edge - Original')
    ax.set_title('Whitecap {} Tracking - original - frame: {}'.format(whitecap.id, boundary_index + whitecap.start_frame), fontsize=20) # not -1 to be consistent with the other plots
    ax.axis('off')
    ax.legend(loc='upper right')
def plot_vs(ax, vs, whitecap, boundary_index):
    global _kde_cache_v
    if vs is None:
        for i in range(whitecap.end_frame - whitecap.start_frame - 1):
            fl = whitecap.cb_OF_xyz[i + 1][whitecap.cb_OF_ori[i + 1] == 1]
            v = np.linalg.norm(fl, axis=1) * whitecap.f
            vs.append(v)
    means = np.array([np.nanmean(v) for v in vs])
    stds = np.array([np.nanstd(v) for v in vs])

    ax.plot(means, color='white', label='Mean')
    # if hasattr(whitecap, 'cb_OF_mag_TS'):
    #     ax.plot(whitecap.cb_OF_mag_TS[1:], color='black', label='Ori_Mean')
    ax.fill_between(np.arange(len(means)), means - stds, means + stds,
                    color='gray', alpha=0.5, label='Std Dev')

    for i, y in enumerate(vs):
        y[y==0]=np.nan
        y_valid = y[~np.isnan(y)]
        if len(y_valid) <= 1:
            continue
        key = hash(y_valid.tobytes())
        if key in _kde_cache_v:
            kde, z_kde, y_cached, z_cached = _kde_cache_v[key]
        else:
            if len(y_valid) > 2:
                kde = gaussian_kde(y_valid)
                z_kde = kde(y_valid)
                idx = z_kde.argsort()
                y_cached = y_valid[idx]
                z_cached = z_kde[idx]
            else: 
                kde = None
                y_cached = y_valid if len(y_valid) > 0 else np.array([np.nan])
                z_cached = np.zeros_like(y_cached)
            _kde_cache_v[key] = (kde, None, y_cached, z_cached)
        if len(y_cached) > 200: # downsample
            y_cached = y_cached[::round(len(y_cached)/200)]
            z_cached = z_cached[::round(len(z_cached)/200)]
        ax.scatter(np.ones(len(y_cached)) * i, y_cached, c=z_cached, s=1, cmap='viridis')

    duration = (len(vs) - 1) / whitecap.f
    num_items = min(int(duration) + 1, 10)
    time_ticks = np.linspace(0, duration, num_items)
    time_ticks = np.unique(np.round(time_ticks).astype(int))
    indices = time_ticks * whitecap.f
    ax.set_xticks(indices)
    ax.set_xticklabels([f"{t:d}s" for t in time_ticks], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlim(0, len(vs) - 1)
    ax.set_title(f"Velocity of whitecap {whitecap.id} in Frame {boundary_index + whitecap.start_frame}",
                 fontsize=20, fontweight='bold')
    ax.set_xlabel("Time", fontsize=18)
    ax.set_ylabel(r"$C_b$ (m/s)", fontsize=18)
    vmin, vmax = np.nanmin(means), np.nanmax(means)
    if hasattr(whitecap, 't_A0'):
        t_A0_index = round(whitecap.t_A0 * whitecap.f)
        ax.plot([t_A0_index, t_A0_index], [vmin, vmax],
                color='red', lw=2, zorder=10, label=r't$_{A0}$')
    ax.plot([boundary_index, boundary_index], [vmin, vmax],
            color='black', lw=2, zorder=10, label='current_time')
    
    v_595 = whitecap.pixelwise_v(cal_mean_range=[5, 95])
    ax.plot([0, t_A0_index], [v_595, v_595],
            color='red', linestyle='--', lw=2, zorder=10, label=f'Cb v2: {v_595:.2f}')
    ax.plot([0, t_A0_index], [whitecap.cb_OF_mag_EV, whitecap.cb_OF_mag_EV],
            color='cyan', linestyle='--', lw=2, zorder=10, label=f'Cb ori: {whitecap.cb_OF_mag_EV:.2f}')
    # v_Gemmer = whitecap.pixelwise_v(cal_mean_range=[67, 100])
    # ax.plot([0, t_A0_index], [v_Gemmer, v_Gemmer],
    #         color='green', linestyle='--', lw=2, zorder=10, label=f'Cb Gemmrich et al. 2008: {v_Gemmer:.2f}')
    
    ax.legend(loc='upper right')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='upper right', fontsize=14)
def plot_zt(ax, zt, whitecap, boundary_index):
    global _kde_cache_z
    means = np.array([np.nanmean(z) for z in zt])
    stds = np.array([np.nanstd(z) for z in zt])

    ax.plot(means, color='white', label='Mean')
    ax.fill_between(np.arange(len(means)), means - stds, means + stds, color='gray', alpha=0.5, label='Std Dev')

    for i, y in enumerate(zt):
        y_valid = y[~np.isnan(y)]
        if len(y_valid) <= 1:
            continue
        key = hash(y_valid.tobytes())
        if key in _kde_cache_z:
            kde, z_kde, y_cached, z_cached = _kde_cache_z[key]
        else:
            if len(y_valid) > 2:
                kde = gaussian_kde(y_valid)
                z_kde = kde(y_valid)
                idx = z_kde.argsort()
                y_cached = y_valid[idx]
                z_cached = z_kde[idx]
            else: 
                kde = None
                y_cached = y_valid if len(y_valid) > 0 else np.array([np.nan])
                z_cached = np.zeros_like(y_cached)
            _kde_cache_z[key] = (kde, None, y_cached, z_cached)
        if len(y_cached) > 200: # downsample
            y_cached = y_cached[::round(len(y_cached)/200)]
            z_cached = z_cached[::round(len(z_cached)/200)]
        ax.scatter(np.ones(len(y_cached)) * i, y_cached, c=z_cached, s=1, cmap='viridis')


    duration = (len(zt) - 1) / whitecap.f
    num_items = min(int(duration) + 1, 10)
    time_ticks = np.linspace(0, duration, num_items)
    time_ticks = np.unique(np.round(time_ticks).astype(int))
    indices = time_ticks * whitecap.f
    ax.set_xticks(indices)
    ax.set_xticklabels([f"{t:d}s" for t in time_ticks], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlim(0, len(zt) - 1)
    ax.set_title(f"Elevations of Whitecap {whitecap.id} in Frame {boundary_index + whitecap.start_frame}", fontsize=20, fontweight='bold')
    ax.set_xlabel("Time", fontsize=18)
    ax.set_ylabel("Z (m)", fontsize=18)

    if hasattr(whitecap, 't_A0'):
        ax.axvline(whitecap.t_A0 * whitecap.f, color='red', lw=2, zorder=10, label=r't$_{A0}$')
    ax.axvline(boundary_index, color='black', lw=2, zorder=10, label='current_time')
    ax.legend(loc='upper right', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
def plot_zs(ax, zs, whitecap, boundary_index, zs1=None, zs2=None):
    if hasattr(whitecap, 't_A0'):
        t_A0_idx = round(whitecap.t_A0 * whitecap.f)
    else:
        t_A0_idx = 0
    indices = np.linspace(0, len(zs) - 1, num=min(len(zs), 10))
    indices = np.round(indices).astype(int)
    ax.set_xticks(indices)
    ax.plot(np.array(zs), color='blue', label='zs')
    if zs1 is not None:
        ax.plot(np.array(zs1), color='cyan', label='zs1')
    if zs2 is not None:
        ax.plot(np.array(zs2), color='skyblue', label='zs2')
    seconds_labels = [f"{(whitecap.start_frame + idx)/12:.2f}s" for idx in indices]
    ax.set_xticklabels(seconds_labels, fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlim(0, len(zs) - 1)
    if zs1 is not None and zs2 is not None:
        zs_min = np.nanmin([np.nanmin(np.array(zs)), np.nanmin(np.array(zs1)), np.nanmin(np.array(zs2))])
        zs_max = np.nanmax([np.nanmax(np.array(zs)), np.nanmax(np.array(zs1)), np.nanmax(np.array(zs2))])
    else:
        zs_min = np.nanmin(np.array(zs))
        zs_max = np.nanmax(np.array(zs))
    ax.set_ylim(zs_min, zs_max)
    ax.set_title(f"Whitecap Regional Elevation Difference {whitecap.id} in Frame {boundary_index + whitecap.start_frame}", fontsize=20, fontweight='bold')
    ax.set_xlabel("Time", fontsize=18)
    ax.set_ylabel("Z (m)", fontsize=18)
    if hasattr(whitecap, 't_A0'):
        ax.plot([t_A0_idx, t_A0_idx], [zs_min, zs_max], color='red', lw=2, zorder=10, label=r't$_{A0}$')
    ax.plot([boundary_index, boundary_index], [zs_min, zs_max], color='green', lw=2, zorder=10, label='current_time')
    ax.legend(loc='upper right')
def plot_dir(ax, dires, whitecap, boundary_index):
    # Nonlinear radial scale for better visibility of early times
    r = np.arange(dires.shape[0])
    if hasattr(whitecap, 't_A0'):
        t_A0_idx = min(round(whitecap.t_A0 * 12), r.max())
    else:
        t_A0_idx = 0

    # if boundary_index < t_A0_idx:
    #     r_nonlinear = np.log1p(r)
    # elif boundary_index < t_A0_idx * 2:
    #     r_nonlinear = np.sqrt(r)
    # else:
    #     r_nonlinear = r
    r_nonlinear = np.sqrt(r)

    theta = np.linspace(-np.pi, np.pi, dires.shape[1])
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    R, Theta = np.meshgrid(r_nonlinear, theta, indexing='ij')
    pcm = ax.pcolormesh(Theta, R, dires, cmap='jet', shading='auto')
    ax.set_title(f"Directional Distribution - ID: {whitecap.id} - frame: {boundary_index + whitecap.start_frame}", fontsize=12)
    ax.plot(np.linspace(-np.pi, np.pi, 100), np.full(100, r_nonlinear[boundary_index]), color='white', lw=2, zorder=10, label='Current Frame')
    if hasattr(whitecap, 't_A0'):
        ax.plot(np.linspace(-np.pi, np.pi, 100), np.full(100, r_nonlinear[t_A0_idx]), color='red', lw=2, zorder=10, label=r't$_{A0}$')
    if hasattr(whitecap, 'cb_OF_dir_TS'):
        cb_dir = np.array(whitecap.cb_OF_dir_TS)
        ax.plot(
            np.deg2rad(cb_dir[1:(1+t_A0_idx)]),
            r_nonlinear[:t_A0_idx],
            color='white', lw=2, zorder=10, label='Mean Direction'
        )
    ax.text(np.radians(0), ax.get_ylim()[1]*1.13, 'N', ha='center', va='center', fontsize='large', fontweight='bold')
    ax.text(np.radians(90), ax.get_ylim()[1]*1.13, 'E', ha='center', va='center', fontsize='large', fontweight='bold')
    ax.text(np.radians(180), ax.get_ylim()[1]*1.13, 'S', ha='center', va='center', fontsize='large', fontweight='bold')
    ax.text(np.radians(270), ax.get_ylim()[1]*1.13, 'W', ha='center', va='center', fontsize='large', fontweight='bold')
    ax.legend(loc='upper right')
    r_ticks = ax.get_yticks()
    r_ticklabels = []
    for tick in r_ticks:
        orig_tick = tick ** 2
        r_ticklabels.append(f"{orig_tick/12:.1f} s")
    ax.set_yticklabels(r_ticklabels, color='white', fontsize=10)
def plot_hist(ax, ax2, hists, whitecap, boundary_index):
    hist = hists[boundary_index]
    ax2.plot(hist, color='white')
    ax2.set_ylim(0, np.max(hists) * 1.2)
    ax2.set_title(f"Histogram - ID: {whitecap.id} - frame: {boundary_index + whitecap.start_frame}", fontsize=12)
    im_hist = ax.imshow(hists, aspect='auto', cmap='jet', interpolation='none')
    im_hist.set_clim(vmin=hists.min(), vmax=hists.max())
    num_items = min(len(hists), 20)
    indices = np.linspace(0, len(hists) - 1, num=num_items)
    indices = np.round(indices).astype(int)
    ax.set_yticks(indices)
    ax.set_yticklabels(whitecap.start_frame + indices)
    ax.set_xlabel("Pixel Value", fontsize=10)
    ax.set_ylabel("Frame/Frequency", fontsize=10)
    xlim = 256
    ax.set_xticks(np.arange(0, xlim, 32))
    ax.plot([0, xlim], [boundary_index, boundary_index], color='white', lw=1, zorder=10, label='Current Frame')
    if hasattr(whitecap, 't_A0'):
        ax.plot([0, xlim], [round(whitecap.t_A0 * 12), round(whitecap.t_A0 * 12)], color='red', lw=1, zorder=10, label=r't$_{A0}$')
    ax.set_xlim([0, xlim])
    ax.legend(loc='upper right')
def plot_NED(ax, NED, whitecap, boundary_index):
    ax.plot(NED, color='cyan', label='NED')
    ax.set_title(f"Normalized Evolving Distance (NED) - ID: {whitecap.id} - frame: {boundary_index + whitecap.start_frame}", fontsize=18)
    ax.set_xlabel("Frame", fontsize=14)
    ax.set_ylabel("NED", fontsize=14)
    # Mark current time
    ax.axvline(boundary_index, color='green', lw=2, label='Current Time')
    # Mark t_A0 if available
    if hasattr(whitecap, 't_A0'):
        ax.axvline(round(whitecap.t_A0 * 12), color='red', lw=2, label=r't$_{A0}$')
    ax.legend(loc='upper right')
    
    duration = (len(NED) - 1) / whitecap.f
    num_items = min(int(duration) + 1, 10)
    time_ticks = np.linspace(0, duration, num_items)
    time_ticks = np.unique(np.round(time_ticks).astype(int))
    indices = time_ticks * whitecap.f
    ax.set_xticks(indices)
    ax.set_xticklabels([f"{t:d}s" for t in time_ticks], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlim(0, len(NED) - 1)
    ax.set_ylim(0, 1)
    ax.grid(color='gray', linestyle='--', linewidth=0.5)
def plot_A(ax, whitecap,  boundary_index):
    frames = np.arange(0, whitecap.end_frame - 1 - whitecap.start_frame) # Convert frame indices to seconds
    # ax.plot(frames, whitecap.A_GD, color='orange', lw=1.5, alpha=0.7, label=r'A$_{GD}$')
    ax.plot(frames, whitecap.A_t, color='royalblue', lw=2.5, label=r'A$_t$')
    if hasattr(whitecap, 't_A0'):
        t_A0_index = round(whitecap.t_A0 * whitecap.f)
        ax.axvline((t_A0_index), color='red', lw=2, label=r't$_{A0}$')

    ax.axvline((boundary_index), color='green', lw=2, label='current frame')
    
    duration = (len(frames) - 1) / whitecap.f
    num_items = min(int(duration) + 1, 10)
    time_ticks = np.linspace(0, duration, num_items)
    time_ticks = np.unique(np.round(time_ticks).astype(int))
    indices = time_ticks * whitecap.f
    ax.set_xticks(indices)
    ax.set_xticklabels([f"{t:d}s" for t in time_ticks], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlabel("Time (s)", fontsize=16)
    ax.set_ylabel(r"A$_{t}$ (m²)", fontsize=16)
    ax.set_title(f"Whitecap Area Over Time - ID: {whitecap.id} - frame: {boundary_index + whitecap.start_frame}", fontsize=20)
    ax.legend(loc='upper right')
    ax.grid(color='gray', linestyle='--', linewidth=0.5)
def plot_v_ins(ax, vs, whitecap, boundary_index):
    num_bins_angle = 72
    num_bins_mag = 50
    angles_deg_world, magnitudes = calculate_dire(whitecap=whitecap, boundary_index=boundary_index, mode="xyz")
    magnitudes = magnitudes * whitecap.f  # Convert to m/s
    if 'rmin' not in locals():
        rmin, rmax = np.nanmin(np.array([np.nanmin(v) for v in vs])), np.nanmax(np.array([np.nanmax(v) for v in vs]))
    bin_edges_angle = np.linspace(-180, 180, num=num_bins_angle + 1)
    bin_edges_mag = np.linspace(rmin, rmax, num=num_bins_mag + 1)
    H, angle_edges, mag_edges = np.histogram2d(
        angles_deg_world, magnitudes,
        bins=[bin_edges_angle, bin_edges_mag]
    )
    theta = np.deg2rad((angle_edges[:-1] + angle_edges[1:]) / 2)
    r = (mag_edges[:-1] + mag_edges[1:]) / 2
    Theta, R = np.meshgrid(theta, r, indexing='ij')
    pcm = ax.pcolormesh(Theta, R, H, cmap='jet', shading='auto')
    ax.set_rlim(rmin, rmax)
    ax.set_title(f"Velocity Polar Heatmap - ID: {whitecap.id} - frame: {boundary_index + whitecap.start_frame}", fontsize=16)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    pcm.set_clim(vmin=0, vmax=10)
    plt.colorbar(pcm, ax=ax, orientation='vertical', label='Frequency', extend='max')
def _emd_decompose(dist, z, max_imf=2):
    """
    Minimal EMD via cubic-spline envelope sifting (no external dependencies).

    Returns (imfs, residue) where imfs[0] is the highest-frequency IMF.
    Uses dist as the spatial coordinate so non-uniform sampling is handled.
    """
    residue = np.asarray(z, dtype=float).copy()
    x = np.asarray(dist, dtype=float)
    imfs = []

    for _ in range(max_imf):
        h = residue.copy()
        for _sift in range(20):
            dh = np.diff(h)
            max_idx = np.where((dh[:-1] > 0) & (dh[1:] <= 0))[0] + 1
            min_idx = np.where((dh[:-1] < 0) & (dh[1:] >= 0))[0] + 1
            if len(max_idx) < 2 or len(min_idx) < 2:
                break
            # endpoints added to both knot sets to avoid wild extrapolation
            max_knots = np.unique(np.r_[0, max_idx, len(h) - 1])
            min_knots = np.unique(np.r_[0, min_idx, len(h) - 1])
            upper = CubicSpline(x[max_knots], h[max_knots])(x)
            lower = CubicSpline(x[min_knots], h[min_knots])(x)
            m = 0.5 * (upper + lower)
            prev = h.copy()
            h = h - m
            if np.sum((prev - h) ** 2) / (np.sum(prev ** 2) + 1e-12) < 0.05:
                break
        imfs.append(h)
        residue = residue - h
        dr = np.diff(residue)
        if len(np.where((dr[:-1] > 0) & (dr[1:] <= 0))[0]) < 2:
            break

    return imfs, residue


# How far ahead of the profile centre (the leading-edge marker) the breaking
# crest may sit. The marker routinely lands a few tens of cm behind the crest:
# on the events that failed, the reconstruction stops 0.5-1.3 m behind the marker
# and the crest falls 0.2-1.0 m ahead of it; widening to 2 m recovers nothing
# further, so 1 m does not reach the neighbouring wave.
# Applied UNCONDITIONALLY. It used to be a fallback only, because applying it
# always re-picked the crest on 5/25 working events (93192, 119524, 72221,
# 57892, 126065) and moved S_wf 2-3x. Plotting those 20 lines showed every
# re-pick was the obvious breaking crest 0.02-0.41 m ahead of the marker, and
# every dist <= 0 pick was a minor bump 4-26 m behind it -- i.e. the "working"
# values were the wrong ones, and as a fallback the tolerance never fired on
# them because a wrong crest still yields a front.
# 2 m since 2026-11-13: at 1 m the obvious crest at +1.1 to +1.7 m was missed
# (ids 108462, 148986, 150592, 69467). No rear bound: the Gaussian weight
# (CREST_CENTER_SIGMA) handles crests far behind.
CREST_AHEAD_TOL = 2.0   # m

# Gaussian half-width (m) of the centre preference when picking the breaking
# crest for the WAVE-FRONT slope. Measured over 548 lines of
# AA_2022-06-14_09-08-34_12Hz: at 5 m a taller peak up to 12.7 m behind the
# whitecap wins on 22 % of lines, and those lines return about half the slope of
# the ones that pick the crest at the centre (median 0.052-0.087 vs 0.129), so
# the crest must be held much closer to the whitecap than the old 5 m allowed.
CREST_CENTER_SIGMA = 2.0   # m

# Minimum crest score (m) for the wave-front slope: score = (crest height above
# the lowest point of the line) x exp(-0.5 (dist/CREST_CENTER_SIGMA)^2). If the
# best peak scores less, the line has no crest near the whitecap and returns no
# slope. Over 912 lines of AA_2022-06-14_09-08-34_12Hz the 10 lines below it
# (ids 72045, 147886: bumps 7-9 m behind, scores 1e-5 to 5e-4) are all wrong
# picks, and the next-lowest winning score is above 0.03, so any value from
# 1e-3 to 3e-2 gives the same result. It is in metres, so it scales with
# wave height: recheck on a low-sea-state acquisition.
# The weight is the UNnormalised Gaussian (1 at dist = 0 for any sigma), so the
# threshold needs no rescaling when CREST_CENTER_SIGMA changes: a peak of
# height h is rejected beyond |dist| = sigma * sqrt(2 ln(h / MIN_CREST_SCORE_M)),
# i.e. the cut-off distance scales with sigma automatically.
MIN_CREST_SCORE_M = 0.005

# Same weighting for the HHT instantaneous steepness, kept at the original 5 m:
# S_HHT is a different quantity and is not being changed here.
HHT_CENTER_SIGMA = 5.0     # m

# Which front length defines the wave-front slope: 'trough' (crest to the
# ripple-tolerant trough ahead, active) or 'mwl' (crest to the crossing of the
# windowed mean level ahead, the alternative). Both share the crest rule and
# the L_p/2 search limit. See wavefront_slope_from_profile.
WAVEFRONT_METHOD = 'trough'

# What the per-whitecap S_wf (mean_wavefront_slope, load_mat.Whitecap.S_wf)
# reports: 'trough', 'mwl', or 'max' = per line the larger of the two, then
# averaged over the lines (user's choice, 2026-11-13).
WAVEFRONT_SLOPE_CHOICE = 'max'

# Dominant wavelength L_p = 2*pi*cp^2/g of the acquisition. L_p/2 is how far
# either side of the crest a zero crossing (or trough) may be sought, because
# the half-wavelength between the two zero crossings around a crest is
# lambda/2 and no wave of interest is longer than the dominant one. It only
# sets search distances, not the slope itself. It depends on the acquisition,
# so it is a required argument (L_p=..., metres) of calculate_elevations_line,
# wavefront_slope_from_profile, mean_wavefront_slope and plot_zl; W_stat.py
# computes it from the cp of its config block (2026-11-18; it used to be a
# fixed 31.3 m, the AA_2022-06-14_09-08-34_12Hz value, for every acquisition).


def _half_window(L_p):
    """L_p/2 (m), with a clear error for a missing or bad L_p."""
    v = float(L_p) if L_p is not None else np.nan
    if not (np.isfinite(v) and v > 0):
        raise ValueError(f'L_p must be the positive dominant wavelength in metres '
                         f'(2*pi*cp^2/g of the acquisition), got {L_p!r}')
    return 0.5 * v

# method='trough' (2026-11-13, user-directed): candidate troughs are ALL local
# minima ahead of the crest, within L_p/2, whose topographic prominence
# (depth below the lower of the two maxima bounding them,
# scipy.signal.peak_prominences on -z) is >= TROUGH_PROMINENCE_M; the trough is
# the candidate giving the largest S = pi*(z_crest - z_trough)/2 / distance.
# Replaced: the 5 cm hysteresis "climb-out" trough and the ripple-tolerant hump
# walk on the crest. Earlier rules tried and dropped, over 1334 lines
# of AA_2022-06-14_09-08-34_12Hz (median a_b / median lambda_b / share of lines
# with lambda_b < 1 m): 'first' local minimum 0.165 m / 3.8 m / 7.5 % (13 % of
# lines gave a ~3 mm crest-to-trough height, i.e. noise); first drop >= 5 cm
# below the crest 0.209 m / 5.3 m / 0.4 % (biased short: 0.036 vs 0.081 on a
# noisy sinusoid, because a smooth face has dropped 5 cm a short way past the
# crest); 'deepest' point within L_p/2 0.265 m / 11.0 m / 2.0 % (its p95
# lambda_b equals the window, so the window, not the wave, set it). Smoothing
# the profile first made 'first' worse (10 % ripple): a moving average creates
# plateaus that register as minima.
TROUGH_PROMINENCE_M = 0.01
#
# method='mwl': reference level is the mean of the profile within
# L_p/2 of the crest, i.e. one dominant wavelength centred on it as far
# as the data reach. (It used to be the mean of the whole line, which reaches a
# median 5.7 m behind the whitecap but 35 m ahead, so the crossing could land
# tens of metres away -- lambda_b to 52 m.) The crossing is the first one ahead
# of the crest, with hysteresis MWL_CROSSING_TOL_M; 0 means plain first
# crossing. The crest stands well above the mean, so ripple can only matter
# right at the crossing.
MWL_CROSSING_TOL_M = 0.0


def _select_crest_index(dist, values, center_sigma=CREST_CENTER_SIGMA, max_ahead=0.0,
                        min_prominence=None, from_min=False, include_ends=False,
                        min_score=None):
    """
    Index of the crest that most likely belongs to the whitecap.

    The whitecap sits at the profile centre (dist == 0) and its crest only
    occurs on the negative-dist side, so the search is one-sided (dist <= 0).
    Candidates are restricted to *actual crests* — interior local maxima of
    ``values`` — so the result is always a genuine peak rather than an
    arbitrary point on a rising or falling flank. Among those peaks the one
    belonging to the whitecap is chosen by maximising height *weighted* by
    proximity to the centre. A Gaussian weight exp(-0.5*(dist/center_sigma)^2)
    damps tall peaks that lie far from the centre. center_sigma (same units as
    dist) sets how quickly that preference decays; larger values weight height
    more.

    Returns the integer index of the selected crest, or None if no local
    maximum exists on the negative-dist side.
    """
    dist = np.asarray(dist, dtype=float)
    values = np.asarray(values, dtype=float)

    # interior local maxima of the profile: the true crests
    dv = np.diff(values)
    peaks = np.where((dv[:-1] > 0) & (dv[1:] <= 0))[0] + 1
    if include_ends and values.size >= 2:
        # an end sample higher than its neighbour may be the crest whose other
        # flank was not reconstructed (e.g. id 28719); it competes on score
        ends = [i for i, nb in ((0, 1), (values.size - 1, values.size - 2))
                if values[i] > values[nb]]
        peaks = np.union1d(peaks, np.array(ends, dtype=int))
    # one-sided search: the whitecap crest only occurs where dist <= max_ahead
    # (wavefront_slope_from_profile passes CREST_AHEAD_TOL)
    peaks = peaks[dist[peaks] <= max_ahead]
    if peaks.size == 0:
        return None
    if min_prominence is not None:
        # keep only peaks that stand min_prominence above their surroundings, so
        # a noise-scale bump cannot be chosen as the breaking crest. Applied
        # AFTER the distance cut: on a noisy flat top whose highest sample lies
        # just past max_ahead, filtering first leaves only that sample, which
        # the cut then removes. If nothing passes, all peaks are kept (the
        # 'ripple' trough rule then walks to the top of the hump).
        try:
            from scipy.signal import peak_prominences
            prom = peak_prominences(values, peaks)[0]
            kept = peaks[prom >= min_prominence]
            if kept.size:
                peaks = kept
        except Exception:
            pass

    weight = np.exp(-0.5 * (dist[peaks] / center_sigma) ** 2)
    height = values[peaks]
    if from_min:
        # The weight can only penalise distance if height >= 0: multiplying a
        # NEGATIVE height by a weight < 1 raises the score. With height
        # measured from the line mean, every peak below the mean has score < 0,
        # and a peak 20 m away (weight ~1e-22) scores ~0 > any negative score,
        # so it wins -- the weight then rewards distance (ids 7726, 93411,
        # 94083). Measuring height from the lowest point of the profile makes
        # every height >= 0, so the weight works as intended.
        height = height - np.nanmin(values)
    score = height * weight
    best = int(np.nanargmax(score))
    if min_score is not None and not score[best] >= min_score:
        return None
    return int(peaks[best])


def wavefront_slope_from_profile(dist, z, center_sigma=None, method=None,
                                 return_reason=False, *, L_p):
    """
    Wave-front slope of the breaking crest, measured on the raw profile.

    `dist` is the signed distance along the line from the leading-edge marker
    (positive in the direction of breaking); `method` defaults to
    WAVEFRONT_METHOD. Both methods share the crest and the search limit:

    crest   among ALL local maxima at dist <= CREST_AHEAD_TOL (including an end
            of the valid data that is higher than its neighbour), the one with the
            largest (height above the profile minimum) x
            exp(-0.5 (dist/center_sigma)^2)  (_select_crest_index). Nothing
            else: no prominence filter, no ripple rule.
    window  the far end of the front is sought no further than L_p/2 from the
            crest; L_p (keyword, required) = 2*pi*cp^2/g of the acquisition (m).

    method='trough'  (active)
        candidates = all local minima ahead of the crest within the window
        with prominence >= TROUGH_PROMINENCE_M (1 cm), plus the end of the
        search, min(crest + L_p/2, data end), when the surface is still
        falling there (no prominence required);
        trough = the candidate
        giving the largest slope. a_b = half the crest-to-trough height,
        lambda_b = crest-to-trough distance,

            S_wf = pi * a_b / lambda_b          (= a*k for a sinusoid)

        Also returned: x_trough_candidates.

    method='mwl'
        reference level = mean of the profile within L_p/2 of the crest.
        a_b = a' = crest height above it, lambda_b = L' = crest to the first
        downward crossing of it ahead (within the window),

            S_wf = pi * a_b / (2 * lambda_b)    (= a*k for a sinusoid)

        i.e. (pi/2) * a'/L'. Also returned: zeta = L'/(L - L'), with L the
        distance between the crossings either side of the crest (NaN when the
        rear crossing is not within the window, e.g. truncated data).
        zeta = 1 is a symmetric crest. zeta recovers the zero-crossing
        steepness of Cao, Padilla, Chen & Callaghan 2026 (arXiv:2605.28907,
        Eq. 8), S_zc = pi a'/L = S_wf * 2 zeta / (1 + zeta), so S_zc is not
        stored separately.

    Returns a dict with a_b, lambda_b, S_b, x_crest, x_zero, mwl (the level
    the measurement is drawn against: crest-trough mid-level for 'trough',
    the windowed mean for 'mwl'), mwl_line, method, formula, imf1, and for
    'mwl' also zeta, L_half, x_zero_rear. On failure returns None, or
    {'fail': reason} when return_reason is True.
    """
    def _fail(reason):
        return {'fail': reason} if return_reason else None

    z = np.asarray(z, dtype=float)
    dist = np.asarray(dist, dtype=float)
    if center_sigma is None:
        center_sigma = CREST_CENTER_SIGMA
    if method is None:
        method = WAVEFRONT_METHOD
    if method not in ('trough', 'mwl'):
        raise ValueError(f"unknown wave-front slope method {method!r}")
    half = _half_window(L_p)        # L_p/2 of this acquisition
    good = np.isfinite(z) & np.isfinite(dist)
    z, dist = z[good], dist[good]
    n = z.size
    if n < 8:
        return _fail('too few valid samples')
    # the line mean (kept for the IMF overlay; the crest score is shift-free)
    mwl_line = float(np.mean(z))
    zc = z - mwl_line

    # ---- crest -------------------------------------------------------------
    pk = _select_crest_index(dist, zc, center_sigma, max_ahead=CREST_AHEAD_TOL,
                             from_min=True, include_ends=True,
                             min_score=MIN_CREST_SCORE_M)
    if pk is None:
        return _fail('no crest (none at dist <= CREST_AHEAD_TOL, or best score '
                     '< MIN_CREST_SCORE_M)')
    x_c = float(dist[pk])

    # ---- far end of the front ----------------------------------------------
    if method == 'trough':
        from scipy.signal import peak_prominences
        dv = np.diff(z)
        mins = np.where((dv[:-1] < 0) & (dv[1:] >= 0))[0] + 1
        mins = mins[(mins > pk) & (dist[mins] - x_c <= half)]
        prom = np.zeros(mins.size)
        if mins.size:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                prom = peak_prominences(-z, mins)[0]
        # the end of the search, min(crest + L_p/2, end of the valid data), is
        # a candidate too when the surface is still falling there (lower than
        # the sample before it). It has only one side, so no prominence is
        # required of it.
        inwin = np.where((np.arange(n) > pk) & (dist - x_c <= half))[0]
        if inwin.size >= 2:
            e = int(inwin[-1])
            if z[e] < z[e - 1]:
                mins = np.append(mins, e)
                prom = np.append(prom, np.inf)
        if mins.size == 0:
            return _fail('no local minimum within L_p/2')
        mins = mins[(prom >= TROUGH_PROMINENCE_M) & (z[mins] < z[pk])]
        if mins.size == 0:
            return _fail('no trough with prominence >= 1 cm within L_p/2')
        slope = (z[pk] - z[mins]) / (dist[mins] - x_c)
        tj = int(mins[np.argmax(slope)])
        a_b = 0.5 * float(z[pk] - z[tj])
        lambda_b = float(dist[tj]) - x_c
        if not (a_b > 0 and lambda_b > 0):
            return _fail('degenerate')
        out = dict(a_b=a_b, lambda_b=lambda_b, S_b=np.pi * a_b / lambda_b,
                   x_crest=x_c, x_zero=float(dist[tj]),
                   x_trough_candidates=dist[mins].copy(),
                   mwl=float(z[pk]) - a_b,       # crest-trough mid-level
                   formula=r'$S_{wf}=\pi a_b/\lambda_b$')
    else:
        win = np.abs(dist - x_c) <= half
        ref = float(np.mean(z[win]))
        s = z - ref
        if s[pk] <= 0:
            return _fail('crest below the windowed mean')

        def _crossing(step):
            """Interpolated first downward crossing of the reference on one
            side of the crest within the window (hysteresis
            MWL_CROSSING_TOL_M), or None."""
            j = pk
            while 0 <= j + step < n and abs(dist[j + step] - x_c) <= half:
                j += step
                if s[j] > 0.0:
                    continue
                if MWL_CROSSING_TOL_M > 0:
                    k, deep = j, False
                    while 0 <= k < n and abs(dist[k] - x_c) <= half:
                        if s[k] <= -MWL_CROSSING_TOL_M:
                            deep = True
                            break
                        if k != j and s[k] > 0.0:
                            break
                        k += step
                    if not deep:
                        continue
                a0, a1 = s[j - step], s[j]
                frac = 0.0 if a1 == a0 else (0.0 - a0) / (a1 - a0)
                return float(dist[j - step] + frac * (dist[j] - dist[j - step]))
            return None

        x_f = _crossing(+1)
        if x_f is None:
            return _fail('no crossing within L_p/2')
        a_b = float(s[pk])
        lambda_b = x_f - x_c
        if not lambda_b > 0:
            return _fail('degenerate')
        x_r = _crossing(-1)
        L_half = (x_f - x_r) if x_r is not None else np.nan
        have_L = np.isfinite(L_half) and L_half > lambda_b
        out = dict(a_b=a_b, lambda_b=lambda_b,
                   S_b=np.pi * a_b / (2.0 * lambda_b),
                   x_crest=x_c, x_zero=x_f,
                   x_zero_rear=(x_r if x_r is not None else np.nan),
                   L_half=L_half,
                   zeta=(lambda_b / (L_half - lambda_b) if have_L else np.nan),
                   mwl=ref,
                   formula=r'$S_{wf}=\pi a_b/(2\lambda_b)$')

    # highest-frequency IMF of the profile, kept for the overlay in plot_zl
    imfs, _ = _emd_decompose(dist, zc, max_imf=2)
    out['imf1'] = imfs[0] if imfs else np.zeros_like(dist)
    out['mwl_line'] = mwl_line
    out['method'] = method
    return out


def hht_slope_from_profile(dist, z, center_sigma=HHT_CENTER_SIGMA, max_imf=8):
    """
    Instantaneous steepness via the Hilbert-Huang Transform (Huang et al., 1998).

        S_HHT = A(x) * w_k(x)

    The profile is decomposed into intrinsic mode functions by EMD; each IMF j
    is turned into an analytic signal by the Hilbert transform, giving a local
    amplitude a_j(x) and local wavenumber w_j(x) = d(phase)/dx. Following the
    standard HHT steepness definition, the *total* amplitude

        A(x) = sum_j a_j(x)

    is paired with the wavenumber of the *dominant* IMF k — the one with the
    largest instantaneous amplitude at that point, a_k(x) = max_j a_j(x) — so
    S_HHT is the steepness of the instantaneous dominant wave.

    Because ``dist`` is a spatial coordinate, w is already a wavenumber [rad/m]
    and S = A * k is the (dimensionless) steepness directly; no deep-water
    dispersion factor (w^2 / g) is applied — that conversion only belongs to
    temporal surface-elevation records, where w is a frequency and w^2 = g k.

    Reported at the crest that is both high in amplitude and near the profile
    centre (see _select_crest_index), so it tracks the whitecap rather than the
    largest A anywhere on the line.

    Returns dict with keys S_HHT, A_crest, w_crest, x_crest  —  or None.
    """
    z = np.asarray(z, dtype=float)
    dist = np.asarray(dist, dtype=float)
    good = np.isfinite(z) & np.isfinite(dist)
    z, dist = z[good], dist[good]
    if z.size < 8:
        return None

    imfs, _ = _emd_decompose(dist, z, max_imf=max_imf)
    if not imfs:
        return None

    dx = np.gradient(dist)
    a_all, w_all = [], []
    for imf in imfs:
        analytic = sp_hilbert(imf)
        a_all.append(np.abs(analytic))
        phi = np.unwrap(np.angle(analytic))
        w_all.append(np.abs(np.gradient(phi) / (dx + 1e-12)))
    a_all = np.vstack(a_all)        # (n_imf, n_x)
    w_all = np.vstack(w_all)

    # total amplitude A(x) and the wavenumber of the dominant IMF at each point
    A = a_all.sum(axis=0)
    k_dom = np.argmax(a_all, axis=0)
    w_dom = w_all[k_dom, np.arange(w_all.shape[1])]

    # spatial steepness of the instantaneous dominant wave: S = A * k
    S_inst = A * w_dom
    # crest belonging to the whitecap: high amplitude *and* near the centre, dist <= 0
    ci = _select_crest_index(dist, A, center_sigma)
    if ci is None:
        return None
    S_HHT = float(S_inst[ci])

    if not np.isfinite(S_HHT) or S_HHT > 10.0:
        return None

    return dict(S_HHT=S_HHT, A_crest=float(A[ci]), w_crest=float(w_dom[ci]),
                x_crest=float(dist[ci]))

def mean_wavefront_slope(whitecap, xyz_folder, boundary_index=0, center_sigma=None,
                         method=None, return_all=False, *, L_p):
    """Mean wave-front slope S_wf of the breaking crest at one frame.

    Runs wavefront_slope_from_profile (the raw-profile crest-front steepness,
    NOT the HHT instantaneous steepness) on every elevation line that
    calculate_elevations_line draws through the whitecap front, and averages the
    usable lines. boundary_index=0 is the breaking onset. `center_sigma`
    defaults to CREST_CENTER_SIGMA. L_p (keyword, required) = 2*pi*cp^2/g of
    the acquisition (m); it sets the line length and the search window.

    `method` (default WAVEFRONT_SLOPE_CHOICE):
        'trough' / 'mwl'  that method alone, mean over the lines where it works
        'max'             per line the larger of the two (whichever works if only
                          one does), then the mean over lines
    With return_all=True returns a dict with all three ('trough', 'mwl', 'max')
    and the line counts ('n_lines', 'n_trough', 'n_mwl', 'n_max'). Returns NaN
    (or a dict of NaNs) if the elevation lines cannot be read.
    """
    if method is None:
        method = WAVEFRONT_SLOPE_CHOICE
    nan_all = dict(trough=np.nan, mwl=np.nan, max=np.nan, n_lines=0, n_trough=0, n_mwl=0, n_max=0)
    _half_window(L_p)       # a missing L_p is an error, not a NaN slope
    try:
        zs, xs_lines, ys_lines = calculate_elevations_line(xyz_folder, whitecap, boundary_index, L_p=L_p)
    except Exception:
        return nan_all if return_all else np.nan
    n_samples = zs.shape[1]
    per = {'trough': [], 'mwl': [], 'max': []}
    n_lines = 0
    for i in range(zs.shape[0]):
        nanmask = np.isnan(zs[i])
        z = zs[i][~nanmask]
        xs = xs_lines[i][~nanmask]
        ys = ys_lines[i][~nanmask]
        if z.size < 8:
            continue
        # arc length along the line, referenced to the profile centre (the whitecap)
        cumlen = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))))
        center_idx = np.where(np.where(~nanmask)[0] == n_samples // 2)[0]
        if center_idx.size == 0:
            continue
        n_lines += 1
        dist = cumlen - cumlen[center_idx[0]]
        got = {}
        for m in ('trough', 'mwl'):
            rec = wavefront_slope_from_profile(dist, z, center_sigma, m, L_p=L_p)
            if rec is not None and np.isfinite(rec['S_b']):
                got[m] = rec['S_b']
                per[m].append(rec['S_b'])
        if got:
            per['max'].append(max(got.values()))
    out = {m: (float(np.mean(v)) if v else np.nan) for m, v in per.items()}
    if return_all:
        out.update(n_lines=n_lines, **{f'n_{m}': len(v) for m, v in per.items()})
        return out
    return out[method]


def plot_zl(ax, elevations, xs_lines, ys_lines, whitecap=None, boundary_index=0, cmap='viridis', linewidth=1.5, alpha=0.9, show_center=True, center_sigma=None, *, L_p):
    """
    Plot elevation profiles returned by calculate_elevations_line.
    L_p (keyword, required): dominant wavelength 2*pi*cp^2/g of the acquisition
    (m), for the S_wf search window of the overlaid crest/trough markers.

    Args:
        ax: matplotlib Axes to draw on.
        elevations: (n_lines, n_samples) ndarray of interpolated Z values.
        xs_lines, ys_lines: (n_lines, n_samples) coordinate arrays matching elevations.
        whitecap: optional object for title/labels (expects .id and .start_frame).
        boundary_index: current frame index used for title.
        cmap: colormap name for differentiating lines.
        linewidth, alpha: plotting style.
        show_center: if True, mark the center point for each line.
        center_sigma: Gaussian half-width (m) controlling how strongly the
            crest selection favours peaks near the profile centre, where the
            whitecap sits (see _select_crest_index). None (default) uses each
            quantity's own setting: CREST_CENTER_SIGMA for the wave-front slope
            so the overlay shows the crest that S_wf is actually measured on,
            and HHT_CENTER_SIGMA for the HHT steepness.
    """
    wf_sigma = CREST_CENTER_SIGMA if center_sigma is None else center_sigma
    hht_sigma = HHT_CENTER_SIGMA if center_sigma is None else center_sigma
    n_lines, n_samples = elevations.shape
    cmap_obj = plt.get_cmap(cmap)
    colors = cmap_obj(np.linspace(0, 1, n_lines))

    slope_records = []  # wavefront slope dicts (one per valid line)
    hht_records = []    # HHT slope dicts (one per valid line)

    for i in range(n_lines):
        xs = xs_lines[i]
        ys = ys_lines[i]
        z = elevations[i]
        mask = np.isnan(z)
        z = z[~mask]
        xs = xs[~mask]
        ys = ys[~mask]

        # skip completely empty lines
        if np.all(~np.isfinite(z)):
            continue

        # cumulative arc length along the sampled line (in pixels)
        dx = np.diff(xs)
        dy = np.diff(ys)
        seg_len = np.hypot(dx, dy)
        cumlen = np.concatenate(([0.0], np.cumsum(seg_len)))

        ori_index = np.where(~mask)[0]
        center_idx = np.where(ori_index == n_samples // 2)[0]

        # signed distance from center (meters)
        if center_idx.size == 0:
            continue
        signed_dist = cumlen - cumlen[center_idx[0]]

        # plot the elevation curve (skip NaNs to keep lines continuous where valid)
        valid = np.isfinite(z)
        if np.any(valid):
            ax.plot(signed_dist[valid], z[valid], color=colors[i], lw=linewidth, alpha=alpha)
            # optionally mark center point
            if show_center and np.isfinite(z[center_idx]):
                ax.scatter(signed_dist[center_idx], z[center_idx], color="red", s=6, alpha=alpha)

            # wave-front slope: raw profile vs mean water level, front
            # (breaking-direction) face only
            rec = wavefront_slope_from_profile(signed_dist[valid], z[valid], wf_sigma, L_p=L_p)
            if rec is not None:
                rec['_dist'] = signed_dist[valid]
                slope_records.append(rec)
                # mark the front mean-level crossing that defines lambda
                ax.scatter([rec['x_zero']], [rec['mwl']],
                           color=colors[i], s=14, marker='|', alpha=0.6, zorder=4)

            # HHT instantaneous slope: A(x) * w(x) at dominant IMF1 crest
            hrec = hht_slope_from_profile(signed_dist[valid], z[valid], hht_sigma)
            if hrec is not None:
                hht_records.append(hrec)

    ax.set_xlabel("Distance from center (m)")
    ax.set_ylabel("Elevation (Z)")
    title_id = f" - ID: {getattr(whitecap, 'id', '')}" if whitecap is not None else ""
    title_frame = f"frame: {boundary_index + getattr(whitecap, 'start_frame', 0)}" if whitecap is not None else f"frame: {boundary_index}"
    ax.set_title(f"Elevation Lines{title_id} - {title_frame}")
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_xlim(-40, 40)
    ax.set_ylim(-1.5, 1.5)

    # --- slope summary + visualisation of the calculation -----------
    if slope_records:
        slopes = np.array([r['S_b'] for r in slope_records], dtype=float)
        S_mean = float(np.nanmean(slopes))
        S_std = float(np.nanstd(slopes))

        hht_slopes = np.array([r['S_HHT'] for r in hht_records], dtype=float) if hht_records else np.array([], dtype=float)
        S_hht_mean = float(np.nanmean(hht_slopes)) if hht_slopes.size else float('nan')
        S_hht_std = float(np.nanstd(hht_slopes)) if hht_slopes.size else float('nan')

        # print(f"Wave-front slope S_wf (IMF): mean={S_mean:.3f} +/- {S_std:.3f} (n={slopes.size})")
        # if hht_slopes.size:
        #     print(f"HHT slope S_HHT = A*k : mean={S_hht_mean:.3f} +/- {S_hht_std:.3f} (n={hht_slopes.size})")

        # illustrate on the most representative profile: large crest amplitude
        # *and* near the centre (same height/centre weighting as crest picking)
        rep = max(slope_records,
                  key=lambda d: d['a_b'] * np.exp(-0.5 * (d['x_crest'] / wf_sigma) ** 2))

        # the level the measurement is referenced to: the crest-trough
        # mid-level for method='trough', the line mean for method='mwl'
        ax.axhline(rep['mwl'], color='grey', lw=1.0, ls='--', alpha=0.65, zorder=3)

        # overlay IMF1 for the representative profile (dashed, zero-centred)
        ax.plot(rep['_dist'], rep['imf1'], color='grey', lw=1.0, ls='--', alpha=0.65, zorder=3)

        # a_b: crest height above that reference level
        ax.annotate('', xy=(rep['x_crest'], rep['mwl'] + rep['a_b']),
                    xytext=(rep['x_crest'], rep['mwl']),
                    arrowprops=dict(arrowstyle='<->', color='k', lw=1.2), zorder=6)
        ax.text(rep['x_crest'], rep['mwl'] + 0.5 * rep['a_b'], r' $a_b$',
                va='center', ha='left', fontsize=9, zorder=6)
        # lambda_b: horizontal crest -> front of the wave (the adjacent trough
        # for method='trough', the mean-level crossing for method='mwl')
        ax.annotate('', xy=(rep['x_zero'], rep['mwl']), xytext=(rep['x_crest'], rep['mwl']),
                    arrowprops=dict(arrowstyle='<->', color='k', lw=1.2), zorder=6)
        ax.text(0.5 * (rep['x_crest'] + rep['x_zero']), rep['mwl'] - 0.07,
                r'$\lambda_b$', va='top', ha='center', fontsize=9, zorder=6)

        # value box (both methods); the formula follows the method in use
        txt = (rep.get('formula', r'$S_{wf}$')
               + r' $=%.3f\pm%.3f$' % (S_mean, S_std) + f'\n(n={slopes.size} lines)')
        if hht_slopes.size:
            txt += '\n' + r'$S_{HHT}=A{\cdot}k=%.3f\pm%.3f$' % (S_hht_mean, S_hht_std) + f'\n(n={hht_slopes.size} lines)'
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va='top', ha='left', fontsize=10,
                bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.85), zorder=7)

        # inset: wavefront circles at x=0, HHT diamonds at x=1
        has_hht = hht_slopes.size > 0
        iax = ax.inset_axes([0.78, 0.12, 0.20 if has_hht else 0.16, 0.55])
        iax.scatter(np.zeros_like(slopes), slopes, color='tab:blue', s=10, alpha=0.4, marker='o', zorder=1)
        iax.errorbar([0], [S_mean], yerr=[S_std], fmt='o', color='tab:red',
                     capsize=5, lw=1.5, ms=6, zorder=2)
        if has_hht:
            iax.scatter(np.ones_like(hht_slopes), hht_slopes, color='tab:green', s=10, alpha=0.4, marker='D', zorder=1)
            iax.errorbar([1], [S_hht_mean], yerr=[S_hht_std], fmt='D', color='tab:purple',
                         capsize=5, lw=1.5, ms=6, zorder=2)
        iax.set_xticks([0, 1] if has_hht else [0])
        iax.set_xticklabels([r'$S_{wf}$', r'$S_{HHT}$'] if has_hht else [r'$S_{wf}$'], fontsize=8)
        iax.set_xlim(-0.6, 1.6 if has_hht else 0.6)
        iax.tick_params(labelsize=8)
        iax.grid(True, axis='y', linestyle='--', alpha=0.3)

    if n_lines > 1 and len(ax.figure.axes) > 1 and any(isinstance(a, plt.Axes) and hasattr(a, 'get_label') and 'colorbar' in a.get_label() for a in ax.figure.axes):
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=plt.Normalize(vmin=0, vmax=n_lines - 1))
        sm.set_array([])
        cb = ax.figure.colorbar(sm, ax=ax, orientation='vertical', pad=0.02)
        cb.set_ticks([0, n_lines - 1])
        cb.set_ticklabels(['outer', 'outer'])

    return slope_records
def plot_beta(ax, whitecap, boundary_index):
    n_frames = len(whitecap.A_t)
    if hasattr(whitecap, "t_A0"):
        tA0_frame = int(round(whitecap.t_A0 * whitecap.f)) + 1 # +1 to include the t_A0 frame
    else:
        tA0_frame = n_frames
    frames = np.arange(tA0_frame) # arrange(4) = 0,1,,2,3
    beta = np.full(tA0_frame, np.nan)
    # beta = whitecap.compute_beta(mode='ori', reduce="non")
    beta = whitecap.compute_beta(mode='physical', reduce="non")

    ax.plot(
        frames,
        beta,
        color="cyan",
        lw=2,
        label=r"$\beta$"
    )

    ax.set_ylabel(r"$\beta$", fontsize=14)
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    ax2.plot(
        frames,
        whitecap.crest_length_proj[:tA0_frame],
        color="orange",
        lw=1.8,
        label="Crest length (proj)"
    )
    ax2.plot(
        frames,
        whitecap.crest_length_arc[:tA0_frame],
        color="purple",
        lw=1.8,
        label="Crest length (arc)"
    )
    ax2.plot(
        frames,
        whitecap.crest_length[:tA0_frame],
        color="gray",
        lw=1.8,
        linestyle="--",
        label="Crest length"
    )
    ax2.set_ylabel("Crest length (m)", fontsize=14)
    ax2.tick_params(axis="y", labelsize=12)

    ax.axvline(
        boundary_index,
        color="green",
        lw=2,
        label="Current time"
    )
    if hasattr(whitecap, "t_A0"):
        ax.axvline(
            tA0_frame,
            color="red",
            lw=2,
            label=r"$t_{A0}$"
        )

    ax.set_title(
        f"Beta & Crest Lengths – ID: {whitecap.id} – frame: {boundary_index + whitecap.start_frame}",
        fontsize=18
    )

    ax.set_xlabel("Time", fontsize=14)
    ax.tick_params(axis="y", labelsize=12)

    duration = tA0_frame / whitecap.f
    num_items = min(int(duration) + 1, 10)
    time_ticks = np.linspace(0, duration, num_items)
    time_ticks = np.unique(np.round(time_ticks).astype(int))
    indices = time_ticks * 12
    ax.set_xticks(indices)
    ax.set_xticklabels([f"{t:d}s" for t in time_ticks], fontsize=15)

    ax.set_xlim(0, tA0_frame - 1)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
        fontsize=12
    )

    ax.grid(color="gray", linestyle="--", linewidth=0.5)


@lru_cache(maxsize=512)
def load_mat_file(file_path):
    """
    Loads MATLAB .mat files (v7.3 and earlier) safely.

    Returns:
        xyz (np.ndarray): The variable 'px_2_3D' as a NumPy array with the shape of 3*h*w.
    """
    try:
        # Try HDF5 format first (v7.3+)
        with h5py.File(file_path, 'r') as f:
            if 'px_2_3D' not in f:
                raise KeyError("'px_2_3D' not found in HDF5 file.")
            data = f['px_2_3D'][:]
            xyz = np.array(data)
            return xyz

    except (OSError, KeyError):
        # Fall back to old MATLAB format
        mat = loadmat(file_path)
        if 'px_2_3D' not in mat:
            raise KeyError(f"'px_2_3D' not found in MATLAB file {file_path}")
        xyz = np.array(mat['px_2_3D'])
        if xyz.shape[2] == 3 and xyz.ndim == 3: # pre-v7.3 stores arrays in column-major order (Fortran style) and need to be transposed
            xyz = np.transpose(xyz, (2, 1, 0))
        return xyz
@lru_cache(maxsize=512)
def cached_imread(path):
    return cv2.imread(path)

def split_blobs(array):
        """Split an array using NaNs as separators into a list of blobs."""
        if len(array)==0:
            return []
        isnan = np.isnan(array[:, 0])
        indices = np.where(isnan)[0]
        start_idx = 0
        blobs = []
        for idx in indices:
            if idx > start_idx:
                blobs.append(array[start_idx:idx])
            start_idx = idx + 1
        if start_idx < len(array):
            blobs.append(array[start_idx:])
        return blobs
def compute_normals(points, mode):
    """Estimate normal vectors using finite differences and perpendicular tangents."""
    if mode == 'forward':
        edges = np.roll(points, -1, axis=0) - points
    elif mode == 'backward':
        edges = points - np.roll(points, 1, axis=0)
    elif mode == 'central':
        edges = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    normals = np.empty_like(edges, dtype=np.float64)
    normals[:, 0] = -edges[:, 1]
    normals[:, 1] = edges[:, 0]
    
    norm = np.linalg.norm(normals, axis=1)
    normals[norm == 0] = np.nan
    normals[norm != 0] /= norm[norm != 0][:, None]
    return np.array(normals)
def circular_mean(degs, weights=None):
    """
    Calculate the circular mean of angles in degrees.
    If weights are provided, calculate the weighted circular mean.
    """
    if weights is None:
        weights = np.ones_like(degs)
    else:
        weights = np.array(weights)
    degs_rad = np.radians(degs)
    sin_mean = np.average(np.sin(degs_rad), weights=weights)
    cos_mean = np.average(np.cos(degs_rad), weights=weights)
    mean_angle_rad = np.arctan2(sin_mean, cos_mean)
    mean_angle_deg = np.degrees(mean_angle_rad)
    return mean_angle_deg
def circular_std(degs, weights=None, mode="AWDAT"):
    """
    Calculate directional spread (circular standard deviation or mean angular deviation)
    using either the Yamartino method or the AWDAT angle-based approach.

    Parameters
    ----------
    degs_rad : array-like
        Input angles in radians.
    weights : array-like, optional
        Weights for each angle. If None, equal weighting is applied.
    mode : {"yamartino", "AWDAT"}, default="yamartino"
        - "yamartino": Computes true circular standard deviation using
          vector strength (R) and Yamartino approximation.
        - "AWDAT"   : Computes average angular deviation from the mean direction
          using normalized directional vectors and dot products.

    Returns
    -------
    spread_deg : float
        Angular spread in degrees.
        - For "yamartino": circular standard deviation in degrees.
        - For "AWDAT": mean angular deviation from the mean direction.

    Notes
    -----
    When to Use Which?
    Situation |	Recommended Method
    Smooth, narrow directional distribution (Gaussian-like):	Yamartino
    Highly spread directions (e.g., foam eddies, wave splash patterns):	AWDAT
    Want classical "standard deviation"?:	Yamartino
    Want geometric mean angular error / intuitive angle difference:	AWDAT
    Possible multi-modal or ring-shaped dispersion:	AWDAT
    """
    if weights is None:
        weights = np.ones_like(degs)
    else:
        weights = np.array(weights)
    degs_rad = np.radians(degs)
    if mode == "yamartino":
        sin_mean = np.average(np.sin(degs_rad), weights=weights)
        cos_mean = np.average(np.cos(degs_rad), weights=weights)
        R = np.sqrt(sin_mean**2 + cos_mean**2)
        circular_std_rad = np.sqrt(-2 * np.log(R))
        circular_std_deg = np.rad2deg(circular_std_rad)
        return circular_std_deg
    elif mode == "AWDAT":
        all_v = np.array([np.sin(degs_rad), np.cos(degs_rad)]) * weights
        norms = np.linalg.norm(all_v, axis=0, keepdims=True)
        all_v = all_v / norms
        VV_m = np.nanmean(all_v, axis=1)
        VV_m = VV_m / np.linalg.norm(VV_m)
        dots = np.dot(all_v.T, VV_m)
        all_angles  = np.nanmean(np.degrees(np.arccos(dots)))
        return all_angles
def polygon_area(xy):
    if xy is None or len(xy) == 0:
        return 0
    
    # 1. Clean and Sort
    xy = np.unique(xy, axis=0)
    if len(xy) < 3:
        return len(xy) # Returns 1 or 2 for points/lines

    centroid = np.mean(xy, axis=0)
    angles = np.arctan2(xy[:,1] - centroid[1], xy[:,0] - centroid[0])
    xy = xy[np.argsort(angles)]
    
    # 2. Geometric Area (Shoelace Formula)
    x = xy[:, 0]
    y = xy[:, 1]
    shoelace_area = 0.5 * np.abs(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    )
    
    if shoelace_area == 0:
        return len(xy)

    # 3. Calculate Boundary Points (B)
    # The number of integer points on a segment (x1,y1) to (x2,y2) 
    # is gcd(|x2-x1|, |y2-y1|)
    boundary_points = 0
    for i in range(len(xy)):
        p1 = xy[i]
        p2 = xy[(i + 1) % len(xy)] # Next point (looping back to start)
        
        dx = abs(p2[0] - p1[0])
        dy = abs(p2[1] - p1[1])
        boundary_points += math.gcd(int(dx), int(dy))

    # 4. Apply Pick's Theorem adjusted for total inclusion
    # Total = Shoelace + (B/2) + 1
    return shoelace_area + (boundary_points / 2) + 1
def feret_min_max(boundary, n_angles=360):
    """
    Compute minimum and maximum Feret diameters.
    Parameters
    boundary : (N, 2) ndarray
    Returns
    feret_min, feret_max, theta_min, theta_max : float
    """

    try:
        hull = ConvexHull(boundary)
    except: # usually because the boundary points is not enough for convexhull
        return np.nan, np.nan, np.nan, np.nan
    pts = boundary[hull.vertices]

    thetas = np.linspace(0, np.pi, n_angles, endpoint=False)

    feret_min = np.inf
    feret_max = 0.0
    theta_min = 0.0
    theta_max = 0.0

    for theta in thetas:
        u = np.array([np.cos(theta), np.sin(theta)])
        proj = pts @ u
        D = proj.max() - proj.min()

        if D < feret_min:
            feret_min = D
            theta_min = theta
        if D > feret_max:
            feret_max = D
            theta_max = theta
    return feret_min, feret_max, theta_min, theta_max

def get_min_max_with_edge(boundary, edge_size, image_shape):
    """
    Calculate min and max coordinates with edge padding, clipped to image boundaries.

    Args:
        boundary (np.ndarray): Nx2 array of [y, x] coordinates.
        edge_size (int): Padding size.
        image_shape (tuple): Shape of the image (height, width, channels).

    Returns:
        min_y, min_x, max_y, max_x (int): Clipped coordinates.
    """
    min_y, min_x = np.floor(np.nanmin(boundary, axis=0)).astype(int)
    max_y, max_x = np.ceil(np.nanmax(boundary, axis=0)).astype(int)
    min_y = max(min_y - edge_size, 0)
    min_x = max(min_x - edge_size, 0)
    max_y = min(max_y + edge_size, image_shape[1])
    max_x = min(max_x + edge_size, image_shape[0])
    return min_y, min_x, max_y, max_x
def xyz_mask(xyz):
    mask = ~np.isnan(xyz[0, :, :])
    # if all mask elements are True
    if mask.all():
        # usually because the filler is not NaN
        c00 = xyz[2, 0, 0]
        c_end0 = xyz[2, -1, 0]
        c_0end = xyz[2, 0, -1]
        c_endend = xyz[2, -1, -1]

        if c00 == c_end0 == c_0end == c_endend:
            filler = c00
        else:
            print("Suspect mask is not available, please have a check")

        # set mask to 0 where xyz[:,:,2] equals filler
        mask[xyz[2, :, :] == filler] = False
    return mask
def plot_beta_pixel_debug(
    whitecap,
    idx,
    beta,
    envelope,
    save_dir,
    save_static_2d=True,
    save_static_3d=True,
    save_interactive_3d=True,
):
    """
    Save debug plots used when pixel-based beta looks suspicious.

    Args:
        whitecap: Whitecap instance containing boundaries and optional SOA_px/hole_boundary.
        idx: Frame count used in compute_beta (t_A0 index + 1).
        beta: Sequence of beta values up to idx.
        envelope: Alphashape/shapely polygon envelope.
        save_dir: Directory to write output files.
        save_static_2d: Save 2D boundary/envelope figure.
        save_static_3d: Save 3D matplotlib figure.
        save_interactive_3d: Save interactive Plotly HTML figure.
    """
    from itertools import combinations, product

    os.makedirs(save_dir, exist_ok=True)
    idx_1 = idx - 1
    if idx_1 < 0:
        return

    if save_static_2d:
        fig, ax = plt.subplots(figsize=(10, 8))
        cmap = plt.cm.viridis
        for i, b in enumerate(whitecap.boundary[:idx_1]):
            b = np.array(b)
            color = cmap(i / max(idx_1, 1))
            ax.plot(b[:, 0], b[:, 1], color=color, linewidth=2, label=f"Boundary {i}")
            if len(whitecap.hole_boundary[i]) > 0:
                h_b = np.array(whitecap.hole_boundary[i])
                ax.plot(
                    h_b[:, 0],
                    h_b[:, 1],
                    color=color,
                    linewidth=2,
                    linestyle="--",
                    label=f"Hole {i}",
                )

        specific_bndry = np.array(whitecap.boundary[idx_1])
        ax.plot(specific_bndry[:, 0], specific_bndry[:, 1], "r-", linewidth=2, label="Boundary")
        ax.fill(specific_bndry[:, 0], specific_bndry[:, 1], facecolor="red", alpha=0.2)

        if envelope is not None:
            if isinstance(envelope, np.ndarray):
                # envelope is a numpy array of polygon coordinates
                ax.plot(envelope[:, 0], envelope[:, 1], color="blue", lw=2, label="Alpha Shape Envelope")
            elif envelope.geom_type == "Polygon":
                x, y = envelope.exterior.xy
                ax.plot(x, y, color="blue", lw=2, label="Alpha Shape Envelope")
            elif envelope.geom_type == "MultiPolygon":
                for poly in envelope.geoms:
                    x, y = poly.exterior.xy
                    ax.plot(x, y, color="blue", lw=2)

        if len(whitecap.SOA_px[idx_1]) > 0:
            ax.plot(whitecap.SOA_px[idx_1][:, 0], whitecap.SOA_px[idx_1][:, 1], color="cyan", lw=2, label="SOA")

        ax.set_title(f"Whitecap ID {whitecap.id}: A0 & SOA Comparison, Beta is {np.nanmean(beta):.4f}", fontsize=14)
        ax.set_aspect("equal")
        fig.savefig(os.path.join(save_dir, f"SOA_{whitecap.id}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    all_points = []
    if save_static_3d or save_interactive_3d:
        for i, b in enumerate(whitecap.boundary[: (idx_1 + 1)]):
            b = np.unique(np.array(b), axis=0)
            all_points.append(np.column_stack((b, np.full(len(b), i))))

    if save_static_3d and all_points:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection="3d")
        cmap = plt.cm.viridis

        for i, b in enumerate(whitecap.boundary[: (idx_1 + 1)]):
            b = np.array(b)
            z_val = i
            color = cmap(i / max(idx_1, 1))
            ax.plot(b[:, 0], b[:, 1], z_val, color=color, linewidth=1.5, alpha=0.6)
            if len(whitecap.hole_boundary[i]) > 0:
                h_b = np.array(whitecap.hole_boundary[i])
                ax.plot(h_b[:, 0], h_b[:, 1], z_val, color=color, linewidth=1, linestyle="--")

        spec_b = np.array(whitecap.boundary[idx_1])
        ax.plot(spec_b[:, 0], spec_b[:, 1], idx_1, "r-", linewidth=3, label="Current Boundary")

        pts_array = np.vstack(all_points)
        min_x, min_y, min_z = pts_array.min(axis=0)
        max_x, max_y, max_z = pts_array.max(axis=0)
        for s, e in combinations(np.array(list(product([min_x, max_x], [min_y, max_y], [min_z, max_z]))), 2):
            if np.sum(np.abs(s - e) > 0.001) == 1:
                ax.plot3D(*zip(s, e), color="black", linestyle=":", alpha=0.3)

        all_points_3d = pts_array[~np.isnan(pts_array).any(axis=1)]
        if len(all_points_3d) > 4:
            hull = ConvexHull(all_points_3d)
            ax.plot_trisurf(
                all_points_3d[:, 0],
                all_points_3d[:, 1],
                all_points_3d[:, 2],
                triangles=hull.simplices,
                color="royalblue",
                alpha=0.2,
                edgecolor="none",
                lw=0.5,
                shade=True,
            )

        ax.set_xlabel("X px")
        ax.set_ylabel("Y px")
        ax.set_zlabel("Frame")
        ax.set_title(f"3D Whitecap ID {whitecap.id}: Beta {np.nanmean(beta):.4f}")
        ax.view_init(elev=90, azim=-90)
        fig.savefig(os.path.join(save_dir, f"SOA_{whitecap.id}_3D.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    if save_interactive_3d and all_points:
        try:
            import plotly.graph_objects as go
            import plotly.express as px
        except ImportError:
            return

        pts_array = np.vstack(all_points)
        all_points_3d = pts_array[~np.isnan(pts_array).any(axis=1)]
        cmap = px.colors.sequential.Viridis
        fig_interactive = go.Figure()

        if len(all_points_3d) > 4:
            hull = ConvexHull(all_points_3d, qhull_options='QJ')
            fig_interactive.add_trace(
                go.Mesh3d(
                    x=all_points_3d[:, 0],
                    y=all_points_3d[:, 1],
                    z=all_points_3d[:, 2],
                    i=hull.simplices[:, 0],
                    j=hull.simplices[:, 1],
                    k=hull.simplices[:, 2],
                    color="royalblue",
                    opacity=0.2,
                    name="Envelope Surface",
                )
            )

        for i, b in enumerate(whitecap.boundary[:idx_1]):
            b = np.array(b)
            color_idx = int((i / max(idx_1, 1)) * (len(cmap) - 1))
            fig_interactive.add_trace(
                go.Scatter3d(
                    x=b[:, 0],
                    y=b[:, 1],
                    z=np.full(len(b), i),
                    mode="lines",
                    line=dict(color=cmap[color_idx], width=3),
                    name=f"Frame {i}",
                    showlegend=False,
                )
            )

        spec_b = np.array(whitecap.boundary[idx_1])
        fig_interactive.add_trace(
            go.Scatter3d(
                x=spec_b[:, 0],
                y=spec_b[:, 1],
                z=np.full(len(spec_b), idx_1),
                mode="lines",
                line=dict(color="red", width=6),
                name="Current Boundary",
            )
        )

        min_x, min_y, min_z = pts_array.min(axis=0)
        max_x, max_y, max_z = pts_array.max(axis=0)
        for s, e in combinations(np.array(list(product([min_x, max_x], [min_y, max_y], [min_z, max_z]))), 2):
            if np.sum(np.abs(s - e) > 0.001) == 1:
                fig_interactive.add_trace(
                    go.Scatter3d(
                        x=[s[0], e[0]],
                        y=[s[1], e[1]],
                        z=[s[2], e[2]],
                        mode="lines",
                        line=dict(color="black", width=1, dash="dot"),
                        showlegend=False,
                        hoverinfo="none",
                    )
                )

        fig_interactive.update_layout(
            title=f"3D Whitecap ID {whitecap.id}: Beta {np.nanmean(beta):.4f}",
            scene=dict(
                xaxis_title="X px",
                yaxis_title="Y px",
                zaxis_title="Frame",
                camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0)),
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=1),
            ),
            margin=dict(l=0, r=0, b=0, t=40),
        )
        fig_interactive.write_html(os.path.join(save_dir, f"SOA_{whitecap.id}_3D_Interactive.html"))

"""
Schematic figure: three conceptual whitecap breaking schemes.

All three schemes share the same constant breaking (advection) speed and the
same mean crest length over the bubble persistence time t (0 to T_MAX
seconds), fixed at MEAN_L m. The only difference between them is how the
crest length L(t) is distributed in time:

  concave     -> crest length grows slowly then rapidly (sides cave in)
  linear      -> triangle, apex (single vertex) down
  convex      -> crest length grows rapidly then levels off (sides bulge out)

Panels are lettered (e)-(j), column by column, continuing from the (a)-(d)
of breaking_shape_examples; T_MAX plays the role of t_A0 (1 s).

Because the schemes redistribute the same mean crest length differently in
time, the crest length at t = 0 (the top, freshest foam) differs between them.

Colour encodes bubble persistence time using the jet colormap: t = 0 (top,
freshly broken) is blue, t = T_MAX (bottom, oldest foam before it
disappears) is red.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.lines import Line2D
from figure_panel_frames import frame_panels

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 20,
    "axes.linewidth": 1.0,
    "axes.titlesize": 28,
    "axes.labelsize": 24,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})

T_MAX = 1          # t_A0 (s)
N = 120
t = np.linspace(0, T_MAX, N)

MEAN_L = 1.0

P_CONCAVE = 1.8
P_CONVEX = 1.0 / 3.0


def crest_length(t, p, mean_l=MEAN_L, t_max=T_MAX):
    wmax = mean_l * (p + 1)
    return wmax * (t / t_max) ** p


schemes = [
    ("Concave", crest_length(t, P_CONCAVE)),
    ("Linear", crest_length(t, 1.0)),
    ("Convex", crest_length(t, P_CONVEX)),
]
# panel letters continue from breaking_shape_examples ((a)-(d)): top, bottom per column
panel_letters = [("e", "f"), ("g", "h"), ("i", "j")]
scheme_colors = ["tab:green", "tab:blue", "tab:red"]

wmax_common = max(w.max() for _, w in schemes)

fig = plt.figure(figsize=(20, 9.5))
gs = fig.add_gridspec(
    2, 3, height_ratios=[1.25, 3],
    left=0.07, right=0.90, bottom=0.13, top=0.86,
    hspace=0.75, wspace=0.48,
)
top_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
bottom_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
for ax in bottom_axes[1:]:
    ax.sharey(bottom_axes[0])

cmap = plt.get_cmap("jet")

for top_ax, ax, color, (title, w), (letter_top, letter_bottom) in zip(
        top_axes, bottom_axes, scheme_colors, schemes, panel_letters):
    mean_l = np.trapz(w, t) / T_MAX

    # shape factor C_Lτ = ∫0^1 [L'(s) τ'(s)/(L̄ τ̄)] ds, with s = t/T_MAX and
    # τ'(s)/τ̄ = 1 - 2s for a linearly-decaying bubble-persistence weight.
    s = t / T_MAX
    C_Ltau = np.trapz((w / mean_l) * (1 - 2 * s), s)
    print(f"{title}: mean_l={mean_l:.3f} m, C_Ltau={C_Ltau:.3f}")

    # --- top: L(t) vs t line plot, aligned above its corresponding shape ---
    top_ax.plot(t, w, color=color, lw=3.0)
    top_ax.axhline(mean_l, color="k", ls="--", lw=1.8)
    top_ax.text(
        T_MAX * 0.97, mean_l, rf"$\bar L$={mean_l:.2f} m",
        ha="right", va="bottom", fontsize=18,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )
    top_ax.set_title(title, pad=12)
    top_ax.set_xlim(0, T_MAX)
    top_ax.set_ylim(0, w.max() * 1.18)
    top_ax.set_xlabel("Time elapsed (s)", fontsize=24)
    top_ax.set_ylabel("$L(t)$ (m)", fontsize=24)
    top_ax.tick_params(labelsize=20)
    top_ax.spines[["top", "right"]].set_visible(False)
    top_ax.text(-0.22, 1.12, f"({letter_top})", transform=top_ax.transAxes,
                ha="left", va="bottom", fontsize=26)

    # --- bottom: shape panel ---
    left = -w / 2
    right = w / 2
    verts = list(zip(left, t)) + list(zip(right[::-1], t[::-1]))
    path = Path(verts + [verts[0]])
    patch = PathPatch(path, facecolor="none", edgecolor="none")
    ax.add_patch(patch)

    wmax = w.max()
    grad = np.linspace(T_MAX, 0, 500).reshape(-1, 1) * np.ones((1, 2))
    im = ax.imshow(
        grad,
        extent=[-wmax * 0.6, wmax * 0.6, 0, T_MAX],
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=T_MAX,
    )
    im.set_clip_path(patch)

    ax.plot(left, t, color="k", lw=1.2)
    ax.plot(right, t, color="k", lw=1.2)
    ax.plot([left[-1], right[-1]], [T_MAX, T_MAX], color="k", lw=1.2)

    # equal-area rectangle: same area as the shape, width = time-mean crest length
    rect = Rectangle(
        (-mean_l / 2, 0), mean_l, T_MAX,
        fill=False, edgecolor="k", linestyle="--", linewidth=2.0, zorder=6,
    )
    ax.add_patch(rect)
    # double arrow across the rectangle: its width is the time-mean crest length
    y_arrow = 0.15 * T_MAX
    ax.annotate("", xy=(mean_l / 2, y_arrow), xytext=(-mean_l / 2, y_arrow),
                arrowprops=dict(arrowstyle="<->", color="k", lw=2.0,
                                shrinkA=0, shrinkB=0), zorder=7)
    ax.text(0, y_arrow + 0.03 * T_MAX, r"$\bar L$", ha="center", va="bottom",
            fontsize=22, zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    final_l = w.max()
    ax.text(
        0.5, 1.04, rf"$L(t_{{A_0}})$ = {final_l:.2f} m",
        transform=ax.transAxes, ha="center", fontsize=20,
    )
    ax.text(-0.22, 1.04, f"({letter_bottom})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=26)
    ax.set_xlim(-wmax_common * 0.55, wmax_common * 0.55)
    ax.set_ylim(0, T_MAX * 1.05)
    ax.set_aspect("auto")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Crest length $L(t)$ (m)")

yticks = np.linspace(0, T_MAX, 6)
bottom_axes[0].set_yticks(yticks)
bottom_axes[0].set_yticklabels([f"{v:g}" for v in yticks])
bottom_axes[0].set_ylabel("Time Elapsed (s)")

cbar_ax = fig.add_axes([0.93, 0.13, 0.02, 0.62])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=T_MAX))
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Bubble persistence time (s)", fontsize=24)
cbar.ax.tick_params(labelsize=20)
cbar.ax.invert_yaxis()

# fig.suptitle(
#     "Whitecap Evolution Shapes Influence on Timescale",
#     fontsize=28, y=0.99,
# )

frame_panels(fig, [[top_ax, ax] for top_ax, ax in zip(top_axes, bottom_axes)])
fig.savefig("W_stat/acq_data/breaking_shape_schemes.png", dpi=600, bbox_inches="tight")
fig.savefig("W_stat/acq_data/breaking_shape_schemes.pdf", bbox_inches="tight")
plt.show()

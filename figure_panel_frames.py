"""Thin enclosing frames for multi-axis publication panels, and the tiler that
consolidates a figure's panels into the single file AGU requires at revision.

AGU, Text and Graphics Requirements: "each figure file must be complete and
contain all parts of a single numbered figure. In other words, a figure with
multiple parts must be consolidated into a single cohesive file ... Separate
files for different parts of a figure cannot be accommodated."

Run this module to rebuild every consolidated figure:
    python figure_panel_frames.py            (from Tracking/)
"""
import os

from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox


def frame_panels(fig, panels, pad=0.009):
    """Enclose each group of axes/text/legends after layout has settled."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artists in panels:
        bounds = Bbox.union([
            artist.get_tightbbox(renderer) for artist in artists
        ]).transformed(fig.transFigure.inverted())
        fig.add_artist(Rectangle(
            (bounds.x0 - pad, bounds.y0 - pad),
            bounds.width + 2 * pad, bounds.height + 2 * pad,
            transform=fig.transFigure, fill=False, edgecolor='0.65',
            linewidth=0.9, clip_on=False, zorder=0,
        ))


PANEL_LABEL_FONTSIZE = 30   # same for every 12 x 9 in paper panel


def panel_label(ax, text, fontsize=PANEL_LABEL_FONTSIZE, pad=(10, -8)):
    """Paper panel label such as '(a)' in the top left corner inside the axes, in bold.

    ``pad`` is the (right, down) offset in points from the corner; mathtext in the label (the
    Figure 8 timescales) stays in the normal math font.
    """
    return ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=pad,
                       textcoords='offset points', ha='left', va='top', fontsize=fontsize,
                       fontweight='bold', zorder=10)


# ---------------------------------------------------------------------------
# Panel consolidation: tile the per-panel PDFs onto one page, vector preserved.
# ---------------------------------------------------------------------------
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'Draft_Paper_overleaf_fixed', 'imgs')

# One entry per multi-part figure in main.tex / SI.tex, keyed by its \label.
# `rows` mirrors the subfigure grid the LaTeX used; `letters` is only for
# panels whose letter was typeset by LaTeX rather than drawn by panel_label.
PAPER_FIGURES = {
    'fig:ctauL': dict(out='fig_ctauL.pdf', rows=[
        ['breaking_shape_examples.pdf'],
        ['breaking_shape_schemes.pdf'],
    ]),
    'fig:cov_pdf': dict(out='fig_cov_pdf.pdf', rows=[
        ['PDF_assembly_int_0_1_fracctaubarcbartau_d_t_t_A_0.pdf',
         'PDF_assembly_int_0_1_fractauLbartaubarL_d_t_t_A_0.pdf'],
        ['PDF_assembly_int_0_1_fraccLbarcbarL_d_t_t_A_0.pdf',
         'PDF_assembly_int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0.pdf'],
    ]),
    'fig:shape_factor_validation': dict(out='fig_shape_factor_validation.pdf', rows=[
        ['scatter_assembly_cltauCov.pdf', 'tau_lambda_covariance_ratio.pdf'],
    ]),
    'fig:cdf_assembly': dict(out='fig_cdf_assembly.pdf', rows=[
        ['CDF_assembly_cb_vs_cumN.pdf', 'CDF_assembly_cb_vs_cumA.pdf'],
        ['CDF_assembly_tA0_vs_cumN.pdf', 'CDF_assembly_tA0_vs_cumA.pdf'],
    ]),
    'fig:parameter_distributions': dict(out='fig_parameter_distributions.pdf', rows=[
        ['scatter_assembly_BetaC.pdf', 'scatter_assembly_cltauC.pdf'],
        ['scatter_assembly_Ta0Beta_ll.pdf', 'scatter_assembly_Ta0cltau_l.pdf'],
    ]),
    'fig:int_timescale_closure': dict(out='fig_int_timescale_closure.pdf', rows=[
        ['int2.pdf', 'int1.pdf'],
    ]),
    'fig:element_tau_comparison': dict(out='fig_element_tau_comparison.pdf', rows=[
        ['element_tau.pdf', 'element_tA0_approx.pdf'],
        ['element_tA0_approx_mean.pdf', 'element_tA0_const.pdf'],
        ['element_tA0.pdf', 'element_c2.pdf'],
    ]),
    'fig:ct_ctau': dict(out='fig_ct_ctau.pdf', rows=[
        ['ct_values_all.pdf', 'tau_interp_all.pdf'],
    ]),
    # SI: these four carried their (a)-(d) as LaTeX text under each minipage,
    # so the letters have to be drawn into the consolidated file instead.
    'si:fig:cdf_assembly': dict(out='fig_si_cdf_assembly.pdf', letters=True, rows=[
        ['CDF_assembly_cb_vs_cumN_by_cp.pdf', 'CDF_assembly_cb_vs_cumA_by_cp.pdf'],
        ['CDF_assembly_tA0_vs_cumN_by_Tp.pdf', 'CDF_assembly_tA0_vs_cumA_by_Tp.pdf'],
    ]),
}

LETTERS = 'abcdefghijklmnop'


def combine_panels(rows, out_path, img_dir=IMG_DIR, gap_frac=0.04,
                   row_gap_frac=0.025, letters=False, letter_size=34):
    """Tile per-panel PDFs onto one page and write it to `out_path`.

    `rows` is a list of lists of file names, one inner list per row of the
    grid. Within a row every panel gets an equal share of the page width (as
    the equal-width subfigure boxes did) and keeps its own aspect ratio;
    shorter panels are centred vertically in the row. Page width is taken from
    the widest row at the panels' natural size, so nothing is up- or
    downsampled and text keeps the size it had in the standalone figure.

    Vector content is copied through with show_pdf_page, so the result is not
    a rasterisation. Returns (width, height) of the page in points.
    """
    import fitz

    docs = {}

    def page_of(name):
        if name not in docs:
            path = name if os.path.isabs(name) else os.path.join(img_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            docs[name] = fitz.open(path)
        return docs[name][0]

    # natural size of every panel
    size = {n: (page_of(n).rect.width, page_of(n).rect.height)
            for row in rows for n in row}

    # page width: the widest row laid out at natural size
    page_w = 0.0
    for row in rows:
        natural = sum(size[n][0] for n in row)
        page_w = max(page_w, natural / (1.0 - gap_frac * (len(row) - 1)))
    gap = gap_frac * page_w
    row_gap = row_gap_frac * page_w

    # row geometry
    geom = []
    for row in rows:
        col_w = (page_w - gap * (len(row) - 1)) / len(row)
        heights = [col_w * size[n][1] / size[n][0] for n in row]
        geom.append((col_w, heights, max(heights)))
    page_h = sum(g[2] for g in geom) + row_gap * (len(rows) - 1)
    if letters:
        page_h += letter_size * 1.5 * len(rows)

    out = fitz.open()
    page = out.new_page(width=page_w, height=page_h)
    k = 0
    y = 0.0
    for row, (col_w, heights, row_h) in zip(rows, geom):
        x = 0.0
        for name, h in zip(row, heights):
            top = y + (row_h - h) / 2.0
            page.show_pdf_page(fitz.Rect(x, top, x + col_w, top + h),
                               docs[name], 0)
            if letters:
                page.insert_text((x + col_w / 2.0 - letter_size * 0.6,
                                  y + row_h + letter_size),
                                 '(%s)' % LETTERS[k], fontname='hebo',
                                 fontsize=letter_size)
            k += 1
            x += col_w + gap
        y += row_h + row_gap + (letter_size * 1.5 if letters else 0.0)

    out.save(out_path)
    out.close()
    for d in docs.values():
        d.close()
    return page_w, page_h


def build_paper_figures(img_dir=IMG_DIR, only=None):
    """Rebuild every consolidated figure listed in PAPER_FIGURES."""
    made = []
    for label, spec in PAPER_FIGURES.items():
        if only and label not in only:
            continue
        out_path = os.path.join(img_dir, spec['out'])
        try:
            w, h = combine_panels(spec['rows'], out_path, img_dir=img_dir,
                                  letters=spec.get('letters', False))
        except FileNotFoundError as exc:
            print('  SKIP %-30s missing panel: %s' % (label, exc))
            continue
        n = sum(len(r) for r in spec['rows'])
        print('  %-30s -> %-34s %d panels, %.0f x %.0f pt'
              % (label, spec['out'], n, w, h))
        made.append(out_path)
    return made


if __name__ == '__main__':
    print('Consolidating multi-part figures into single files (AGU revision rule):')
    build_paper_figures()

"""Reproduce every figure of the paper from the archived data.

    python make_figures.py              # all figures
    python make_figures.py --list       # show the figure -> script map and stop
    python make_figures.py W_acq.py     # rerun one script, then re-tile

Each plotting script is run unmodified, with ``Figure.savefig`` wrapped so that a
vector .pdf is written beside every .png (the scripts save .png only). The panels
land in ``W_stat/acq_data/``; they are then copied into ``figures/panels/`` and
tiled into the one-file-per-figure PDFs that AGU requires at revision, written to
``figures/``.

The figures as published are kept in ``figures/published/`` for comparison.

Figure 1a (``breaking_shape_examples.pdf``) is the only panel that cannot be
rebuilt here: it is drawn from the raw stereo imagery, which is far too large to
archive (see README). The published panel is shipped in ``figures/panels/`` so
that Figure 1 still tiles; ``pipeline/breaking_ex.py`` is the code that made it.
"""
import os
import runpy
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure

HERE = os.path.dirname(os.path.abspath(__file__))
ACQ = os.path.join(HERE, 'W_stat', 'acq_data')
FIGDIR = os.path.join(HERE, 'figures')
PANELS = os.path.join(FIGDIR, 'panels')

# script -> the figures of the paper it contributes panels to
SCRIPTS = [
    ('breaking_shape.py',    'Figure 1, schematic panels'),
    ('W_acq.py',             'Figures 2, 7, 8, 9'),
    ('W_PDF_assembly.py',    'Figure 3 (dimensionless covariances)'),
    ('W_scatter_assemble.py', 'Figures 4a, 6, S1'),
    ('W_cov_tau_lambda.py',  'Figures 4b, S3'),
    ('W_CDF_assembly.py',    'Figures 5, S2'),
]

_savefig = Figure.savefig


def _savefig_with_pdf(self, fname, *args, **kwargs):
    """Write the .png the script asked for, and a vector .pdf beside it."""
    _savefig(self, fname, *args, **kwargs)
    if isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith('.png'):
        _savefig(self, os.path.splitext(str(fname))[0] + '.pdf', *args,
                 **dict(kwargs, format='pdf'))


def run_scripts(only=None):
    Figure.savefig = _savefig_with_pdf
    try:
        for script, what in SCRIPTS:
            if only and script not in only:
                continue
            print('\n' + '=' * 72)
            print('%s  ->  %s' % (script, what))
            print('=' * 72)
            sys.argv = [script]
            runpy.run_path(os.path.join(HERE, script), run_name='__main__')
    finally:
        Figure.savefig = _savefig


def collect_panels():
    """Copy every panel PDF the tiler needs out of W_stat/acq_data."""
    from figure_panel_frames import PAPER_FIGURES
    wanted = {f for spec in PAPER_FIGURES.values() for row in spec['rows'] for f in row}
    wanted |= set(SINGLE)
    found = {}
    for root, _dirs, files in os.walk(ACQ):
        for f in files:
            if f in wanted:
                found[f] = os.path.join(root, f)
    os.makedirs(PANELS, exist_ok=True)
    for f, src in sorted(found.items()):
        shutil.copy2(src, os.path.join(PANELS, f))
    missing = sorted(wanted - set(found))
    print('\ncollected %d/%d panels into figures/panels/' % (len(found), len(wanted)))
    for m in missing:
        have = os.path.exists(os.path.join(PANELS, m))
        print('   %s %s' % ('kept shipped copy:' if have else 'MISSING:', m))
    return missing


# single-panel figures: copied straight through, no tiling needed
SINGLE = {
    'Lambda_Distribution_all_acq.pdf': 'Figure 2',
    'scatter_assembly_cltauR.pdf': 'Figure S1',
    'tau_lambda_covariance.pdf': 'Figure S3',
}


def main():
    if '--list' in sys.argv:
        for script, what in SCRIPTS:
            print('%-24s %s' % (script, what))
        return
    os.chdir(HERE)          # the scripts use paths relative to the repository root
    sys.path.insert(0, HERE)
    only = [a for a in sys.argv[1:] if a.endswith('.py')] or None
    run_scripts(only)
    collect_panels()

    from figure_panel_frames import build_paper_figures
    print('\nTiling the multi-part figures (one file per figure, AGU revision rule):')
    build_paper_figures(img_dir=PANELS)
    for f in os.listdir(PANELS):
        if f.startswith('fig_'):
            shutil.move(os.path.join(PANELS, f), os.path.join(FIGDIR, f))
    for name, label in SINGLE.items():
        src = os.path.join(PANELS, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(FIGDIR, name))
            print('  %-34s -> figures/%s' % (label, name))
    print('\nDone. The paper figures are in figures/.')


if __name__ == '__main__':
    main()

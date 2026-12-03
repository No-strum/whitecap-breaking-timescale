"""Run a plotting script unchanged, but write a vector .pdf next to every .png it saves.

Figure.savefig is wrapped for the duration of the run; plt.savefig goes through it
too. The .pdf gets the same keyword arguments (bbox_inches, facecolor, ...) as
the .png, with format='pdf'.

Usage:  python run_with_pdf.py W_acq.py [args...]      (from Tracking/, env `wass`)
"""
import os
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure

_savefig = Figure.savefig


def _savefig_with_pdf(self, fname, *args, **kwargs):
    _savefig(self, fname, *args, **kwargs)
    if isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith('.png'):
        pdf_kwargs = dict(kwargs, format='pdf')
        _savefig(self, os.path.splitext(str(fname))[0] + '.pdf', *args, **pdf_kwargs)


Figure.savefig = _savefig_with_pdf

if __name__ == '__main__':
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name='__main__')

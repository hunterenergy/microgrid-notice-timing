"""Compact manuscript Figure 6. Labels are added by LaTeX; original data and 9 pt font retained. Source: plot_fig5.py."""

from pathlib import Path
import argparse
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

SIZE = (165 / 25.4, 55 / 25.4)
BLUE, LIGHT, DARK, OCHRE = '#0072B2', '#E3E3E3', '#303030', '#E69F00'

def configure_fonts(font_dir=None):
    if font_dir:
        for path in Path(font_dir).rglob('*'):
            if path.suffix.lower() in ('.ttf', '.otf', '.ttc'):
                fm.fontManager.addfont(str(path))
    paths = {}
    for role, style, weight in [('regular', 'normal', 'normal'),
                                ('bold', 'normal', 'bold'),
                                ('italic', 'italic', 'normal')]:
        prop = fm.FontProperties(family='Times New Roman', style=style, weight=weight)
        try:
            path = fm.findfont(prop, fallback_to_default=False)
        except ValueError as exc:
            raise RuntimeError(f'Missing Times New Roman {role}; supply --font-dir. No substitute export.') from exc
        if fm.FontProperties(fname=path).get_name() != 'Times New Roman':
            raise RuntimeError(f'Wrong font for {role}: {path}')
        paths[role] = path
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.serif': ['Times New Roman'],
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
        'figure.titlesize': 9, 'axes.titleweight': 'normal', 'font.weight': 'normal',
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
        'mathtext.sf': 'Times New Roman', 'mathtext.tt': 'Times New Roman',
        'mathtext.cal': 'Times New Roman:italic', 'mathtext.fallback': None,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .6,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'axes.unicode_minus': True, 'text.color': DARK, 'axes.labelcolor': DARK,
        'axes.edgecolor': DARK, 'xtick.color': DARK, 'ytick.color': DARK,
        'legend.frameon': False, 'legend.handlelength': 1.5,
        'legend.handletextpad': .5, 'legend.labelspacing': .35,
        'legend.borderaxespad': 0, 'legend.borderpad': 0,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.bbox': None,
        'figure.constrained_layout.use': False,
    })
    return paths

def canvas():
    return plt.figure(figsize=SIZE, dpi=150)

def axes(fig, box):
    ax = fig.add_axes(box)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(pad=3)
    return ax

def heading(fig, x, letter, title):
    # One figure-coordinate baseline for both panel labels; no axis-relative drift.
    fig.text(x, .965, f'({letter})', ha='left', va='top', fontsize=9,
             fontweight='bold', gid='panel_label')
    fig.text(x + .041, .965, title, ha='left', va='top', fontsize=9,
             fontweight='normal', linespacing=1.08, gid='panel_heading')

def note(ax, x, y, label, dx=0, dy=5, ha='center', va='bottom', **kwargs):
    return ax.annotate(label, (x, y), xytext=(dx, dy), textcoords='offset points',
                       ha=ha, va=va, fontsize=9, annotation_clip=False, **kwargs)

def finish(fig, number, args, font_paths):
    out = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / 'images'
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.canvas.draw()
        fig.savefig(out / f'fig{number}.png', dpi=600, bbox_inches=None)
        if not args.preview_only:
            fig.savefig(out / f'fig{number}.pdf', bbox_inches=None,
                        metadata={'Title': f'Figure {number}', 'Creator': 'Matplotlib'})
    bad = [str(w.message) for w in caught if 'Glyph' in str(w.message) or 'font' in str(w.message).lower()]
    assert not bad, bad
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font-dir', help='Local directory with Times New Roman fonts')
    parser.add_argument('--output-dir', help='Default: directory containing this script')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    fonts = configure_fonts(args.font_dir)
    finish(build_figure(), NUMBER, args, fonts)

NUMBER = 6
DATA = {'K': [190,380,760], 'eta': .95, 'valley_price':470.,
        'gas_cost':670., 'peak_grid_cost':1350.,
        'min': [0.,0.,-421.74], 'mean':[10.998704,28.542200,3.860617],
        'max':[286.60,743.73,172.24]}

def build_figure():
    kk=np.asarray(DATA['K'])
    delivered=DATA['valley_price']/DATA['eta']**2+2*kk/DATA['eta']
    assert np.allclose(delivered, [920.78,1320.78,2120.78],atol=.005,rtol=0)
    fig=canvas()
    a=axes(fig,[.12,.28,.35,.55])
    b=axes(fig,[.645,.28,.33,.55])
    a.plot(kk,delivered,'o-',color=BLUE,lw=.9,ms=4)
    a.axhline(DATA['gas_cost'],color=DARK,lw=.8,ls=':')
    a.axhline(DATA['peak_grid_cost'],color=OCHRE,lw=.8,ls='--')
    for k,v in zip(kk,delivered):
        note(a,k,v,f'{v:.2f}',dy=6)
    a.set(xlim=(100,865),xticks=kk,ylim=(0,2500),yticks=[0,500,1000,1500,2000],
          xlabel='Throughput cost, K\n(CNY/MWh)',ylabel='Unit supply cost\n(CNY/MWh)')
    fig.legend(handles=[Line2D([],[],color=DARK,lw=.8,ls=':',label='Gas turbine'),
                        Line2D([],[],color=OCHRE,lw=.8,ls='--',label='Peak-period grid purchase')],
               loc='upper left',bbox_to_anchor=(.12,.99),fontsize=9)
    for k,lo,mean,hi in zip(kk,DATA['min'],DATA['mean'],DATA['max']):
        b.vlines(k,lo,hi,color=DARK,lw=.9)
        b.hlines([lo,hi],k-18,k+18,color=DARK,lw=.9)
        b.plot(k,mean,'D',color=BLUE,ms=4.5,mec='white',mew=.4,zorder=3)
        note(b,k,hi,f'{hi:.2f}',dy=5)
        note(b,k,lo,'0' if lo==0 else f'{lo:.2f}'.replace('-','−'),dy=-7,va='top')
    b.axhline(0,color=DARK,lw=.6,alpha=.7,zorder=0)
    b.set(xlim=(100,865),xticks=kk,ylim=(-760,960),yticks=[-400,0,400,800],
          xlabel='Throughput cost, K\n(CNY/MWh)',ylabel='Timing effect, ΔV\n(CNY per case)')
    fig.legend(handles=[Line2D([],[],color=DARK,lw=.9,marker='_',ms=6,label='Min–max'),
                        Line2D([],[],color=BLUE,ls='',marker='D',ms=4.5,label='Mean')],
               loc='upper left',bbox_to_anchor=(.645,.99),ncol=2,columnspacing=1.2,fontsize=9)
    return fig

if __name__ == '__main__':
    main()

"""Compact manuscript Figure 7. Labels are added by LaTeX; original data and 9 pt font retained. Source: plot_fig6.py."""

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

SIZE = (165 / 25.4, 50 / 25.4)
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

NUMBER = 7
DATA = {'VH_counts':[40,41,15], 'delta_counts':[17,63,16],
        'contributions':[15.581367,.067784], 'mean_delta':15.649151}

def build_figure():
    assert sum(DATA['VH_counts'])==sum(DATA['delta_counts'])==96
    assert abs(sum(DATA['contributions'])-DATA['mean_delta'])<2e-6
    fig=canvas()
    a=axes(fig,[.10,.29,.35,.53])
    b=axes(fig,[.765,.29,.215,.53])
    styles=[dict(color=BLUE,edgecolor=BLUE),dict(color=LIGHT,edgecolor='white'),
            dict(color='white',edgecolor='#858585',hatch='///')]
    for y,counts in zip([1,0],[DATA['VH_counts'],DATA['delta_counts']]):
        left=0
        for i,(n,style) in enumerate(zip(counts,styles)):
            a.barh(y,n,left=left,height=.4,linewidth=.5,**style)
            a.text(left+n/2,y,str(n),ha='center',va='center',fontsize=9,
                   color='white' if i==0 else DARK)
            left+=n
    a.set(xlim=(0,96),xticks=[0,24,48,72,96],ylim=(-.6,1.6),
          yticks=[1,0],yticklabels=[r'$V_\mathrm{H}$',r'$\Delta V$'],
          xlabel='Number of scheduled cases')
    fig.legend(handles=[Patch(facecolor=BLUE,label='Above 1 CNY'),
                        Patch(facecolor=LIGHT,label='Within ±1 CNY'),
                        Patch(facecolor='white',edgecolor='#858585',hatch='///',label='Undefined')],
               loc='upper left',bbox_to_anchor=(.075,.98),ncol=3,columnspacing=1.2,fontsize=9)
    for y,value in zip([1,0],DATA['contributions']):
        b.plot([0,value],[y,y],color=BLUE,lw=1)
        b.plot(value,y,'o',color=BLUE,ms=4)
        note(b,value,y,f'{value:.2f}',dx=4,dy=0,ha='left',va='center')
    b.set(xlim=(0,20),xticks=[0,5,10,15],ylim=(-.6,1.6),yticks=[1,0],
          yticklabels=['Normal operation or\nevening grid outage','Other realized events'],
          xlabel='Contribution to mean ΔV\n(CNY per comparable case)')
    b.axvline(0,color=DARK,lw=.6)
    return fig

if __name__ == '__main__':
    main()

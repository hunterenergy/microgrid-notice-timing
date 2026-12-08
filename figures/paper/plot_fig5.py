"""Figure 5: compact layout; data embedded from the user brief."""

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

SIZE = (165 / 25.4, 60 / 25.4)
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
        fig.savefig(out / f'fig{number}_preview.png', dpi=180, bbox_inches=None)
        if not args.preview_only:
            fig.savefig(out / f'fig{number}.pdf', bbox_inches=None,
                        metadata={'Title': f'Figure {number}', 'Creator': 'Matplotlib'})
            fig.savefig(out / f'fig{number}.png', dpi=600, bbox_inches=None)
    bad = [str(w.message) for w in caught if 'Glyph' in str(w.message) or 'font' in str(w.message).lower()]
    if bad:
        raise RuntimeError('Font/glyph warning: ' + '; '.join(bad))
    from PIL import Image
    with Image.open(out / f'fig{number}_preview.png') as im:
        im.convert('L').save(out / f'fig{number}_grayscale.png')
    (out / f'fig{number}_metadata.json').write_text(json.dumps({
        'size_mm': [165, 60], 'base_font_pt': 9, 'png_dpi': 600,
        'font_paths': font_paths, 'embedded_plot_data': DATA,
        'source': 'User supplied figure brief; local results used only for verification',
        'canvas_not_cropped': True, 'glyph_warnings': bad,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font-dir', help='Local directory with Times New Roman fonts')
    parser.add_argument('--output-dir', help='Default: images subdirectory beside this script')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    fonts = configure_fonts(args.font_dir)
    finish(build_figure(), NUMBER, args, fonts)

NUMBER = 5
# Release correction: the archived X10 notice policy charges 0.102114 MWh
# during 02:00–18:00; an earlier manuscript chart displayed zero.
DATA = {'labels': ['Full catalog /\nEarly disclosure', 'Full catalog /\nHourly observation',
                   'X10 set /\nHourly observation'],
        'charged_mwh': [0.,1.2663069623,0.10211405241218821], 'stored_mwh': [.597,1.800,.597],
        'daily_cost_cny': [8504.73,9248.46,8504.73],
        'cost_changes_cny': [595.16,-765.70,914.27], 'net_change_cny': 743.73}

def build_figure():
    assert abs(sum(DATA['cost_changes_cny'])-DATA['net_change_cny']) < 1e-9
    assert abs(DATA['daily_cost_cny'][1]-DATA['daily_cost_cny'][0]-DATA['net_change_cny']) < 1e-9
    fig = canvas()
    a = axes(fig, [.080, .20, .445, .66])
    b = axes(fig, [.665, .20, .32, .66])
    xx=np.arange(3)
    for values, shift, color in [(DATA['charged_mwh'], -.18, OCHRE),
                                 (DATA['stored_mwh'], .18, BLUE)]:
        a.bar(xx+shift, values, width=.30, color=color, edgecolor=DARK,
              linewidth=.4, zorder=2)
        for x,v in zip(xx+shift, values):
            note(a, x, v, '0' if v==0 else f'{v:.3f}', dy=4)
    a.set(xticks=xx, xticklabels=DATA['labels'], xlim=(-.43,2.43),
          ylim=(0,2.15), yticks=[0,.5,1,1.5,2], ylabel='Energy (MWh)')
    a.tick_params(axis='x', length=0, pad=5)
    fig.legend(handles=[Patch(facecolor=OCHRE, edgecolor=DARK, linewidth=.4,
                              label='Charged, 02:00–18:00'),
                        Patch(facecolor=BLUE, label='Stored at 18:00')],
               loc='upper left', bbox_to_anchor=(.075,.985), ncol=2, columnspacing=.7, handlelength=1.2, handletextpad=.35, fontsize=9)
    # Per user revision, daily cost totals remain in DATA but are not drawn.
    cumulative=0.
    for x,change in enumerate(DATA['cost_changes_cny']):
        end=cumulative+change
        b.bar(x, change, bottom=cumulative, width=.62,
              color=BLUE if change>0 else OCHRE, linewidth=0, zorder=2)
        note(b, x, max(cumulative,end) if change>0 else min(cumulative,end),
             f'{change:+.2f}'.replace('-', '−'), dy=4 if change>0 else -5,
             va='bottom' if change>0 else 'top')
        if x<2:
            b.plot([x+.31,x+1-.31], [end,end], color=DARK, lw=.6)
        cumulative=end
    b.bar(3, DATA['net_change_cny'], width=.62, color=DARK, zorder=2)
    note(b,3,DATA['net_change_cny'], f'+{DATA["net_change_cny"]:.2f}',dy=4)
    b.axhline(0,color=DARK,lw=.6,zorder=1)
    b.set(xticks=np.arange(4), xticklabels=['Grid\npurchases','Gas\nturbine',
          'Battery\nthroughput','Net\nchange'], xlim=(-.4,3.4), ylim=(-540,1110),
          yticks=[-250,0,250,500,750,1000], ylabel='Change in daily cost (CNY)')
    b.tick_params(axis='x', length=0, pad=5)
    return fig

if __name__ == '__main__':
    main()

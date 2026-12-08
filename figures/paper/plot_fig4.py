"""Figure 4: compact layout; data embedded from the user brief."""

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

SIZE = (165 / 25.4, 58 / 25.4)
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
        'size_mm': [165, 58], 'base_font_pt': 9, 'png_dpi': 600,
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

NUMBER = 4
DATA = {'dates': ['Mar 15', 'Jun 15', 'Sep 15', 'Dec 15'],
        'initial_mwh': [.5, 1.5],
        'positive_zero_based_columns': [[1, 2, 4, 9], [1, 2, 4, 9],
            [1, 2, 4, 9], [], [1, 2, 4, 9], [], [], []],
        'day_mean_delta': [78.47, 16.32, 19.38, 0.00]}

def build_figure():
    matrix = np.zeros((8,12), dtype=int)
    for row, cols in enumerate(DATA['positive_zero_based_columns']):
        matrix[row, cols] = 1
    assert matrix.sum() == 16 and not matrix[:,3].any()
    assert abs(np.mean(DATA['day_mean_delta'])-28.542200) < .005
    fig = canvas()
    a = axes(fig, [.20, .245, .50, .605])
    b = axes(fig, [.79, .245, .20, .605])
    a.spines[['left','bottom']].set_visible(False)
    for row in range(8):
        y = 7-row
        for col in range(12):
            positive = matrix[row, col] == 1
            a.add_patch(Rectangle((col-.5, y-.5), 1, 1,
                                 facecolor=BLUE if positive else LIGHT,
                                 edgecolor='white', linewidth=.65))
            if positive:
                a.plot(col, y, 'o', color='white', ms=2.3)
    for boundary in [1.5, 3.5, 5.5]:
        a.axhline(boundary, color=DARK, lw=.55)
    a.set(xlim=(-.5,11.5), ylim=(-.5,7.5), xticks=np.arange(12),
          xticklabels=[f'X{i:02d}' for i in range(1,13)], yticks=[], xlabel='Notice')
    a.tick_params(axis='x', length=0, pad=5)
    transform = blended_transform_factory(fig.transFigure, a.transData)
    for index, date in enumerate(DATA['dates']):
        a.text(.027, 6.5-2*index, date, transform=transform, fontsize=9,
               ha='left', va='center', clip_on=False)
    for row in range(8):
        a.text(.159, 7-row, f'{DATA["initial_mwh"][row%2]:.1f}', transform=transform,
               ha='center', va='center', fontsize=9, clip_on=False)
    fig.text(.027, .875, 'Date', fontsize=9, ha='left', va='bottom')
    fig.text(.159, .875, r'$E_0$ (MWh)', fontsize=9, ha='center', va='bottom')
    fig.legend(handles=[(Patch(facecolor=BLUE),
                         Line2D([], [], marker='o', ls='', color='white', ms=2.3)),
                        Patch(facecolor=LIGHT)], labels=['Positive', 'Numerically zero'],
               handler_map={tuple: HandlerTuple(ndivide=1)},
               loc='upper left', bbox_to_anchor=(.235, .985), ncol=2,
               columnspacing=1.3, fontsize=9)
    for y, mean in zip([6.5,4.5,2.5,.5], DATA['day_mean_delta']):
        b.plot([0, mean], [y,y], color=BLUE, lw=1)
        b.plot(mean, y, marker='D', ms=4.3, color=BLUE)
        note(b, mean, y, f'{mean:.2f}', dx=5, dy=0, ha='left', va='center')
    b.set(ylim=(-.5,7.5), xlim=(-6,115), yticks=[], xticks=[0,40,80],
          xlabel='Mean ΔV\n(CNY per case)')
    b.spines['left'].set_visible(False)
    b.axvline(0, color=DARK, lw=.6)
    return fig

if __name__ == '__main__':
    main()

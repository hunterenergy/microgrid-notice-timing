"""Figure 2: compact layout; data embedded from the user brief."""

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

NUMBER = 2
DATA = {'weights': ['Uniform', 'Catalog order', 'Reverse catalog order'],
        'VR': [-.340720, -.979043, .368549],
        'VH': [28.201480, 30.636933, 26.715195],
        'delta': [28.542200, 31.615975, 26.346646],
        'VH_sign_counts': [26, 66, 4], 'delta_sign_counts': [16, 80, 0]}

def build_figure():
    assert np.allclose(np.array(DATA['VH'])-DATA['VR'], DATA['delta'], atol=2e-6, rtol=0)
    assert sum(DATA['VH_sign_counts']) == sum(DATA['delta_sign_counts']) == 96
    fig = canvas()
    a = axes(fig, [.205, .245, .295, .605])
    b = axes(fig, [.715, .245, .26, .605])
    yy = np.array([2, 1, 0])
    for y, vr, vh, delta in zip(yy, DATA['VR'], DATA['VH'], DATA['delta']):
        a.plot([vr, vh], [y, y], color=LIGHT, lw=2, zorder=1)
        a.plot(vr, y, 'o', ms=4.7, mfc='white', mec=OCHRE, mew=.8, zorder=3)
        a.plot(vh, y, 's', ms=4.5, mfc=BLUE, mec=BLUE, zorder=3)
        note(a, (vr+vh)/2, y, f'+{delta:.2f}', dy=6)
    a.axvline(0, color=DARK, lw=.6, alpha=.7, zorder=0)
    a.set(yticks=yy, yticklabels=DATA['weights'], ylim=(-.65, 2.65),
          xlim=(-3, 36), xticks=[0, 10, 20, 30],
          xlabel='Mean notice value\n(CNY per case)')
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=OCHRE,
                              label='Early disclosure (02:00)', ms=4.7),
                        Line2D([], [], marker='s', ls='', color=BLUE,
                              label='Hourly observation', ms=4.5)],
               loc='upper left', bbox_to_anchor=(.070, .985), ncol=2, columnspacing=.8, handlelength=1.1, handletextpad=.35, fontsize=9)
    for y, vh, delta in zip(yy, DATA['VH_sign_counts'], DATA['delta_sign_counts']):
        b.barh(y+.16, vh, height=.27, color=BLUE, zorder=2)
        b.barh(y-.16, delta, height=.27, color=OCHRE, edgecolor=DARK,
               hatch='///', linewidth=.4, zorder=2)
        note(b, vh, y+.16, str(vh), dx=4, dy=0, ha='left', va='center')
        note(b, delta, y-.16, str(delta), dx=4, dy=0, ha='left', va='center')
    b.set(yticks=yy, yticklabels=['Positive', 'Numerically zero', 'Negative'],
          ylim=(-.65, 2.65), xlim=(0, 94), xticks=[0, 20, 40, 60, 80],
          xlabel='Number of cases')
    fig.legend(handles=[Patch(facecolor=BLUE, label=r'Direct value, $V_\mathrm{H}$'),
                        Patch(facecolor=OCHRE, edgecolor=DARK, hatch='///',
                              label=r'Timing effect, $\Delta V$')],
               loc='upper left', bbox_to_anchor=(.605, .985), ncol=2, columnspacing=.8, handlelength=1.1, handletextpad=.35, fontsize=9)
    return fig

if __name__ == '__main__':
    main()

"""Compact Figure 3, using the frozen R7 summary without altering source data.

Run: python figures/paper/plot_fig3.py
Use --preview for the PNG-only visual inspection stage.
Panel labels are deliberately absent; the manuscript supplies them in LaTeX.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "runs/R7/confirmation_time/summary.csv"
OUTPUT = HERE / "images"
SIZE_MM = (165, 58)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    original_bytes = SOURCE.read_bytes()
    digest = hashlib.sha256(original_bytes).hexdigest()
    s = pd.read_csv(SOURCE)
    assert len(s) == 8 and s.defined_tasks.eq(96).all()
    assert not s.isna().any().any()
    assert s.confirmation_hour.tolist() == [2, 4, 6, 7, 8, 10, 14, 18]
    fm.findfont(fm.FontProperties(family="Times New Roman"), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "font.weight": "normal", "axes.linewidth": .6,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "savefig.bbox": None,
        "text.color": "#303030", "axes.labelcolor": "#303030",
        "xtick.color": "#303030", "ytick.color": "#303030",
        "axes.edgecolor": "#303030", "legend.frameon": False,
    })
    x = s.confirmation_hour.to_numpy()
    blue, dark = "#0072B2", "#303030"
    orange = "#E69F00"
    fig = plt.figure(figsize=(SIZE_MM[0] / 25.4, SIZE_MM[1] / 25.4), dpi=180)
    a = fig.add_axes([.12, .205, .35, .665])
    b = fig.add_axes([.64, .205, .345, .665])
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlim=(1.3, 19.2), xticks=x, xlabel="Event confirmation time (h)")
        ax.axvline(8, color=dark, lw=.6, ls=(0, (3, 3)), alpha=.6, zorder=0)
        ax.tick_params(length=3, pad=3)
    fig.text(.12, .98, "All 96 cases", fontsize=9, va="top")
    notice, = a.plot(x, s.mean_notice_value, "o-", color=blue, lw=1, ms=4)
    a.axhline(0, color=dark, lw=.5, alpha=.5, zorder=0)
    a.set(ylim=(-4, 35), yticks=[0, 10, 20, 30],
          ylabel="Mean notice value\n(CNY per case)")
    for hour, dx, ha in [(4, 0, "center"), (7, -5, "right"),
                         (8, -5, "right"), (18, 0, "center")]:
        value = float(s.loc[s.confirmation_hour.eq(hour), "mean_notice_value"].iloc[0])
        a.annotate(f"{value:.2f}".replace("-", "−"), (hour, value),
                   xytext=(dx, 6), textcoords="offset points", ha=ha,
                   va="bottom", fontsize=9)
    without, = b.plot(x, s.x10_without_charge_before08, "o-", color=blue,
                      lw=1, ms=4, label="Without notice")
    with_notice, = b.plot(x, s.x10_with_charge_before08, "s--", color=orange,
                         lw=.9, ms=4, mfc="white", mew=.8, label="With notice")
    b.set(ylim=(0, 1.7), yticks=[0, .5, 1, 1.5],
          ylabel="Energy charged before 08:00\n(MWh)")
    fig.legend(*b.get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.985, .98), ncol=2, borderaxespad=0,
               borderpad=0, handlelength=1.5, handletextpad=.5, columnspacing=1)
    for hour, col, dx, dy, ha in [
        (4, "x10_with_charge_before08", -5, 6, "center"),
        (7, "x10_without_charge_before08", -5, 6, "right"),
        (18, "x10_without_charge_before08", 0, 6, "center"),
    ]:
        value = float(s.loc[s.confirmation_hour.eq(hour), col].iloc[0])
        b.annotate(f"{value:.3f}", (hour, value), xytext=(dx, dy),
                   textcoords="offset points", ha=ha, va="bottom", fontsize=9)
    for line, column in [
        (notice, "mean_notice_value"),
        (without, "x10_without_charge_before08"),
        (with_notice, "x10_with_charge_before08"),
    ]:
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), s[column].to_numpy())
    issues = []  # Layout and numeric assertions below are self-contained.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    overlaps = []
    for (ta, aa), (tb, bb) in itertools.combinations(texts, 2):
        if (min(aa.x1, bb.x1) - max(aa.x0, bb.x0) > 1 and
                min(aa.y1, bb.y1) - max(aa.y0, bb.y0) > 1):
            overlaps.append([ta.get_text(), tb.get_text()])
    assert not issues and not overlaps, (issues, overlaps)
    assert all(t.get_fontsize() == 9 for t, _ in texts)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "fig3.png", dpi=600, bbox_inches=None, facecolor="white")
    qa = {"size_mm": SIZE_MM, "font_pt": 9, "source_sha256": digest,
          "rows": len(s), "cases_per_time": 96, "series_values_unchanged": True,
          "layout_issues": issues, "text_overlaps": overlaps,
          "latex_label_top_left_percent_of_width": {"a": [2.5, .70], "b": [54, .70]}}
    if not args.preview:
        import fitz
        fig.savefig(OUTPUT / "fig3.pdf", bbox_inches=None, facecolor="white")
        with fitz.open(OUTPUT / "fig3.pdf") as doc:
            for font in doc[0].get_fonts():
                name, ext, kind, content = doc.extract_font(font[0])
                assert "TimesNewRoman" in name and len(content) > 100 and kind != "Type3"
            assert abs(doc[0].rect.width * 25.4 / 72 - SIZE_MM[0]) < .001
            assert abs(doc[0].rect.height * 25.4 / 72 - SIZE_MM[1]) < .001
        qa["font_embedding_verified"] = True
    assert SOURCE.read_bytes() == original_bytes
    print(json.dumps(qa, ensure_ascii=False, indent=2))
    plt.close(fig)


if __name__ == "__main__":
    main()

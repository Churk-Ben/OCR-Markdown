"""Build the paper's vector figures. Only the two bundled JSON files are needed."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / "data/results.json").read_text(encoding="utf-8"))
AUDIT = json.loads((ROOT / "data/split_audit.json").read_text(encoding="utf-8"))
C, N, M = D["casia"], D["notes"], D["memorization"]
INK, BLUE, TEAL, RUST = "#172C3C", "#365D82", "#08796D", "#AA4E22"
LIGHT, GRID, MUTED = "#E6EDF2", "#D3DFE6", "#466072"
WIDTH = 6.4
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.linewidth": 0.5,
        "grid.color": GRID,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "figure.dpi": 150,
        "savefig.facecolor": "white",
    }
)


def check():
    assert AUDIT["grouped"]["chars"] == C["chars"] and AUDIT["grouped"]["any_hit"] == 0
    assert len(AUDIT["random_counts"]) == 100
    assert [sum(v) for v in C["edits_before_after"]] == [C["epochs"][i][2] for i in (0, 2)]
    sub = C["newline_subset"]
    assert [sum(x) for x in zip(sub["edits_before_after"], sub["other_edits"])] == [1095, 231]
    for group in (C, N):
        assert sum(group["paired_improved_tied_worse"]) == group["lines"]
    totals = [sum(v) for v in list(zip(*N["pages"]))[1:]]
    assert totals == [N["lines"], N["chars"], *map(sum, N["edits_before_after"]), 24, 18, 39, 42]
    assert sum(N["pilot"]["unchanged_space_punctuation"]) == N["pilot"]["lines"]
    assert min(C["epochs"][1:], key=lambda e: e[2])[0] == 1800
    assert M["autoregressive"][-1] == M["ctc"][-1] == M["lines"]


def heading(f, x, text):
    f.text(x, 0.955, text, weight="bold", fontsize=9.3, va="top")


def legend(f, handles, y=0.00):
    f.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, y),
        handlelength=1.45,
        handletextpad=0.55,
        columnspacing=1.9,
        borderaxespad=0,
    )


def errors():
    f = plt.figure(figsize=(WIDTH, 2.10))
    panels = [
        (C, "a   CASIA validation", 0.018, 0.17, 0.335, 980, [0, 200, 400, 600, 800]),
        (N, "b   Notebook holdout", 0.545, 0.65, 0.33, 26, [0, 5, 10, 15, 20]),
    ]
    for data, title, head, x, width, limit, ticks in panels:
        heading(f, head, title)
        ax = f.add_axes((x, 0.29, width, 0.52))
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.set(xlim=(0, limit), ylim=(-0.48, 2.48), xticks=ticks)
        ax.set_yticks([2, 1, 0], ["Substitutions", "Deletions", "Insertions"])
        for values, color, offset in zip(data["edits_before_after"], (BLUE, TEAL), (0.18, -0.18)):
            for y, v in zip((2, 1, 0), values):
                ax.barh(y + offset, v, height=0.3, color=color)
                ax.annotate(
                    str(v),
                    (v, y + offset),
                    xytext=(3, 0),
                    textcoords="offset points",
                    color=color,
                    va="center",
                    fontsize=8.0,
                    weight="bold",
                )
    legend(f, [Patch(color=BLUE, label="Base OvisOCR3"), Patch(color=TEAL, label="After CASIA adaptation")])
    return f


def architecture():
    f = plt.figure(figsize=(WIDTH, 2.44))
    a = f.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(0, 40))
    a.axis("off")

    def box(x, y, w, h, title, detail="", color=BLUE, face="#F1F5F8"):
        a.add_patch(
            FancyBboxPatch(
                (x, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.01,rounding_size=0.6",
                linewidth=0.8,
                facecolor=face,
                edgecolor=color,
            )
        )
        a.text(
            x + w / 2,
            y + (0.99 if detail else 0),
            title,
            ha="center",
            va="center",
            weight="bold",
            color=color,
            fontsize=8.25,
        )
        if detail:
            a.text(x + w / 2, y - 1.45, detail, ha="center", va="center", fontsize=7.6)

    def arrow(x, y, u, v):
        a.annotate(
            "",
            xy=(u - 0.16, v),
            xytext=(x + 0.16, y),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, mutation_scale=8, color=MUTED, shrinkA=0, shrinkB=0),
        )

    a.text(1, 37.4, "a   Training from scratch", weight="bold", fontsize=9.3)
    box(1, 28.6, 17.5, 8.0, "Line crop", "Grayscale")
    box(22.3, 28.6, 18.8, 8.0, "MiniResNet", "Stride 8")
    box(45, 28.6, 21, 8.0, "Transformer", "4-layer encoder")
    box(72.5, 32.2, 26.5, 5.9, "CTC head", "Frame scores")
    box(72.5, 25.1, 26.5, 5.9, "AR decoder", "3 causal layers")
    arrow(18.5, 28.6, 22.3, 28.6)
    arrow(41.1, 28.6, 45, 28.6)
    for y in (32.2, 25.1):
        arrow(66, 28.6, 72.5, y)
    a.plot([1, 99], [20.3, 20.3], color=GRID, lw=0.8)
    a.text(1, 16.6, "b   Adapting OvisOCR3", weight="bold", fontsize=9.3)
    box(1, 9.6, 17.5, 8, "Line crop", "RGB")
    box(22.3, 9.6, 18.8, 8, "Vision stack", "Frozen")
    box(45, 9.6, 30.0, 8, "Language model", "Frozen base + LoRA", TEAL, "#E9F5F3")
    box(79, 9.6, 20, 8, "Transcript", "Greedy decode")
    for x, u in [(18.5, 22.3), (41.1, 45), (75, 79)]:
        arrow(x, 9.6, u, 9.6)
    a.text(45, 1.75, "Prompt tokens", ha="center", va="center", fontsize=7.9, color=MUTED)
    a.plot([53.0, 60], [1.75, 1.75], color=MUTED, lw=0.85)
    arrow(59.84, 1.75, 60.16, 5.6)
    return f


def overlap():
    f = plt.figure(figsize=(WIDTH, 1.93))
    a = f.add_axes((0.237, 0.315, 0.63, 0.505))
    counts = AUDIT["random_counts"]
    data = [(mean(r[0] for r in counts), mean(r[1] for r in counts), 800)]
    for k in ["grouped", "test_against_train", "test_against_pool"]:
        r = AUDIT[k]
        data.append((r["exact"], r["any_hit"], r["n"]))
    f.text(0.238, 0.91, "Share of held-out lines", fontsize=9, weight="bold", va="center")
    f.text(0.99, 0.91, "Any match", fontsize=8.2, weight="bold", va="center", ha="right")
    a.set_axisbelow(True)
    a.grid(axis="x")
    a.set(xlim=(0, 100), ylim=(-0.55, 3.55))
    a.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    a.set_yticks([3, 2, 1, 0], ["Random validation", "Grouped validation", "Test vs. training", "Test vs. full pool"])
    a.tick_params(axis="y", pad=5)
    for y, (exact, hits, size) in zip((3, 2, 1, 0), data):
        start = 0
        for n, color in [(exact, BLUE), (hits - exact, TEAL), (size - hits, LIGHT)]:
            a.barh(y, 100 * n / size, left=start, height=0.68, color=color)
            start += 100 * n / size
        a.text(119, y, f"{100 * hits / size:.1f}%", ha="right", va="center", weight="bold", fontsize=8.4)
    legend(
        f,
        [
            Patch(color=BLUE, label="Exact text"),
            Patch(color=TEAL, label="Shared fragment only"),
            Patch(color=LIGHT, label="No match"),
        ],
    )
    return f


def hybrid():
    f = plt.figure(figsize=(WIDTH, 2.39))
    heading(f, 0.017, "a   Recall on the 32 training lines")
    heading(f, 0.537, "b   Image controls at step 600")
    a = f.add_axes((0.067, 0.31, 0.405, 0.50))
    b = f.add_axes((0.564, 0.31, 0.415, 0.50))
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y")
        ax.set(ylim=(-1.9, 37), yticks=[0, 8, 16, 24, 32])
    for key, color, offset, marker, ls in [("autoregressive", BLUE, -0.165, "o", "-"), ("ctc", RUST, 0.165, "s", "--")]:
        a.plot(
            M["updates"],
            M[key],
            color=color,
            ls=ls,
            marker=marker,
            lw=1.6,
            mfc="white" if key == "ctc" else color,
            mew=1.4,
            ms=4.1 if key == "ctc" else 5.6,
        )
        for j, value in enumerate(M[key + "_controls"]):
            b.bar(j + offset, value, 0.28, color=color)
            b.text(j + offset, value + 0.8, str(value), va="bottom", ha="center", fontsize=8, color=color)
    a.set(xlim=(230, 625), xticks=M["updates"], xlabel="Optimizer step")
    b.set(xlim=(-0.5, 2.5))
    b.set_xticks([0, 1, 2], M["controls"])
    b.set_xlabel("Image condition")
    legend(
        f,
        [
            Line2D([], [], color=BLUE, marker="o", ms=4.5, label="Autoregressive"),
            Line2D([], [], color=RUST, ls="--", marker="s", mfc="white", ms=4.5, label="CTC"),
        ],
    )
    return f


def learning():
    f = plt.figure(figsize=(WIDTH, 2.02))
    trained = C["epochs"][1:]
    for x, title, data, color, limits, ticks, fmt in [
        (0.09, "a   Mean training loss", [r[1] for r in trained], BLUE, (0, 0.067), [0, 0.02, 0.04, 0.06], ".4f"),
        (
            0.59,
            "b   Validation CER (%)",
            [r[2] * 100 / C["chars"] for r in trained],
            TEAL,
            (1.10, 1.417),
            [1.10, 1.20, 1.30, 1.40],
            ".3f",
        ),
    ]:
        heading(f, x - 0.069, title)
        a = f.add_axes((x, 0.2, 0.385, 0.58))
        a.set_axisbelow(True)
        a.grid(axis="y")
        a.set(xlim=(0.67, 3.33), ylim=limits, yticks=ticks)
        a.set_xticks([1, 2, 3], ["Epoch 1", "Epoch 2", "Epoch 3"])
        a.axvspan(1.76, 2.24, color="#EDF4F4", zorder=0)
        a.plot([1, 2, 3], data, marker="o", color=color, lw=1.6, ms=5)
        for i, value in enumerate(data, 1):
            a.annotate(
                format(value, fmt),
                (i, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=color,
                weight="bold",
                fontsize=8.1,
            )
    return f


def sensitivity():
    f = plt.figure(figsize=(WIDTH, 2.39))
    pages = N["pages"]
    scenarios = [pages] + [[p for p in pages if p != omit] for omit in pages]
    labels = ["All five pages"] + ["Omit " + p[0] for p in pages]
    for which, x, title, col, color in [
        (0, 0.17, "a   Strict CER reduction", 3, BLUE),
        (1, 0.608, "b   Weighted CER reduction", 5, TEAL),
    ]:
        heading(f, (0.013, 0.53)[which], title)
        a = f.add_axes((x, 0.244, 0.36, 0.57))
        a.set(xlim=(0, 1.58), ylim=(-0.5, 5.5), xticks=[0, 0.4, 0.8, 1.2])
        a.set_yticks(range(6), labels[::-1] if not which else [""] * 6)
        a.set_axisbelow(True)
        a.grid(axis="x")
        a.axhline(4.5, ls="--", color="#8298A5", lw=0.7)
        a.axhspan(-0.46, 0.46, color="#FDF1EA", zorder=0)
        for y, rows in zip(range(5, -1, -1), scenarios):
            delta = 100 * sum(r[col] - r[col + 1] for r in rows) / sum(r[2] for r in rows)
            ink = color if y != 0 else RUST
            a.plot([0, delta], [y, y], color=ink, lw=2.4 if y == 5 else 1.3)
            a.plot(delta, y, marker="o", ms=5.0, color=ink, mfc=ink if y in (0, 5) else "white", mew=1.2)
            a.text(
                delta + 0.065,
                y,
                f"{delta:.2f}",
                va="center",
                color=ink,
                fontsize=8.1,
                weight="bold" if y in (0, 5) else "normal",
            )
    f.text(0.555, 0.035, "Base minus adapted CER (percentage points)", ha="center", fontsize=8.5)
    return f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--png-dir", type=Path, help="Also save 300 dpi PNG files for presentations.")
    args = parser.parse_args()
    check()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
    for build in (errors, architecture, overlap, hybrid, learning, sensitivity):
        fig = build()
        name = build.__name__
        fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        if args.png_dir:
            fig.savefig(args.png_dir / f"{name}.png", dpi=300)
        print("Created", name)
        plt.close(fig)

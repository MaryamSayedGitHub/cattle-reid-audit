"""Two explanatory drawings for the report: the run order of the scripts, and which cows and dates the protocol uses.
Called by build_report.py -> outputs/figures/pipeline.png, outputs/figures/protocol.png. Counts are read from outputs/*.json."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
GREY, BLUE, GREEN, RED, YELLOW = "#f0efec", "#d9e8fa", "#d5ecd5", "#f6d5d5", "#fbeccb"


def box(ax, x, y, w, h, title, text="", color=GREY, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=color, ec=LINE, lw=.8))
    ax.text(x + w / 2, y + h * (.68 if text else .5), title, ha="center", va="center", size=size, weight="bold", color=INK)
    if text:
        ax.text(x + w / 2, y + h * .32, text, ha="center", va="center", size=size - 1.5, color=MUTED)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=1, shrinkB=1))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def pipeline(path, tau):
    steps = [("1. Load the data", "load.py", "Read the table and the embeddings.\nCorrect the wrong ids (cow_083, 081, 115, one image).", BLUE),
             ("2. Audit the vendor", "audit_vendor, open_set_preview", "Repeat the 99.7%. Then ask: were the test cows really new?", GREY),
             ("3. Check the data", "check_videos, check_mislabels,\ncheck_081_136, pair_grid", "Look for wrong labels and for one cow under two ids.", GREY),
             ("4. Fair protocol", "run_protocol (uses protocol.py)", f"500 random splits. Choose the threshold ({tau}),\nthen test it on other cows.", GREEN),
             ("5. Matrices and ROC", "evaluation_pipeline, roc_curve", "Compare: vendor test, then unseen cows, then our protocol.", GREEN),
             ("6. Stress checks", "robustness, extra_cows, herd_growth,\nper_cow_lighting, tau_rule", "Does it hold with other dates, more cows, dark images?", YELLOW),
             ("7. Build the report", "build_report", "Read every result from outputs/ and write the PDF.", BLUE)]
    h, gap = .86, .3
    fig, ax = canvas(9.6, len(steps) * (h + gap) - gap + .2)
    y = len(steps) * (h + gap) - gap + .1 - h
    for i, (title, scripts, what, color) in enumerate(steps):
        box(ax, .1, y, 3.7, h, title, scripts, color, 10.5)
        ax.text(4.05, y + h / 2, what, va="center", size=11, color=INK, linespacing=1.4)
        if i < len(steps) - 1:
            arrow(ax, 1.95, y, 1.95, y - gap)
        y -= h + gap
    fig.savefig(path, dpi=150); plt.close(fig)


def protocol(path, ids, trained, unseen, cows, pool, herd, cal, test, counts):
    fig, ax = canvas(9.6, 7.2)
    ax.set_ylim(-.3, 6.9)
    box(ax, 3.3, 6.1, 3.0, .7, f"{ids} ids in the data", size=11)
    arrow(ax, 4.2, 6.1, 2.2, 5.6); arrow(ax, 5.4, 6.1, 6.9, 5.6)
    box(ax, .5, 4.8, 3.4, .8, f"{trained} ids: seen in training", "not used: the model knows them", RED)
    box(ax, 5.2, 4.8, 3.9, .8, f"{unseen} ids = {cows} cows: never seen", "after correcting the wrong ids", GREEN)
    arrow(ax, 6.2, 4.8, 3.6, 4.35); arrow(ax, 7.85, 4.8, 7.85, 4.35)
    box(ax, .3, 3.55, 5.95, .8, f"{pool} cows can be registered", "mixed again in each of the 500 splits", GREEN)
    box(ax, 6.4, 3.55, 2.9, .8, f"{cows - pool} cows with few images", "strangers in every test", GREEN)
    for x in (1.7, 4.8, 7.2):
        arrow(ax, 3.3, 3.55, x, 3.1)
    arrow(ax, 8.2, 3.55, 8.2, 3.1)
    box(ax, .3, 2.3, 2.9, .8, f"{herd} registered cows", "the system should know them", BLUE)
    box(ax, 3.35, 2.3, 2.9, .8, f"{cal} strangers", "used to CHOOSE the threshold", YELLOW)
    box(ax, 6.4, 2.3, 2.9, .8, f"{test} other strangers", f"{test - cows + pool} + {cows - pool}, used to TEST it", GREY)
    ax.text(.3, 1.78, "Dates for the registered cows, and what the 50 cows have in each period", size=10.5, weight="bold", color=INK)
    box(ax, .3, .75, 2.5, .8, "up to 16 Feb", "register: up to 10 images", BLUE)
    box(ax, 2.9, .75, 1.1, .8, "gap", "5 days", "#ffffff", 9.5)
    box(ax, 4.1, .75, 2.4, .8, "21 to 29 Feb", "choose the threshold", YELLOW)
    box(ax, 6.6, .75, 2.7, .8, "from 1 March", "final test", GREY)
    for x, k in ((1.55, "registration"), (3.45, "gap"), (5.3, "choosing"), (7.95, "test")):
        ax.text(x, .62, f"{counts[k]['images']} images\n{counts[k]['cows']} cows", ha="center", va="top", size=9.5, weight="bold", color=INK)
    arrow(ax, .3, .12, 9.3, .12)
    ax.text(9.3, -.12, "time", ha="right", size=9.5, color=MUTED)
    ax.text(.3, -.12, "2020. Strangers are never registered, so any of their later images can be used.", size=9, color=MUTED)
    fig.savefig(path, dpi=150); plt.close(fig)

"""Final test: our embedder against the vendor's embeddings, on the 50 test cows, with exactly the audit's protocol
(500 splits, threshold chosen on the choosing part, scored on the test part).

python embedder/test_embedder.py
-> outputs/embedder/test.json, outputs/figures/embedder_vs_vendor.png, outputs/figures/embedder_training.png

Run validate.py before this script: its scores are part of the figure. Settings are compared there; tuning by the score of this test would make it unfair.
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import SETTINGS
from dataset import HERE, images, load
from model import Embedder, embed
from train import RESULTS, WEIGHTS


FIGURES = HERE.parent / "outputs" / "figures"


def audit_scores(emb):
    """(numbers, confusion counts) of the audit for any embedding array whose rows follow metadata.csv."""
    import evaluation_pipeline
    import run_protocol
    run_protocol.emb = emb.astype(np.float32)
    res = run_protocol.run()
    _, _, after = evaluation_pipeline.fair_stage(run_protocol, ())
    scores = dict(final_score=evaluation_pipeline.accuracy(after)["balanced"], threshold=res["tau_per_draw"], **res["animal_bootstrap"])
    return scores | dict(row_rates=evaluation_pipeline.rates(after)), after


def wrong_names(top=3):
    """The most common wrong names in the test part: known cow, the name it got, share of all wrong names.
    Uses the embeddings audit_scores put in run_protocol."""
    import run_protocol as R
    pool, count = R.P.make_pool(R.meta, R.splits), Counter()
    for i in range(R.N_DRAWS):
        d = R.one_draw(pool, i)
        t = d["tst"]
        name = t["gal_lab"][(R.emb[t["idx"]] @ R.emb[t["gal_idx"]].T).argmax(1)]
        wrong = (t["best"] >= d["tau"]) & t["known"] & ~t["correct"]
        count.update((str(a), str(b)) for a, b in zip(t["animal"][wrong], name[wrong]))
    return [dict(cow=a, logged_as=b, share=round(n / count.total(), 4)) for (a, b), n in count.most_common(top)]


def draw_comparison(vendor, ours):
    """The final confusion matrix of both models. vendor, ours: (numbers, counts) from audit_scores."""
    from evaluation_pipeline import draw
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7))
    for ax, name, (scores, counts) in zip(axes, ("Vendor's model", "Our model (DINOv2)"), (vendor, ours)):
        draw(ax, counts, f"{name}, threshold {scores['threshold']['median']:.2f}", False)
    fig.text(.5, .015, "Final test images of the 50 cows, 500 draws pooled. Each model uses its own threshold.", ha="center", size=9, color="#52514e")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(FIGURES / "embedder_vs_vendor.png", dpi=150)
    plt.close(fig)


def draw_training(log, validation):
    """Left: loss per epoch. Right: final score of each validation fold and their average."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2))
    epochs, loss = [r["epoch"] for r in log], [r["loss"] for r in log]
    axes[0].plot(epochs, loss, color="#257de0", lw=2, marker="o", ms=5)
    axes[0].set_title("Training loss (lower is better, lowest possible 1.10)", size=10)
    axes[0].set_xlabel("epoch")
    axes[0].set_xticks(epochs)
    names = [f"fold {i + 1}" for i in range(len(validation["folds"]))] + ["average"]
    values = [100 * s["final_score"] for s in (*validation["folds"], validation["average"])]
    axes[1].barh(names, values, color=["#9cc4f2"] * (len(names) - 1) + ["#257de0"], height=.6)
    for y, v in enumerate(values):
        axes[1].text(v + 1, y, f"{v:.1f}%", va="center", size=9)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 110)
    axes[1].set_xticks(range(0, 101, 20))
    axes[1].set_title("Validation: final score on cows left out of the training (%)", size=10)
    for ax, axis in zip(axes, ("both", "x")):
        ax.grid(alpha=.25, axis=axis)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "embedder_training.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    model = SETTINGS["model"]
    meta, vendor, _, _ = load()
    net = Embedder(model["backbone"], model["embedding_dim"], pretrained=False)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    ours = embed(net.to("cuda" if torch.cuda.is_available() else "cpu"), images(meta))
    v, o = audit_scores(vendor), audit_scores(ours)
    res = dict(vendor=v[0], ours=o[0] | dict(most_common_wrong_names=wrong_names()))
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_comparison(v, o)
    draw_training(json.loads((RESULTS / "training.json").read_text())["epochs"], json.loads((RESULTS / "validation.json").read_text()))
    (RESULTS / "test.json").write_text(json.dumps(res, indent=1))
    print(f"{'':16s}{'vendor':>10s}{'ours':>10s}")
    print(f"{'threshold':16s}{res['vendor']['threshold']['median']:10.2f}{res['ours']['threshold']['median']:10.2f}")
    print(f"{'final_score':16s}" + "".join(f"{100 * res[k]['final_score']:9.1f}%" for k in ("vendor", "ours")))
    for m in ("silent", "review", "auto_correct", "false_accept", "wrong_known"):
        print(f"{m:16s}" + "".join(f"{100 * res[k][m]['point']:9.1f}%" for k in ("vendor", "ours")))

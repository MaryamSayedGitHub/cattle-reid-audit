"""Final test: our embedder against the vendor's embeddings, on the 50 test cows, with exactly the audit's protocol
(500 splits, threshold chosen on the choosing part, scored on the test part).

python embedder/test_embedder.py
-> outputs/embedder/test.json, outputs/figures/embedder_vs_vendor.png, outputs/figures/embedder_training.png

The kept epoch was chosen on the validation cows. Tuning by this score would make the test unfair.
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


def draw_training(log):
    """Loss and validation score per epoch; the saved epoch is marked."""
    epochs = [r["epoch"] for r in log]
    best = max(log, key=lambda r: r["right_at_1pct_silent"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2))
    for ax, key, scale, title in ((axes[0], "loss", 1, "Training loss (lower is better, lowest possible 1.10)"),
                                  (axes[1], "right_at_1pct_silent", 100, "Validation: known cows under the right name (%)")):
        values = [scale * r[key] for r in log]
        ax.plot(epochs, values, color="#257de0", lw=2, marker="o", ms=5)
        ax.plot(best, values[best - 1], "o", ms=11, color="#f47230")
        ax.annotate(f"saved: epoch {best}", (best, values[best - 1]), xytext=(0, 14 if key == "loss" else -20), textcoords="offset points", ha="center", size=9)
        ax.set_title(title, size=10)
        ax.set_xlabel("epoch")
        ax.set_xticks(epochs)
        ax.grid(alpha=.25)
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
    draw_training(json.loads((RESULTS / "training.json").read_text())["epochs"])
    (RESULTS / "test.json").write_text(json.dumps(res, indent=1))
    print(f"{'':16s}{'vendor':>10s}{'ours':>10s}")
    print(f"{'threshold':16s}{res['vendor']['threshold']['median']:10.2f}{res['ours']['threshold']['median']:10.2f}")
    print(f"{'final_score':16s}" + "".join(f"{100 * res[k]['final_score']:9.1f}%" for k in ("vendor", "ours")))
    for m in ("silent", "review", "auto_correct", "false_accept", "wrong_known"):
        print(f"{m:16s}" + "".join(f"{100 * res[k][m]['point']:9.1f}%" for k in ("vendor", "ours")))

"""Validation of the training settings on the 94 training cows, in 3 folds. The 50 test cows are not read.

python embedder/validate.py            3 trainings, about 20 minutes
python embedder/validate.py --wandb    also draw the loss live on Weights & Biases

Each training learns from two folds and is scored on the third one with the rules of the audit. Use it to compare settings of config.yaml.
Writes outputs/embedder/validation.json.
"""
import argparse
import json

import numpy as np

from config import SETTINGS
from dataset import P, images, load, make_folds, split_cows
from model import embed
from train import RESULTS, fit, start_wandb


def audit_scores(emb, meta, cows, draws=200, n_choose=5, n_test=5):
    """Average over `draws` random roles: some cows registered, 5 strangers to choose the threshold, other strangers to score it."""
    pool = P.make_pool(meta, None, exclude=set(meta.animal_id) - set(cows))
    rows = []
    for i in range(draws):
        rng = np.random.default_rng([77, i])
        order = list(rng.permutation(pool["animals"]))
        choose, herd = order[:n_choose], order[n_choose + n_test:]
        test = order[n_choose:n_choose + n_test] + pool["test_only"]
        early = P.score(emb, pool, herd, pool["early"], choose, ["early", "late"], rng)
        late = P.score(emb, pool, herd, pool["late"], test, ["early", "late"], rng)
        r = P.at(P.curves(late), P.choose_tau(P.curves(early)))
        rows.append([(r["ok_known"] + 1 - r["false_accept"]) / 2, r["silent"], r["review"]])
    return dict(zip(("final_score", "silent", "review"), np.mean(rows, 0).round(4).tolist()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb", action="store_true", help="also send settings and scores to Weights & Biases")
    args = ap.parse_args()
    meta, _, vendor_splits, _ = load()
    meta, pictures = meta.reset_index(drop=True), images(meta)
    folds, scores = make_folds(split_cows(meta, vendor_splits)["train"]), []
    for i, held_out in enumerate(folds):
        print(f"fold {i + 1} of {len(folds)}")
        run = start_wandb(f"validation_fold{i + 1}") if args.wandb else None
        net, _ = fit(sorted(c for f in folds if f is not held_out for c in f), meta, pictures, run)
        rows = np.flatnonzero(meta.animal_id.isin(held_out))
        emb = np.zeros((len(meta), SETTINGS["model"]["embedding_dim"]), np.float32)
        emb[rows] = embed(net, pictures[rows])
        scores.append(audit_scores(emb, meta, held_out))
        print("  ", scores[-1])
        if run:
            run.summary.update(scores[-1])
            run.finish()
    average = {k: round(float(np.mean([s[k] for s in scores])), 4) for k in scores[0]}
    print("average", average)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "validation.json").write_text(json.dumps(dict(settings=SETTINGS, folds=scores, average=average), indent=1))

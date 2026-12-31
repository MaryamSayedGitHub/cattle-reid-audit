"""Score of an embedder on the 20 validation cows. Used to choose which epoch to keep."""
import numpy as np
from sklearn.metrics import roc_auc_score

from dataset import P


def validation_scores(emb, meta, cows, draws=200, registered=12):
    """Each draw registers 12 of the cows and keeps 8 as strangers. Registration and later dates as in the audit.
    rank1                 known-cow images whose best match is the right cow (no threshold)
    auc                   how well the similarity separates known cows from strangers
    right_at_1pct_silent  known-cow images accepted under the right name at the smallest threshold with silent error <= 1%"""
    def rows(period):
        return {c: np.flatnonzero(((meta.animal_id == c) & period).to_numpy()) for c in cows}
    pool = dict(gal=rows(meta.capture_date <= P.CUTOFF), late=rows(meta.capture_date >= "2020-02-21"))
    rank1, auc, right = [], [], []
    for i in range(draws):
        rng = np.random.default_rng([5, i])
        order = list(rng.permutation(cows))
        strangers, herd = order[:-registered], order[-registered:]
        s = P.score(emb, pool, herd, pool["late"], strangers, ["late"], rng)
        best, known, correct = s["best"], s["known"], s["correct"]
        rank1.append(correct[known].mean())
        auc.append(roc_auc_score(known, best))
        taus = np.unique(best)
        share = P.STRANGER_SHARE
        silent = [(1 - share) * ((best >= t) & ~correct)[known].mean() + share * (best >= t)[~known].mean() for t in taus]
        ok = np.flatnonzero(np.array(silent) <= P.SILENT_TARGET)
        right.append(((best >= taus[ok[0]]) & correct)[known].mean() if len(ok) else 0.0)
    return dict(rank1=float(np.mean(rank1)), auc=float(np.mean(auc)), right_at_1pct_silent=float(np.mean(right)))

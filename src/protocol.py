"""Fair open-set evaluation protocol (step 3) - library of functions.

Design (each choice is justified in the report):
  * POOL      = animals the vendor model NEVER trained on (51), minus label-suspect animals.
  * TIME      = gallery (enrolment) images from the first days, probe images 5+ days later.
                (a video never spans two dates, so this also guarantees video-disjoint.)
  * ROLES     = per random draw the pool animals are split BY ANIMAL into
                registered herd R, calibration strangers C, test strangers T.
  * THRESHOLD = chosen on (R-early probes + C strangers), evaluated on (R-late probes + T strangers).
  * DECISION  = best cosine match over gallery images; logged if >= tau, else 'unknown'.
"""
import numpy as np
import pandas as pd

CUTOFF = "2020-02-16"      # gallery images: dates <= cutoff
GAP_DAYS = 5               # probes start >= cutoff + gap  -> 2020-02-21
SPLIT_PROBE = "2020-03-01"  # probes before: calibration window, from here: test window
EXCLUDE_DEFAULT = ("cow_081", "cow_136")   # suspected same cow / id switch (data_issues.csv)
GRID = np.round(np.linspace(0.30, 0.99, 70), 3)
G_DEFAULT = 10             # enrolment images per animal
PROBE_CAP = 30             # max probe images per animal per list (so busy cows do not dominate)
STRANGER_SHARE = 0.05      # assumption: 5% of passages are unregistered animals
SILENT_TARGET = 0.01       # assumption: at most 1% of passages logged as the wrong cow


def make_pool(meta, splits, exclude=EXCLUDE_DEFAULT, min_gal=5, min_each_half=3):
    trained = set(splits.animal_id)
    d = pd.to_datetime(meta.capture_date)
    cut = pd.Timestamp(CUTOFF)
    p0 = cut + pd.Timedelta(days=GAP_DAYS)
    p1 = pd.Timestamp(SPLIT_PROBE)
    base = ~meta.animal_id.isin(trained) & ~meta.animal_id.isin(exclude)
    gal = meta[base & (d <= cut)]
    early = meta[base & (d >= p0) & (d < p1)]
    late = meta[base & (d >= p1)]
    by = lambda df: {a: g.index.to_numpy() for a, g in df.groupby("animal_id")}
    G, E, L = by(gal), by(early), by(late)
    animals = sorted(a for a in G if len(G[a]) >= min_gal and len(E.get(a, [])) >= min_each_half
                     and len(L.get(a, [])) >= min_each_half)
    return dict(animals=animals, gal={a: G[a] for a in animals},
                early={a: E[a] for a in animals}, late={a: L[a] for a in animals})


def _stack(idx_by_animal, animals, cap, rng):
    idx, lab = [], []
    for a in animals:
        i = idx_by_animal[a]
        if len(i) > cap:
            i = rng.choice(i, cap, replace=False)
        idx.append(i)
        lab += [a] * len(i)
    return np.concatenate(idx), np.array(lab)


def score(emb, pool, registered, known_probe_idx, stranger_animals, stranger_windows, rng, G=G_DEFAULT):
    """Match every probe against the gallery of `registered` animals.
    known_probe_idx: dict animal -> image idx of KNOWN probes (e.g. pool['early']).
    stranger probes: images of `stranger_animals` taken from the windows in `stranger_windows`."""
    gi, gl = _stack(pool["gal"], registered, G, rng)
    ki, kl = _stack(known_probe_idx, registered, PROBE_CAP, rng)
    merged = {a: np.concatenate([pool[w][a] for w in stranger_windows]) for a in stranger_animals}
    si, sl = _stack(merged, stranger_animals, PROBE_CAP, rng)
    pi = np.concatenate([ki, si]); pl = np.concatenate([kl, sl])
    S = emb[pi] @ emb[gi].T
    best, top = S.max(1), gl[S.argmax(1)]
    known = np.arange(len(pi)) < len(ki)
    return dict(best=best, known=known, correct=known & (top == pl), animal=pl,
                idx=pi, gal_idx=gi, gal_lab=gl)   # idx/gal_idx/gal_lab added for per-cow and lighting analysis (no effect on numbers)


def curves(sc, s=STRANGER_SHARE, grid=GRID):
    """Rates for every threshold. 'silent' = passage logged as a WRONG cow (the dangerous error)."""
    acc = sc["best"][:, None] >= grid[None, :]
    k = sc["known"]
    ok = (acc & sc["correct"][:, None])[k].mean(0)          # known cow, logged correctly
    wrong = (acc & ~sc["correct"][:, None])[k].mean(0)      # known cow, logged as another cow
    unk_k = (~acc)[k].mean(0)                               # known cow, sent to human
    fa = acc[~k].mean(0)                                    # stranger logged as a registered cow
    return dict(ok_known=ok, wrong_known=wrong, unknown_known=unk_k, false_accept=fa,
                silent=(1 - s) * wrong + s * fa,
                review=(1 - s) * unk_k + s * (1 - fa),
                auto_correct=(1 - s) * ok)


def choose_tau(cv, target=SILENT_TARGET, grid=GRID):
    """Smallest threshold whose silent-error rate is <= target (=> most automatic logging)."""
    hit = np.where(cv["silent"] <= target)[0]
    return float(grid[hit[0]]) if len(hit) else float(grid[-1])


def at(cv, tau, grid=GRID):
    i = int(np.argmin(np.abs(grid - tau)))
    return {k: float(v[i]) for k, v in cv.items()}

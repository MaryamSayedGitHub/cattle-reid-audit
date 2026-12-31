"""Fair open-set evaluation protocol (step 3) - library of functions.

Design (each choice is justified in the report):
  * POOL      = animals the vendor model NEVER trained on (50 after the label fixes in load.py).
  * TIME      = gallery (enrolment) images from the first days, probe images 5+ days later.
                (a video never spans two dates, so this also guarantees video-disjoint.)
  * ROLES     = per random draw the pool animals are split BY ANIMAL into
                registered herd R, calibration strangers C, test strangers T.
  * EVERY COW = a cow needs 5 images to be registered and 3 to choose the threshold. One without test images still
                counts: it is registered and others can be confused with it. A cow that cannot be registered is a
                stranger in the test of every split ("test_only"); a stranger needs no registration.
  * THRESHOLD = chosen on (R-early probes + C strangers), evaluated on (R-late probes + T strangers).
  * DECISION  = best cosine match over gallery images; logged if >= tau, else 'unknown'.
"""
import numpy as np
import pandas as pd

CUTOFF = "2020-02-16"      # gallery images: dates <= cutoff
GAP_DAYS = 5               # probes start >= cutoff + gap  -> 2020-02-21
SPLIT_PROBE = "2020-03-01"  # probes before: calibration window, from here: test window
EXCLUDE_DEFAULT = ()       # ids kept out by hand: none, label problems are corrected in load.py
# thresholds 0.20, 0.21, ..., 0.99. Starts below the vendor's 0.28 so that value is scored exactly, not snapped to 0.30.
GRID = np.round(np.linspace(0.20, 0.99, 80), 3)
G_DEFAULT = 10             # enrolment images per animal
PROBE_CAP = 30             # max probe images per animal per list (so busy cows do not dominate)
STRANGER_SHARE = 0.05      # assumption: 5% of passages are unregistered animals
SILENT_TARGET = 0.01       # assumption: at most 1% of passages logged as the wrong cow


def auto_windows(meta, trained=(), gallery_share=0.25):
    """Time windows derived from the data itself (for a new kit whose dates differ from 2020-02/03).
    Over the capture days of never-trained animals: the first `gallery_share` of days is the gallery,
    probes start GAP_DAYS later, and the probe days are split in half into calibration and test windows."""
    days = np.sort(pd.to_datetime(meta.loc[~meta.animal_id.isin(set(trained)), "capture_date"]).unique())
    if len(days) < 3:
        raise ValueError(f"only {len(days)} capture days: a time split needs at least 3")
    cut = pd.Timestamp(days[max(0, int(np.ceil(gallery_share * len(days))) - 1)])
    gap = GAP_DAYS
    later = days[days >= cut + pd.Timedelta(days=gap)]
    if len(later) < 2:                       # short recording: shrink the gap rather than return an empty pool
        gap = 1
        later = days[days >= cut + pd.Timedelta(days=gap)]
    if len(later) < 2:
        raise ValueError("not enough capture days after the gallery window for calibration and test windows")
    split = pd.Timestamp(later[len(later) // 2])
    return dict(cutoff=str(cut.date()), gap_days=gap, probe_split=str(split.date()))


def make_pool(meta, splits, exclude=EXCLUDE_DEFAULT, min_gal=5, min_early=3, min_late=0,
              test_only=True, cutoff=None, gap_days=None, probe_split=None):
    """animals = cows that can be registered; test_only = the other never-trained cows, strangers in the test part only
    (all their images are used). Windows default to the module constants (read at call time, so robustness.py can change them)."""
    trained = set(splits.animal_id) if splits is not None else set()
    d = pd.to_datetime(meta.capture_date)
    cut = pd.Timestamp(cutoff or CUTOFF)
    p0 = cut + pd.Timedelta(days=GAP_DAYS if gap_days is None else gap_days)
    p1 = pd.Timestamp(probe_split or SPLIT_PROBE)
    base = ~meta.animal_id.isin(trained) & ~meta.animal_id.isin(exclude)
    gal = meta[base & (d <= cut)]
    early = meta[base & (d >= p0) & (d < p1)]
    late = meta[base & (d >= p1)]
    by = lambda df: {a: g.index.to_numpy() for a, g in df.groupby("animal_id")}
    G, E, L = by(gal), by(early), by(late)
    animals = sorted(a for a in G if len(G[a]) >= min_gal and len(E.get(a, [])) >= min_early
                     and len(L.get(a, [])) >= min_late)
    none = np.array([], int)
    pool = dict(animals=animals, test_only=[], gal={a: G[a] for a in animals},
                early={a: E.get(a, none) for a in animals}, late={a: L.get(a, none) for a in animals})
    if test_only:
        everything = by(meta[base])
        pool["test_only"] = sorted(set(everything) - set(animals))
        for a in pool["test_only"]:
            pool["early"][a], pool["late"][a] = everything[a], none
    return pool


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
    """Rates at threshold tau. tau must be ON the grid: an off-grid value is refused instead of silently
    replaced by its nearest neighbour (that is how 0.28 was once scored as 0.30)."""
    i = int(np.argmin(np.abs(grid - tau)))
    if abs(grid[i] - tau) > 1e-9:
        raise ValueError(f"threshold {tau} is not on the grid ({grid[0]}..{grid[-1]}, step {grid[1] - grid[0]:.2f})")
    return {k: float(v[i]) for k, v in cv.items()}

"""Train our embedder: DINOv2 fine-tuned on the 74 training cows. Settings: config.yaml.

python embedder/train.py             train
python embedder/train.py --wandb     also draw the scores live on Weights & Biases (run `wandb login` once before)

Writes embedder/weights/dinov2.pt (best validation epoch, not in git) and outputs/embedder/training.json (settings and scores per epoch).
With --wandb the settings, the scores and general computer information (such as GPU use) go to your account: no images, no weights, no code.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from config import SETTINGS
from dataset import HERE, images, load, split_cows
from model import Embedder, augment, contrastive_loss, embed, to_input
from validate import validation_scores

WEIGHTS, RESULTS = HERE / "weights" / "dinov2.pt", HERE.parent / "outputs" / "embedder"


def rows_per_day(meta, cows):
    """cow -> list of arrays, one array of image rows per capture day."""
    rows = meta.reset_index(drop=True)
    return {c: [d.index.to_numpy() for _, d in rows[rows.animal_id == c].groupby("capture_date")] for c in cows}


def draw_batch(per_day, cows, data, rng):
    """Image rows, label and mirror flag of one batch. A mirrored cow gets the label cow + len(cows): a new cow."""
    rows, label, mirror = [], [], []
    for c in rng.choice(len(cows), data["cows_per_batch"], replace=False):
        flip = bool(rng.random() < data["mirror"])
        days = per_day[cows[c]]
        for d in rng.choice(len(days), data["images_per_cow"], replace=len(days) < data["images_per_cow"]):
            rows.append(int(rng.choice(days[d])))
            label.append(int(c) + (len(cows) if flip else 0))
            mirror.append(flip)
    return np.array(rows), label, mirror


def train(use_wandb=False):
    s = SETTINGS
    t, dim = s["train"], s["model"]["embedding_dim"]
    torch.manual_seed(s["seed"])
    rng = np.random.default_rng(s["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta, _, vendor_splits, _ = load()
    cows, pictures = split_cows(meta, vendor_splits), images(meta)
    per_day = rows_per_day(meta, cows["train"])
    val_rows = np.flatnonzero(meta.animal_id.isin(cows["validation"]))

    net = Embedder(s["model"]["backbone"], dim).to(device)
    # the new layer starts from random numbers, so it learns faster than the pretrained backbone
    opt = torch.optim.AdamW([dict(params=net.backbone.parameters(), lr=t["lr"]), dict(params=net.head.parameters(), lr=t["head_lr_factor"] * t["lr"])],
                            weight_decay=t["weight_decay"])
    total = t["epochs"] * t["steps_per_epoch"]
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / t["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(1, i / total))))

    run = None
    if use_wandb:
        import wandb
        run = wandb.init(project="cow-embedder", name="dinov2", config=s, dir=HERE / "cache",
                         settings=wandb.Settings(disable_git=True, disable_code=True, console="off"))
    WEIGHTS.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log, best, start = [], -1.0, time.time()
    for epoch in range(1, t["epochs"] + 1):
        net.train()
        losses = []
        for _ in range(t["steps_per_epoch"]):
            rows, label, mirror = draw_batch(per_day, cows["train"], s["data"], rng)
            x = augment(to_input(pictures[rows], device), torch.tensor(mirror, device=device), rng)
            with torch.autocast(device, dtype=torch.bfloat16):
                z = net(x)
            loss = contrastive_loss(z, torch.tensor(label, device=device), t["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            losses.append(loss.item())
        emb = np.zeros((len(meta), dim), np.float32)
        emb[val_rows] = embed(net, pictures[val_rows])
        row = dict(epoch=epoch, loss=float(np.mean(losses)), **validation_scores(emb, meta, cows["validation"]))
        log.append({k: round(v, 4) for k, v in row.items()})
        if run:
            run.log(log[-1])
        print(log[-1], f"{time.time() - start:.0f} s", flush=True)
        if row["right_at_1pct_silent"] > best:
            best = row["right_at_1pct_silent"]
            torch.save(net.state_dict(), WEIGHTS)
        (RESULTS / "training.json").write_text(json.dumps(dict(settings=s, epochs=log), indent=1))
    if run:
        run.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb", action="store_true", help="also send settings and scores to Weights & Biases")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("warning: no GPU found, training on the CPU takes hours")
    train(args.wandb)

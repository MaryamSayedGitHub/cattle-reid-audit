"""Train our embedder: DINOv2 fine-tuned on the 94 training cows. Settings: config.yaml.

python embedder/train.py             train
python embedder/train.py --wandb     also draw the loss live on Weights & Biases (run `wandb login` once before)

Writes embedder/weights/dinov2.pt (the last epoch, not in git) and outputs/embedder/training.json (settings and loss per epoch).
With --wandb the settings, the scores and general computer information (such as GPU use) go to your account: no images, no weights, no code.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from config import SETTINGS
from dataset import HERE, images, load, split_cows
from model import Embedder, augment, contrastive_loss, to_input

WEIGHTS, RESULTS = HERE / "weights" / "dinov2.pt", HERE.parent / "outputs" / "embedder"


def start_wandb(name):
    import wandb
    return wandb.init(project="cow-embedder", name=name, config=SETTINGS, dir=HERE / "cache",
                      settings=wandb.Settings(disable_git=True, disable_code=True, console="off"))


def choose_cows(n, size, closest, rng):
    """`size` of the n cows for one batch. closest=None: at random. Otherwise size/4 random cows, each with 3 of its closest cows."""
    if closest is None:
        return rng.choice(n, size, replace=False).tolist()
    cows = []
    for c in rng.choice(n, size // 4, replace=False):
        cows += [int(c), *(int(x) for x in rng.choice(closest[c], 3, replace=False))]
    cows = list(dict.fromkeys(cows))
    return cows + [int(c) for c in rng.permutation(n) if c not in cows][:size - len(cows)]


def draw_batch(per_day, closest, data, rng):
    """Image rows, label and mirror flag of one batch. A mirrored cow gets the label cow + number of cows: a new cow.
    per_day: for every cow a list of arrays, one array of image rows per capture day."""
    n, per_cow = len(per_day), data["images_per_cow"]
    alike = closest is not None and rng.random() < data["look_alike"]
    flip_all = rng.random() < data["mirror"]
    rows, label, mirror = [], [], []
    for c in choose_cows(n, data["cows_per_batch"], closest if alike else None, rng):
        # look-alikes are mirrored together, or they would no longer look alike
        flip = bool(flip_all if alike else rng.random() < data["mirror"])
        days = per_day[c]
        for d in rng.choice(len(days), per_cow, replace=len(days) < per_cow):
            rows.append(int(rng.choice(days[d])))
            label.append(c + n * flip)
            mirror.append(flip)
    return np.array(rows), label, mirror


def fit(cows, meta, pictures, run=None):
    """Train on these cows. Returns the network and the loss per epoch. run: a Weights & Biases run or None."""
    data, t, dim = SETTINGS["data"], SETTINGS["train"], SETTINGS["model"]["embedding_dim"]
    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = meta.reset_index(drop=True)
    per_day = [[d.index.to_numpy() for _, d in meta[meta.animal_id == c].groupby("capture_date")] for c in cows]

    net = Embedder(SETTINGS["model"]["backbone"], dim).to(device)
    # the new layer starts from random numbers, so it learns faster than the pretrained backbone
    opt = torch.optim.AdamW([dict(params=net.backbone.parameters(), lr=t["lr"]), dict(params=net.head.parameters(), lr=t["head_lr_factor"] * t["lr"])],
                            weight_decay=t["weight_decay"])
    total = t["epochs"] * t["steps_per_epoch"]
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / t["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(1, i / total))))

    n, log, start = len(cows), [], time.time()
    centre = torch.zeros(n, dim, device=device)      # running average embedding of every cow
    closest = None                                   # per cow the cows nearest to it, known after the first epoch
    for epoch in range(1, t["epochs"] + 1):
        net.train()
        losses = []
        for _ in range(t["steps_per_epoch"]):
            rows, label, mirror = draw_batch(per_day, closest, data, rng)
            label = torch.tensor(label, device=device)
            x = augment(to_input(pictures[rows], device), torch.tensor(mirror, device=device), rng)
            with torch.autocast(device, dtype=torch.bfloat16):
                z = net(x)
            loss = contrastive_loss(z, label, t["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            losses.append(loss.item())
            normal = label < n                       # not mirrored
            centre = F.normalize(centre.index_add(0, label[normal], 0.3 * z[normal].detach()), dim=1)
        if data["look_alike"] > 0:
            closest = (centre @ centre.T).fill_diagonal_(-2).topk(data["closest"], 1).indices.cpu().numpy()
        log.append(dict(epoch=epoch, loss=round(float(np.mean(losses)), 4)))
        if run:
            run.log(log[-1])
        print(f"  epoch {epoch:2d}/{t['epochs']}  loss {log[-1]['loss']:.3f}  {time.time() - start:4.0f} s", flush=True)
    return net, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb", action="store_true", help="also send settings and scores to Weights & Biases")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("warning: no GPU found, training on the CPU takes hours")
    meta, _, vendor_splits, _ = load()
    cows = split_cows(meta, vendor_splits)["train"]
    pictures = images(meta)
    print(f"training on {len(cows)} cows")
    run = start_wandb("dinov2") if args.wandb else None
    net, log = fit(cows, meta, pictures, run)
    if run:
        run.finish()
    WEIGHTS.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), WEIGHTS)
    (RESULTS / "training.json").write_text(json.dumps(dict(settings=SETTINGS, epochs=log), indent=1))

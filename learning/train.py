"""Train one model:  python -m learning.train --model cnn1d --seed 0 [--window 30 --features all]"""
import argparse
import copy
import os
import numpy as np
import torch
from torch import nn
from .data import generate
from .models import MODELS, FEATURES


def windows(eps, W, cols, mean, std, stride):
    X, y = [], []
    for ep in eps:
        f = torch.from_numpy((ep["features"][:, cols] - mean) / std)
        if len(f) < W:
            continue
        X.append(f.unfold(0, W, 1).transpose(1, 2)[::stride])
        y.append(torch.from_numpy(ep["label"][W - 1:][::stride]))
    return torch.cat(X).contiguous(), torch.cat(y).long()


def train(model_name, seed, W=30, features="all", out=None, epochs=20, stride=3, patience=4):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    cols = FEATURES[features]
    tr, va = generate("train"), generate("val")
    allf = np.concatenate([e["features"][:, cols] for e in tr])
    mean, std = allf.mean(0), allf.std(0) + 1e-6
    X, y = windows(tr, W, cols, mean, std, stride)
    Xv, yv = windows(va, W, cols, mean, std, stride)
    count = torch.bincount(y, minlength=5).float()
    lossf = nn.CrossEntropyLoss(weight=count.sum() / (5 * count))
    net = MODELS[model_name](n_in=len(cols))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    best, state, wait, hist = np.inf, None, 0, []
    out = out or f"learning/weights/{model_name}_s{seed}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ckpt = out + ".ckpt"                     # written every epoch so an interrupted run can resume
    if os.path.exists(ckpt):
        c = torch.load(ckpt, weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        torch.set_rng_state(c["rng"])
        best, state, wait, hist = c["best"], c["state"], c["wait"], c["hist"]
    for ep in range(len(hist), epochs):
        if wait >= patience:
            break
        net.train()
        for b in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            lossf(net(X[b]), y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lv = lossf(torch.cat([net(b) for b in Xv.split(2048)]), yv).item()
        hist.append(lv)
        print(f"epoch {ep} val_loss {lv:.4f}", flush=True)
        if lv < best - 1e-4:
            best, state, wait = lv, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(),
                        best=best, state=state, wait=wait, hist=hist), ckpt)
    torch.save(dict(model=model_name, window=W, cols=cols, mean=torch.from_numpy(mean),
                    std=torch.from_numpy(std), state=state, val_loss=best, epochs=len(hist)), out)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print("saved", out, "n_windows", len(y))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--features", choices=list(FEATURES), default="all")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    train(a.model, a.seed, a.window, a.features, a.out, a.epochs)

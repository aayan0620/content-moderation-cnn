"""Train the moderation CNN.

    python -m modcnn.train --source fashion-mnist --out runs/tuned
    python -m modcnn.train --source folder --data data/ --out runs/mine --image-size 96
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import data as data_mod
from .metrics import classification_report
from .model import ModerationCNN, count_parameters


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def predict(model: nn.Module, dl) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in dl:
        logits = model(x)
        loss_sum += crit(logits, y).item()
        n += len(y)
        ys.append(y.numpy())
        ps.append(logits.argmax(1).numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(n, 1)


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    spec, train_ds, val_ds, test_ds = data_mod.load(
        args.source, args.data, augment=not args.no_augment, train_limit=args.train_limit,
        image_size=args.image_size, seed=args.seed)
    train_dl = data_mod.loader(train_ds, args.batch_size, True, args.workers)
    val_dl = data_mod.loader(val_ds, 512, False, args.workers)
    test_dl = data_mod.loader(test_ds, 512, False, args.workers)

    model = ModerationCNN(len(spec.labels), spec.in_channels, dropout=args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_dl))
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"params={count_parameters(model):,} labels={spec.labels}")

    history, best_val, best_epoch, bad = [], float("inf"), 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_dl:
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
        yv, pv, vloss = predict(model, val_dl)
        vacc = float((yv == pv).mean())
        history.append({"epoch": epoch, "train_loss": tl / tn, "train_acc": tc / tn,
                        "val_loss": vloss, "val_acc": vacc, "elapsed_s": round(time.time() - t0, 1)})
        print(f"epoch {epoch:2d}  train_loss {tl/tn:.4f} acc {tc/tn:.4f}  "
              f"val_loss {vloss:.4f} acc {vacc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if vloss < best_val - 1e-4:
            best_val, best_epoch, bad = vloss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "spec": asdict(spec),
                        "dropout": args.dropout}, out / "model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    ckpt = torch.load(out / "model.pt", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    yt, pt, tloss = predict(model, test_dl)
    report = classification_report(yt, pt, spec.labels)
    result = {
        "config": vars(args), "best_epoch": best_epoch, "train_seconds": round(time.time() - t0, 1),
        "num_train": len(train_ds), "num_val": len(val_ds), "num_test": len(test_ds),
        "parameters": count_parameters(model), "history": history,
        "test_loss": tloss, "test": report,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"test accuracy {report['accuracy']:.4f}  macro F1 {report['macro_avg']['f1']:.4f}")
    return result


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["fashion-mnist", "folder"], default="fashion-mnist")
    p.add_argument("--data", default="data", help="dataset root (downloaded here for fashion-mnist)")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--train-limit", type=int, help="use only the first N training images")
    p.add_argument("--image-size", type=int, default=64, help="resize for folder datasets")
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())

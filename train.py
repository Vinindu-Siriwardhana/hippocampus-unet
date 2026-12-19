"""Train on all coronal slices, selecting the checkpoint by validation volume Dice."""
import argparse
import json
import platform
from pathlib import Path
from statistics import mean

import nibabel
import numpy as np
import torch
from torch.nn import functional as F

from data import make_split, read_case
from evaluate import score
from model import UNet


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    splits = make_split()
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "split.json", splits)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch_size = 96
    cases = [read_case(name) for name in splits["train"]]
    images = torch.cat([x for x, _, _ in cases]).to(device)
    masks = torch.cat([y for _, y, _ in cases]).to(device)
    del cases
    details = dict(seed=42, epochs=args.epochs, batch_size=batch_size, learning_rate=0.001,
                   optimizer="Adam", train_slices=len(images), python=platform.python_version(),
                   torch=str(torch.__version__), numpy=np.__version__, nibabel=nibabel.__version__,
                   device=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    print(details, flush=True)
    save_json(args.out / "run.json", details)
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        permutation = torch.randperm(len(images), device=device)
        for indices in permutation.split(batch_size):
            target = masks[indices].float()
            logits = model(images[indices])
            prob = logits.sigmoid()
            soft_dice = (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + (1 - soft_dice)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indices)
        validation = score(model, splits["validation"], device)
        metric = mean(row["dice"] for row in validation)
        history.append(dict(epoch=epoch, train_loss=loss_sum.item() / len(images),
                            validation_dice=metric))
        if metric > best:
            best = metric
            torch.save(model.state_dict(), args.out / "best.pt")
        save_json(args.out / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs}  validation Dice {metric:.4f}", flush=True)


if __name__ == "__main__":
    main()

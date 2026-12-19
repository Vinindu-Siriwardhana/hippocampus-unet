"""Compute a foreground Dice score for every held-out volume."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from data import read_case
from model import UNet


@torch.inference_mode()
def score(model, names, device):
    model.eval()
    rows = []
    for name in names:
        x, y, (h, w) = read_case(name)
        pred = model(x.to(device))[:, :, h, w].cpu() >= 0
        target = y[:, :, h, w]
        intersection = int((pred & target).sum())
        predicted, reference = int(pred.sum()), int(target.sum())
        total = predicted + reference
        rows.append(dict(volume=name, intersection=intersection, predicted=predicted,
                         reference=reference, dice=2 * intersection / total if total else 1.0))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=device, weights_only=True))
    split = json.loads((args.run / "split.json").read_text())
    rows = score(model, split["test"], device)
    result = {"mean_volume_dice": mean(row["dice"] for row in rows), "cases": rows}
    (args.run / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Internal test mean Dice {result['mean_volume_dice']:.4f} ({len(rows)} volumes)")


if __name__ == "__main__":
    main()

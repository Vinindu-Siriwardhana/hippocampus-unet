"""Plot the middle coronal slice of the first internal test case."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import read_case
from model import UNet


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    name = json.loads((args.run / "split.json").read_text())["test"][0]
    image, label, (h, w) = read_case(name)
    model = UNet().eval()
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu", weights_only=True))
    index = len(image) // 2
    prediction = model(image[index:index + 1])[0, 0, h, w].numpy() >= 0
    truth = label[index, 0, h, w].numpy()
    pixels = image[index, 0, h, w].numpy()
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4), layout="constrained")
    for axis, title in zip(axes, ["MRI crop", "Reference mask", "U-Net prediction"]):
        axis.imshow(pixels, origin="lower", cmap="gray", interpolation="nearest")
        axis.set_title(title)
        axis.set_axis_off()
    for axis, mask in zip(axes[1:], [truth, prediction]):
        if mask.any() and not mask.all():
            axis.contour(mask, levels=[0.5], colors=["#ffb454"], linewidths=1.5)
    fig.suptitle(f"{name.split('.')[0]}   |   Coronal slice {index + 1} of {len(image)}")
    fig.savefig(args.run / "example.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()

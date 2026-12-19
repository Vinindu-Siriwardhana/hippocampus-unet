import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prepare import ROOT

SIZE = 48


def make_split():
    entries = json.loads((ROOT / "dataset.json").read_text())["training"]
    names = sorted(Path(entry["image"]).name for entry in entries)
    groups = {}
    for name in names:
        # Keep IDs with the same two-digit suffix together across hemispheric crops.
        key = name.split(".")[0][-2:]
        groups.setdefault(key, []).append(name)
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    cut1, cut2 = round(0.7 * len(keys)), round(0.85 * len(keys))
    partitions = {"train": keys[:cut1], "validation": keys[cut1:cut2], "test": keys[cut2:]}
    return {part: sorted(n for key in subset for n in groups[key])
            for part, subset in partitions.items()}


def read_case(name):
    image = nib.as_closest_canonical(nib.load(ROOT / "imagesTr" / name))
    label = nib.as_closest_canonical(nib.load(ROOT / "labelsTr" / name))
    if image.shape != label.shape or not np.allclose(image.affine, label.affine):
        raise ValueError(f"Image and annotation grids differ for {name}")
    x = image.get_fdata(dtype=np.float32).transpose(1, 2, 0)
    y = (np.asarray(label.dataobj) > 0).transpose(1, 2, 0)
    x = (x - x.mean()) / max(float(x.std()), 1e-6)
    height, width = x.shape[1:]
    dh, dw = SIZE - height, SIZE - width
    if min(dh, dw) < 0:
        raise ValueError(f"Volume {name} exceeds the {SIZE}-pixel canvas")
    padding = ((0, 0), (dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2))
    valid = (slice(dh // 2, dh // 2 + height), slice(dw // 2, dw // 2 + width))
    x = torch.from_numpy(np.pad(x, padding).copy())[:, None]
    y = torch.from_numpy(np.pad(y, padding).copy())[:, None]
    return x, y, valid

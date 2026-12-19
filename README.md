# Hippocampus segmentation with a 2D U-Net

A compact PyTorch U-Net outlines the whole hippocampus in cropped T1 MRI volumes from Task04 of the Medical Segmentation Decathlon. It takes one coronal slice at a time and combines its predictions into a 3D mask. The target merges the dataset's anterior and posterior labels.

## Results

**Mean foreground Dice was 0.8993 on 38 held-out MRI crops.** Epoch 11 achieved the best validation Dice, 0.8960 across 37 crops. Both scores use the whole-hippocampus binary mask and the project's internal split of the public labeled data.

The score uses every slice, including slices with no foreground. For each volume, Dice is twice the number of overlapping foreground voxels divided by the total foreground voxel count across the prediction and reference. The reported mean gives each volume equal weight. [Test summary](results/summary.json) · [Training history](results/history.json)

## Experiment

- **Split.** Of 260 labeled crops, 185 went to training, 37 to validation and 38 to internal testing. All slices from a volume stay together. Crop IDs sharing their last two digits also stay together as a precaution for paired hemispheres. The release metadata lacks a verified crop-to-patient mapping. [Seeded split generation](data.py)
- **Input.** Reorient each volume to RAS, standardize its intensities by its own mean and standard deviation, and center-pad the coronal slices to 48 × 48. Evaluation excludes padding.
- **Model.** Two encoder stages with 8 and 16 channels feed a 32-channel bottleneck. Transposed convolutions upsample the features, and skip connections carry fine detail into each decoder stage.
- **Training.** Train from scratch for 12 epochs using Adam, a learning rate of 0.001, batches of 96 slices, and binary cross-entropy plus soft Dice loss. Select the checkpoint with the highest mean validation volume Dice. Use a fixed foreground probability threshold of 0.5. [Run environment](results/run.json)

This experiment measures segmentation within supplied hippocampus crops on one internal split. Whole-brain localization, separate anterior/posterior segmentation, and external clinical validation are outside its scope.

## Reproduce

In a Python 3.11–3.13 virtual environment, run the following from the repository root. A CUDA-enabled PyTorch installation uses the GPU automatically.

```sh
python -m pip install -r requirements.txt
python prepare.py
python train.py --out runs/reproduction
python evaluate.py runs/reproduction
python example.py runs/reproduction
```

The data preparation script downloads the 27 MiB Task04 archive and verifies its checksum. Training saves the split, epoch history, environment and best weights in the specified new directory. A fresh training run can vary across hardware and PyTorch builds.

Evaluation writes the per-volume scores to `test.json`. The example script plots the middle slice of the first held-out filename in sorted order beside its reference and predicted outlines.

Task04 data and reference annotations are from Vanderbilt University Medical Center via the Medical Segmentation Decathlon and are shared under CC BY-SA 4.0. [Dataset paper](https://doi.org/10.1038/s41467-022-30695-9) · [Dataset mirror and checksum](https://monai-dev.readthedocs.io/en/stable/_modules/monai/apps/datasets.html) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

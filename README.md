# Residual connections for colorectal tissue classification

[Read the one-page CBIO7501 capstone proposal](capstone-proposal.md).

This experiment compares a six-block ResNet with a plain CNN on the nine PathMNIST colorectal tissue classes. Both models have the same learned layers. The experimental change is adding the input of each block to its output. Each pair shares its initial weights, training subset, minibatch order and optimization settings.

## Run with Pixi

From a clone of this repository on Apple Silicon macOS or x86-64 Linux, run:

```sh
pixi install --locked
pixi run smoke
pixi run reproduce
```

The smoke test uses tiny synthetic inputs and prints its results. The reproduce task downloads the official 28 × 28 PathMNIST archive, verifies its publisher-provided MD5, and runs the experiment on CPU. Keep the downloaded archive in `data/pathmnist.npz` to reuse it.

Both models train for eight epochs per seed, using a fixed subset of 900 training patches per class. For each model and seed, validation macro-F1 selects the checkpoint. The test set comes from a separate clinical center. The file `results/comparison.json` contains both test scores, the paired differences (ResNet minus plain CNN), and their mean. F1 is reported on a 0–1 scale. For example, a difference of 0.01 means one percentage point.

## Data and attribution

PathMNIST is part of [MedMNIST v2 by Yang et al.](https://doi.org/10.5281/zenodo.10519652), based on [Kather et al.’s colorectal histology datasets](https://doi.org/10.5281/zenodo.1214456). Its license is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The download contains 89,996 training, 10,004 validation, and 7,180 test images. The code selects a training subset; validation and test use their complete official splits.

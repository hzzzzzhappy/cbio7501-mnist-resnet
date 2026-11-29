# Handwritten digit recognition with a ResNet

[Read the one-page CBIO7501 project description](capstone-proposal.md).

This project trains a small convolutional network with three residual blocks to classify handwritten digits from 0 through 9. A confusion matrix shows which digits the network mistakes for one another.

## Reproduce the experiment

Clone the repository and run the following commands in its root directory. The Pixi lock file covers Apple Silicon macOS and x86-64 Linux.

```sh
pixi install --locked
pixi run reproduce
```

The reproduce task downloads the [Keras MNIST archive](https://keras.io/api/datasets/mnist/), verifies its SHA-256 checksum, and trains on CPU for three epochs. A fixed seed (7501) splits the 60,000 training images into 55,000 training and 5,000 validation images. The checkpoint with the highest validation accuracy is evaluated on the 10,000 official test images.

The output file, `results/metrics.json`, contains test accuracy, a confusion matrix (rows are true digits, columns are predictions), and the five most common errors. For a quick installation check with synthetic inputs, run `pixi run smoke`.

## Data attribution

MNIST is derived from the original NIST digit datasets. The Keras documentation credits the data copyright to Yann LeCun and Corinna Cortes and identifies the license as [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The repository downloads the data on demand.

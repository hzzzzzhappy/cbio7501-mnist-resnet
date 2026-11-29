# Handwritten digit recognition with a ResNet

[Read the one-page CBIO7501 project description](capstone-proposal.md).

This project trains a small convolutional network with three residual blocks to classify handwritten digits from 0 through 9. A confusion matrix shows which digits the network mistakes for one another.

## Windows reviewer quick start

Use **Git Bash on 64-bit Windows (Intel or AMD)**. Git for Windows provides Git Bash. If you need Git or Pixi, install the missing tool from PowerShell, then close and reopen Git Bash:

```powershell
winget install --id Git.Git -e
winget install --id prefix-dev.pixi -e
```

Download [reproduce-windows.sh](https://raw.githubusercontent.com/hzzzzzhappy/cbio7501-mnist-resnet/main/reproduce-windows.sh). Open Git Bash in the folder containing the script and run:

```bash
bash reproduce-windows.sh
```

If you already cloned this repository, run the same command from its root. A standalone copy clones the public repository into the current directory. Pixi installs the locked CPU environment on the first run, and the script verifies MNIST, trains for three epochs and scores all 10,000 test images. Allow time for the first download. Later runs reuse the environment and data.

The terminal prints the number of correct predictions, accuracy, the most frequent mistake and the full path to `results/metrics.json`. For a shorter installation check, `bash reproduce-windows.sh --smoke` runs one synthetic batch through training and evaluation. The full command above produces the review metrics.

## Reproduce the experiment on macOS or Linux

Clone the repository and run the following commands in its root directory. The Pixi lock file also covers Apple Silicon macOS and x86-64 Linux.

```sh
pixi install --locked
pixi run reproduce
```

The reproduce task downloads the [Keras MNIST archive](https://keras.io/api/datasets/mnist/), verifies its SHA-256 checksum, and trains on CPU for three epochs. A fixed seed (7501) splits the 60,000 training images into 55,000 training and 5,000 validation images. The checkpoint with the highest validation accuracy is evaluated on the 10,000 official test images.

The output file, `results/metrics.json`, contains test accuracy, a confusion matrix (rows are true digits, columns are predictions), and the five most common errors. For a quick installation check with synthetic inputs, run `pixi run smoke`.

## Data attribution

MNIST is derived from the original NIST digit datasets. The Keras documentation credits the data copyright to Yann LeCun and Corinna Cortes and identifies the license as [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The repository downloads the data on demand.

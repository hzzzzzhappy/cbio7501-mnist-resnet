# Do residual connections improve colorectal tissue classification across centers?

## Project description

I will train a small ResNet to classify colorectal tissue in 28 × 28 color histology patches. The comparison model uses the same convolutional layers and number of trainable parameters, with the six identity shortcuts switched off. Pixi will manage the software environment and the commands for downloading the data, training both models, and reproducing the comparison.

## Scientific question

When tested on patches from a different clinical center, does the ResNet achieve a higher macro-F1 score than the matched plain CNN? I will train both on the same 900 patches per tissue class and pair their initial weights and minibatch order across three random seeds. I will select each model’s checkpoint on the official validation split, then report the difference in test macro-F1 for each seed and the mean difference. Macro-F1 gives each of the nine tissue classes equal weight.

## GitHub repository

[hzzzzzhappy/cbio7501-pathmnist-resnet](https://github.com/hzzzzzhappy/cbio7501-pathmnist-resnet)

## Data and license

I will use [PathMNIST from MedMNIST v2](https://zenodo.org/records/10519652), derived from [Kather et al.’s colorectal histology datasets](https://zenodo.org/records/1214456). The training and validation patches come from NCT-CRC-HE-100K. The 7,180 external test patches come from CRC-VAL-HE-7K. PathMNIST is distributed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

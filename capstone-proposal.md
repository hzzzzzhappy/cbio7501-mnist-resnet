# Handwritten digit recognition with a ResNet

## Project description

I will train a small residual neural network (ResNet) to recognize handwritten digits from 0 to 9. The model takes a 28 × 28 grayscale image and predicts one digit. I will use Pixi to make the data download, training, and evaluation reproducible.

## Scientific question

How accurately can the ResNet classify previously unseen handwriting, and which digits does it most often confuse? I will use 55,000 images for training and 5,000 for validation. I will select the checkpoint with the highest validation accuracy, then evaluate it on the 10,000 official test images. I will report overall accuracy and use a confusion matrix to identify the most frequent errors, such as a 4 predicted as a 9.

## GitHub repository

[hzzzzzhappy/cbio7501-mnist-resnet](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet) · [Windows reproduction guide](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet#windows-reviewer-quick-start)

## Data and license

I will use the [MNIST handwritten digit dataset distributed by Keras](https://keras.io/api/datasets/mnist/). Yann LeCun and Corinna Cortes hold the dataset copyright. MNIST is available under [Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)](https://creativecommons.org/licenses/by-sa/3.0/).

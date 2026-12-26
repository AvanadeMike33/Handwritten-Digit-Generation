# Handwritten Digit Generation 

# Generative AI Applications

**Author:** Michele Giammarini

## Project Overview

This project implements a Variational Autoencoder (VAE) using PyTorch to generate synthetic images of handwritten digits.

The model is trained on the MNIST dataset, which contains 70,000 grayscale images of handwritten digits.

The primary objective is to investigate whether a probabilistic latent representation can support the generation of recognizable and diverse handwritten digit images.

The project focuses on:

- Generative deep learning
- Variational Autoencoders
- Latent space representation
- Image reconstruction
- Synthetic image generation
- Model evaluation
- Ethical and responsible AI

## Research Question

Can a Variational Autoencoder learn a meaningful latent representation of handwritten digits and generate new, recognizable digit images?

## Dataset

**Dataset:** MNIST Handwritten Digit Database

**Source:** Yann LeCun and collaborators

**Public dataset repository:**
https://github.com/cvdfoundation/mnist

MNIST contains:

| Property | Description |
|---|---|
| Total images | 70,000 |
| Training images | 60,000 |
| Test images | 10,000 |
| Image dimensions | 28 × 28 pixels |
| Color channels | 1 (grayscale) |
| Classes | Digits 0–9 |

### Data Preprocessing

Images are loaded using:

```python
torchvision.datasets.MNIST
```

The preprocessing pipeline uses:

```python
transforms.ToTensor()
```

This converts images into PyTorch tensors with pixel values between 0 and 1.

The training dataset is shuffled during training.

The test dataset is reserved for evaluating image reconstruction.

Digit labels are not used during VAE optimization.

The dataset is downloaded automatically using Torchvision and is not included in this repository.

## Model Architecture

The generative model is a fully connected Variational Autoencoder.

### Encoder

The encoder transforms input images into a probabilistic latent representation.

Architecture:

1. Input layer: 784 features
2. Fully connected layer

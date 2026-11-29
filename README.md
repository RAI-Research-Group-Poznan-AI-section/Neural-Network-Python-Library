# Neural-Network-Python-Library

A neural network library written in Python with NumPy, developed by the AI section of the RAI Research Group Poznań. It is built from scratch, without deep learning frameworks, to understand how feedforward networks, backpropagation and training techniques work under the hood.

## What it can do

The library trains fully connected networks for classification, with handwritten digit recognition (MNIST) as the main test case. It supports:

- Networks with any layer layout, e.g. `[784, 64, 10]`
- Sigmoid and ReLU activations, plus softmax on the output
- Quadratic and cross-entropy cost functions
- Mini-batch training with matrix-based batching and backpropagation
- Weight initialization based on standard deviation
- Regularization against overfitting, including dropout
- SGD with momentum
- Dynamic learning rate and early stopping when training stops improving
- Training monitor that logs to the console and to a text file
- Confusion matrix for evaluating results
- Saving a trained model to JSON, loading it back and predicting on single images
- Data augmentation (shift, rotation, zoom, shear, noise, blur, brightness, flips, random erasing)

## What it can be used for

- Learning and experimenting with neural network internals
- A base for testing new ideas (activations, regularization, optimizers) on small datasets
- Small image classification experiments

## Repository overview

| File | Purpose |
|------|---------|
| `main_class.py` | Main network class: feedforward, backpropagation, training, dropout, evaluation |
| `mathematic_functions.py` | Activation and cost functions with their derivatives |
| `data_management.py` | Loading images and labels, training logs, saving models |
| `model_loader.py` | Loading saved models and making predictions |
| `augmentation.py` | Data augmentation methods |
| `neural_try.py`, `predict.py` | Example scripts for training and prediction |

## Quick example

```python
import main_class as nn

data = nn.load_data("mnist_test_export/pictures", "mnist_test_export/labels.csv")
train, val = data[:7000], data[7000:8000]

network = nn.polska_gurom([784, 64, 10], cost="cross_entropy", dropout=True)
network.train(train, epochs=30, batch_size=10, learning_rate=0.5, test_data=val)
```

Inputs are column vectors of shape `(n, 1)`, labels are one-hot column vectors.

## Team and contributions

| Person | GitHub |
|--------|--------|
| Karol | [karol_soppa](https://github.com/karol-soppa) |
| Julek | [julianbro]((https://github.com/julianbro471)) |
| Kuba | [godulajka](https://github.com/godulajka) |

The class structure was designed together at a team meeting. Individual work:

**Karol ([karol_soppa](https://github.com/karol-soppa))**
- Feedforward and the evaluation function
- Sigmoid and its derivative
- Saving and loading models (JSON)
- Training monitor (console and text file)
- Dropout
- Data augmentation
- ReLU
- SGD with momentum

**Julek ([julianbro](https://github.com/julianbro471))**
- Splitting data into mini-batches and applying updated weights per batch
- Softmax
- Weight initialization
- Overfitting regularization techniques
- Early stopping when training stops improving
- Confusion matrix

**Kuba ([godulajka](https://github.com/godulajka))**
- Backpropagation
- Cost function, cross-entropy and its derivative
- Epoch training loop
- Matrix-based batching and backpropagation
- Dynamic learning rate

## Requirements

Python 3.10+, NumPy, Pillow (SciPy may be needed for some augmentations).

```bash
pip install numpy pillow scipy
```

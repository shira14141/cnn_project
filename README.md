# 👕 Fashion-MNIST CNN

A convolutional neural network in PyTorch that classifies Fashion-MNIST clothing images, with a small hyperparameter study on learning rate and batch size.

## Model
- Two convolutional blocks (32 → 64 channels, 3×3 kernels, padding 1), each followed by ReLU and max-pooling
- Fully connected head with dropout
- Adam optimizer, cross-entropy loss, StepLR schedule (learning rate × 0.1 every 4 epochs)

## Experiments
| Experiment | Learning rate | Batch size | Test accuracy |
|---|---|---|---|
| Baseline | 0.001 | 64 | **89.77%** |
| High LR | 0.01 | 64 | 87.11% |
| Small batch | 0.001 | 32 | 89.65% |

A higher learning rate converged faster but to a worse optimum; a smaller batch size matched the baseline at higher training cost.

## What's in the notebook
`CNN_EX.ipynb` contains the full pipeline: data loading and transforms, the `FashionCNN` model, training and evaluation loops, loss/accuracy curves, a classification report, first-layer filter visualization, and the experiment runner that produced the table above.

## Run it
Open the notebook in Google Colab or Jupyter and run all cells. Dependencies: `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`. Fashion-MNIST downloads automatically on first run.

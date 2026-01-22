# LeNet Reimplementation: NumPy and PyTorch

This repository contains a full reimplementation of the LeNet-5 convolutional neural network architecture, first implemented from scratch using NumPy and then reproduced using PyTorch. The primary goal of this project is to understand convolutional neural networks at a mathematical and implementation level, rather than focusing solely on achieving high accuracy.

The project includes manual forward and backward propagation, optimizer comparisons, pooling experiments, and a PyTorch reproduction for validation and performance comparison.

---

## Project Objectives

* Reimplement LeNet-5 completely from scratch in NumPy
* Implement manual backpropagation for convolutional and dense layers
* Compare different optimizers (SGD, Momentum, Adam)
* Compare average pooling and max pooling
* Reproduce the same architecture in PyTorch
* Analyze performance, convergence behavior, and generalization

---

## Repository Structure

```
lenet_reimplemented/
│
├── numpy/
│   ├── notebook.ipynb
│   └── library.py        # all NumPy implementations from scratch
│
├── pytorch/
│   └── notebook.ipynb
│
├── data.md
├── experiments.md
├── README.md
```

---

## Architecture

The implemented LeNet architecture follows:

```
Conv → ReLU → Pool  
Conv → ReLU → Pool  

FC → ReLU  
FC → ReLU  
FC → Output
```

Minor adaptations from the original LeNet-5 include the use of ReLU activations and modern optimizers.

---

## Dataset

The MNIST handwritten digit dataset was used:

* 60,000 training samples
* 10,000 test samples
* 28×28 grayscale images
* Pixel values normalized to [0,1]

Dataset details are provided in [`data.md`](data.md).

---

## Results Summary

| Implementation | Optimizer      | Training Accuracy | Test Accuracy |
| -------------- | -------------- | ----------------- | ------------- |
| NumPy          | Adam           | ~99.94%           | —             |
| PyTorch        | SGD + Momentum | ~99.10%           | ~99.07%       |
| PyTorch        | Adam           | ~99.06%           | ~98.82%       |

Full experimental analysis, optimizer comparisons, and ablation studies are available in [`experiments.md`](experiments.md).

---

## Key Learnings

* Manual backpropagation provides strong intuition about gradient flow
* Momentum significantly stabilizes SGD
* Adam converges faster but does not always improve generalization
* PyTorch greatly simplifies implementation while preserving mathematical correctness
* Classical model reproduction is an effective deep learning learning strategy

---

## How to Run

### NumPy Version

Open:

```
numpy/notebook.ipynb
```

and run all cells sequentially.

### PyTorch Version

Open:

```
pytorch/notebook.ipynb
```

and run all cells sequentially.

GPU is automatically used if available.

---

## Reproducibility

All experiments in this repository are fully reproducible using the provided notebooks. No pretrained models are used.

---

## Motivation

This project was created as a learning-oriented reproduction study to gain a deeper understanding of convolutional neural networks, optimization methods, and experimental reproducibility.

---

## References

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998).
**Gradient-Based Learning Applied to Document Recognition.**

---

## Author

This project was implemented and documented as part of a personal deep learning research study.
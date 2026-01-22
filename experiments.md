# LeNet Reimplementation Experiments

## Motivation

The goal of this project was to understand convolutional neural networks at a low level by reimplementing LeNet from scratch in NumPy and then reproducing the same architecture in PyTorch while comparing their performance. The focus was not only on achieving high accuracy, but on understanding forward propagation, backpropagation, and the behavior of different optimizers.

---

## Introduction

LeNet was introduced by Yann LeCun in 1998 for the purpose of recognizing handwritten digits in images. It was one of the first published convolutional neural networks and gained wide attention for its strong performance on computer vision tasks. At the time, LeNet achieved results comparable to support vector machines, which were the dominant supervised learning method, reaching an error rate of less than 1% per digit.

LeNet was later adopted in practical applications such as digit recognition in ATM deposit processing systems, demonstrating the real-world impact of convolutional neural networks.

---

## Architecture

The implementation follows the original LeNet-5 design.

At a high level, LeNet-5 consists of two main components:

1. A convolutional encoder consisting of two convolutional layers.
2. A dense classifier consisting of three fully connected layers.

![Architecture](figures/image.png)

```bash
Conv → ReLU → Pool  
Conv → ReLU → Pool  
FC → ReLU  
FC → ReLU  
FC → Output
```

### Differences from the original paper

* ReLU activation was used instead of tanh.
* Max pooling and average pooling were tested for comparison.
* Modern optimizers (Momentum and Adam) were evaluated.

---

## Dataset

MNIST handwritten digit dataset:

* 60,000 training samples
* 10,000 test samples
* 28×28 grayscale images
* Pixel values normalized to [0,1]

---

## Implementation Results

### NumPy Implementation

The model was implemented fully from scratch in NumPy, including:

* Convolution layers
* Pooling layers
* Fully connected layers
* Backpropagation
* Optimizers

#### Optimizer Comparison

| Optimizer      | Training Accuracy |
| -------------- | ----------------- |
| SGD            | ~96.8%            |
| Mini-Batch SGD | ~91.4%            |
| SGD + Momentum | ~97.98%           |
| Adam           | ~99.94%           |

#### Observations

* Mini-batch SGD was faster but less stable.
* Momentum significantly improved convergence.
* Adam converged fastest and achieved the highest training accuracy.
* Training time was high due to Python loops in NumPy.

#### Pooling Comparison

| Pooling  | Accuracy        |
| -------- | --------------- |
| Avg Pool | ~96.5%          |
| Max Pool | Slightly higher |

**Observation:** Max pooling preserved stronger features and performed slightly better.

---

### PyTorch Implementation

The same LeNet architecture was reimplemented in PyTorch using `nn.Conv2d`, `nn.Linear`, and automatic differentiation.

#### Optimizer Comparison

| Optimizer      | Training Accuracy | Test Accuracy |
| -------------- | ----------------- | ------------- |
| SGD + Momentum | ~99.06%           | ~98.86%       |
| Adam           | ~99.01%           | ~98.82%       |

---

### NumPy vs PyTorch

| Aspect      | NumPy     | PyTorch   |
| ----------- | --------- | --------- |
| Speed       | Very slow | Very fast |
| Stability   | Manual    | Automatic |
| Backprop    | Manual    | Autograd  |
| Accuracy    | High      | High      |
| Ease of Use | Low       | High      |

PyTorch achieved similar or better results with significantly less computation time and much simpler code.

---

## Optimizer Behavior

Adam converged faster than SGD with momentum, but both reached similar final accuracy. This supports the common observation that Adam improves convergence speed but does not necessarily improve generalization in vision tasks.

---

## Ablation Studies

To evaluate the sensitivity of LeNet to architectural design choices, three ablation experiments were conducted while keeping all other training settings fixed.

### Ablation Results

| Model Variant             | Test Accuracy |
| ------------------------- | ------------- |
| Baseline (ReLU + MaxPool) | 98.83%        |
| Tanh Activation           | 98.82%        |
| Average Pooling           | 98.80%        |
| FC Layer Removed          | 98.77%        |

![alt text](figures/image-1.png)

**Figure**: Training and test accuracy comparison across baseline and ablation variants of LeNet-5. Results demonstrate strong robustness of LeNet to architectural changes on MNIST.

### Observations

* Replacing ReLU with tanh resulted in nearly identical performance, indicating that activation choice has limited impact on LeNet-scale models trained on MNIST.
* Average pooling slightly reduced accuracy compared to max pooling, supporting the view that max pooling better preserves salient spatial features.
* Removing one fully connected layer caused only a minor performance drop, suggesting that the original LeNet architecture is mildly over-parameterized for MNIST.
* Overall, LeNet demonstrated strong robustness to architectural changes, highlighting the relative simplicity of the MNIST classification task.

---

## Key Learnings

* Implementing backpropagation manually provides strong intuition about gradient flow.
* Momentum significantly stabilizes SGD.
* Adam converges fastest but is not always superior in generalization.
* PyTorch simplifies training while preserving mathematical correctness.
* Reproducing classical architectures is an effective way to learn deep learning.

---

## Future Work

Possible future extensions include:

* Batch normalization
* Dropout
* Learning rate scheduling
* Residual connections
* Vision Transformer comparison

---

## Conclusion

This project successfully reproduced LeNet-5 using both NumPy and PyTorch. Through optimizer comparisons, pooling experiments, and ablation studies, meaningful insights into CNN training behavior were obtained.

---

## Training Subset Note

Due to the computational cost of the NumPy implementation, experiments using the NumPy version were performed on subsets of the MNIST training set (e.g., 1000 or 5000 samples). This allowed faster experimentation while preserving relative optimizer and pooling behavior.

All PyTorch experiments were conducted on the full MNIST training set.

---

## Reproducibility

All implementations and experiments are provided in this repository to allow easy reproduction and further experimentation.
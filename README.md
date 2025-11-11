# CIFAR-10 Convolutional Neural Network

## 📘 Description
This project implements a **Convolutional Neural Network (CNN)** to classify images from the **CIFAR-10** dataset.  
The model is built with **PyTorch**, trained on **32×32 RGB images**, and achieves around **88.7% test accuracy**.

---

## 🧠 Goal
- Build a CNN architecture from scratch.  
- Apply **data augmentation** and **regularization** techniques.  
- Visualize the learning curves with **Matplotlib**.  
- Explain the **mathematical foundations** behind CNNs.  
- Analyze the **performance limits** of small CNNs on CIFAR-10.

---

## 🧩 Model Architecture
The `SimpleCNN` model includes:
- 6 convolutional layers (3→512 feature maps)
- Batch normalization (`BatchNorm2d`)
- `LeakyReLU(0.1)` activation
- Max pooling (`MaxPool2d(2×2)`)
- Dropout (`p=0.5`)
- Two fully connected layers (512 → 10)

This design provides a balance between model capacity and computational cost.

---

## ⚙️ Training
Training is handled by `train.py` using:
- **Optimizer:** Adam  
- **Scheduler:** OneCycleLR  
- **Loss function:** CrossEntropyLoss  
- **Epochs:** 40–50  
- **Data augmentation:**  
  Random rotations, crops, horizontal flips, and color jittering

---

## 🧮 Mathematical Foundations

### 1. Convolution Operation
Each convolutional layer applies a kernel **K** over an input tensor **X**:

$$
Y_{i,j,k} = \sum_{c=1}^{C_{in}} \sum_{m=1}^{h} \sum_{n=1}^{w} X_{c, i+m, j+n} \cdot K_{k,c,m,n}
$$

- $C_{in}$: number of input channels  
- $K_{k,c,m,n}$: weight of the filter  
- $Y_{i,j,k}$: output feature map at position $(i,j)$ and channel $k$  

Padding and stride are used to control spatial dimensions.

---

### 2. Activation Function (LeakyReLU)
The LeakyReLU activation introduces non-linearity and avoids the “dying ReLU” problem:

$$
f(x) =
\begin{cases}
x, & x > 0 \\
\alpha x, & x \le 0
\end{cases}
$$

with $\alpha = 0.1$.

---

### 3. Batch Normalization
BatchNorm stabilizes training by normalizing activations:

$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad
y = \gamma \hat{x} + \beta
$$

where $\mu_B$ and $\sigma_B^2$ are the batch mean and variance.  
Parameters $\gamma, \beta$ are learnable scale and shift factors.

---

### 4. Pooling
Max pooling reduces spatial dimensions and retains the most important features:

$$
Y_{i,j,k} = \max_{(m,n) \in \text{window}} X_{m+i, n+j, k}
$$

It effectively halves width and height at each layer (using a 2×2 kernel).

---

### 5. Fully Connected Layers
At the end, feature maps are flattened and passed through dense layers:

$$
z = W x + b
$$

where $W$ is the weight matrix and $b$ the bias vector.

---

### 6. Softmax and Cross-Entropy Loss
The network outputs a probability vector using Softmax:

$$
P(y_i) = \frac{e^{z_i}}{\sum_{j} e^{z_j}}
$$

The Cross-Entropy loss measures the difference between predictions and ground truth:

$$
L = - \sum_{i=1}^{C} y_i \log(P(y_i))
$$

---

## 📦 Saved Models
Two trained models are available in the `models/` folder:

```text
models/
├── 40epochs.pth   # after 40 epochs
└── 50epoch.pth    # final model (≈88.7% accuracy)
```

> Training beyond 50 epochs was not possible due to limited computing power,  
> as each epoch became significantly longer on the available hardware.

---

## 📊 Results

| Metric | Value |
|---------|--------|
| **Final Accuracy** | **≈ 88.7 %** |
| **Final Loss** | **≈ 0.30** |
| **Dataset** | CIFAR-10 (50k training / 10k test) |

### Learning Curves
**Training Loss:**
![Training Loss](doc/loss.png)

**Test Accuracy:**
![Test Accuracy](doc/accuracy.png)

---

## 🧪 Model Limitations
- **Low image resolution (32×32)** → limited visual detail.  
- **Model capacity** too small to represent complex intra-class variations.  
- Even with extensive **data augmentation**, accuracy plateaus near 88–90%.  
- **Hardware limitation:** training was capped at 50 epochs due to long GPU runtimes.  

---

## 🚀 Possible Improvements
- Use pre-trained models such as **ResNet18**, **VGG16**, or **DenseNet** (+5–8% gain).  
- Increase input resolution (48×48 or 64×64) → slight improvement (+1–2%).  
- Add advanced regularization: `LabelSmoothing`, `Mixup`, `CosineAnnealingLR`.  
- Train longer on a more powerful GPU.

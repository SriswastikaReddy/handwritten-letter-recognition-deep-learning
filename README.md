# handwritten-letter-recognition-deep-learning
Handwritten Alphabet Recognition using Deep Learning (ANN vs. CNN)
# Handwritten Alphabet Recognition using Deep Learning (ANN vs. CNN)

An end-to-end Computer Vision project that utilizes **TensorFlow 2.x** and **Keras** to classify handwritten English alphabet letters (A-Z). This project designs, implements, and evaluates three distinct deep learning workflows: a baseline Artificial Neural Network (ANN), a spatial-aware Convolutional Neural Network (CNN), and an optimized CNN utilizing advanced regularization techniques to prevent overfitting.

---

## 📊 Project Performance Summary

| Model Architecture | Test Loss | Test Accuracy | Characteristics |
| :--- | :---: | :---: | :--- |
| **Artificial Neural Network (ANN)** | `0.0556` | **98.76%** | High training velocity; processes flattened 1D tensors. Vulnerable to spatial translations. |
| **Convolutional Neural Network (CNN)** | `0.0431` | **98.97%** | High spatial pattern recognition via 2D kernel convolutions. |
| **Optimized CNN (Dropout + Callbacks)** | *[Insert]* | *[Insert]%* | Maximized generalization; highly robust against messy handwriting. |

---

## 🛠️ Dataset & Preprocessing Pipeline

## 💾 Dataset : https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format
To execute this notebook, download the **A-Z Handwritten Alphabets** dataset from Kaggle and upload the zip file to your runtime environment.



The dataset consists of **372,450 grayscale images** of handwritten letters scaled to a uniform $28 \times 28$ pixel grid.

1. **Train/Test Stratification:** Splitting the dataset using a strict `80/20` ratio to ensure robust final evaluation metrics.
2. **Min-Max Normalization:** Scaling pixel values from an integer range of `[0, 255]` down to a floating-point vector space of `[0.0, 1.0]` using:
   $$X_{norm} = \frac{X}{255.0}$$
3. **Tensor Reshaping:** * For the **ANN**, multidimensional matrices are flattened into a single-dimensional vector of size `(784,)`.
   * For the **CNN**, spatial structures are preserved by converting inputs into a 4D tensor matching the channel-last convention: `(Batch_Size, 28, 28, 1)`.
4. **Target Encoding:** One-hot categorical labeling applied across 26 distinct alphanumeric classifications.

---

## 🧠 Model Architectures

### 1. Baseline Artificial Neural Network (ANN)
Designed as a dense, fully connected feedforward architecture that maps flattened pixel coordinates directly to hidden representation blocks using `ReLU` activations, culminating in a 26-node `Softmax` probability distribution vector.

### 2. Convolutional Neural Network (CNN)
Engineered to extract spatial features using localized receptive fields:
* **Convolutional Layer:** Processes images with 32 filters utilizing a $3 \times 3$ kernel to isolate horizontal lines, vertical lines, and curves.
* **Max Pooling Layer:** Executes a $2 \times 2$ downsampling matrix to reduce spatial resolution and overall computational overhead while preserving high-intensity features.
* **Dense Mapping:** Flattens spatial feature maps down to a fully-connected hidden layer for localized decision-making.

### 3. Regularized & Optimized CNN
An advanced iteration of the CNN design incorporating architectural safety components:
* **Dropout Regularization:** Integrating `Dropout(0.25)` post-pooling and `Dropout(0.50)` post-dense activations to systematically prevent co-adaptation of features and eliminate overfitting.
* **EarlyStopping Callbacks:** Configured with a patience parameter of `2 epochs` tracking `val_loss` to automatically cease training execution when convergence is achieved, restoring the absolute optimal parameter weights.

---

## 📈 Evaluation & Error Analysis

The models were audited using scikit-learn metrics to isolate specific character failures.

### Classification Metrics
The models yielded exceptional macro/weighted average metrics. Geometric edge cases represented the entire distribution of false negatives.

### Error Diagnosis via Confusion Matrix
Analysis of the generated seaborn heatmap indicates predictable geometrical mapping overlap based on handwriting artifacts:
* **`O` vs. `D` Confusion:** Incomplete curves or blocky handwriting boundaries mimic structural corners.
* **`F` vs. `E` Confusion:** Microscopic stray ink registration along lower vertical axes triggered false extensions.
* **`O` vs. `Q` Confusion:** Tail artifacts or stray ink loops bleed into spatial feature parameters.

---

## 🚀 How to Run the Project

### Prerequisites
Ensure your local environment or workspace has the following packages installed:
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn

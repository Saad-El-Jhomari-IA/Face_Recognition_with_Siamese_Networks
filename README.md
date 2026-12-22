# 🧠 Face Recognition with Siamese Networks (One-Shot Learning)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?logo=keras&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Data%20Split-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An implementation of a facial recognition system built on a **Siamese Neural Network** architecture trained with **Triplet Loss**. This project demonstrates how to achieve high verification performance (**96.35% triplet accuracy**) on a strictly limited dataset (10 images per subject from the AT&T Faces dataset) by leveraging the **One-Shot Learning** paradigm.

---

## 📋 Table of Contents

1. [Context & Problem Statement](#-context--problem-statement)
2. [How Siamese Networks & Triplet Loss Work](#-how-siamese-networks--triplet-loss-work)
3. [Project Pipeline](#-project-pipeline)
4. [Model Architecture](#-model-architecture)
5. [Results & Performance](#-results--performance)
6. [Installation & Usage](#-installation--usage)
7. [Repository Structure](#-repository-structure)
8. [Future Improvements](#-future-improvements)
9. [Author](#-author)

---

## 🎯 Context & Problem Statement

Standard Convolutional Neural Networks (CNNs) trained for multi-class classification face two major limitations in facial recognition:
* They require a large volume of labeled images per individual to generalize effectively.
* Adding a new person requires modifying the final classification layer and retraining the network.

**One-Shot Learning** addresses these challenges by reframing the problem: instead of directly classifying a face into one of $N$ fixed identities, the network learns a **similarity function** capable of determining whether two images belong to the same person—even with just a single reference image.

---

## 🔬 How Siamese Networks & Triplet Loss Work

A **Siamese Network** consists of multiple identical sub-networks that share the exact same architecture and **tied weights**. Each input image is mapped by this shared encoder $f(\cdot)$ into a dense latent vector representation (*embedding* of dimension 4,096).

In this project, the architecture is extended into a **Triplet Network** processing three images simultaneously:
* **Anchor ($A$):** Reference image of an individual.
* **Positive ($P$):** Another image of the **same** individual.
* **Negative ($N$):** Image of a **different** individual.

```text
Anchor Image (A)   ──► [ Shared CNN Encoder f(·) ] ──► Embedding f(A) ─┐
Positive Image (P) ──► [ Shared CNN Encoder f(·) ] ──► Embedding f(P) ─┼──► Triplet Loss
Negative Image (N) ──► [ Shared CNN Encoder f(·) ] ──► Embedding f(N) ─┘
                        (Strictly shared weights)
```

### Loss Function: Triplet Loss

During training, the network optimizes the embedding space to **pull** $f(A)$ and $f(P)$ closer together while **pushing** $f(A)$ and $f(N)$ apart by at least a margin $\alpha$:

$$\mathcal{L}(A, P, N) = \max\left( \Vert{}f(A) - f(P)\Vert{}_2^2 - \Vert{}f(A) - f(N)\Vert{}_2^2 + \alpha, \; 0 \right)$$

* $d(A, P) = \Vert{}f(A) - f(P)\Vert{}_2^2$: squared Euclidean distance between the Anchor and Positive embeddings.
* $d(A, N) = \Vert{}f(A) - f(N)\Vert{}_2^2$: squared Euclidean distance between the Anchor and Negative embeddings.
* $\alpha = 1.0$: minimum enforced margin between positive and negative pairs.

A triplet prediction is counted as correct (`triplet_accuracy`) whenever:

$$d(A, P) < d(A, N)$$

---

## 🛠️ Project Pipeline

The notebook follows a structured 6-stage workflow:

### 1. Data Loading & Preprocessing
* Uses the **AT&T (ORL) Database of Faces**, containing 40 distinct subjects with 10 images per class.
* Converts all images uniformly to **RGB** format and resizes them to **`105 × 105` pixels**.

### 2. Triplet Generation & Dataset Splitting
* Exhaustively pairs all positive combinations $(i, j)$ within each identity and matches each pair with a randomly sampled negative image from a different class, yielding **1,800 triplets** in total.
* Holds out **5 triplets** for qualitative visual inspection.
* Splits the remaining **1,795 triplets** into **80% training** (1,436 triplets) and **20% validation/evaluation** (359 triplets) with `random_state=42`.

### 3. On-the-Fly Data Augmentation
To mitigate overfitting on a small dataset, a custom generator (`gen_triplets`) dynamically applies random spatial transformations to every batch via `ImageDataGenerator`:
* Random rotations up to `±30°`
* Horizontal and vertical shifts (`30%`)
* Shear and zoom transformations (`30%`)
* Random horizontal flips

### 4. Siamese Network Construction
* Builds a custom CNN encoder inspired by classic Siamese architectures, enhanced with `BatchNormalization`, `Dropout (0.3)`, and **L2 regularization (`1e-4`)** on the final dense embedding layer.
* Stacks the three output embeddings via a `Lambda` layer for vectorized Triplet Loss computation.

### 5. Training & Dynamic Regularization
* **Optimizer:** `Adam` with an initial learning rate of `5e-4`.
* **Batch size:** `32` for up to `50` epochs.
* **Callbacks:**
  * `ReduceLROnPlateau`: reduces the learning rate by a factor of `0.2` if `val_loss` plateaus for 5 consecutive epochs (`min_lr=1e-7`).
  * `EarlyStopping`: halts training after 10 epochs without `val_loss` improvement and automatically restores the best weights (`restore_best_weights=True`). Training stops at epoch **44**, restoring the optimal checkpoint from epoch **34**.

### 6. Evaluation & Visualization
* Quantitative evaluation on unaugmented validation/test triplets.
* Plotting of training/validation accuracy and loss curves (`matplotlib`).
* Visual inspection of predicted test triplets (Anchor, Positive, Negative).

---

## 🏗️ Model Architecture

Layer-by-layer breakdown of the shared CNN encoder (`base_network`) taking `(105, 105, 3)` inputs:

| Block | Layers | Key Parameters |
| :--- | :--- | :--- |
| **Block 1** | `Conv2D` → `MaxPooling2D` → `BatchNorm` → `Dropout` | 64 filters `10×10` (ReLU), Pool `2×2`, Dropout `0.3` |
| **Block 2** | `Conv2D` → `MaxPooling2D` → `BatchNorm` → `Dropout` | 128 filters `7×7` (ReLU), Pool `2×2`, Dropout `0.3` |
| **Block 3** | `Conv2D` → `MaxPooling2D` → `BatchNorm` → `Dropout` | 128 filters `4×4` (ReLU), Pool `2×2`, Dropout `0.3` |
| **Block 4** | `Conv2D` → `MaxPooling2D` → `BatchNorm` → `Dropout` | 256 filters `4×4` (ReLU), Pool `2×2`, Dropout `0.3` |
| **Output** | `Flatten` → `Dense` (Embedding) | 4,096 units (Sigmoid), `L2(1e-4)` regularization |

---

## 📊 Results & Performance

| Metric | Value |
| :--- | :---: |
| **Best `val_triplet_accuracy` (augmented data, epoch 34)** | **90.62%** |
| **Best `val_loss` (augmented data, epoch 34)** | **2.6750** |
| **Evaluation Accuracy (`triplet_accuracy`, raw data)** | **96.35%** |
| **Evaluation Loss (`triplet_loss`, raw data)** | **1.2672** |

### Learning Curves & Visual Predictions

> 💡 *Save your Matplotlib figures from the notebook into an `assets/` directory to display them automatically below.*

```markdown
![Accuracy and Loss Curves](assets/training_curves.png)
![Test Triplet Predictions](assets/triplet_predictions.png)
```

---

## 🚀 Installation & Usage

### Prerequisites
* Python 3.8+
* Recommended environment: **Google Colab (T4 GPU)** or a local machine with TensorFlow installed.

### 1. Clone the repository
```bash
git clone [https://github.com/Saad-El-Jhomari-IA/](https://github.com/Saad-El-Jhomari-IA/)<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install tensorflow numpy pillow scikit-learn matplotlib
```

### 3. Prepare the dataset
Download the **AT&T Database of Faces** (40 folders `s1` to `s40`, 10 images each) and update the `dataset_dir` path in the notebook:
```python
dataset_dir = "/path/to/your/atnt"
```

### 4. Run the notebook
```bash
jupyter notebook siamese_one_shot_face_recognition.ipynb
```
Or open the `.ipynb` file directly in **Google Colab**.

---

## 📂 Repository Structure

```text
├── assets/
│   ├── siamese_architecture.png     
│   ├── training_curves.png          
│   └── triplet_predictions.png      
├── siamese_one_shot_face_recognition.ipynb
├── requirements.txt
└── README.md
```

---

## 🔮 Future Improvements

* **L2 Embedding Normalization:** Project output vectors onto the unit hypersphere (`tf.math.l2_normalize`) to stabilize Euclidean distance computations and margin tuning.
* **Strict Identity-Disjoint Splitting:** Split by *identities* (e.g., 32 subjects for training, 8 unseen subjects for testing) to rigorously benchmark true zero-/one-shot generalization on unseen faces.
* **Hard / Semi-Hard Triplet Mining:** Dynamically select the most informative triplets during training to speed up convergence and improve embedding separability.
* **Transfer Learning:** Replace the custom from-scratch CNN with a lightweight pre-trained backbone (e.g., `MobileNetV2` or `ResNet50`) for better robustness under real-world lighting and pose variations.
* **Deployment:** Export the trained `base_network` encoder and wrap it in an inference API (FastAPI) or interactive web app (Streamlit / Gradio) for threshold-based face verification.

---

## 👤 Author

**Saad El Jhomari**  
GitHub: [@Saad-El-Jhomari-IA](https://github.com/Saad-El-Jhomari-IA)

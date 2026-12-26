# Handwritten Digit Canvas Recognizer Using Classical Machine Learning and Deep Learning

**Injibara University**  
**College of Engineering and Technology — Department of Software Engineering**  
**Course:** Machine Learning  
**Instructor:** Wanos Guade Wolle  
**Group Number:** 06 (3 Members)  
**Project Title:** Handwritten Digit Canvas Recognizer  
**Dataset:** Official MNIST Database (LeCun et al., 1998)  
**Training Environment:** Google Colab / Local Jupyter Notebook  
**Deployment Stack:** Python Flask, HTML5 Canvas, CSS3, JavaScript  
**Date:** December 2026  

---

## Abstract

Handwritten digit recognition is a foundational benchmark in computer vision and pattern recognition with practical applications in postal sorting, automated form digitization, banking check reading, and educational interactive tools. This project designs, implements, evaluates, and deploys an end-to-end **Handwritten Digit Canvas Recognizer** trained on the official **MNIST dataset** (60,000 training images and 10,000 held-out testing images across digit classes `0–9`). Following a leakage-free experimental protocol with a stratified `54,000 / 6,000` train/validation split and an untouched `10,000`-image test set, we implement and compare four distinct algorithms spanning classical machine learning and deep learning: **K-Nearest Neighbors (KNN)**, **Support Vector Machine (SVM with PCA-50 and RBF kernel)**, **Artificial Neural Network / Multi-Layer Perceptron (ANN/MLP)**, and **Convolutional Neural Network (CNN)**.

Experimental results demonstrate that the **CNN (`32-64-128`)** achieves the highest overall performance with **99.26% test accuracy**, **99.27% macro precision**, **99.25% macro recall**, and **99.26% macro F1-score** (misclassifying only `74` of `10,000` test images), while maintaining fast inference (**`0.3161 ms/image`** on CPU). By comparison, **SVM (`PCA-50, RBF, C=5`)** achieves **98.52%**, **ANN/MLP (`256-128`)** achieves **98.21%** with the fastest inference (**`0.0622 ms/image`**), and **KNN (`k=3, distance`)** achieves **97.09%** with near-instant training (`0.05 s`) but the slowest inference (**`3.9903 ms/image`**). The selected CNN model is serialized as `model/best_model.keras` and deployed behind a responsive blue-and-white **Python Flask** web application featuring an interactive mouse- and touch-enabled HTML5 drawing canvas, MNIST-matched `20×20` bounding-box cropping and center-of-mass preprocessing, Top-3 predictions, full `0–9` probability visualization, input validation, and a dynamically loaded model comparison table.

---

## 1. Introduction

### 1.1 Background and Motivation
Optical Character Recognition (OCR) converts handwritten or printed glyphs into machine-readable text. Recognizing isolated handwritten digits (`0–9`) remains an ideal capstone problem for demonstrating the full software engineering and machine learning lifecycle—from raw data inspection and feature representation to hyperparameter tuning, deep neural architectures, fair quantitative evaluation, error analysis, and production web deployment.

Human handwriting exhibits substantial variation in stroke thickness, slant, aspect ratio, looping style, and centering. Classical algorithms rely on Euclidean distances or kernel margins over flattened pixel vectors or linearly compressed components, whereas Convolutional Neural Networks (CNNs) explicitly exploit two-dimensional spatial locality through weight-shared convolutional filters.

### 1.2 Problem Statement
Given a `28×28` grayscale image—or a user-drawn digit captured in real time from a web browser HTML5 canvas via mouse or touchscreen—design a software system that accurately classifies the image into one of ten mutually exclusive digit classes (`0–9`), outputs calibrated class probabilities, and handles blank or malformed user input reliably.

### 1.3 Project Objectives
1. Load, inspect, visualize, and preprocess the official MNIST dataset without data leakage.
2. Implement, tune, and evaluate two classical ML models (**KNN** and **SVM**).
3. Implement, regularize, train, and evaluate two deep learning models (**ANN/MLP** and **CNN**).
4. Compare all four models fairly on the **identical held-out 10,000-image test set** using accuracy, precision, recall, F1-score, confusion matrices, classification reports, training time, and inference latency.
5. Select the best practical model based on empirical evidence and serialize it with complete metadata.
6. Deploy a responsive **Flask web application** whose preprocessing matches the training distribution and whose UI loads evaluation metrics dynamically from disk.

---

## 2. Dataset Description and Exploratory Data Analysis

### 2.1 Official MNIST Dataset and Citation
This project uses the **official MNIST database** loaded via `tensorflow.keras.datasets.mnist`:

> LeCun, Y., Cortes, C., & Burges, C. J. (1998). *The MNIST Database of Handwritten Digits*. http://yann.lecun.com/exdb/mnist/

MNIST was originally constructed from NIST Special Databases 1 and 3 by normalizing each binary digit image to fit inside a `20×20` pixel box while preserving its aspect ratio, applying anti-aliasing (producing grayscale intensities `0–255`), and placing the result inside a `28×28` frame centered by the pixel **center of mass**.

### 2.2 Raw Dataset Characteristics
Inspection executed in `notebooks/Group_06_Handwritten_Digit_Recognizer.ipynb` confirmed:

| Property | Training Split | Testing Split |
| :--- | :--- | :--- |
| Image Tensor Shape | `(60000, 28, 28)` | `(10000, 28, 28)` |
| Label Array Shape | `(60000,)` | `(10000,)` |
| Data Type | `uint8` | `uint8` |
| Raw Memory Footprint | `47.04 MB` | `7.84 MB` |
| Pixel Value Range | `[0, 255]` | `[0, 255]` |
| Mean Pixel Intensity | `33.32` | `33.79` |
| Std. Dev. Pixel Intensity | `78.57` | `79.17` |
| NaN / Missing Values | `0` | `0` |
| Blank (All-Zero) Images | `0` | `0` |
| Non-Zero Pixel Ratio (Train) | `19.12%` | — |

The low mean intensity (`33.32`) and `19.12%` non-zero pixel ratio confirm that MNIST digits are sparse bright strokes (`~255`) centered on a dark background (`0`).

### 2.3 Class Distribution and Visual Analysis
Exploratory visualizations generated and saved in `evaluation/plots/` include:
- **`sample_digits.png`:** Five random handwritten samples per digit class (`0–9`), illustrating variations in slant (especially `1` and `7`), loop closure (`0`, `6`, `8`, `9`), and crossbars (`7`, `4`).
- **`class_distribution.png`:** Bar chart comparing training and testing counts across classes `0–9`. The dataset is nearly balanced: class `1` has the largest test support (`1,135` images) and class `5` has the smallest (`892` images), while all other classes lie between `958` and `1,032` images. Because of this mild imbalance, **macro-averaged** precision, recall, and F1-score are reported alongside overall accuracy and weighted F1-score.
- **`pixel_intensity_and_means.png`:** Log-scale pixel intensity histogram confirming bimodal concentrations near `0` (background) and `255` (ink foreground) with mid-tone anti-aliasing values, alongside average digit templates showing each class's canonical spatial footprint.

---

## 3. Methodology and Experimental Protocol

### 3.1 Reproducibility and Leakage Prevention
To ensure reproducible and scientifically valid comparisons:
- **Deterministic Random Seed:** `SEED = 42` was applied across `PYTHONHASHSEED`, Python's `random`, NumPy, `scikit-learn`, and `keras.utils.set_random_seed(42)`.
- **Strict Split Isolation:** The `10,000`-image official test set was locked away before any tuning, dimensionality reduction, or model selection. Only the `60,000`-image training set was partitioned using `train_test_split(..., test_size=0.10, stratify=y_train_full, random_state=42)` into:
  - **Training Set:** `54,000` images (90%)
  - **Validation Set:** `6,000` images (10%, stratified across classes)
  - **Held-Out Test Set:** `10,000` images (official MNIST test split)
- **Pipeline Encapsulation:** For SVM, `PCA(n_components=50)` was fit strictly inside the training split (`sklearn.pipeline.Pipeline`) so no validation or test statistics ever leaked into dimensionality reduction.

### 3.2 Normalization and Input Representations
Pixel values were cast to `float32` and scaled linearly from `[0, 255]` to `[0.0, 1.0]` by dividing by `255.0`. Because this scaling is stateless and exact, it introduces zero leakage and matches the web application's preprocessing identically:
- **Flattened Vectors `(N, 784)`:** Used for KNN, SVM, and ANN/MLP.
- **Spatial Image Tensors `(N, 28, 28, 1)`:** Used for CNN to preserve 2D local pixel neighborhoods.

### 3.3 Evaluation Metrics
All four models were evaluated on the identical `10,000` held-out test images using:
- **Accuracy:** Fraction of correctly classified digits across all `10,000` test samples.
- **Macro Precision / Recall / F1-Score:** Unweighted arithmetic mean across classes `0–9`, giving equal importance to smaller classes like `5` (`892` samples) and larger classes like `1` (`1,135` samples).
- **Weighted F1-Score:** Support-weighted F1 across classes.
- **Confusion Matrix (`10×10`):** Visualizes exact per-class true positives and pairwise confusion patterns.
- **Training Time (`s`) & Inference Time (`s` total for 10k images and `ms/image`):** Quantifies computational cost for practical deployment.

---

## 4. Classical Machine Learning Models

### 4.1 K-Nearest Neighbors (KNN)
KNN is a non-parametric, instance-based (*lazy*) classifier that stores training vectors directly and classifies each query image using majority vote (or inverse-distance-weighted vote) among its `k` nearest neighbors under Euclidean distance in `ℝ⁷⁸⁴`.

Hyperparameters `n_neighbors ∈ {3, 5, 7}` and `weights ∈ {'uniform', 'distance'}` were tuned on a stratified `12,000`-sample subset evaluated against the `6,000`-image validation set:

| `n_neighbors` | `weights` | Validation Accuracy | Validation Macro F1 | Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: |
| **3** | **distance** | **94.97%** | **94.96%** | 7.09 |
| 5 | distance | 94.95% | 94.94% | 6.20 |
| 3 | uniform | 94.85% | 94.84% | 8.63 |
| 7 | distance | 94.70% | 94.70% | 6.00 |
| 5 | uniform | 94.70% | 94.69% | 7.08 |
| 7 | uniform | 94.42% | 94.42% | 6.75 |

**Selected configuration:** `n_neighbors=3`, `weights='distance'`, `metric='euclidean'`, refit on all `54,000` training samples. Distance weighting consistently outperformed uniform weighting because closer handwriting matches contribute stronger votes than borderline neighbors. Training took only **`0.05 s`** (indexing only), yielding **97.23% validation accuracy** and **97.09% test accuracy**, but inference over `10,000` test samples required **`39.90 s`** (`3.9903 ms/image`).

### 4.2 Support Vector Machine (SVM with PCA-50 and RBF Kernel)
A Radial Basis Function (RBF) kernel SVM finds maximum-margin decision boundaries in a nonlinearly mapped feature space. Because RBF kernel SVM training scales super-linearly with both sample count and dimensionality, `PCA(n_components=50)` was placed ahead of `SVC` inside an `sklearn.pipeline.Pipeline`. On the `12,000`-image tuning split, 50 principal components retained **82.55%** of variance (and **82.47%** on the full `54,000`-image training set) while drastically reducing noise and runtime.

Hyperparameters `C ∈ {1.0, 5.0, 10.0}` and `gamma ∈ {'scale', 0.05}` were evaluated on the `6,000`-image validation set:

| `C` | `gamma` | Validation Accuracy | Validation Macro F1 | Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: |
| **5.0** | **scale** | **97.63%** | **97.61%** | 8.19 |
| 10.0 | scale | 97.58% | 97.57% | 10.75 |
| 5.0 | 0.05 | 97.52% | 97.49% | 18.72 |
| 10.0 | 0.05 | 97.50% | 97.47% | 18.26 |
| 1.0 | 0.05 | 97.42% | 97.40% | 15.83 |
| 1.0 | scale | 96.97% | 96.95% | 7.61 |

**Selected configuration:** `PCA(50) → SVC(kernel='rbf', C=5.0, gamma='scale')`, refit on all `54,000` training samples. Training completed in **`58.66 s`**, achieving **98.47% validation accuracy** and **98.52% test accuracy**—surpassing the flattened ANN/MLP by `0.31` percentage points—with test inference taking **`24.88 s`** (`2.4879 ms/image`).

---

## 5. Deep Learning Models

Both neural networks were implemented in **TensorFlow `2.22.1` / Keras `3.16.0`**, trained using:
- **Optimizer:** `Adam` (`learning_rate=1e-3`)
- **Loss Function:** `sparse_categorical_crossentropy` (appropriate for integer class labels `0–9` with a `10`-unit `softmax` output)
- **Batch Size:** `256`
- **Callbacks:** `EarlyStopping` (monitoring `val_loss`, `restore_best_weights=True`) and `ReduceLROnPlateau` (`factor=0.5`, `patience=2`, `min_lr=1e-5`).

### 5.1 Artificial Neural Network (ANN / MLP)
The ANN receives flattened `784`-element vectors and learns nonlinear combinations through two fully connected hidden layers regularized with **Batch Normalization** and **Dropout**:

- **Architecture:** `Input(784) → Dense(256, no bias) + BN + ReLU + Dropout(0.30) → Dense(128, no bias) + BN + ReLU + Dropout(0.25) → Dense(10, softmax)`
- **Parameter Count:** `236,298` total parameters
- **Training Dynamics:** Ran for **`19` epochs** (`EarlyStopping` patience=`4`), with learning rate reduced at epochs `10`, `14`, `17`, and `19`. Best validation loss (`0.0669`, validation accuracy `98.20%`) was restored from **epoch `15`**.
- **Runtime & Performance:** Training took **`76.59 s`**, achieving **98.21% test accuracy** and the **fastest inference of all four models** at **`0.62 s`** total (**`0.0622 ms/image`**).

*(Training and validation curves are saved in `evaluation/plots/ann_training_curves.png`.)*

### 5.2 Convolutional Neural Network (CNN)
The CNN operates directly on `28×28×1` tensors, extracting translation-equivariant local edge, corner, and stroke features via weight-shared `3×3` convolutional kernels followed by spatial downsampling (`2×2` max pooling):

| Layer | Output Shape | Key Configuration | Parameters |
| :--- | :---: | :--- | :---: |
| `Input` | `(28, 28, 1)` | Normalized grayscale image `[0, 1]` | `0` |
| `conv1` (`Conv2D`) | `(28, 28, 32)` | `3×3`, `same` padding, `use_bias=False` | `288` |
| `bn_conv1` + `relu_conv1` | `(28, 28, 32)` | Batch Normalization + ReLU | `128` |
| `pool1` + `drop_conv1` | `(14, 14, 32)` | MaxPooling `2×2` + Dropout `0.20` | `0` |
| `conv2` (`Conv2D`) | `(14, 14, 64)` | `3×3`, `same` padding, `use_bias=False` | `18,432` |
| `bn_conv2` + `relu_conv2` | `(14, 14, 64)` | Batch Normalization + ReLU | `256` |
| `pool2` + `drop_conv2` | `(7, 7, 64)` | MaxPooling `2×2` + Dropout `0.25` | `0` |
| `flatten` | `(3136,)` | Spatial feature map vectorization | `0` |
| `dense_128` + `bn_dense` + `relu_dense` + `drop_dense` | `(128,)` | Dense `128`, BN, ReLU, Dropout `0.35` | `401,920` |
| `output_softmax` | `(10,)` | Softmax probability distribution | `1,290` |

- **Total Parameters:** `422,314` (`421,866` trainable, `448` non-trainable BN statistics; `1.61 MB` model footprint)
- **Training Dynamics:** Trained up to `12` epochs with `EarlyStopping(patience=3)`. Notice that during **epochs `1–2`**, validation accuracy appeared low (`11.23%` and `33.70%`, `val_loss=6.3251` and `2.2711`)—a well-known transient warmup effect of `BatchNormalization` running mean/variance statistics before stabilizing on epoch `3` (`val_accuracy=96.20%`, `val_loss=0.1267`). Learning rate halved at epoch `8` (`5e-4`) and epoch `11` (`2.5e-4`). Best weights were restored from **epoch `9`** (`val_accuracy=99.08%`, `val_loss=0.0325`).
- **Runtime & Performance:** CPU training required **`1087.87 s`** (`~18.1 min` on a 4-core CPU; substantially faster on a Google Colab T4 GPU), delivering **99.26% test accuracy** and **`3.16 s`** total inference (**`0.3161 ms/image`**).

*(Training and validation curves are saved in `evaluation/plots/cnn_training_curves.png`.)*

---

## 6. Experimental Results and Comparative Evaluation

### 6.1 Summary Comparison Table (Identical 10,000 Held-Out Test Set)

All metrics below are taken directly from `evaluation/model_comparison.csv`:

| Model | Category | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) | Train Time (s) | Infer Total 10k (s) | Latency (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN (32-64-128)** | Deep Learning | **99.26%** | **99.27%** | **99.25%** | **99.26%** | **99.26%** | 1087.87 | 3.16 | 0.3161 |
| **SVM (PCA-50, RBF, C=5)** | Classical ML | 98.52% | 98.51% | 98.51% | 98.51% | 98.52% | 58.66 | 24.88 | 2.4879 |
| **ANN / MLP (256-128)** | Deep Learning | 98.21% | 98.21% | 98.20% | 98.20% | 98.21% | 76.59 | **0.62** | **0.0622** |
| **KNN (k=3, distance)** | Classical ML | 97.09% | 97.11% | 97.06% | 97.07% | 97.09% | **0.05** | 39.90 | 3.9903 |

### 6.2 Per-Class Performance of the Best Model (CNN)
From `evaluation/classification_reports.txt`:

| Digit | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9919 | 0.9980 | 0.9949 | 980 |
| **1** | 0.9878 | 0.9982 | 0.9930 | 1,135 |
| **2** | 0.9951 | 0.9922 | 0.9937 | 1,032 |
| **3** | 0.9941 | 0.9960 | 0.9951 | 1,010 |
| **4** | 0.9949 | 0.9949 | 0.9949 | 982 |
| **5** | 0.9888 | 0.9933 | 0.9911 | 892 |
| **6** | 0.9968 | 0.9875 | 0.9921 | 958 |
| **7** | 0.9874 | 0.9942 | 0.9908 | 1,028 |
| **8** | 0.9979 | 0.9846 | 0.9912 | 974 |
| **9** | 0.9920 | 0.9861 | 0.9891 | 1,009 |
| **Macro Avg** | **0.9927** | **0.9925** | **0.9926** | **10,000** |

### 6.3 Key Observations and Error Analysis
1. **Why CNN wins clearly:** Flattening discards 2D adjacency between strokes. The CNN reduces error rate from **2.91%** (`KNN`, 291 errors), **1.79%** (`ANN`, 179 errors), and **1.48%** (`SVM`, 148 errors) down to **0.74%** (**only `74` errors out of `10,000` test images**)—halving the error rate relative to the strongest classical model (`SVM`).
2. **Notable Classical Strength:** `SVM (PCA-50, RBF, C=5)` outperformed `ANN/MLP` on accuracy (`98.52%` vs. `98.21%`), illustrating that kernel margins on clean, low-variance principal components can beat basic flattened MLPs on medium-sized datasets—though at a `40×` slower inference cost than ANN.
3. **Training vs. Inference Trade-off:** `KNN` requires virtually zero training time (`0.05 s`) but is **`12.6×` slower at inference** than CNN and **`64×` slower** than ANN because it must compute distances against all `54,000` stored vectors per query. In an interactive web application, inference latency and accuracy matter far more than one-time offline training cost.
4. **Hardest Digit Classes:** Across all four models, **`9`** and **`8`** tend to produce the lowest F1-scores or recall (for CNN: digit `9` has `0.9891` F1 and `0.9861` recall; digit `8` has `0.9846` recall), whereas **`0`**, **`1`**, **`3`**, and **`4`** exceed `0.993–0.995` F1. Sample misclassifications (`evaluation/plots/best_model_errors.png`) show genuinely ambiguous, broken, or heavily slanted strokes that even human readers find challenging.

### 6.4 Model Selection Decision
**Selected Deployed Model:** **`CNN (32-64-128)`** saved to `model/best_model.keras` with complete metadata in `model/model_metadata.json`.  
**Justification:** Highest accuracy (`99.26%`), highest macro F1-score (`99.26%`), compact model size (`422,314` parameters), balanced per-class performance (`>98.9%` F1 on every single digit class), and sub-millisecond batched inference (`0.3161 ms/image`).

---

## 7. Web Application Design and Implementation

### 7.1 Architecture Overview
The deployed web application follows a clean three-tier structure inside `app/`:
- **Presentation Layer (`templates/index.html`, `static/style.css`, `static/script.js`):** Responsive dark-first DigitLab workspace with overview, recognition studio, prediction history, model performance, dataset explorer, About, Contact, Documentation and Settings sections, plus an interactive `280×280` HTML5 `<canvas>` using **Pointer Events** (`pointerdown`, `pointermove`, `pointerup`, `pointercancel`) so both mouse and touchscreen devices draw smoothly without page scrolling (`touch-action: none`).
- **Application & Inference Layer (`app/app.py`):** Flask server that loads `model/best_model.keras`, `model/model_metadata.json`, and `evaluation/model_comparison.csv` dynamically at startup—zero hardcoded predictions or metrics.
- **API Endpoints:**
  - `GET /` — Renders the main interface with active model metadata and comparison table.
  - `POST /predict` — Validates base64 image input, runs preprocessing, executes real Keras inference, and returns JSON with `predicted_digit`, `confidence`, `probabilities` (length 10), `top3`, `inference_time_ms`, `model_name`, and `preprocessed_preview`.
  - `GET /api/model-info` — Returns active metadata and CSV comparison rows as JSON.
  - `GET /health` — Reports server and model readiness status.
  - `POST /api/contact` — Validates contact form fields and stores submitted messages as JSON Lines under `instance/contact_messages.jsonl` (local storage only; no email delivery is configured).
  - `GET /media/evaluation/<path>` — Serves evaluation images used by the research views.

### 7.2 Preprocessing Consistency with Training
A frequent failure mode in deployed digit recognizers is *train–serve skew*: drawing a small or off-center digit directly rescaled to `28×28` looks very different from MNIST. To replicate MNIST's exact construction pipeline, `preprocess_canvas_image()` performs:
1. Alpha compositing onto a solid black background and grayscale conversion (`L`).
2. Polarity check (auto-inverts only if the border mean exceeds `127`, supporting black-on-white input).
3. Noise thresholding (`pixel < 15 → 0`) and blank-canvas rejection (`< 5` active pixels).
4. Tight bounding-box cropping around active ink.
5. Aspect-ratio-preserving scaling so the longest side equals **`20` pixels** (`Image.Resampling.LANCZOS`).
6. Placement inside a `28×28` frame and **center-of-mass alignment** to `(13.5, 13.5)` using `scipy.ndimage.center_of_mass` and `scipy.ndimage.shift`.
7. Soft peak normalization only for very faint thin strokes (`peak < 180`), followed by linear scaling to `float32` in `[0.0, 1.0]` and reshaping to `(1, 28, 28, 1)`.

The exact `28×28` preprocessed image is also returned to the UI so users and instructors can visually inspect what the CNN received.

### 7.3 Automated Verification Results
Automated Flask `test_client()` verification confirmed:
- `GET /` returns `HTTP 200` with dynamic `"CNN (32-64-128)"`, `"99.26%"`, and all four CSV model rows rendered.
- `GET /health` returns `HTTP 200` with `model_loaded: true`.
- `GET /api/model-info` returns `HTTP 200` with `4` model comparison rows.
- `POST /predict` cleanly rejects empty JSON, malformed base64, non-image payloads, and blank black canvases (`HTTP 400`).
- **Upscaled `280×280` MNIST test digits (`0–9`):** **`9/10` predicted accurately** (`94.13%–100.00%` confidence on correct digits), with valid probability sums (`≈ 1.0`), sorted Top-3 predictions, and PNG preview returned.
- **Synthetic canvas tests:** White-on-black drawn **`7`** predicted as `7` (**`100.00%`**); black-on-white auto-inverted drawn **`0`** predicted as `0` (**`99.98%`**).

---

## 8. Limitations and Future Improvements

### 8.1 Current Limitations
1. **Single-Digit Scope:** The system expects one isolated digit (`0–9`) per prediction; multi-digit strings (e.g., `2026`) are cropped into a single box rather than segmented.
2. **Domain Shift Between Stylus/Mouse and Scanned Paper:** Handwritten mouse strokes are typically smoother and more uniform than scanned NIST pen strokes, occasionally lowering confidence on unusual shapes (for example, the one misclassified upscaled test `3` predicted as `5` in the smoke test).
3. **Training-Time Data Augmentation Omitted on CPU:** Per-step affine augmentation (`RandomRotation`/`RandomTranslation`) was omitted from the final CPU run to avoid excessive training time; adding it on GPU typically boosts generalization on tilted drawings even further.
4. **No Out-of-Distribution (OOD) Rejection:** Softmax outputs always assign probabilities summing to `1.0`; drawing a letter (`A`), smiley face, or scribble will still force a digit prediction.
5. **CPU-Only Single-Thread Flask Server:** Flask's built-in development server is intended for local demonstration and academic evaluation rather than high-concurrency production traffic.

### 8.2 Future Improvements
1. **GPU-Trained Data Augmentation & Deeper CNN / Ensemble:** Add gentle rotation (`±15°`), shear, elastic distortion, and zoom augmentation on Google Colab GPU, or evaluate a ResNet-style block / ensemble targeting **`99.5%+`**.
2. **Multi-Digit Segmentation:** Use OpenCV connected components / contour detection to split and recognize multi-digit handwritten numbers left-to-right.
3. **EMNIST Extension:** Expand classes beyond `0–9` to support handwritten English letters (`A–Z`, `a–z`) or Ethiopic/Ge'ez numerals (`፩–፲`) in future academic work at Injibara University.
4. **Uncertainty / OOD Handling:** Introduce entropy thresholds or MC Dropout to warn users when a drawing does not resemble any valid digit.
5. **Production Deployment & Logging:** Serve via `gunicorn`/`waitress` inside Docker, and add optional user feedback logging (*"Was this correct?"*) to collect ethically anonymized canvas examples for continual improvement.

---

## 9. Conclusion

This project successfully delivered a complete, reproducible, and empirically validated **Handwritten Digit Canvas Recognizer** for **Injibara University, Department of Software Engineering (Group 06)**. Four diverse models spanning classical machine learning and deep learning were implemented under a strict leakage-free methodology and compared fairly on the identical held-out `10,000`-image MNIST test set. The **Convolutional Neural Network (`CNN 32-64-128`)** proved the best practical model with **99.26% accuracy**, **99.26% macro F1-score**, and **`0.3161 ms/image`** batched inference latency. Integrating this saved Keras model behind a responsive, MNIST-preprocessing-matched **Flask web application** bridges theoretical machine learning experimentation with usable software engineering.

---

## 10. References

1. LeCun, Y., Cortes, C., & Burges, C. J. (1998). *The MNIST Database of Handwritten Digits*. http://yann.lecun.com/exdb/mnist/
2. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
3. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
4. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
5. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.
6. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(1), 1929–1958.
7. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
9. Chollet, F., et al. (2015). *Keras*. https://keras.io
10. Pallets Projects. *Flask Web Framework Documentation*. https://flask.palletsprojects.com/

---

## Appendix A: Individual Group Contribution Template (Group 06)

> **Important:** Fill in actual student names, IDs, verified tasks, and percentage contributions prior to final submission. No contributions have been fabricated here.

| No. | Full Name | Student ID | Assigned Responsibilities / Actual Contributions | Contribution (%) | Signature |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | *[Member 1 Name]* | *[ID]* | *[e.g., Stage 1 EDA, dataset split, documentation]* | *[__%]* | *[________]* |
| 2 | *[Member 2 Name]* | *[ID]* | *[e.g., Stage 2 KNN/SVM tuning, Stage 3 ANN/CNN training, evaluation]* | *[__%]* | *[________]* |
| 3 | *[Member 3 Name]* | *[ID]* | *[e.g., Stage 5 Flask backend, preprocessing pipeline, HTML/CSS/JS UI & testing]* | *[__%]* | *[________]* |
| | | | **Total** | **100%** | |

---

## Appendix B: Presentation & Individual Viva Preparation Guide

Below are key questions the instructor (**Wanos Guade Wolle**) may ask each group member during defense, along with concise evidence-based answers:

1. **Why did you split 60,000 into 54,000/6,000 instead of tuning on the 10,000 test set?**  
   *Answer:* Tuning hyperparameters, fitting PCA, or triggering early stopping on the test set causes **data leakage** and optimistically biased accuracy estimates. Keeping the official 10,000-image test set completely unseen until Stage 4 ensures a fair, unbiased evaluation.
2. **Why did you apply PCA before RBF SVM?**  
   *Answer:* Raw MNIST images have 784 correlated features (mostly zero borders). Kernel SVM complexity grows super-linearly with sample count and dimensionality. `PCA(50)` fitted **inside a Pipeline on training data only** retains `82.47%` of variance while making full 54,000-sample training practical (`58.66 s`) and yielding `98.52%` test accuracy.
3. **Why did KNN train in `0.05 s` yet take `39.90 s` at test time?**  
   *Answer:* KNN is a *lazy learner*: fitting only stores the 54,000 vectors. Prediction must compute Euclidean distances between every test digit and all 54,000 training digits, making it unsuitable for low-latency web inference compared to parametric neural networks.
4. **Why did SVM beat the ANN/MLP (`98.52%` vs. `98.21%`), yet CNN beat both (`99.26%`)?**  
   *Answer:* Both SVM and ANN discard 2D geometry by flattening pixels, where RBF kernel margins can outperform a shallow MLP. CNN explicitly exploits 2D locality through shared `3×3` convolutional filters and `2×2` max pooling, learning hierarchical stroke features and cutting errors in half (`74` vs. `148`).
5. **What is the purpose of Dropout, Batch Normalization, and Early Stopping?**  
   *Answer:* `BatchNormalization` stabilizes and accelerates gradient descent by normalizing layer activations; `Dropout` randomly zeroes activations during training to prevent co-adaptation and overfitting; `EarlyStopping` stops training once `val_loss` stops improving and restores the best weights (epoch `15` for ANN, epoch `9` for CNN).
6. **Why does the CNN show low `val_accuracy` in Epochs 1–2 before jumping to `96%+` in Epoch 3?**  
   *Answer:* During early iterations, `BatchNormalization` moving mean and variance estimates lag behind rapidly changing convolutional weights during `model.evaluate()`. Once training stabilizes by epoch 3, validation accuracy jumps to `96.20%` and reaches `99.08%` by epoch 9.
7. **Why does `app/app.py` crop to a `20×20` box and align the center of mass inside `28×28`?**  
   *Answer:* That replicates the exact construction protocol of the official MNIST dataset (LeCun et al., 1998). Without bounding-box cropping and center-of-mass shifting, off-center or small mouse drawings suffer severe distribution shift and poor accuracy.
8. **How do you guarantee the web app does not hardcode predictions or metrics?**  
   *Answer:* `app/app.py` loads `model/best_model.keras` directly with `tf.keras.models.load_model()` for every `/predict` call, and reads `evaluation/model_comparison.csv` and `model/model_metadata.json` dynamically from disk to populate the dashboard.


### 7.4 DigitLab Interface Upgrade (December 2026)
The interface was upgraded to a dark-first, responsive research workspace. Navigation provides Overview, Recognition Studio, Prediction History, Model Performance, Dataset Explorer, About, Contact, Documentation and Settings views. The recognition studio adds brush-size control, eraser, undo/redo, image upload for PNG/JPEG/WebP, PNG export, keyboard shortcuts, a preprocessed-input preview, Top-3 output and class-probability bars. Prediction history is stored in browser local storage and can be exported as CSV; it is not synchronized between devices. The Contact endpoint validates submitted fields and stores messages locally in `instance/contact_messages.jsonl`; production deployment should replace local file storage with protected persistent storage and configure an actual message-delivery workflow if required.


---

## Professional Web Application Upgrade Addendum

The web application was extended as a presentation and interaction layer around the existing trained CNN. The saved model artifact (`model/best_model.keras`), model architecture, MNIST preprocessing implementation and original evaluation metrics are retained.

The upgraded workspace includes:
- Analytics Dashboard based on browser-local prediction activity.
- Batch Recognition for up to ten image inputs per request.
- Image Processing Lab showing the original grayscale input and final 28×28 model input.
- Model Monitoring based on the Flask health endpoint and runtime environment.
- AI Practice Mode with a session-only challenge score.
- Prediction feedback stored with local history records.
- CSV and JSON exports plus a browser-printable project summary.
- A local display profile stored in browser local storage.

**Scope and interpretation:** Browser-local analytics and practice scores are usage features; they are not additional MNIST test-set experiments and do not modify model weights. The Workspace Profile is not secure authentication. A production multi-user deployment would require a separately designed server-side identity, authorization, session-security and persistent user-data layer.

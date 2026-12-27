# 🧠 Group 06 — Handwritten Digit Recognition System

<p align="center">
  <strong>An Interactive Machine Learning Laboratory for Recognizing Handwritten Digits (0–9)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.22.1-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-3.16-red?logo=keras" alt="Keras">
  <img src="https://img.shields.io/badge/Flask-3.x-black?logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/MNIST-Dataset-success" alt="MNIST">
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen" alt="Project status">
</p>

---

## Project Overview

**DigitLab - Handwritten Digit Recognition System** is a web-based Machine Learning and Deep Learning project developed by Group 06 of the Software Engineering Department at Injibara University.

The project explores how intelligent systems recognize handwritten numerical characters using image processing, feature learning, and classification algorithms.

### Project Objective

To design, implement, train, and evaluate Machine Learning models capable of recognizing handwritten digits from 0 to 9 using the MNIST dataset.

### How It Works

1. **Input:** A user draws a digit using the interactive web canvas.
2. **Preprocessing:** The application converts the drawing into a normalized 28 x 28 grayscale image.
3. **Prediction:** The trained CNN model analyzes the processed image.
4. **Output:** The application displays the predicted digit and confidence score.

### Project Highlights

- **99.26% test accuracy** achieved by our best-performing CNN model.
- Four classification models implemented and evaluated.
- 70,000 MNIST images across training, validation, and testing.
- Interactive Flask-based web application.
- Image preprocessing and prediction confidence visualization.
- Evaluation reports, confusion matrices, and performance charts.

### Academic Information

| Item | Description |
|---|---|
| University | Injibara University |
| College | College of Engineering and Technology |
| Department | Software Engineering |
| Course | Machine Learning |
| Project Group | Group 06 |
| Instructor | Wanos Guade Wolle |
| Dataset | MNIST Handwritten Digits |

**This project demonstrates the practical application of Machine Learning and Deep Learning concepts in building an interactive image classification system.**

---

## 🖥️ Application Screenshots

### Overview Dashboard

![DigitLab Overview Dashboard](docs/screenshots/overview.png)

### Handwritten Digit Recognition Studio

![DigitLab Recognition Studio](docs/screenshots/recognition-studio.png)

---

## ✨ Key Features

- Interactive web-based drawing canvas.
- Recognition of handwritten digits from 0 to 9.
- Trained CNN model integrated into a Flask application.
- Image preprocessing and normalization.
- Automatic image inversion when necessary.
- Prediction confidence visualization.
- Comparison of four Machine Learning models.
- Model evaluation reports and visualization graphs.
- Preloaded sample digit gallery.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep Learning framework |
| Keras | CNN model development |
| Scikit-learn | Classical ML algorithms and evaluation |
| Flask | Web application backend |
| NumPy | Numerical computation |
| Pandas | Data processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Pillow | Image processing |
| SciPy | Image preprocessing |

## 🧠 Machine Learning Models

We implemented and evaluated four classification models:

1. **CNN (Convolutional Neural Network)** — Deep Learning.
2. **SVM (Support Vector Machine)** — Classical Machine Learning.
3. **ANN / MLP (Artificial Neural Network)** — Deep Learning.
4. **KNN (K-Nearest Neighbors)** — Classical Machine Learning.

### 📊 Model Performance Comparison

The following results are from our recorded MNIST test evaluation.

| Model | Accuracy |
|---|---:|
| CNN (32-64-128) | **99.26%** |
| SVM (PCA-50, RBF) | 98.52% |
| ANN / MLP (256-128) | 98.21% |
| KNN (k=3) | 97.09% |

### 🏆 Best Model: CNN

Our selected CNN architecture contains:

- Convolutional layer with 32 filters.
- Convolutional layer with 64 filters.
- Batch Normalization and ReLU activation.
- Max Pooling and Dropout.
- Dense layer with 128 units.
- Output layer with 10 neurons and Softmax activation.

**Model details:**

| Parameter | Value |
|---|---|
| Input shape | 28 × 28 × 1 |
| Number of classes | 10 |
| Trainable parameters | 422,314 |
| Training epochs | 12 |
| Batch size | 256 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Test accuracy | 99.26% |

## 📸 Project Visualizations

### Sample Handwritten Digits

![Sample handwritten digits](evaluation/plots/sample_digits.png)

### Model Accuracy Comparison

![Model comparison](evaluation/plots/model_comparison.png)

### CNN Training Curves

![CNN training curves](evaluation/plots/cnn_training_curves.png)

### Best Model Prediction Errors

![Best model errors](evaluation/plots/best_model_errors.png)

### Class Distribution

![MNIST class distribution](evaluation/plots/class_distribution.png)

## ⚙️ Image Preprocessing

To prepare user-drawn images for prediction, the application performs these operations:

1. Convert the image to grayscale.
2. Automatically invert bright-background images when necessary.
3. Remove faint background noise.
4. Detect and crop the digit bounding box.
5. Resize the digit while preserving its aspect ratio.
6. Place it inside a 28 × 28 image.
7. Normalize pixel values to the range [0, 1].

This preprocessing helps align user drawings with the MNIST image format.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/temaregudie16-commits/GROUP-6-ML-PROJECT.git
```

### 2. Navigate to the project

```bash
cd GROUP-6-ML-PROJECT
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows Git Bash:**

```bash
source .venv/Scripts/activate
```

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r app/requirements.txt
```

### 6. Run the application

```bash
python app/app.py
```

Follow the local address displayed in your terminal to open the application in your browser.

> The trained model is included in `model/best_model.keras`. The application also requires the accompanying model metadata file.

## Group 06 Contributors

The following students contributed to the development of the DigitLab Handwritten Digit Recognition System at Injibara University.

| No. | Contributor Name | Student ID | Contribution |
|---:|---|---|---|
| 1 | Haymanote Ebabu | 1500893 | Machine Learning project development |
| 2 | Hiwet Meseret | 1601331 | Machine Learning project development |
| 3 | Temare Gudie | 1601626 | Machine Learning project development |
| 4 | Solomon Mekuria | 1601600 | Machine Learning project development |
| 5 | Esmael Geremew | 1601884 | Machine Learning project development |
| 6 | Tesfahun Abebe | 1601639 | Machine Learning project development |
| 7 | Yikeber Biresaw | 1601788 | Machine Learning project development |

All members participated as contributors to Group 06's academic Machine Learning project.

---

## 📂 Project Structure

```text
GROUP-6-ML-PROJECT/
│
├── app/
│   ├── app.py
│   ├── requirements.txt
│   ├── static/
│   │   ├── demo_digits/
│   │   ├── favicon.svg
│   │   ├── script.js
│   │   └── style.css
│   └── templates/
│       └── index.html
│
├── evaluation/
│   ├── confusion_matrices/
│   ├── plots/
│   ├── classification_reports.txt
│   └── model_comparison.csv
│
├── model/
│   ├── best_model.keras
│   └── model_metadata.json
│
├── notebooks/
│   └── Group_06_Handwritten_Digit_Recognizer.ipynb
│
├── report/
│   └── project_report.md
│
├── README.md
├── CHANGELOG.md
└── UPGRADE_NOTES.md
```

## 📚 Dataset

This project uses the official **MNIST Handwritten Digits Dataset**.

| Dataset split | Number of images |
|---|---:|
| Training | 54,000 |
| Validation | 6,000 |
| Testing | 10,000 |
| Image dimensions | 28 × 28 |
| Classes | 10 (0–9) |

The training and validation sets are separated from the original MNIST training data.

**Reference:**

LeCun, Y., Cortes, C., & Burges, C. (1998). The MNIST Database of Handwritten Digits.

## 🎓 Academic Information

| Information | Details |
|---|---|
| University | Injibara University |
| College | College of Engineering and Technology |
| Department | Software Engineering |
| Course | Machine Learning |
| Project | Handwritten Digit Recognition |
| Group | Group 06 |
| Instructor | Wanos Guade Wolle |

## 👥 Contributors

**Group 06 — Software Engineering Students**

Add the names of all group members and their GitHub profiles here.

## 📄 License

No license has been specified for this repository yet. All rights are reserved by the respective project authors unless a license is added.

---

<p align="center">
  <strong>Group 06 | Injibara University | Machine Learning Project</strong>
</p>

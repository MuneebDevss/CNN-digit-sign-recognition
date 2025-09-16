# Hand Sign Classification using CNN

This project implements a **Convolutional Neural Network (CNN)** in TensorFlow/Keras for classifying hand sign images representing digits (0–9).  
It demonstrates the effects of hyperparameters (batch size, learning rate, dropout, patience, etc.) on model performance.

---

## 🚀 Features
- Loads and preprocesses **hand sign images** (grayscale, normalization, one-hot encoding).
- Configurable hyperparameters for experimentation.
- CNN architecture with L2 regularization and dropout to reduce overfitting.
- Training with early stopping for efficient convergence.
- Model evaluation with accuracy, loss, confusion matrix, classification report, and ROC curves.
- Visualizations for dataset samples, training history, and performance metrics.

---

## ⚙️ Requirements
Install dependencies before running:

```bash
pip install numpy matplotlib seaborn opencv-python scikit-learn tensorflow

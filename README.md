# 🧠 AI-Driven Medical Detection and Diagnosis Using Chest X-Ray Imaging: Tuberculosis Classification 🩺

This repository contains a deep learning pipeline designed to automatically detect Tuberculosis (TB) from chest X-ray images. Built with Python, TensorFlow, and Keras, the project leverages transfer learning to achieve highly accurate binary classification (TB vs. Normal), serving as a robust AI-driven medical diagnostic tool.

## 🚀 Project Overview

Medical imaging plays a crucial role in the early detection of respiratory diseases. This project automates the diagnostic process by implementing a Convolutional Neural Network (CNN) based on the **InceptionResNetV2** architecture. By utilizing a two-phase training approach (feature extraction and fine-tuning), the model efficiently learns complex patterns in pulmonary radiographs to distinguish between infected and healthy lungs.

## 🧠 Model Architecture

The model is built using a pre-trained base with a custom classification head:

* **Base Model:** `InceptionResNetV2` (initialized with ImageNet weights).
* **Custom Classification Head:** * `GlobalAveragePooling2D()` to flatten the feature maps.
  * `Dense` layer (1024 units, ReLU activation) for high-level reasoning.
  * `Dropout(0.5)` to reduce overfitting.
  * `Dense` output layer (1 unit, Sigmoid activation) for binary classification output.

## 📊 Dataset & Preprocessing

The model expects the data to be structured into three main directories: `Train`, `Validate`, and `Test`. 

To ensure the model generalizes well to unseen data, the `ImageDataGenerator` applies real-time data augmentation to the training images, including:
* Rescaling (`1./255`)
* Random rotations (up to 20 degrees)
* Zooming (up to 20%)
* Horizontal flipping

All images are automatically resized to `224x224` pixels during the pipeline execution.

## ⚙️ Training Strategy

The training process is strategically split into two phases to maximize accuracy and stability:

**Phase 1: Feature Extraction** * The entire base `InceptionResNetV2` model is frozen.
* Only the custom classification head is trained for 10 epochs using the `Adam` optimizer.
* Callbacks: `EarlyStopping` (patience of 5) and `ModelCheckpoint` to save the best weights.

**Phase 2: Fine-Tuning**
* The top layers of the base model (from layer 249 onwards) are unfrozen to allow feature refinement.
* The model is compiled with a very low learning rate (`1e-4`) to prevent catastrophic forgetting.
* Trained for an additional 5 epochs, pushing the training accuracy to **~98.8%**.

## 🛠️ Requirements

To run this notebook, ensure you have the following installed:
* Python 3.x
* TensorFlow / Keras

## 💻 Usage

1. Clone this repository and open the Jupyter Notebook (`InceptionResNetv2_model_on_TB.ipynb`).
2. Ensure your dataset is uploaded to Google Drive (or modify the `TRAIN_DIR`, `VAL_DIR`, and `TEST_DIR` paths to point to your local directories).
3. Run the cells sequentially.
4. Once training is complete, the best models will be automatically saved to your directory in `.keras` format (e.g., `trainable_inceptionresnetv2_tb_model.keras`), which can then be loaded for future inference.

## 📈 Future Scope

Potential future improvements for this project include:
* Integrating an Optical Character Recognition (OCR) pipeline to extract patient metadata directly from medical scans.
* Implementing Grad-CAM or similar explainable AI (XAI) techniques to highlight the specific regions of the chest X-ray that influence the model's diagnosis.
* Expanding the dataset to tackle multi-class pulmonary disease detection (e.g., Pneumonia, COVID-19).

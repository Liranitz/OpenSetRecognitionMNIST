# Open Set Recognition on MNIST with OOD Detection

Final project for the **Applied Deep Learning** course, Department of Computer Science, Ben-Gurion University.  
Developed by **Liran Azran, Nadav Sadhe, and Shahar Benishay**.

![alt text](docs/image.png)

## Overview

This project implements an **Open Set Recognition (OSR)** framework for **Out-of-Distribution (OOD) detection** on the MNIST dataset.  
The goal is not only to classify known handwritten digits (0-9), but also to detect previously unseen inputs and label them as **Unknown**. 

Unlike standard closed-set classification, where every input is forced into one of the known classes, OSR allows the model to reject unfamiliar samples. In this project, **FashionMNIST** and **CIFAR-10** are used as proxy OOD datasets to evaluate the model’s ability to identify unknown inputs. 

## Motivation

Traditional classifiers assume that test-time data comes from the same distribution as the training set. In real-world scenarios, this assumption often fails. A reliable system should not only classify known classes accurately, but also recognize when an input does not belong to any learned class.

This project addresses that challenge by combining:
- **digit classification**
- **latent representation learning**
- **uncertainty estimation**
- **OOD rejection through thresholding** 

## Main Idea

The project is based on a **multi-task convolutional autoencoder** with a classification head.  
The model learns:
1. to classify MNIST digits,
2. to reconstruct the input image,
3. to organize the latent space so that known classes are better separated from unknown samples. 

During inference, the system uses **Monte Carlo Dropout (MC Dropout)** to estimate prediction uncertainty. Instead of relying only on the predicted class, the model performs multiple stochastic forward passes and measures uncertainty. If uncertainty exceeds a chosen threshold, the sample is labeled as **Unknown**. 

## Model Architecture

The model consists of three main parts:

### 1. Encoder
A convolutional encoder extracts a compact latent representation from the input image.  
It uses:
- convolutional layers
- batch normalization
- LeakyReLU activations
- dropout
- max pooling

The final latent representation has dimension **256**.

### 2. Decoder
The decoder reconstructs the input image from the latent vector using transposed convolutions.  
This reconstruction objective encourages the latent space to preserve useful visual information. 
### 3. Classification Head
A small MLP head predicts class probabilities over **11 labels**:
- digits **0-9**
- one additional **Unknown/OOD** label

## Training Objective

The model is trained with a custom multi-loss function that combines several learning objectives:

- **Classification Loss** - encourages correct digit classification
- **Reconstruction Loss** - ensures meaningful latent representations
- **Triplet Loss** - pulls similar samples closer and pushes different classes apart
- **Distancing Loss** - pushes OOD representations away from in-distribution samples in latent space 

This combination improves both feature quality and open-set separation.

## Datasets

### In-Distribution
- **MNIST** - used as the main in-distribution dataset for training and evaluation.

### Out-of-Distribution
- **CIFAR-10** - used as a proxy OOD dataset
- **FashionMNIST** - also used as an OOD dataset for additional evaluation 

## Evaluation Setup

The project evaluates the model in three settings:

1. **MNIST only** - standard digit classification
2. **OOD only** - detection of unknown samples
3. **OSR setting** - mixed evaluation with MNIST and OOD data together 

## Results

Using the MC Dropout uncertainty-based approach, the model achieved:

- **98.16%** accuracy on **MNIST**
- **95.80%** accuracy on **MNIST + CIFAR-10** in the OSR setup
- **100.00%** accuracy on **CIFAR-10 OOD-only**
- approximately **99%** accuracy on **FashionMNIST OOD-only**

These results showed that uncertainty estimation significantly improved the model’s ability to reject unseen samples compared with a more naive classification-only approach.

## Visualization and Analysis

To better understand the learned representation space, the project includes:
- **t-SNE** visualization
- **3D PCA** visualization of embeddings

These analyses help show how known and unknown samples are distributed in latent space.

## Key Contributions

- Built an **Open Set Recognition** pipeline for digit classification
- Added **OOD detection** using uncertainty estimation
- Combined **classification**, **reconstruction**, **triplet**, and **distancing** losses
- Applied **Monte Carlo Dropout** during inference for robust rejection of unknown inputs
- Evaluated performance across **MNIST**, **CIFAR-10**, and **FashionMNIST** 

## Runtime

The notebook was designed to satisfy the course constraint of running in under 10 minutes.  
The reported full notebook runtime was about **2.66 minutes**. 

## Future Improvements

Possible next steps include:
- testing on more challenging OOD datasets such as **CIFAR-100**, **SVHN**, or **TinyImageNet**
- improving threshold selection
- exploring stronger uncertainty estimation methods
- extending the framework to more complex image classification tasks

## Technologies Used

- Python
- PyTorch
- torchvision
- NumPy
- matplotlib
- seaborn
- scikit-learn
- Plotly

## How to Run

1. Prepare the environment with the required Python packages.
2. Download the datasets automatically through `torchvision`.
3. Train the model or load the saved weights.
4. Run evaluation on:
   - MNIST
   - CIFAR-10
   - FashionMNIST
5. Visualize results using confusion matrices, ROC analysis, t-SNE, and PCA. 

> Note: The main runnable artifact for this project is the Colab notebook. The Python files under `src/` are included for maintenance and easier development, but the notebook is the recommended entry point.

## Project Summary

This project demonstrates how a classifier can be extended into an **uncertainty-aware open-set recognition system**.  
Rather than forcing every input into a known label, the model learns when to say **"I don’t know"**, which is a key requirement for building more trustworthy machine learning systems. 
# Custom Lightweight U-Net for Image Segmentation
By: sakshampandit77-cyber

This repository contains a custom, optimized U-Net deep learning architecture implemented from scratch using Keras and TensorFlow. It is specifically designed for highly accurate image segmentation tasks, particularly in biomedical imaging.

## Architecture Highlights

This project implements a modified version of the standard U-Net to improve training speed and stability:
- **Lightweight Filter Configuration**: Uses a reduced parameter count (32, 64, 128, 256, 512 filters) which speeds up training significantly on personal computers and prevents overfitting on smaller datasets.
- **Batch Normalization**: Custom integrations of `BatchNormalization` layers after every convolutional block ensure faster convergence and a more stable training process.
- **Optimized for Binary Segmentation**: The final layer uses a sigmoid activation with binary crossentropy loss.

## Project Structure

- `model.py`: Contains the core implementation of the neural network architecture.
- `data.py`: Utilities for data loading, preprocessing, and real-time data augmentation.
- `main.py`: The execution script that brings everything together, trains the model, and outputs predictions.
- `trainUnet.ipynb` & `dataPrepare.ipynb`: Interactive Jupyter notebooks for step-by-step experimentation.

## Getting Started

### Prerequisites

Ensure you have the following installed:
- Python 3.x
- TensorFlow
- Keras
- scikit-image
- numpy

### Dataset Setup

The default configuration looks for data in the `data/membrane/` directory. 
- Place your training images in `data/membrane/train/image` and their corresponding ground-truth masks in `data/membrane/train/label`.
- Place your test images in `data/membrane/test`.

If you don't have enough data, the `data.py` script automatically handles heavy data augmentation (rotation, shifting, shearing, zooming, and flipping) during training.

### Running the Model

You can run the entire pipeline with a single script:

```bash
python main.py
```

This will:
1. Initialize the custom U-Net model.
2. Train the model using the provided data generators.
3. Save the best-performing model weights to `unet_membrane.hdf5`.
4. Run inference on the test images and save the segmented output masks to `data/membrane/test`.

## Performance

Due to the lightweight architecture and Batch Normalization, the model trains rapidly and reaches an accuracy of ~97% within just a few epochs.

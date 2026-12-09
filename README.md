<h1 align="center">Face Recognition System</h1>

<p align="center">
  Real-time face recognition from a phone camera, built with OpenCV and a Keras CNN.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

---

## Overview

This project detects faces in a live video feed streamed from a phone (IP Webcam app) and recognises **who** each person is. Faces are found with an OpenCV Haar cascade, then classified by a convolutional neural network trained on grayscale face crops.

## How it works

```mermaid
flowchart LR
    A[Phone camera<br/>IP Webcam] --> B[Haar cascade<br/>face detection]
    B --> C[Crop, grayscale,<br/>resize to 100x100]
    C --> D[Histogram<br/>equalization]
    D --> E[CNN classifier]
    E --> F[Name and confidence<br/>on live video]
```

## Features

- Live face detection from a phone camera over Wi-Fi
- Face recognition with a confidence percentage on each detected face
- Built-in data collection: captures 100 face images per person
- Training pipeline in a single Jupyter notebook
- Existing model is checked and backed up automatically before anything is changed

## Tech stack

| Area | Tools |
|------|-------|
| Language | Python 3.11 |
| Computer vision | OpenCV (Haar cascade face detector) |
| Deep learning | TensorFlow / Keras CNN |
| Data and utilities | NumPy, scikit-learn, Matplotlib |
| Environment | Anaconda, Jupyter Notebook |
| Camera input | IP Webcam (Android app) |

<details>
<summary><b>Model details (click to expand)</b></summary>

<br>

| Item | Value |
|------|-------|
| Input | 100 x 100 grayscale image, histogram equalised, scaled to 0-1 |
| Layers | Conv2D(32) - MaxPool - Conv2D(64) - MaxPool - Flatten - Dense(200) - Dense(100) - Softmax |
| Parameters | about 6.8 million |
| Optimizer | Adam (learning rate 0.001) |
| Loss | Categorical cross-entropy |
| Training | 20 epochs, batch size 32, 80/20 train-test split |
| Classes | 2 people in the included model |

</details>

## Project structure

```
Face-Recognition-System/
|-- Face_Detection.ipynb   # collect data, train, run live recognition
|-- final_model.h5         # trained model (2 people)
|-- README.md
`-- .gitignore
```

## Getting started

### 1. Set up the environment

```bash
conda create -n face python=3.11 -y
conda activate face
pip install tensorflow "opencv-python<5" numpy matplotlib scikit-learn notebook ipykernel
```

### 2. Start the phone camera

1. Install **IP Webcam** on an Android phone and tap **Start server**.
2. Connect the phone and laptop to the same Wi-Fi.
3. Note the address shown in the app, for example `http://192.168.1.5:8080`.

### 3. Run the notebook

```bash
jupyter notebook
```

Open `Face_Detection.ipynb`, set `URL = "http://<your-phone-ip>:8080/shot.jpg"` in the first cell, then run the cells one at a time:

| Step | What it does | When to run |
|------|--------------|-------------|
| 1 | Setup and folder check | Always, first |
| 2 | Loads and inspects the model | Optional check |
| 3 | Captures 100 face images per person | Once per person |
| 4 | Builds the dataset files | After step 3 |
| 5 | Trains the CNN | After step 4 |
| 6 | Live recognition (press `q` to stop) | Whenever you want to demo |

## Privacy note

Face images and dataset files are **not** included in this repository. Collect images only from people who have agreed to it, and train your own model with them.

## Limitations

- The model only knows the people it was trained on, so a stranger will be labelled as one of them.
- Accuracy depends on lighting, camera angle and the number of training images.

## Future improvements

- Add an "unknown person" option using a confidence threshold
- Log recognised faces with timestamps
- Support more people with data augmentation

## Author

**Abhijeet Behera** - [GitHub](https://github.com/Abhijeet200705)

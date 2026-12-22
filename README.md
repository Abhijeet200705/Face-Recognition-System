# Face / Found

A face detection and recognition project built with OpenCV and a TensorFlow/Keras CNN. It includes the original phone-camera notebook workflow and a responsive web studio for trying the existing model from a browser.

The web studio can scan an uploaded photo or a browser camera frame, draw face boxes, and show each model match. A match score is a model output, not proof of identity. This is a learning demo, not a security or surveillance system.

## Features

- Browser image upload and camera capture
- OpenCV Haar-cascade face detection
- CNN recognition using the included two-class model
- FastAPI backend and responsive single-page interface
- No account, gallery, or image history; request bytes are processed in memory and not saved by the app
- Original notebook for collecting samples, training, and phone-camera recognition

## How it works

```mermaid
flowchart LR
    A[Photo or browser camera] --> B[OpenCV face detection]
    B --> C[Crop, grayscale, resize to 100x100]
    C --> D[Histogram equalization]
    D --> E[CNN classifier]
    E --> F[Face box, class, match score]
```

## Tech stack

| Area | Tools |
|------|-------|
| Language | Python 3.10 |
| Computer vision | OpenCV Haar cascade |
| Deep learning | TensorFlow / Keras CNN |
| API | FastAPI and Uvicorn |
| Interface | HTML, CSS, JavaScript |
| Notebook workflow | Jupyter, NumPy, scikit-learn |

## Run the web studio locally

From the project folder in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FACE_LABELS = "Asu,Ronit"
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and readiness is at `/api/health`.

To preview the Streamlit Cloud interface locally instead, run `.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py` and open the local URL it prints (normally `http://localhost:8501`).

If you retrain the model, set `FACE_LABELS` to its classes in the same alphabetical order used during training. The app defaults to `Person 1,Person 2` if this variable is not set.

## Deploy for free with Streamlit Community Cloud

The `streamlit_app.py` entry point runs the same model inside a Streamlit app and is configured for Streamlit Community Cloud:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that owns this repository.
2. Select **Create app**, choose this repository, the `main` branch, and `streamlit_app.py` as the main file.
3. Deploy. The app installs its dependencies from `requirements.txt`; the included model labels default to `Asu,Ronit`.

Community Cloud is free for personal apps, has resource limits, and may put an idle app to sleep. Its published resource limits are approximate and can change. If the TensorFlow model exceeds the app's memory limit, the deploy will need a smaller runtime or a separately funded host; do not upgrade to a paid plan without checking its price first.

## Run the original notebook

The notebook uses an Android phone with the IP Webcam app for collecting images and live recognition:

1. Install the notebook dependencies: `pip install tensorflow "opencv-python<5" numpy matplotlib scikit-learn notebook ipykernel`.
2. Start IP Webcam and connect the phone and computer to the same Wi-Fi.
3. Set `URL` in the notebook's setup cell to the address shown by the app, for example `http://192.168.1.5:8080/shot.jpg`.
4. Run the notebook cells one at a time: setup, optional model check, collect images (once per person), consolidate data, train if needed, then live recognition (press `q` to stop).

## Privacy and limitations

Only use face images with the informed permission of the people shown. Images sent to the web app are received by its server for inference but are not written to disk by the app. The `images/` and `data/` training folders are ignored by Git; the existing root-level `Asu_0.jpg` sample remains tracked in the repository. The web app serves only the `web/` folder and does not expose that sample as a website asset.

The model always picks one of its known classes, so an unknown person can be misidentified. Lighting, angle, and similar adjacent frames affect results; test with new captures before making accuracy claims. The current pickle dataset has 193 samples while the images folder contains 192 files, so reconcile the data before retraining.

## Project files

- `web/`: responsive studio interface
- `app.py`: FastAPI endpoints, shared model loading, and image inference
- `streamlit_app.py`: free-hosted Streamlit interface using the same inference code
- `Face_Detection.ipynb`: original collection, training, and IP Webcam workflow
- `final_model.h5`: trained two-class Keras model
- `requirements.txt`: web runtime dependencies

## Author

**Abhijeet Behera** - [GitHub](https://github.com/Abhijeet200705)

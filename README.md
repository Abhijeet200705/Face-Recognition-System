# Face / Found

A face detection and recognition learning demo built with OpenCV, TensorFlow/Keras, and FastAPI. The web studio accepts an image or a browser camera frame, detects faces, and shows the model's best class match and score.

The interface is a demo, not a security system. A match score is not proof of identity. Only use face images with the people's informed permission.

## Run locally

Use Python 3.10 and run these commands from the project folder in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FACE_LABELS = "Asu,Ronit"
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). If you retrain the model, set `FACE_LABELS` to its output classes in the same alphabetical order used during training. The default names are `Person 1,Person 2`.

The API is documented at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and its readiness endpoint is `/api/health`.

## Deploy to Render

The included `render.yaml` describes a Render web service. Push this project to a GitHub repository, then create a new Render Blueprint from that repository and apply the `render.yaml` configuration. `FACE_LABELS` is set for the included model; update it in Render if you retrain with different classes, preserving training order. Render's Standard instance is configured because TensorFlow needs more memory than the free tier typically provides. Confirm the current plan and pricing in Render before creating the service.

The model file is part of the repository; the personal training images and pickle files in `images/` and `data/` are excluded. The app does not save uploaded images. The server must still receive each image to process it, so do not deploy or use it with anyone's face without informed consent.

## Project files

- `web/`: responsive single-page studio interface
- `app.py`: FastAPI endpoints and image inference
- `Face_Detection.ipynb`: original collection, training, and IP Webcam workflow
- `final_model.h5`: trained two-class Keras model
- `requirements.txt`: runtime dependencies

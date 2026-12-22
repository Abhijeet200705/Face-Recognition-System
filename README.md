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

## Deploy the web studio for free

The static interface is hosted on Vercel and its FastAPI/TensorFlow API on Render. The repository includes a Render Blueprint (`render.yaml`) and a Vercel rewrite configuration (`web/vercel.json`).

1. Sign in to [Render](https://dashboard.render.com/) with GitHub and create a **Blueprint** from this repository's `main` branch. Confirm the web service uses the **Free** plan; it is named `face-found-api-abhijeet-behera` in the Blueprint.
2. Wait for the Render service to finish building. Check its `/api/health` URL returns `{"status":"ready",...}`.
3. Sign in to [Vercel](https://vercel.com/) with GitHub and import this repository. Set the project **Root Directory** to `web`; no build command is needed. Deploy the static site.
4. Open the Vercel deployment URL and try an image. `/api/health` and `/api/recognize` are proxied to the Render API.

Both providers offer free plans, but their limits matter for this model. Render's free web service has 512 MB RAM, uses 0.1 CPU, and sleeps after 15 minutes without traffic; waking it can take about a minute. The model uses nearly all of that memory in a local test, so startup or inference may exceed the free service's limit. Verify the Render health check and logs before sharing the Vercel link. Do not select or upgrade to a paid plan without checking the price first.

As an alternative, `streamlit_app.py` can be deployed as a single app on [Streamlit Community Cloud](https://share.streamlit.io/): select this repository, branch `main`, and main file `streamlit_app.py`. Its free resource limits are approximate and apps may sleep when idle.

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

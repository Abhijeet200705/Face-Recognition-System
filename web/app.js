const imageInput = document.querySelector("#imageInput");
const cameraButton = document.querySelector("#cameraButton");
const captureButton = document.querySelector("#captureButton");
const cameraVideo = document.querySelector("#cameraVideo");
const previewImage = document.querySelector("#previewImage");
const faceOverlay = document.querySelector("#faceOverlay");
const emptyState = document.querySelector("#emptyState");
const dropZone = document.querySelector("#dropZone");
const scanMessage = document.querySelector("#scanMessage");
const apiStatus = document.querySelector("#apiStatus");
const resultsContent = document.querySelector("#resultsContent");
const overlayContext = faceOverlay.getContext("2d");
let cameraStream = null;
let currentFile = null;
let previewUrl = null;

function setStatus(message, state = "") {
  apiStatus.className = `api-status ${state}`.trim();
  apiStatus.innerHTML = `<i></i>${message}`;
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("The model is not ready");
    const health = await response.json();
    setStatus(health.status === "ready" ? "Model ready" : "Model loading", health.status === "ready" ? "ready" : "");
  } catch {
    setStatus("Model unavailable", "error");
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  cameraVideo.hidden = true;
  cameraVideo.srcObject = null;
  cameraButton.innerHTML = '<span aria-hidden="true">◉</span> Use camera';
}

function clearOverlay() {
  overlayContext.clearRect(0, 0, faceOverlay.width, faceOverlay.height);
  faceOverlay.hidden = true;
}

function setPreview(source, file = null) {
  stopCamera();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = file ? source : null;
  currentFile = file;
  previewImage.src = source;
  previewImage.hidden = false;
  emptyState.hidden = true;
  faceOverlay.hidden = true;
  captureButton.disabled = false;
  scanMessage.hidden = true;
  resultsContent.innerHTML = '<div class="result-placeholder" aria-hidden="true"><span>+</span><span>+</span><span>+</span><span>+</span><div class="placeholder-center">?</div></div><h3>Frame is ready.</h3><p>Run a scan to see the model’s readout.</p>';
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("Choose a valid image file.");
    imageInput.value = "";
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    showError("That image is larger than 5 MB.");
    imageInput.value = "";
    return;
  }
  setPreview(URL.createObjectURL(file), file);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("is-dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-dragging"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("image/") || file.size > 5 * 1024 * 1024) {
    showError("Choose an image file up to 5 MB.");
    return;
  }
  imageInput.value = "";
  setPreview(URL.createObjectURL(file), file);
});

cameraButton.addEventListener("click", async () => {
  if (cameraStream) {
    stopCamera();
    emptyState.hidden = !previewImage.hidden;
    if (previewImage.hidden) {
      previewImage.hidden = true;
      captureButton.disabled = true;
    }
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("Camera access is not available in this browser. Try uploading an image.");
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    previewImage.hidden = true;
    emptyState.hidden = true;
    cameraVideo.srcObject = cameraStream;
    cameraVideo.hidden = false;
    captureButton.disabled = false;
    cameraButton.innerHTML = '<span aria-hidden="true">×</span> Stop camera';
    scanMessage.hidden = true;
  } catch (error) {
    showError(error.name === "NotAllowedError" ? "Allow camera access in your browser, or upload an image." : "Could not start the camera. Try uploading an image.");
  }
});

captureButton.addEventListener("click", async () => {
  let file = currentFile;
  if (cameraStream) {
    if (!cameraVideo.videoWidth) {
      showError("Camera is still starting. Try again in a moment.");
      return;
    }
    const frame = document.createElement("canvas");
    frame.width = cameraVideo.videoWidth;
    frame.height = cameraVideo.videoHeight;
    frame.getContext("2d").drawImage(cameraVideo, 0, 0);
    file = await new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", 0.88));
    if (!file) {
      showError("Could not capture a frame from the camera. Try again.");
      return;
    }
  }
  if (!file) {
    showError("Choose an image or start your camera first.");
    return;
  }
  await scanImage(file);
});

async function scanImage(file) {
  captureButton.disabled = true;
  scanMessage.textContent = "Looking for faces…";
  scanMessage.hidden = false;
  resultsContent.innerHTML = "<h3>Reading the frame…</h3><p>Finding faces and preparing the model’s readout.</p>";
  clearOverlay();
  try {
    const response = await fetch("/api/recognize", {
      method: "POST",
      headers: { "Content-Type": file.type || "image/jpeg" },
      body: file,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || `The scan could not be completed (${response.status}).`);
    renderResults(payload);
  } catch (error) {
    showError(error.message || "Could not reach the model. Check that the backend is running.");
  } finally {
    captureButton.disabled = false;
  }
}

function renderResults(payload) {
  const faces = payload.faces || [];
  scanMessage.textContent = faces.length ? `${faces.length} face${faces.length === 1 ? "" : "s"} found` : "No faces found";
  scanMessage.hidden = false;
  if (!faces.length) {
    resultsContent.innerHTML = '<div class="result-placeholder" aria-hidden="true"><span>+</span><span>+</span><span>+</span><span>+</span><div class="placeholder-center">—</div></div><h3>No faces found.</h3><p>Try a brighter, front-facing photo with one or more faces clearly in view.</p>';
    return;
  }
  resultsContent.innerHTML = faces.map((face, index) => {
    const score = Math.max(0, Math.min(100, Math.round(face.match_score * 100)));
    const box = face.box;
    return `<div class="result-entry"><div class="result-entry-top"><strong>Face ${index + 1} · ${escapeHtml(face.name)}</strong><span class="score-label">${score}%</span></div><div class="score-track"><div class="score-fill" style="width:${score}%"></div></div><div class="box-caption">MODEL MATCH SCORE · ${box.width} × ${box.height} px</div></div>`;
  }).join("");
  drawBoxes(faces, payload.image);
}

function drawBoxes(faces, dimensions) {
  const source = previewImage.hidden ? cameraVideo : previewImage;
  const sourceWidth = dimensions?.width || source.videoWidth || source.naturalWidth;
  const sourceHeight = dimensions?.height || source.videoHeight || source.naturalHeight;
  if (!sourceWidth || !sourceHeight || source.hidden) return;
  faceOverlay.width = sourceWidth;
  faceOverlay.height = sourceHeight;
  const sourceBounds = source.getBoundingClientRect();
  faceOverlay.style.width = `${sourceBounds.width}px`;
  faceOverlay.style.height = `${sourceBounds.height}px`;
  overlayContext.strokeStyle = "#f5ff00";
  overlayContext.lineWidth = Math.max(2, sourceWidth / 450);
  overlayContext.font = `${Math.max(14, sourceWidth / 45)}px "DM Mono", monospace`;
  faces.forEach((face) => {
    const { x, y, width, height } = face.box;
    overlayContext.strokeRect(x, y, width, height);
    const label = `${face.name} · ${Math.round(face.match_score * 100)}%`;
    const labelY = Math.max(20, y - 8);
    overlayContext.fillStyle = "#f5ff00";
    overlayContext.fillRect(x, labelY - 20, overlayContext.measureText(label).width + 12, 24);
    overlayContext.fillStyle = "#0d1533";
    overlayContext.fillText(label, x + 6, labelY - 3);
  });
  faceOverlay.hidden = false;
}

function showError(message) {
  scanMessage.textContent = message;
  scanMessage.hidden = false;
  resultsContent.innerHTML = `<h3>Couldn’t run that scan.</h3><p>${escapeHtml(message)}</p>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

previewImage.addEventListener("load", () => {
  if (!faceOverlay.hidden) faceOverlay.style.aspectRatio = `${previewImage.naturalWidth} / ${previewImage.naturalHeight}`;
});
cameraVideo.addEventListener("loadedmetadata", () => {
  if (!faceOverlay.hidden) faceOverlay.style.aspectRatio = `${cameraVideo.videoWidth} / ${cameraVideo.videoHeight}`;
});
window.addEventListener("beforeunload", stopCamera);
window.addEventListener("beforeunload", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});
checkHealth();

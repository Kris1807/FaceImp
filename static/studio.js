const byId = id => document.getElementById(id);
const video = byId('video');
const snapshot = byId('snapshot');
const canvas = byId('canvas');
const viewport = byId('viewport');
const framePlaceholder = byId('framePlaceholder');
const captureState = byId('captureState');
const statusEl = byId('status');
const cropMode = byId('cropMode');
const startCameraButton = byId('startCamera');
const takePictureButton = byId('takePicture');
const analyzeButton = byId('confirmPicture');
const uploadButton = byId('uploadButton');
const retakeButton = byId('retakePicture');
const stopButton = byId('stopCamera');
const uploadInput = byId('uploadInput');
const analysisState = byId('analysisState');
const analysisBody = byId('analysisBody');
const resultEmpty = byId('resultEmpty');
const results = byId('results');
const candidateList = byId('candidateList');
const resultImages = [
  { image: byId('modelInputPreview'), placeholder: byId('modelInputPlaceholder'), field: 'model_input_image' },
  { image: byId('gradCamPreview'), placeholder: byId('gradCamPlaceholder'), field: 'grad_cam_overlay' },
];

const captureButtons = [startCameraButton, takePictureButton, analyzeButton, uploadButton, retakeButton, stopButton];
const defaultHint = 'Use a well-lit portrait with one face.';
let cameraStream = null;
let photo = null;
let busy = false;

function setState(element, label, state) {
  element.textContent = label;
  element.dataset.state = state;
}

function setStatus(message, warning = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle('warning', warning);
}

function renderCapture() {
  const live = cameraStream !== null && photo === null;
  const still = photo !== null;
  viewport.dataset.mode = still ? 'still' : live ? 'live' : 'idle';
  framePlaceholder.hidden = live || still;
  video.hidden = !live;
  snapshot.hidden = !still;

  startCameraButton.hidden = live || still;
  takePictureButton.hidden = !live;
  stopButton.hidden = !live;
  analyzeButton.hidden = !still;
  retakeButton.hidden = !still;
  retakeButton.textContent = photo?.source === 'camera' ? 'Retake' : 'Clear image';
  captureButtons.forEach(button => { button.disabled = busy; });
  cropMode.disabled = busy;
  uploadInput.disabled = busy;
  setState(captureState, still ? 'Image ready' : live ? 'Camera live' : 'Standby', still ? 'ready' : live ? 'live' : 'idle');
}

function setPhoto(dataUrl, source) {
  photo = { dataUrl, source };
  snapshot.src = dataUrl;
  uploadInput.value = '';
  resetAnalysis('Review pending');
}

function stopCamera() {
  const stream = cameraStream;
  cameraStream = null;
  video.srcObject = null;
  stream?.getTracks().forEach(track => track.stop());
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus('Camera access needs a secure connection and a supported browser. You can upload a photo instead.', true);
    return;
  }

  busy = true;
  renderCapture();
  setStatus('Waiting for camera permission.');

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    const stream = cameraStream;
    video.srcObject = stream;
    renderCapture();
    await video.play();
    stream.getVideoTracks()[0]?.addEventListener('ended', () => {
      if (cameraStream !== stream) return;
      stopCamera();
      renderCapture();
      setStatus('The camera disconnected. Restart it or upload a photo.', true);
    });
    setStatus('Center your face in the frame, then take a picture.');
  } catch (error) {
    stopCamera();
    const message = error.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow access in your browser or upload a photo.'
      : 'The camera could not start. Check that it is connected, or upload a photo.';
    setStatus(message, true);
  } finally {
    busy = false;
    renderCapture();
    if (cameraStream) takePictureButton.focus();
    else startCameraButton.focus();
  }
}

function takePicture() {
  if (!video.videoWidth || !video.videoHeight) {
    setStatus('The camera is still warming up. Try again in a moment.', true);
    return;
  }
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  setPhoto(canvas.toDataURL('image/jpeg', 0.92), 'camera');
  stopCamera();
  renderCapture();
  setStatus('Review the snapshot, then select Analyze image.');
  analyzeButton.focus();
}

function resetAnalysis(label = 'Awaiting image') {
  setState(analysisState, label, 'idle');
  results.hidden = true;
  resultEmpty.hidden = false;
  byId('emptyTitle').textContent = 'No prediction yet';
  byId('emptyCopy').textContent = 'Analyze a portrait to see the top expression and its confidence score.';
  candidateList.replaceChildren();
  for (const { image, placeholder } of resultImages) {
    image.hidden = true;
    image.removeAttribute('src');
    placeholder.hidden = false;
  }
}

function formatScore(score) {
  return `${(score * 100).toFixed(1)}%`;
}

function buildCandidate({ emotion, confidence }) {
  const row = document.createElement('li');
  const name = document.createElement('span');
  const score = document.createElement('span');
  const track = document.createElement('span');
  const fill = document.createElement('span');

  name.className = 'candidate-name';
  name.textContent = emotion;
  score.className = 'candidate-score';
  score.textContent = formatScore(confidence);
  track.className = 'candidate-bar';
  track.setAttribute('aria-hidden', 'true');
  fill.className = 'candidate-fill';
  fill.style.width = score.textContent;
  track.append(fill);
  row.append(name, track, score);
  return row;
}

function renderPrediction(payload) {
  byId('predictionName').textContent = payload.predicted_emotion;
  byId('predictionConfidence').textContent = formatScore(payload.confidence);
  candidateList.replaceChildren(...payload.top_predictions.map(buildCandidate));
  for (const { image, placeholder, field } of resultImages) {
    image.src = payload[field];
    image.hidden = false;
    placeholder.hidden = true;
  }
  resultEmpty.hidden = true;
  results.hidden = false;
  setState(analysisState, 'Complete', 'ready');
}

function drawCropToDataUrl(source, box) {
  const outputCanvas = document.createElement('canvas');
  outputCanvas.width = Math.max(1, Math.round(box.width));
  outputCanvas.height = Math.max(1, Math.round(box.height));
  const context = outputCanvas.getContext('2d');
  context.drawImage(
    source,
    box.x,
    box.y,
    box.width,
    box.height,
    0,
    0,
    outputCanvas.width,
    outputCanvas.height,
  );
  return outputCanvas.toDataURL('image/jpeg', 0.92);
}

function buildFallbackBox(width, height) {
  const cropWidth = width * 0.56;
  const cropHeight = height * 0.68;
  const x = (width - cropWidth) / 2;
  const y = height * 0.18;
  return {
    x: Math.max(0, x),
    y: Math.max(0, y),
    width: Math.min(cropWidth, width),
    height: Math.min(cropHeight, height - Math.max(0, y)),
  };
}

function expandFaceBox(box, width, height) {
  const padding = Math.max(box.width, box.height) * 0.28;
  const x = Math.max(0, box.x - padding);
  const y = Math.max(0, box.y - padding);
  const right = Math.min(width, box.x + box.width + padding);
  const bottom = Math.min(height, box.y + box.height + padding);
  return { x, y, width: right - x, height: bottom - y };
}

async function prepareDataUrlForPrediction(dataUrl) {
  const selectedMode = cropMode.value;
  if (selectedMode !== 'face') {
    return {
      dataUrl,
      cropMode: selectedMode,
      browserCropStrategy: `server ${selectedMode}`,
    };
  }

  const blob = await (await fetch(dataUrl)).blob();
  const bitmap = await createImageBitmap(blob);

  try {
    const supportsDetection = 'FaceDetector' in window;
    if (supportsDetection) {
      try {
        const detector = new FaceDetector({ fastMode: true, maxDetectedFaces: 1 });
        const faces = await detector.detect(bitmap);
        if (faces.length > 0) {
          const faceBox = expandFaceBox(faces[0].boundingBox, bitmap.width, bitmap.height);
          return {
            dataUrl: drawCropToDataUrl(bitmap, faceBox),
            cropMode: 'full',
            browserCropStrategy: 'browser face detector',
          };
        }
      } catch (error) {
        console.warn('Browser face detection failed, using fallback crop.', error);
      }
    }

    return {
      dataUrl: drawCropToDataUrl(bitmap, buildFallbackBox(bitmap.width, bitmap.height)),
      cropMode: 'full',
      browserCropStrategy: supportsDetection ? 'browser fallback crop' : 'manual fallback crop',
    };
  } finally {
    bitmap.close();
  }
}

async function analyzePhoto() {
  if (!photo || busy) return;

  busy = true;
  renderCapture();
  resetAnalysis('Analyzing');
  setState(analysisState, 'Analyzing', 'busy');
  analysisBody.setAttribute('aria-busy', 'true');
  byId('emptyTitle').textContent = 'Analyzing your image';
  byId('emptyCopy').textContent = 'Running the model and generating the Grad-CAM overlay.';
  setStatus('Analyzing your image. The first request may take longer.');

  let succeeded = false;
  try {
    const prepared = await prepareDataUrlForPrediction(photo.dataUrl);
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image: prepared.dataUrl,
        crop_mode: prepared.cropMode,
        top_k: 3,
        browser_crop_strategy: prepared.browserCropStrategy,
      }),
    });
    if (!response.ok) throw new Error(`Prediction request returned ${response.status}`);

    const payload = await response.json();
    renderPrediction(payload);
    setStatus(`Analysis complete. Top prediction: ${payload.predicted_emotion}, ${formatScore(payload.confidence)} confidence.`);
    succeeded = true;
  } catch (error) {
    console.error(error);
    resetAnalysis();
    setState(analysisState, 'Try again', 'error');
    byId('emptyTitle').textContent = 'Analysis unavailable';
    byId('emptyCopy').textContent = 'Your image is still ready. Try analyzing it again.';
    setStatus('Could not analyze this image. Try again or choose another photo.', true);
  } finally {
    analysisBody.setAttribute('aria-busy', 'false');
    busy = false;
    renderCapture();
    if (succeeded) byId('resultHeading').focus();
    else analyzeButton.focus();
  }
}

function readUploadedFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

startCameraButton.addEventListener('click', startCamera);
takePictureButton.addEventListener('click', takePicture);
analyzeButton.addEventListener('click', analyzePhoto);
uploadButton.addEventListener('click', () => uploadInput.click());
stopButton.addEventListener('click', () => {
  stopCamera();
  renderCapture();
  setStatus('Camera stopped.');
  startCameraButton.focus();
});

retakeButton.addEventListener('click', () => {
  const source = photo.source;
  photo = null;
  snapshot.removeAttribute('src');
  resetAnalysis();
  renderCapture();
  setStatus(defaultHint);
  if (source === 'camera') {
    startCamera();
  } else {
    uploadButton.focus();
  }
});

uploadInput.addEventListener('change', async () => {
  const file = uploadInput.files[0];
  if (!file) return;

  busy = true;
  renderCapture();
  try {
    const dataUrl = await readUploadedFile(file);
    const image = new Image();
    image.src = dataUrl;
    await image.decode();
    stopCamera();
    setPhoto(dataUrl, 'upload');
    setStatus('Review the photo, then select Analyze image.');
  } catch {
    setStatus('This file could not be opened as an image. Try a JPEG or PNG.', true);
  } finally {
    uploadInput.value = '';
    busy = false;
    renderCapture();
    if (photo) analyzeButton.focus();
    else uploadButton.focus();
  }
});

window.addEventListener('pagehide', () => {
  stopCamera();
  renderCapture();
});

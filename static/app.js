const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const captureButton = document.getElementById("captureButton");
const blockSelect = document.getElementById("blockSelect");
const modelLine = document.getElementById("modelLine");
const deviceStat = document.getElementById("deviceStat");
const latencyStat = document.getElementById("latencyStat");
const fpsStat = document.getElementById("fpsStat");
const droppedStat = document.getElementById("droppedStat");
const referenceStat = document.getElementById("referenceStat");
const statusStat = document.getElementById("statusStat");
const sourceFrameStat = document.getElementById("sourceFrameStat");
const heatmapFrameStat = document.getElementById("heatmapFrameStat");
const video = document.getElementById("webcamVideo");
const captureCanvas = document.getElementById("captureCanvas");
const sourceCanvas = document.getElementById("sourceCanvas");
const heatmapCanvas = document.getElementById("heatmapCanvas");

const captureCtx = captureCanvas.getContext("2d", { alpha: false });
const sourceCtx = sourceCanvas.getContext("2d", { alpha: false });
const heatmapCtx = heatmapCanvas.getContext("2d", { alpha: false });

const state = {
  ws: null,
  events: null,
  stream: null,
  frameId: 0,
  targetLongEdge: 256,
  maxFps: 8,
  captureTimer: null,
  running: false,
  frames: new Map(),
  healthTimer: null,
  numLayers: null,
  reference: null,
  frozenForSelection: false,
  hasShownFirstFrame: false,
  frozenCapture: null,
  awaitingTemplateFrameId: null,
};

function setStatus(message, kind = "") {
  statusStat.textContent = message;
  statusStat.classList.toggle("is-error", kind === "error");
  statusStat.classList.toggle("is-warning", kind === "warning");
}

async function fetchHealth() {
  const response = await fetch("/health", { cache: "no-store" });
  const health = await response.json();
  state.targetLongEdge = Number(health.target_long_edge || 256);
  state.maxFps = Number(health.max_fps || 8);
  deviceStat.textContent = health.device || "-";
  modelLine.textContent = `${health.model_id} · ${health.model_loaded ? "loaded" : health.model_loading ? "loading" : "not loaded"}`;
  if (health.model_error) {
    modelLine.textContent = health.model_error;
    modelLine.classList.add("is-error");
    setStatus("Model error", "error");
  } else {
    modelLine.classList.remove("is-error");
    if (!state.running) {
      setStatus(health.model_loading ? "Loading model" : health.model_loaded ? "Ready" : "Idle");
    }
  }
  if (Number.isInteger(health.num_layers) && health.num_layers !== state.numLayers) {
    state.numLayers = health.num_layers;
    rebuildBlockOptions(health.num_layers, health.selected_block || "final");
  }
  if (health.reference && !state.reference) {
    state.reference = health.reference;
    updateReferenceStat();
  }
}

function rebuildBlockOptions(numLayers, selected) {
  const current = String(selected ?? blockSelect.value ?? "final");
  blockSelect.innerHTML = "";
  blockSelect.append(new Option("Final", "final"));
  for (let index = 1; index <= numLayers; index += 1) {
    blockSelect.append(new Option(`Block ${index}`, String(index)));
  }
  blockSelect.value = [...blockSelect.options].some((option) => option.value === current) ? current : "final";
}

function endpointUrl(path, protocol) {
  const url = new URL(path, window.location.href);
  url.protocol = protocol;
  return url.toString();
}

function connectStreams() {
  if (!state.events) {
    state.events = new EventSource("/events");
    state.events.addEventListener("heatmap", onHeatmap);
    state.events.addEventListener("status", onStreamStatus);
    state.events.addEventListener("error", (event) => {
      try {
        const data = JSON.parse(event.data);
        setStatus(data.message || "Runtime error", "error");
      } catch {
        setStatus("Runtime error", "error");
      }
    });
  }

  if (!state.ws || state.ws.readyState > WebSocket.OPEN) {
    state.ws = new WebSocket(endpointUrl("/ws/frames", window.location.protocol === "https:" ? "wss:" : "ws:"));
    state.ws.addEventListener("open", () => {
      state.ws.send(JSON.stringify({ type: "start" }));
      state.ws.send(JSON.stringify({ type: "set_block", block: blockSelect.value }));
      if (state.reference) {
        sendReference();
        setStatus("Streaming");
      } else {
        setStatus("Click original frame");
      }
    });
    state.ws.addEventListener("message", (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.reference) {
          state.reference = data.reference;
          updateReferenceStat();
        }
      } catch {
        // Binary messages are not used by the server.
      }
    });
    state.ws.addEventListener("close", () => {
      if (state.running) {
        setStatus("WebSocket closed", "error");
      }
    });
    state.ws.addEventListener("error", () => setStatus("WebSocket error", "error"));
  }
}

async function startStream() {
  await fetchHealth();
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    },
    audio: false,
  });
  video.srcObject = state.stream;
  await video.play();
  state.running = true;
  state.reference = null;
  state.frozenForSelection = false;
  state.hasShownFirstFrame = false;
  releaseFrozenCapture();
  updateReferenceStat();
  startButton.disabled = true;
  stopButton.disabled = false;
  captureButton.disabled = false;
  connectStreams();
  scheduleCapture(0);
}

function stopStream() {
  state.running = false;
  startButton.disabled = false;
  stopButton.disabled = true;
  captureButton.disabled = true;
  state.frozenForSelection = false;
  releaseFrozenCapture();
  if (state.captureTimer) {
    clearTimeout(state.captureTimer);
    state.captureTimer = null;
  }
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "stop" }));
  }
  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }
  setStatus("Stopped");
}

function scheduleCapture(delay) {
  if (!state.running) return;
  state.captureTimer = setTimeout(async () => {
    await captureFrame();
    scheduleCapture(1000 / Math.max(state.maxFps, 1));
  }, delay);
}

async function captureFrame() {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    return;
  }
  if (state.frozenForSelection && !state.reference) {
    return;
  }
  if (state.awaitingTemplateFrameId !== null) {
    return;
  }

  const capture = await captureVideoFrame();
  if (!capture) return;
  resizeOutputCanvases(capture.width, capture.height);
  drawSourceFrame(capture.bitmap);

  if (!state.reference && !state.hasShownFirstFrame) {
    state.hasShownFirstFrame = true;
    state.frozenForSelection = true;
    state.frozenCapture = capture;
    clearHeatmapCanvas("Click a patch on the captured frame");
    sourceFrameStat.textContent = "Captured";
    setStatus("First frame captured · click a patch", "warning");
    return;
  }

  if (!state.reference) {
    capture.bitmap.close?.();
    setStatus("Click original frame", "warning");
    return;
  }

  await sendCapture(capture);
}

async function sendCapture(capture) {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    capture.bitmap.close?.();
    return null;
  }
  const frameId = ++state.frameId;
  rememberFrame(frameId, capture.bitmap);
  sourceFrameStat.textContent = `Frame ${frameId}`;
  const meta = {
    type: "frame",
    frame_id: frameId,
    width: capture.width,
    height: capture.height,
    mime: capture.blob.type || "image/jpeg",
    timestamp: performance.now(),
  };
  state.ws.send(JSON.stringify(meta));
  state.ws.send(await capture.blob.arrayBuffer());
  return frameId;
}

async function captureVideoFrame() {
  const { width, height } = targetSize(video.videoWidth, video.videoHeight, state.targetLongEdge);
  captureCanvas.width = width;
  captureCanvas.height = height;
  captureCtx.imageSmoothingEnabled = true;
  captureCtx.imageSmoothingQuality = "high";
  captureCtx.filter = "brightness(1.08) contrast(1.06) saturate(1.08)";
  captureCtx.drawImage(video, 0, 0, width, height);
  captureCtx.filter = "none";
  const bitmap = await createImageBitmap(captureCanvas);
  const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.98));
  if (!blob) {
    bitmap.close?.();
    return null;
  }
  return { blob, bitmap, width, height };
}

async function captureReferenceFrame() {
  if (!state.running || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  const capture = await captureVideoFrame();
  if (!capture) return;
  releaseFrozenCapture();
  resizeOutputCanvases(capture.width, capture.height);
  sourceCtx.drawImage(capture.bitmap, 0, 0, sourceCanvas.width, sourceCanvas.height);
  state.frozenCapture = capture;
  state.reference = null;
  state.frozenForSelection = true;
  state.hasShownFirstFrame = true;
  updateReferenceStat();
  clearHeatmapCanvas("Click a patch on the captured frame");
  sourceFrameStat.textContent = "Captured";
  setStatus("Frame captured · click a patch", "warning");
}

function targetSize(width, height, longEdge) {
  const scale = longEdge / Math.max(width, height);
  const round16 = (value) => Math.max(16, Math.round(value / 16) * 16);
  return {
    width: round16(width * scale),
    height: round16(height * scale),
  };
}

function rememberFrame(frameId, bitmap) {
  state.frames.set(frameId, bitmap);
  while (state.frames.size > 120) {
    const oldestKey = state.frames.keys().next().value;
    const old = state.frames.get(oldestKey);
    if (old && typeof old.close === "function") old.close();
    state.frames.delete(oldestKey);
  }
}

async function onHeatmap(event) {
  const data = JSON.parse(event.data);
  if (data.frame_id === state.awaitingTemplateFrameId) {
    state.awaitingTemplateFrameId = null;
  }
  const source = state.frames.get(data.frame_id);
  if (!source) return;
  const heatmap = await loadBitmap(data.image);

  resizeOutputCanvases(source.width, source.height);
  if (data.reference) {
    state.reference = data.reference;
    updateReferenceStat();
  }
  drawSourceFrame(source);
  heatmapCtx.drawImage(heatmap, 0, 0, heatmapCanvas.width, heatmapCanvas.height);

  sourceFrameStat.textContent = `Frame ${data.frame_id}`;
  heatmapFrameStat.textContent = `Frame ${data.frame_id}`;
  latencyStat.textContent = `${Math.round(data.latency_ms)} ms`;
  fpsStat.textContent = Number(data.inference_fps || 0).toFixed(1);
  droppedStat.textContent = String(data.dropped_frames || 0);
  setStatus(data.cache_hit ? "Streaming · cache hit" : "Streaming");
  heatmap.close?.();
  cleanupThrough(data.frame_id);
}

function onStreamStatus(event) {
  const data = JSON.parse(event.data);
  if (data.needs_reference) {
    setStatus(data.message || "Click original frame", "warning");
  }
}

async function loadBitmap(dataUrl) {
  const response = await fetch(dataUrl);
  const blob = await response.blob();
  return createImageBitmap(blob);
}

function resizeOutputCanvases(width, height) {
  if (sourceCanvas.width !== width || sourceCanvas.height !== height) {
    sourceCanvas.width = width;
    sourceCanvas.height = height;
    heatmapCanvas.width = width;
    heatmapCanvas.height = height;
  }
}

function drawSourceFrame(source) {
  sourceCtx.drawImage(source, 0, 0, sourceCanvas.width, sourceCanvas.height);
  drawReferenceMarker();
}

function clearHeatmapCanvas(message) {
  heatmapCtx.save();
  heatmapCtx.fillStyle = "#101513";
  heatmapCtx.fillRect(0, 0, heatmapCanvas.width, heatmapCanvas.height);
  heatmapCtx.fillStyle = "#dbe5df";
  heatmapCtx.font = `${Math.max(14, Math.round(heatmapCanvas.width * 0.035))}px system-ui, sans-serif`;
  heatmapCtx.textAlign = "center";
  heatmapCtx.textBaseline = "middle";
  heatmapCtx.fillText(message, heatmapCanvas.width / 2, heatmapCanvas.height / 2);
  heatmapCtx.restore();
}

function drawReferenceMarker() {
  if (!state.reference || sourceCanvas.width <= 0 || sourceCanvas.height <= 0) return;
  const x = Number(state.reference.x);
  const y = Number(state.reference.y);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return;
  const size = Math.max(10, Math.round(Math.min(sourceCanvas.width, sourceCanvas.height) * 0.045));
  const half = size / 2;
  sourceCtx.save();
  sourceCtx.lineWidth = Math.max(2, Math.round(size * 0.12));
  sourceCtx.strokeStyle = "#ffe45e";
  sourceCtx.fillStyle = "rgba(255, 228, 94, 0.18)";
  sourceCtx.strokeRect(x - half, y - half, size, size);
  sourceCtx.fillRect(x - half, y - half, size, size);
  sourceCtx.beginPath();
  sourceCtx.moveTo(x - size, y);
  sourceCtx.lineTo(x + size, y);
  sourceCtx.moveTo(x, y - size);
  sourceCtx.lineTo(x, y + size);
  sourceCtx.stroke();
  sourceCtx.restore();
}

function updateReferenceStat() {
  if (!state.reference) {
    referenceStat.textContent = "Click original";
    return;
  }
  const x = Math.round(Number(state.reference.x));
  const y = Math.round(Number(state.reference.y));
  const patch = Number.isInteger(state.reference.patch_x) && Number.isInteger(state.reference.patch_y)
    ? ` · p${state.reference.patch_x},${state.reference.patch_y}`
    : "";
  const confidence = Number.isFinite(Number(state.reference.confidence))
    ? ` · c${Number(state.reference.confidence).toFixed(2)}`
    : "";
  referenceStat.textContent = `${x}, ${y}${patch}${confidence}`;
}

function canvasPointFromEvent(event) {
  const rect = sourceCanvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * sourceCanvas.width,
    y: ((event.clientY - rect.top) / rect.height) * sourceCanvas.height,
  };
}

function sendReference() {
  if (!state.reference || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  state.ws.send(JSON.stringify({
    type: "set_reference",
    x: state.reference.x,
    y: state.reference.y,
    mode: "patch",
  }));
}

function releaseFrozenCapture() {
  if (state.frozenCapture) {
    state.frozenCapture.bitmap.close?.();
    state.frozenCapture = null;
  }
}

function cleanupThrough(frameId) {
  for (const [key, bitmap] of state.frames) {
    if (key <= frameId) {
      bitmap.close?.();
      state.frames.delete(key);
    }
  }
}

blockSelect.addEventListener("change", () => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "set_block", block: blockSelect.value }));
  }
});

sourceCanvas.addEventListener("click", async (event) => {
  const point = canvasPointFromEvent(event);
  state.reference = { x: point.x, y: point.y, mode: "patch" };
  state.frozenForSelection = false;
  updateReferenceStat();
  drawReferenceMarker();
  sendReference();
  if (state.frozenCapture) {
    const capture = state.frozenCapture;
    state.frozenCapture = null;
    state.awaitingTemplateFrameId = -1;
    const frameId = await sendCapture(capture);
    state.awaitingTemplateFrameId = frameId ?? null;
  }
  setStatus(state.running ? "Streaming" : "Reference selected");
});

startButton.addEventListener("click", () => {
  startStream().catch((error) => setStatus(error.message || String(error), "error"));
});

stopButton.addEventListener("click", stopStream);
captureButton.addEventListener("click", () => {
  captureReferenceFrame().catch((error) => setStatus(error.message || String(error), "error"));
});

window.addEventListener("beforeunload", stopStream);

fetchHealth().catch((error) => setStatus(error.message || String(error), "error"));
state.healthTimer = setInterval(() => {
  fetchHealth().catch(() => {});
}, 2000);

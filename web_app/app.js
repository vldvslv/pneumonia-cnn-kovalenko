// Pneumonia classifier: rebuilds the trained Keras CNN in TensorFlow.js and loads its exported weights.
const IMG_SIZE = 128;
const GRAY = [0.2989, 0.587, 0.114];
const $ = id => document.getElementById(id);
const fileInput = $("file"), preview = $("preview"), placeholder = $("placeholder"), drop = $("drop");
const classifyBtn = $("classify"), clearBtn = $("clear"), statusEl = $("status"), predictionEl = $("prediction");
let model = null;
let imageReady = false;

const setStatus = msg => { statusEl.textContent = msg; };
const updateButton = () => { classifyBtn.disabled = !(model && imageReady); };

// same architecture as build_model() in the notebook
function buildModel() {
  const m = tf.sequential();
  [32, 64, 128, 128].forEach((filters, i) => {
    const conv = { filters, kernelSize: 3, padding: "same", useBias: false };
    if (i === 0) conv.inputShape = [IMG_SIZE, IMG_SIZE, 1];
    m.add(tf.layers.conv2d(conv));
    m.add(tf.layers.batchNormalization({ momentum: 0.9, epsilon: 0.001 }));
    m.add(tf.layers.activation({ activation: "relu" }));
    m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  });
  m.add(tf.layers.flatten());
  m.add(tf.layers.dropout({ rate: 0.5 }));
  m.add(tf.layers.dense({ units: 128, activation: "relu" }));
  m.add(tf.layers.dropout({ rate: 0.3 }));
  m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  return m;
}

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

async function loadModel() {
  const manifest = await (await fetchOk("manifest.json")).json();
  const data = new Float32Array(await (await fetchOk("weights.bin")).arrayBuffer());
  const m = buildModel();
  const layers = m.layers.filter(l => l.weights.length > 0);
  if (layers.length !== manifest.length) throw new Error(`layer count ${layers.length} vs ${manifest.length}`);
  layers.forEach((layer, i) => {
    layer.setWeights(manifest[i].weights.map(w => tf.tensor(data.subarray(w.offset, w.offset + w.size), w.shape)));
  });
  return m;
}

// grayscale with the training weights, bilinear resize to 128x128, divide by 255
function preprocess(img) {
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  canvas.getContext("2d").drawImage(img, 0, 0);
  return tf.tidy(() => {
    const rgb = tf.browser.fromPixels(canvas, 3).toFloat();
    const gray = rgb.mul(tf.tensor1d(GRAY)).sum(-1, true);
    const resized = tf.image.resizeBilinear(gray, [IMG_SIZE, IMG_SIZE], false, true);
    return resized.div(255).expandDims(0);
  });
}

function showProbabilities(pPneumonia) {
  const pNormal = 1 - pPneumonia;
  $("barNormal").style.width = `${pNormal * 100}%`;
  $("barPneumonia").style.width = `${pPneumonia * 100}%`;
  $("pNormal").textContent = `${(pNormal * 100).toFixed(1)}%`;
  $("pPneumonia").textContent = `${(pPneumonia * 100).toFixed(1)}%`;
}

function resetResults() {
  predictionEl.textContent = "Prediction: –";
  predictionEl.className = "prediction";
  ["barNormal", "barPneumonia"].forEach(id => { $(id).style.width = "0"; });
  ["pNormal", "pPneumonia"].forEach(id => { $(id).textContent = "–"; });
}

function handleFile(file) {
  if (!/\.(jpe?g|png)$/i.test(file.name)) {
    setStatus("Please upload a JPG, JPEG or PNG image.");
    return;
  }
  const reader = new FileReader();
  preview.onload = () => {
    preview.hidden = false;
    placeholder.hidden = true;
    imageReady = true;
    resetResults();
    updateButton();
    setStatus(model ? `Loaded: ${file.name}. Click Classify Image.` : `Loaded: ${file.name} (model is still loading)`);
  };
  preview.onerror = () => setStatus("The image could not be displayed.");
  reader.onload = () => { preview.src = reader.result; };
  reader.readAsDataURL(file);
}

fileInput.addEventListener("change", () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });

classifyBtn.addEventListener("click", async () => {
  if (!model || !imageReady) return;
  classifyBtn.disabled = true;
  setStatus("Classifying...");
  const t0 = performance.now();
  const x = preprocess(preview);
  const out = model.predict(x);
  const p = (await out.data())[0];
  const ms = performance.now() - t0;
  x.dispose();
  out.dispose();
  const label = p >= 0.5 ? "Pneumonia" : "Normal";
  predictionEl.textContent = `Prediction: ${label}`;
  predictionEl.className = `prediction is-${label.toLowerCase()}`;
  showProbabilities(p);
  setStatus(`Pneumonia probability ${p.toFixed(4)} (threshold 0.5), computed in ${ms.toFixed(0)} ms.`);
  updateButton();
});

clearBtn.addEventListener("click", () => {
  fileInput.value = "";
  preview.removeAttribute("src");
  preview.hidden = true;
  placeholder.hidden = false;
  imageReady = false;
  resetResults();
  updateButton();
  setStatus(model ? "Model ready. Upload a chest X-ray image." : "Loading model...");
});

if (typeof tf === "undefined") {
  setStatus("TensorFlow.js could not be loaded.");
} else {
  setStatus("Loading model...");
  loadModel()
    .then(m => {
      model = m;
      setStatus(imageReady ? "Model ready. Click Classify Image." : "Model ready. Upload a chest X-ray image.");
      updateButton();
    })
    .catch(err => setStatus(`Model failed to load: ${err.message}`));
}

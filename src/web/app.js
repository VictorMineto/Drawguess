"use strict";

const canvas = document.querySelector("#drawing");
const ink = canvas.getContext("2d", { alpha: false });
const guess = document.querySelector("#guess");
const clear = document.querySelector("#clear");
const statusLine = document.querySelector("#status");
const results = document.querySelector("#results");
const modelInfo = document.querySelector("#model-info");
fetch("/model").then(r => { if (!r.ok) throw new Error(); return r.json(); })
  .then(m => { modelInfo.textContent = `${m.architecture} · ${m.categories} classes`; })
  .catch(() => { modelInfo.textContent = "Local model"; });
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
let pointer = null;
let previous = null;
let revision = 0;

function reset() {
  revision++;
  pointer = null;
  ink.fillStyle = "#000";
  ink.fillRect(0, 0, canvas.width, canvas.height);
  ink.fillStyle = "#fff";
  ink.strokeStyle = "#fff";
  ink.lineWidth = 10;
  ink.lineCap = "round";
  statusLine.textContent = "Draw something to get started.";
  results.replaceChildren();
}

function point(event) {
  const box = canvas.getBoundingClientRect();
  return [(event.clientX - box.left) * canvas.width / box.width,
          (event.clientY - box.top) * canvas.height / box.height];
}

canvas.addEventListener("pointerdown", event => {
  if (pointer !== null || event.button !== 0) return;
  event.preventDefault();
  revision++;
  statusLine.textContent = "Ready to predict.";
  results.replaceChildren();
  pointer = event.pointerId;
  canvas.setPointerCapture(pointer);
  previous = point(event);
  ink.beginPath();
  ink.arc(...previous, 5, 0, Math.PI * 2);
  ink.fill();
});
canvas.addEventListener("pointermove", event => {
  if (event.pointerId !== pointer) return;
  revision++;
  statusLine.textContent = "Ready to predict.";
  results.replaceChildren();
  const next = point(event);
  ink.beginPath();
  ink.moveTo(...previous);
  ink.lineTo(...next);
  ink.stroke();
  previous = next;
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  canvas.addEventListener(name, event => {
    if (event.pointerId === pointer) pointer = null;
  });
}
clear.addEventListener("click", reset);

guess.addEventListener("click", async () => {
  const snapshot = revision;
  guess.disabled = true;
  results.replaceChildren();
  statusLine.textContent = "Analyzing sketch…";
  try {
    const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!png) throw new Error("Unable to read sketch.");
    const response = await fetch("/predict", { method: "POST", body: png });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (snapshot !== revision) return;
    statusLine.textContent = "Top predictions";
    for (const { label, score } of data.predictions) {
      const row = document.createElement("li");
      const title = document.createElement("div");
      title.className = "prediction-label";
      const name = document.createElement("span");
      name.textContent = label;
      const value = document.createElement("strong");
      value.textContent = percent.format(score);
      title.append(name, value);
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = `${Math.max(0, Math.min(1, score)) * 100}%`;
      track.append(fill);
      row.append(title, track);
      results.append(row);
    }
  } catch (error) {
    if (snapshot === revision) statusLine.textContent = error.message || "Prediction failed.";
  } finally {
    guess.disabled = false;
  }
});
reset();

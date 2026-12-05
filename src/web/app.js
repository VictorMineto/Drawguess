"use strict";

const canvas = document.querySelector("#drawing");
const ink = canvas.getContext("2d", { alpha: false });
const guess = document.querySelector("#guess");
const clear = document.querySelector("#clear");
const statusLine = document.querySelector("#status");
const results = document.querySelector("#results");
const names = { airplane: "Avion", apple: "Pomme", cat: "Chat", star: "Étoile", tree: "Arbre" };
const percent = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 1 });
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
  statusLine.textContent = "";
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
  statusLine.textContent = "";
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
  statusLine.textContent = "";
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
  statusLine.textContent = "Analyse du dessin…";
  try {
    const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!png) throw new Error("Impossible de lire le dessin.");
    const response = await fetch("/predict", { method: "POST", body: png });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (snapshot !== revision) return;
    statusLine.textContent = "Les trois meilleures propositions :";
    for (const { label, score } of data.predictions) {
      const row = document.createElement("li");
      row.textContent = `${names[label] ?? label} : ${percent.format(score)}`;
      results.append(row);
    }
  } catch (error) {
    if (snapshot === revision) statusLine.textContent = error.message || "Analyse impossible.";
  } finally {
    guess.disabled = false;
  }
});
reset();

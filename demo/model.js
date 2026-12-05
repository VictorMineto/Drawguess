// TinyCNN uses channel-first tensors, two padded convolutions and two linear layers.
const labels = ["airplane", "apple", "cat", "star", "tree"];
let loading;

function loadWeights() {
  if (!loading) loading = fetch("./weights.bin").then(async response => {
    if (!response.ok) throw new Error("Impossible de charger le modèle.");
    const values = new Float32Array(await response.arrayBuffer());
    const sizes = [72, 8, 1152, 16, 50176, 64, 320, 5];
    if (values.length !== sizes.reduce((a, b) => a + b)) throw new Error("Poids invalides.");
    let offset = 0;
    return sizes.map(size => {
      const tensor = values.subarray(offset, offset + size);
      offset += size;
      return tensor;
    });
  }).catch(error => { loading = undefined; throw error; });
  return loading;
}

function prepareSketch(canvas) {
  const {width, height} = canvas;
  const rgba = canvas.getContext("2d").getImageData(0, 0, width, height).data;
  let left = width, right = -1, top = height, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!rgba[4 * (y * width + x)]) continue;
      left = Math.min(left, x); right = Math.max(right, x);
      top = Math.min(top, y); bottom = Math.max(bottom, y);
    }
  }
  if (right < left) return null;
  const w = right - left + 1, h = bottom - top + 1;
  const scale = 20 / Math.max(w, h);
  const dw = Math.max(1, Math.round(w * scale)), dh = Math.max(1, Math.round(h * scale));
  const small = document.createElement("canvas");
  small.width = small.height = 28;
  const ctx = small.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, left, top, w, h, Math.floor((28-dw)/2), Math.floor((28-dh)/2), dw, dh);
  const data = ctx.getImageData(0, 0, 28, 28).data;
  return Float32Array.from({length: 784}, (_, i) => data[4*i] / 255);
}

function convReluPool(input, side, channels, kernel, bias) {
  const pooled = side / 2;
  const output = new Float32Array(bias.length * pooled * pooled);
  for (let c = 0; c < bias.length; c++) {
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        let sum = bias[c];
        for (let k = 0; k < channels; k++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const row = y + dy, col = x + dx;
              if (row < 0 || row >= side || col < 0 || col >= side) continue;
              sum += input[(k * side + row) * side + col] *
                     kernel[(c * channels + k) * 9 + (dy+1) * 3 + dx+1];
            }
          }
        }
        const index = (c * pooled + (y >> 1)) * pooled + (x >> 1);
        output[index] = Math.max(output[index], sum);
      }
    }
  }
  return output;
}

function linear(input, weights, bias) {
  return bias.map((b, row) => {
    let sum = b;
    for (let i = 0; i < input.length; i++) sum += input[i] * weights[row * input.length + i];
    return sum;
  });
}

function classify(input, weights) {
  const [k1,b1,k2,b2,w1,b3,w2,b4] = weights;
  const first = convReluPool(input, 28, 1, k1, b1);
  const second = convReluPool(first, 14, 8, k2, b2);
  const hidden = linear(second, w1, b3).map(x => Math.max(0, x));
  const logits = linear(hidden, w2, b4);
  const peak = Math.max(...logits);
  const exp = logits.map(x => Math.exp(x - peak));
  const total = exp.reduce((a, b) => a + b);
  return labels.map((label, i) => ({label, score: exp[i]/total}))
    .sort((a, b) => b.score - a.score).slice(0, 3);
}

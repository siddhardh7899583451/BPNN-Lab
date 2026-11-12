/**
 * BPNN-Lab — UI Controller
 */

// ---------- Helpers ----------
function $(sel) {
  return document.querySelector(sel);
}
function $$(sel) {
  return document.querySelectorAll(sel);
}

function fmt(n, d = 4) {
  if (Array.isArray(n)) {
    if (Array.isArray(n[0])) {
      return n.map((row) => "[" + row.map((v) => v.toFixed(d)).join(", ") + "]").join("\n");
    }
    return "[" + n.map((v) => v.toFixed(d)).join(", ") + "]";
  }
  return Number(n).toFixed(d);
}

// ---------- Tabs ----------
$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("#" + btn.dataset.tab).classList.add("active");
  });
});

// ============================================================
// TAB 1 — Step-by-Step Math Inspector
// ============================================================
let inspectorNN = null;

function runInspector() {
  const x1 = parseFloat($("#step-x1").value);
  const x2 = parseFloat($("#step-x2").value);
  const y = parseFloat($("#step-y").value);
  const nHidden = parseInt($("#step-hidden").value, 10);
  const act = $("#step-act").value;
  const lr = parseFloat($("#step-lr").value);

  inspectorNN = new FeedForwardBackpropNN({
    nIn: 2,
    nHidden,
    nOut: 1,
    activation: act,
    outputActivation: "sigmoid",
    seed: 42
  });

  const t = inspectorNN.traceOneSample([x1, x2], y);

  // Show results
  const box = $("#trace-results");
  box.innerHTML = `
    <div class="math-box">
      <div class="label">Input & Target</div>
      <div class="value">x = [${fmt(x1)}, ${fmt(x2)}] &nbsp;|&nbsp; y = ${fmt(y, 1)}</div>
    </div>

    <div class="math-box">
      <div class="label">Weights W¹ (Input → Hidden)</div>
      <div class="value">${fmt(t.W1)}</div>
    </div>
    <div class="math-box">
      <div class="label">Bias b¹</div>
      <div class="value">${fmt(t.b1)}</div>
    </div>

    <div class="math-box highlight">
      <div class="label">Forward — Hidden Layer</div>
      <div class="value">
        Z¹ = x·W¹ + b¹ = ${fmt(t.z1)}<br>
        A¹ = ${act}(Z¹) = ${fmt(t.a1)}
      </div>
    </div>

    <div class="math-box">
      <div class="label">Weights W² (Hidden → Output)</div>
      <div class="value">${fmt(t.W2)}</div>
    </div>
    <div class="math-box">
      <div class="label">Bias b²</div>
      <div class="value">${fmt(t.b2)}</div>
    </div>

    <div class="math-box highlight">
      <div class="label">Forward — Output Layer</div>
      <div class="value">
        Z² = A¹·W² + b² = ${fmt(t.z2)}<br>
        ŷ = sigmoid(Z²) = <strong>${fmt(t.yHat)}</strong>
      </div>
    </div>

    <div class="math-box">
      <div class="label">Binary Cross-Entropy Loss</div>
      <div class="value">L = ${fmt(t.loss)}</div>
    </div>

    <div class="math-box highlight">
      <div class="label">Backprop — Output Error δ²</div>
      <div class="value">δ² = ŷ − y = ${fmt(t.delta2)}</div>
    </div>

    <div class="math-box">
      <div class="label">Gradients ∂L/∂W²  &  ∂L/∂b²</div>
      <div class="value">dW² = ${fmt(t.dW2)}<br>db² = ${fmt(t.db2)}</div>
    </div>

    <div class="math-box highlight">
      <div class="label">Backprop — Hidden Error δ¹</div>
      <div class="value">δ¹ = (δ² · W²ᵀ) ⊙ f'(Z¹) = ${fmt(t.delta1)}</div>
    </div>

    <div class="math-box">
      <div class="label">Gradients ∂L/∂W¹  &  ∂L/∂b¹</div>
      <div class="value">dW¹ = ${fmt(t.dW1)}<br>db¹ = ${fmt(t.db1)}</div>
    </div>

    <div class="math-box success">
      <div class="label">After 1 Gradient Step (η = ${lr})</div>
      <div class="value">
        W ← W − η · ∇W<br>
        (Weights have been updated in the live network object)
      </div>
    </div>
  `;

  // Actually apply one update so user can see change on re-run if desired
  inspectorNN.cache = {
    X: [[x1, x2]],
    Z1: [t.z1],
    A1: [t.a1],
    Z2: [t.z2],
    A2: [t.a2]
  };
  inspectorNN.backward([[y]], lr, 0);
}

$("#btn-run-step").addEventListener("click", runInspector);

// ============================================================
// TAB 2 — XOR Solver
// ============================================================
let xorNN = null;
let xorHistory = [];

function trainXOR() {
  const nHidden = parseInt($("#xor-hidden").value, 10);
  const act = $("#xor-act").value;
  const epochs = parseInt($("#xor-epochs").value, 10);
  const lr = parseFloat($("#xor-lr").value);
  const momentum = parseFloat($("#xor-mom").value);

  const { X, y } = getXORDataset();

  xorNN = new FeedForwardBackpropNN({
    nIn: 2,
    nHidden,
    nOut: 1,
    activation: act,
    outputActivation: "sigmoid",
    seed: 7
  });

  const progress = $("#xor-progress");
  const status = $("#xor-status");
  status.textContent = "Training...";
  progress.style.width = "0%";

  xorHistory = [];
  let e = 0;

  function step() {
    const batch = 20; // steps per animation frame
    for (let i = 0; i < batch && e < epochs; i++, e++) {
      const pred = xorNN.forward(X);
      const loss = xorNN.computeLoss(y, pred);
      xorNN.backward(y, lr, momentum);
      xorHistory.push(loss);
    }
    progress.style.width = ((e / epochs) * 100).toFixed(1) + "%";
    status.textContent = `Epoch ${e}/${epochs} — Loss: ${xorHistory[xorHistory.length - 1].toFixed(5)}`;

    if (e < epochs) {
      requestAnimationFrame(step);
    } else {
      finishXOR(X, y);
    }
  }
  requestAnimationFrame(step);
}

function finishXOR(X, y) {
  const pred = xorNN.forward(X);
  const acc = xorNN.accuracy(X, y);

  $("#xor-metrics").innerHTML = `
    <div class="metric"><div class="val">${(acc * 100).toFixed(0)}%</div><div class="lbl">Accuracy</div></div>
    <div class="metric"><div class="val">${xorHistory[xorHistory.length - 1].toFixed(4)}</div><div class="lbl">Final Loss</div></div>
    <div class="metric"><div class="val">${xorHistory.length}</div><div class="lbl">Epochs</div></div>
  `;

  // Predictions table
  let rows = "";
  for (let i = 0; i < 4; i++) {
    const p = pred[i][0];
    const cls = p >= 0.5 ? 1 : 0;
    const ok = cls === y[i][0];
    rows += `<tr>
      <td>${X[i][0]}</td><td>${X[i][1]}</td>
      <td>${y[i][0]}</td>
      <td>${p.toFixed(4)}</td>
      <td style="color:${ok ? "var(--success)" : "var(--danger)"}">${cls} ${ok ? "✓" : "✗"}</td>
    </tr>`;
  }
  $("#xor-table").innerHTML = rows;

  drawLossChart("xor-loss-canvas", xorHistory);
  drawDecisionBoundary("xor-boundary-canvas", xorNN, X, y);
  $("#xor-status").textContent = "Training complete!";
}

$("#btn-train-xor").addEventListener("click", trainXOR);

// ============================================================
// TAB 3 — Dataset Trainer (Banknote-like)
// ============================================================
let dataNN = null;
let dataHistory = [];

function trainDataset() {
  const nHidden = parseInt($("#data-hidden").value, 10);
  const act = $("#data-act").value;
  const epochs = parseInt($("#data-epochs").value, 10);
  const lr = parseFloat($("#data-lr").value);
  const momentum = parseFloat($("#data-mom").value);
  const dataset = $("#data-set").value;

  let X, y;
  if (dataset === "banknote") {
    ({ X, y } = getBanknoteLike(280));
  } else {
    ({ X, y } = getMoonsLike(220));
  }

  // Simple train/val split
  const split = Math.floor(X.length * 0.75);
  const Xtr = X.slice(0, split);
  const ytr = y.slice(0, split);
  const Xva = X.slice(split);
  const yva = y.slice(split);

  dataNN = new FeedForwardBackpropNN({
    nIn: X[0].length,
    nHidden,
    nOut: 1,
    activation: act,
    outputActivation: "sigmoid",
    seed: 123
  });

  const progress = $("#data-progress");
  const status = $("#data-status");
  status.textContent = "Training...";
  progress.style.width = "0%";
  dataHistory = [];
  let e = 0;

  function step() {
    const batch = 15;
    for (let i = 0; i < batch && e < epochs; i++, e++) {
      const pred = dataNN.forward(Xtr);
      const loss = dataNN.computeLoss(ytr, pred);
      dataNN.backward(ytr, lr, momentum);
      dataHistory.push(loss);
    }
    progress.style.width = ((e / epochs) * 100).toFixed(1) + "%";
    status.textContent = `Epoch ${e}/${epochs} — Loss: ${dataHistory.at(-1).toFixed(5)}`;

    if (e < epochs) {
      requestAnimationFrame(step);
    } else {
      const trainAcc = dataNN.accuracy(Xtr, ytr);
      const valAcc = dataNN.accuracy(Xva, yva);
      $("#data-metrics").innerHTML = `
        <div class="metric"><div class="val">${(trainAcc * 100).toFixed(1)}%</div><div class="lbl">Train Acc</div></div>
        <div class="metric"><div class="val">${(valAcc * 100).toFixed(1)}%</div><div class="lbl">Val Acc</div></div>
        <div class="metric"><div class="val">${dataHistory.at(-1).toFixed(4)}</div><div class="lbl">Final Loss</div></div>
      `;
      drawLossChart("data-loss-canvas", dataHistory);
      status.textContent = "Training complete!";
    }
  }
  requestAnimationFrame(step);
}

$("#btn-train-data").addEventListener("click", trainDataset);

// ============================================================
// Drawing helpers
// ============================================================
function drawLossChart(canvasId, history) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // background
  ctx.fillStyle = "#0b0f19";
  ctx.fillRect(0, 0, W, H);

  if (history.length < 2) return;

  const maxL = Math.max(...history);
  const minL = Math.min(...history);
  const range = maxL - minL || 1;

  // grid
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const y = 20 + ((H - 40) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(40, y);
    ctx.lineTo(W - 10, y);
    ctx.stroke();
  }

  // line
  ctx.beginPath();
  ctx.strokeStyle = "#818cf8";
  ctx.lineWidth = 2;
  for (let i = 0; i < history.length; i++) {
    const x = 40 + ((W - 50) * i) / (history.length - 1);
    const y = 20 + (H - 40) * (1 - (history[i] - minL) / range);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // labels
  ctx.fillStyle = "#8b9bb4";
  ctx.font = "11px sans-serif";
  ctx.fillText(maxL.toFixed(3), 4, 28);
  ctx.fillText(minL.toFixed(3), 4, H - 16);
  ctx.fillText("Loss vs Epoch", W / 2 - 30, 14);
}

function drawDecisionBoundary(canvasId, nn, X, y) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b0f19";
  ctx.fillRect(0, 0, W, H);

  // Grid evaluation
  const res = 60;
  const pad = 0.3;
  for (let i = 0; i < res; i++) {
    for (let j = 0; j < res; j++) {
      const x1 = -0.3 + (1.6 * i) / res;
      const x2 = -0.3 + (1.6 * j) / res;
      const p = nn.forward([[x1, x2]])[0][0];
      const g = Math.floor(p * 180);
      ctx.fillStyle = `rgba(${40 + g}, ${60}, ${180 - g * 0.5}, 0.55)`;
      const px = (i / res) * W;
      const py = H - (j / res) * H;
      ctx.fillRect(px, py, W / res + 1, H / res + 1);
    }
  }

  // Points
  for (let i = 0; i < X.length; i++) {
    const px = ((X[i][0] + 0.3) / 1.6) * W;
    const py = H - ((X[i][1] + 0.3) / 1.6) * H;
    ctx.beginPath();
    ctx.arc(px, py, 7, 0, Math.PI * 2);
    ctx.fillStyle = y[i][0] === 1 ? "#22c55e" : "#ef4444";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

// Range value displays
$$("input[type=range]").forEach((r) => {
  const out = document.getElementById(r.id + "-val");
  if (out) {
    out.textContent = r.value;
    r.addEventListener("input", () => (out.textContent = r.value));
  }
});

// Initial run for inspector
window.addEventListener("load", () => {
  runInspector();
});

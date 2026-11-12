/**
 * BPNN-Lab — Pure JavaScript Feedforward + Backpropagation Neural Network
 * 100% transparent mathematics. No external ML libraries.
 */

class FeedForwardBackpropNN {
  constructor({
    nIn = 2,
    nHidden = 4,
    nOut = 1,
    activation = "tanh",
    outputActivation = "sigmoid",
    seed = 42
  } = {}) {
    this.nIn = nIn;
    this.nHidden = nHidden;
    this.nOut = nOut;
    this.activationName = activation.toLowerCase();
    this.outputActivationName = outputActivation.toLowerCase();

    // Simple seeded random
    this._seed = seed;
    const randn = () => {
      // Box-Muller with seeded LCG
      this._seed = (this._seed * 16807) % 2147483647;
      const u1 = (this._seed / 2147483647) || 1e-10;
      this._seed = (this._seed * 16807) % 2147483647;
      const u2 = (this._seed / 2147483647) || 1e-10;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    // Xavier / He initialization
    const limit1 =
      this.activationName === "relu"
        ? Math.sqrt(2 / nIn)
        : Math.sqrt(1 / nIn);
    const limit2 = Math.sqrt(1 / nHidden);

    this.W1 = Array.from({ length: nIn }, () =>
      Array.from({ length: nHidden }, () => randn() * limit1)
    );
    this.b1 = Array(nHidden).fill(0);

    this.W2 = Array.from({ length: nHidden }, () =>
      Array.from({ length: nOut }, () => randn() * limit2)
    );
    this.b2 = Array(nOut).fill(0);

    // Momentum velocities
    this.vW1 = this.W1.map((row) => row.map(() => 0));
    this.vb1 = Array(nHidden).fill(0);
    this.vW2 = this.W2.map((row) => row.map(() => 0));
    this.vb2 = Array(nOut).fill(0);

    // Cache for last forward
    this.cache = null;
  }

  // ---------- Activations ----------
  _activate(z, name) {
    if (name === "sigmoid") return 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, z))));
    if (name === "tanh") return Math.tanh(z);
    if (name === "relu") return Math.max(0, z);
    return z;
  }

  _activateDeriv(z, a, name) {
    if (name === "sigmoid") return a * (1 - a);
    if (name === "tanh") return 1 - a * a;
    if (name === "relu") return z > 0 ? 1 : 0;
    return 1;
  }

  // ---------- Forward ----------
  forward(X) {
    // X: array of samples, each sample is array of features
    const m = X.length;
    const Z1 = [];
    const A1 = [];
    const Z2 = [];
    const A2 = [];

    for (let i = 0; i < m; i++) {
      const x = X[i];
      // Hidden
      const z1 = Array(this.nHidden).fill(0);
      const a1 = Array(this.nHidden).fill(0);
      for (let j = 0; j < this.nHidden; j++) {
        let sum = this.b1[j];
        for (let k = 0; k < this.nIn; k++) sum += x[k] * this.W1[k][j];
        z1[j] = sum;
        a1[j] = this._activate(sum, this.activationName);
      }
      // Output
      const z2 = Array(this.nOut).fill(0);
      const a2 = Array(this.nOut).fill(0);
      for (let j = 0; j < this.nOut; j++) {
        let sum = this.b2[j];
        for (let k = 0; k < this.nHidden; k++) sum += a1[k] * this.W2[k][j];
        z2[j] = sum;
        a2[j] = this._activate(sum, this.outputActivationName);
      }
      Z1.push(z1);
      A1.push(a1);
      Z2.push(z2);
      A2.push(a2);
    }

    this.cache = { X, Z1, A1, Z2, A2 };
    return A2;
  }

  // ---------- Loss (Binary Cross Entropy) ----------
  computeLoss(yTrue, yPred) {
    const m = yTrue.length;
    let loss = 0;
    for (let i = 0; i < m; i++) {
      const yt = yTrue[i][0];
      const yp = Math.max(1e-12, Math.min(1 - 1e-12, yPred[i][0]));
      loss += -(yt * Math.log(yp) + (1 - yt) * Math.log(1 - yp));
    }
    return loss / m;
  }

  // ---------- Backward + Update ----------
  backward(yTrue, lr = 0.1, momentum = 0.9) {
    if (!this.cache) throw new Error("Call forward() first");
    const { X, Z1, A1, Z2, A2 } = this.cache;
    const m = X.length;

    // Gradients
    const dW1 = this.W1.map((row) => row.map(() => 0));
    const db1 = Array(this.nHidden).fill(0);
    const dW2 = this.W2.map((row) => row.map(() => 0));
    const db2 = Array(this.nOut).fill(0);

    for (let i = 0; i < m; i++) {
      // δ² = A² - Y  (for BCE + sigmoid)
      const delta2 = [];
      for (let j = 0; j < this.nOut; j++) {
        delta2[j] = A2[i][j] - yTrue[i][j];
      }

      // dW2, db2
      for (let k = 0; k < this.nHidden; k++) {
        for (let j = 0; j < this.nOut; j++) {
          dW2[k][j] += A1[i][k] * delta2[j];
        }
      }
      for (let j = 0; j < this.nOut; j++) db2[j] += delta2[j];

      // δ¹ = (δ² · W2ᵀ) ⊙ f'(Z¹)
      const delta1 = Array(this.nHidden).fill(0);
      for (let k = 0; k < this.nHidden; k++) {
        let sum = 0;
        for (let j = 0; j < this.nOut; j++) sum += delta2[j] * this.W2[k][j];
        const deriv = this._activateDeriv(Z1[i][k], A1[i][k], this.activationName);
        delta1[k] = sum * deriv;
      }

      // dW1, db1
      for (let p = 0; p < this.nIn; p++) {
        for (let k = 0; k < this.nHidden; k++) {
          dW1[p][k] += X[i][p] * delta1[k];
        }
      }
      for (let k = 0; k < this.nHidden; k++) db1[k] += delta1[k];
    }

    // Average
    for (let p = 0; p < this.nIn; p++)
      for (let k = 0; k < this.nHidden; k++) dW1[p][k] /= m;
    for (let k = 0; k < this.nHidden; k++) db1[k] /= m;
    for (let k = 0; k < this.nHidden; k++)
      for (let j = 0; j < this.nOut; j++) dW2[k][j] /= m;
    for (let j = 0; j < this.nOut; j++) db2[j] /= m;

    // Momentum update
    for (let p = 0; p < this.nIn; p++) {
      for (let k = 0; k < this.nHidden; k++) {
        this.vW1[p][k] = momentum * this.vW1[p][k] - lr * dW1[p][k];
        this.W1[p][k] += this.vW1[p][k];
      }
    }
    for (let k = 0; k < this.nHidden; k++) {
      this.vb1[k] = momentum * this.vb1[k] - lr * db1[k];
      this.b1[k] += this.vb1[k];
    }
    for (let k = 0; k < this.nHidden; k++) {
      for (let j = 0; j < this.nOut; j++) {
        this.vW2[k][j] = momentum * this.vW2[k][j] - lr * dW2[k][j];
        this.W2[k][j] += this.vW2[k][j];
      }
    }
    for (let j = 0; j < this.nOut; j++) {
      this.vb2[j] = momentum * this.vb2[j] - lr * db2[j];
      this.b2[j] += this.vb2[j];
    }

    return { dW1, db1, dW2, db2 };
  }

  // ---------- Train ----------
  fit(X, y, { epochs = 500, lr = 0.5, momentum = 0.9, onEpoch = null } = {}) {
    const history = [];
    for (let e = 0; e < epochs; e++) {
      const pred = this.forward(X);
      const loss = this.computeLoss(y, pred);
      this.backward(y, lr, momentum);
      history.push(loss);
      if (onEpoch) onEpoch(e, loss, pred);
    }
    return history;
  }

  // ---------- Accuracy ----------
  accuracy(X, y) {
    const pred = this.forward(X);
    let correct = 0;
    for (let i = 0; i < y.length; i++) {
      const p = pred[i][0] >= 0.5 ? 1 : 0;
      if (p === y[i][0]) correct++;
    }
    return correct / y.length;
  }

  // ---------- Single-sample detailed trace (for Math Inspector) ----------
  traceOneSample(x, y) {
    // x: [x1, x2, ...], y: number
    const X = [x];
    const yTrue = [[y]];

    // Forward with full details
    const z1 = Array(this.nHidden).fill(0);
    const a1 = Array(this.nHidden).fill(0);
    for (let j = 0; j < this.nHidden; j++) {
      let sum = this.b1[j];
      for (let k = 0; k < this.nIn; k++) sum += x[k] * this.W1[k][j];
      z1[j] = sum;
      a1[j] = this._activate(sum, this.activationName);
    }

    const z2 = Array(this.nOut).fill(0);
    const a2 = Array(this.nOut).fill(0);
    for (let j = 0; j < this.nOut; j++) {
      let sum = this.b2[j];
      for (let k = 0; k < this.nHidden; k++) sum += a1[k] * this.W2[k][j];
      z2[j] = sum;
      a2[j] = this._activate(sum, this.outputActivationName);
    }

    const yHat = a2[0];
    const loss = -(y * Math.log(Math.max(1e-12, yHat)) + (1 - y) * Math.log(Math.max(1e-12, 1 - yHat)));

    // Backward
    const delta2 = [yHat - y];

    const dW2 = this.W2.map((row) => row.map(() => 0));
    const db2 = Array(this.nOut).fill(0);
    for (let k = 0; k < this.nHidden; k++) {
      dW2[k][0] = a1[k] * delta2[0];
    }
    db2[0] = delta2[0];

    const delta1 = Array(this.nHidden).fill(0);
    for (let k = 0; k < this.nHidden; k++) {
      const sum = delta2[0] * this.W2[k][0];
      const deriv = this._activateDeriv(z1[k], a1[k], this.activationName);
      delta1[k] = sum * deriv;
    }

    const dW1 = this.W1.map((row) => row.map(() => 0));
    const db1 = Array(this.nHidden).fill(0);
    for (let p = 0; p < this.nIn; p++) {
      for (let k = 0; k < this.nHidden; k++) {
        dW1[p][k] = x[p] * delta1[k];
      }
    }
    for (let k = 0; k < this.nHidden; k++) db1[k] = delta1[k];

    return {
      x,
      y,
      W1: this.W1.map((r) => [...r]),
      b1: [...this.b1],
      W2: this.W2.map((r) => [...r]),
      b2: [...this.b2],
      z1: [...z1],
      a1: [...a1],
      z2: [...z2],
      a2: [...a2],
      yHat,
      loss,
      delta2: [...delta2],
      delta1: [...delta1],
      dW1,
      db1,
      dW2,
      db2
    };
  }
}

// Export for browser
window.FeedForwardBackpropNN = FeedForwardBackpropNN;

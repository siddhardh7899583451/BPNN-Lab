/**
 * Simple datasets for BPNN-Lab (browser-side)
 */

function getXORDataset() {
  return {
    X: [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1]
    ],
    y: [[0], [1], [1], [0]]
  };
}

/** Generate a simple 2-feature binary classification dataset (moons-like) */
function getMoonsLike(n = 200, noise = 0.15) {
  const X = [];
  const y = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * Math.PI;
    if (i < n / 2) {
      // upper moon
      const x = Math.cos(t) + (Math.random() - 0.5) * noise * 2;
      const yy = Math.sin(t) + (Math.random() - 0.5) * noise * 2;
      X.push([x, yy]);
      y.push([0]);
    } else {
      // lower moon
      const x = 1 - Math.cos(t) + (Math.random() - 0.5) * noise * 2;
      const yy = 0.5 - Math.sin(t) + (Math.random() - 0.5) * noise * 2;
      X.push([x, yy]);
      y.push([1]);
    }
  }
  return { X, y };
}

/** Generated synthetic data with Banknote-style feature ranges; not the UCI dataset. */
function getBanknoteLike(n = 300) {
  const X = [];
  const y = [];
  for (let i = 0; i < n; i++) {
    const genuine = Math.random() > 0.45 ? 1 : 0;
    // Roughly separated features
    const variance = genuine ? (Math.random() * 3 + 1) : (Math.random() * 3 - 2);
    const skewness = genuine ? (Math.random() * 4 - 1) : (Math.random() * 5 - 3);
    const curtosis = genuine ? (Math.random() * 3) : (Math.random() * 6 - 2);
    const entropy = genuine ? (Math.random() * 2 - 1) : (Math.random() * 3 - 2);
    X.push([variance, skewness, curtosis, entropy]);
    y.push([genuine]);
  }
  return { X, y };
}

window.getXORDataset = getXORDataset;
window.getMoonsLike = getMoonsLike;
window.getBanknoteLike = getBanknoteLike;

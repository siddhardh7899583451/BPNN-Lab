---
title: BPNN Lab
emoji: ⚡
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
---

# ⚡ BPNN-Lab — Pure JavaScript Backpropagation Neural Network

**100% client-side** Feedforward + Backpropagation Neural Network laboratory.  
No Python server, no backend, no build step — just open `index.html` or deploy as a **static** site.

Perfect for:
- GitHub Pages
- Hugging Face **Static** Spaces (free tier)
- Local learning & demos

---

## 🌟 Features

| Studio | Description |
|--------|-------------|
| **🎓 Math Inspector** | Trace one full forward pass → loss → chain-rule backprop → weight update on a single sample |
| **🔲 XOR Solver** | Solves the classic non-linear XOR problem with live loss curve + decision boundary |
| **📈 Dataset Trainer** | Train on simulated Banknote Authentication (4 features) or Moons dataset |
| **📖 Formulas** | Complete analytical equations used by the network |

---

## 🚀 Quick Start

### Local
```bash
# Just open the file (or use any static server)
open index.html
# or
npx serve .
```

### Hugging Face Spaces (Static)
1. Create a new Space → **Static**
2. Upload the entire `BPNN-Lab` folder (or push via Git)
3. Space will serve `index.html` automatically

### GitHub Pages
1. Push this repo to GitHub
2. Settings → Pages → Deploy from `main` branch / root
3. Done

---

## 📁 Project Structure

```
BPNN-Lab/
├── index.html          # Main dashboard
├── css/
│   └── style.css       # Dark modern theme
├── js/
│   ├── nn.js           # Pure JS FeedForwardBackpropNN class
│   ├── datasets.js     # XOR, Moons, Banknote-like generators
│   └── app.js          # UI controllers + canvas plots
├── README.md
└── .gitignore
```

---

## 🧠 Core Mathematics (Implemented)

**Forward**
```
Z¹ = X·W¹ + b¹
A¹ = f(Z¹)         # sigmoid | tanh | relu
Z² = A¹·W² + b²
ŷ  = σ(Z²)
```

**Loss** — Binary Cross-Entropy

**Backprop**
```
δ² = ŷ − y
δ¹ = (δ² · W²ᵀ) ⊙ f'(Z¹)
```

**Update** — Momentum SGD
```
v ← β·v − η·∇W
W ← W + v
```

All math is fully transparent and visible in the Math Inspector tab.

---

## 🛠️ Tech

- Vanilla HTML / CSS / JavaScript
- No frameworks, no npm dependencies
- Canvas for loss curves & decision boundaries
- Works offline after first load (fonts from Google)

---

## 📜 License

MIT — free to use, modify, and submit as academic project work.

---

**Built as a clean, modern remake of the classic FFNN + BPNN educational project, fully adapted for free static hosting.**
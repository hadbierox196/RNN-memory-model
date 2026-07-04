# RNN Memory Model — Delayed Match-to-Sample Task

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-EE4C2C.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.19%2B-013243.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Trains a vanilla RNN on a classic working-memory task, then reverse-engineers *how* it remembers — using PCA, attractor analysis, and representational similarity to show that the network spontaneously develops brain-like memory dynamics.

---

## What it does

- Simulates the **Delayed Match-to-Sample (DMS)** task: see a stimulus, hold it in memory through a delay, then judge whether a second stimulus matches
- Trains a vanilla RNN (tanh units) to >95% accuracy on this task
- Projects hidden-state activity into 3D via PCA to visualize memory trajectories
- Quantifies **attractor dynamics** — how stable the network's state becomes during the memory delay vs. other task phases
- Finds **fixed points** via clustering and shows the network converges to discrete "memory states," Hopfield-style
- Builds a **Representational Dissimilarity Matrix (RDM)** to reveal how the network organizes different trial types

---

## Background

**Delayed Match-to-Sample** is a foundational working-memory paradigm from primate neurophysiology: Fixate → see a Sample → hold it through a blank Delay → see a Probe → respond match/non-match. Succeeding requires encoding, maintaining, and comparing information entirely through internal dynamics, with no external cues during the delay.

**Why RNNs are a good model:** their recurrent connections let information persist over time via hidden-state activity — the same basic requirement biological working memory faces. The key hypothesis (going back to Hopfield-style attractor networks) is that memory maintenance corresponds to the network settling into a stable **attractor state**, one for each possible remembered item.

---

## Installation

```bash
git clone https://github.com/yourusername/rnn-memory-model.git
cd rnn-memory-model
python -m venv env && source env/bin/activate   # Windows: env\Scripts\activate
pip install -r requirements.txt
```

**requirements.txt**
```text
torch>=1.7.0
numpy>=1.19.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.23.0
scipy>=1.5.0
tqdm>=4.50.0
```

GPU is optional but cuts training time from ~5–10 minutes to ~1–2 minutes.

---

## Usage

```bash
python rnn_memory_model.py
```

Generates 3,000 DMS trials, trains for up to 100 epochs with early stopping, runs the full dynamics analysis, and saves 7 figures plus the trained model checkpoint.

### Customization

```python
train_dataset = DelayedMatchToSampleDataset(
    n_trials=2000, dt=10, noise_level=0.01
)

hidden_size = 128       # RNN hidden units
batch_size = 32
n_epochs = 100
learning_rate = 0.001
```

---

## Pipeline

1. **Design the task** — Fixation → Sample → Delay → Probe → Response
2. **Train the RNN** with Adam + binary cross-entropy, early stopping on validation accuracy
3. **Extract hidden states** across all timesteps and all trials
4. **Reduce dimensionality** with PCA to visualize trajectories
5. **Quantify stability** — how much the state moves per timestep, by task epoch
6. **Find fixed points** via K-Means clustering on hidden states
7. **Build the RDM** — pairwise dissimilarity between trial-type representations, plus hierarchical clustering

---

## Outputs

| File | Shows |
|---|---|
| `dms_example_trials.png` | Example task trials — inputs, sample/probe timing, match labels |
| `rnn_training_curves.png` | Loss and accuracy over training |
| `rnn_trajectories_3d.png` | Match vs. non-match trial trajectories in PCA space |
| `rnn_delay_analysis.png` | State-space structure and variance specifically during the memory delay |
| `rnn_attractor_analysis.png` | State stability and speed across task epochs |
| `rnn_hopfield_comparison.png` | Identified fixed points and distance-to-fixed-point over time |
| `rnn_rdm_analysis.png` | Representational dissimilarity matrix + dendrogram |

### Example results

| Metric | Result |
|---|---|
| Test accuracy | 95–96% |
| Variance explained by top 3 PCs | ~60–70% |
| Delay vs. sample stability ratio | ~0.4–0.5 (delay is much more stable) |
| Fixed points found | 4 (one per memory condition) |

**Takeaway:** the network isn't just pattern-matching — it develops genuine attractor-like dynamics during the memory delay, settling into distinct, stable states that correspond to what it needs to remember. This mirrors dynamics seen in prefrontal cortex recordings during working-memory tasks.

---

## Math, briefly

**RNN update:** `h(t) = tanh(W_ih·x(t) + W_hh·h(t−1) + b_h)`, output `y(t) = σ(W_ho·h(t) + b_o)`

**Loss:** binary cross-entropy, `L = −[y·log(ŷ) + (1−y)·log(1−ŷ)]`

**State stability:** `S = mean(‖h(t+1) − h(t)‖₂)` over an epoch — lower means more attractor-like

**Representational dissimilarity:** `D(i,j) = 1 − corr(rᵢ, rⱼ)` between condition-averaged representations

---

## Roadmap

- Compare vanilla RNN against LSTM/GRU dynamics
- Add biological constraints (Dale's law, sparse connectivity)
- Test capacity limits (how many items can be held at once)
- Unit-ablation ("lesion") studies
- Compare directly against prefrontal cortex electrophysiology data

---

## Contributing

Issues and PRs welcome — please follow PEP 8, add docstrings, and briefly explain the scientific motivation behind new features.

## License

MIT — see [LICENSE](LICENSE).

## References

- Sussillo & Barak (2013) — *Opening the black box: low-dimensional dynamics in high-dimensional recurrent neural networks*, Neural Computation
- Mante et al. (2013) — *Context-dependent computation by recurrent dynamics in prefrontal cortex*, Nature
- Churchland et al. (2012) — *Neural population dynamics during reaching*, Nature
- Funahashi et al. (1989) — *Mnemonic coding of visual space in the monkey's dorsolateral prefrontal cortex*, Journal of Neurophysiology

---

<div align="center">

**Bridging artificial and biological intelligence through computational neuroscience**

</div>

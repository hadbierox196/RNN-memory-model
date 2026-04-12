# RNN Memory Model - Delayed Match-to-Sample Task

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-EE4C2C.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.19%2B-013243.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A computational neuroscience project implementing and analyzing a vanilla Recurrent Neural Network (RNN) trained on a Delayed Match-to-Sample (DMS) working memory task

## Table of Contents
- [Overview](#overview)
- [What This Project Does](#what-this-project-does)
- [Key Features](#key-features)
- [Scientific Background](#scientific-background)
- [Technologies Used](#technologies-used)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Analysis Pipeline](#analysis-pipeline)
- [Output & Visualizations](#output--visualizations)
- [Results](#results)
- [Project Structure](#project-structure)
- [Mathematical Models](#mathematical-models)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## Overview

This project implements a **vanilla Recurrent Neural Network (RNN)** trained to perform a **Delayed Match-to-Sample (DMS)** task, a classic working memory paradigm used in neuroscience research. The project goes beyond simple training to provide comprehensive analysis of the learned neural dynamics, including:

- Hidden state trajectory visualization in PCA space
- Attractor dynamics analysis
- Fixed point identification
- Representational Dissimilarity Matrix (RDM) analysis
- Comparison with Hopfield-like network dynamics

This work bridges computational neuroscience and machine learning, demonstrating how artificial neural networks can develop memory representations similar to those observed in biological brains.

---

## What This Project Does

### Core Functionality:

1. **Task Implementation**
   - Simulates the Delayed Match-to-Sample (DMS) working memory task
   - Generates synthetic trial data with configurable parameters
   - Models realistic neural noise in inputs

2. **RNN Training**
   - Trains a vanilla RNN with tanh activation
   - Implements PyTorch-based training pipeline
   - Achieves >90% accuracy on memory-dependent decisions

3. **Neural Dynamics Analysis**
   - Extracts and visualizes hidden state trajectories
   - Performs dimensionality reduction (PCA)
   - Identifies attractor states during memory maintenance

4. **Advanced Analyses**
   - State stability quantification across task epochs
   - Fixed point detection using clustering
   - Hierarchical clustering of representational states
   - Publication-quality visualizations

### Real-World Relevance:

This type of analysis is critical for:
- Understanding how brains maintain information over time
- Designing better neural network architectures for sequential tasks
- Bridging artificial and biological intelligence research
- Developing interpretable AI systems

---

## Key Features

- **Complete DMS Task Implementation**: Realistic working memory paradigm with multiple epochs
- **Flexible Dataset Generation**: Configurable trial duration, delay period, and noise levels
- **GPU Acceleration**: Automatic CUDA detection for faster training
- **Comprehensive Training Pipeline**: Includes validation, early stopping, and model checkpointing
- **Multi-dimensional Analysis**: 3D trajectory visualization, PCA, clustering, and RDM
- **Attractor Dynamics**: Fixed point identification and stability analysis
- **Publication-Ready Figures**: 6 high-quality multi-panel visualizations
- **Modular Code**: Clean, well-documented functions for reusability
- **Statistical Rigor**: Variance analysis, stability metrics, and hierarchical clustering

---

## Scientific Background

### What is Delayed Match-to-Sample (DMS)?

**Delayed Match-to-Sample** is a cognitive task used to study working memory:

1. **Fixation**: Subject maintains attention
2. **Sample**: A stimulus (A or B) is presented
3. **Delay**: Stimulus disappears; memory must be maintained
4. **Probe**: A second stimulus is presented
5. **Response**: Subject indicates if probe matches sample

This task requires:
- **Encoding**: Transform sensory input into neural representation
- **Maintenance**: Sustain information during delay period
- **Retrieval**: Compare probe to maintained representation
- **Decision**: Output match/non-match response

### What are Attractor States?

**Attractor states** are stable patterns of neural activity that the network converges to and maintains. During the delay period, the RNN should develop attractors representing "remember A" vs. "remember B" - these stable states allow memory to persist despite no external input.

### Why RNNs for Memory?

RNNs are ideal for memory tasks because:
- **Recurrent connections** allow information to persist over time
- **Hidden states** serve as working memory
- **Learned dynamics** can implement attractor states
- They provide insights into biological memory mechanisms

---

## Technologies Used

### Core Libraries:
- **Python 3.7+**: Primary programming language
- **PyTorch 1.7+**: Deep learning framework for RNN implementation
- **NumPy**: Numerical computing and array operations
- **Matplotlib**: Data visualization
- **Seaborn**: Statistical plotting enhancements
- **Scikit-learn**: PCA, clustering, and machine learning utilities
- **SciPy**: Hierarchical clustering and scientific computing
- **tqdm**: Progress bar visualization

### Key Techniques:
- Recurrent Neural Networks (RNN)
- Principal Component Analysis (PCA)
- K-Means clustering
- Hierarchical clustering
- Representational Dissimilarity Matrix (RDM)
- Gradient descent optimization (Adam)

---

## Prerequisites

### Required Knowledge:
- Basic Python programming
- Understanding of neural networks
- Familiarity with PyTorch (helpful but not required)
- Basic understanding of working memory concepts
- (Optional) Neuroscience background enhances interpretation

### System Requirements:
- **Python**: Version 3.7 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **GPU**: Optional but recommended for faster training (CUDA-compatible)
- **Storage**: ~200MB for code, models, and outputs
- **OS**: Windows, macOS, or Linux

### Python Packages:
```bash
torch >= 1.7.0
numpy >= 1.19.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
scikit-learn >= 0.23.0
scipy >= 1.5.0
tqdm >= 4.50.0
```

---

## Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/rnn-memory-model.git
cd rnn-memory-model
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate

# OR using conda
conda create -n rnn-memory python=3.8
conda activate rnn-memory
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**requirements.txt:**
```text
torch>=1.7.0
numpy>=1.19.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.23.0
scipy>=1.5.0
tqdm>=4.50.0
```

### Step 4: Verify Installation
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Step 5: (Optional) Install GPU Support
If you have an NVIDIA GPU:
```bash
# Visit https://pytorch.org/get-started/locally/ for your specific CUDA version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Usage

### Quick Start:
```bash
python rnn_memory_model.py
```

### What Happens:
1. Generates 3000 DMS trials (2000 train, 500 validation, 500 test)
2. Trains RNN for 100 epochs with early stopping
3. Analyzes hidden state dynamics
4. Generates 6 comprehensive visualization figures
5. Saves trained model checkpoint

### Expected Runtime:
- **Data generation**: approximately 2 seconds
- **Training** (CPU): approximately 5-10 minutes
- **Training** (GPU): approximately 1-2 minutes
- **Analysis**: approximately 10 seconds
- **Visualization**: approximately 5 seconds
- **Total** (GPU): approximately 3-5 minutes

### Customization Options:

#### Modify Task Parameters:
```python
# In the dataset creation section
train_dataset = DelayedMatchToSampleDataset(
    n_trials=2000,           # Number of trials
    dt=10,                   # Time step (ms)
    noise_level=0.01         # Input noise standard deviation
)
```

#### Adjust Network Architecture:
```python
# In the model definition section
hidden_size = 128            # Number of RNN hidden units (default: 128)
```

#### Change Training Hyperparameters:
```python
batch_size = 32              # Batch size
n_epochs = 100               # Maximum epochs
learning_rate = 0.001        # Adam learning rate
```

---

## Analysis Pipeline

### Part 1: Task Design
- **Delayed Match-to-Sample implementation**
- Trial structure: Fixation → Sample → Delay → Probe → Response
- Dataset generation with configurable parameters
- Visualization of example trials

### Part 2: RNN Model Architecture
- **Vanilla RNN** with tanh nonlinearity
- Input layer: 3 units (fixation, stimulus A, stimulus B)
- Hidden layer: 128 units (configurable)
- Output layer: 1 unit (sigmoid for binary classification)
- Total parameters: approximately 17,000

### Part 3: Training
- **Binary cross-entropy loss** for match/non-match classification
- **Adam optimizer** with learning rate 0.001
- **Early stopping** based on validation accuracy
- **Model checkpointing** saves best weights
- Achieves >95% test accuracy

### Part 4: Hidden State Dynamics
- **Extraction** of RNN hidden states across all timesteps
- **PCA** for dimensionality reduction (128D → 3D)
- Visualization of neural trajectories in low-dimensional space
- Separation analysis for match vs. non-match trials

### Part 5: Delay Period Analysis
- Focus on memory maintenance epoch
- Trajectory visualization during delay
- Density plots in state space
- Variance analysis over time

### Part 6: Attractor Dynamics
- **State stability** quantification (consecutive distance metric)
- Comparison across task epochs
- **Speed analysis** of state evolution
- Identification of stable vs. dynamic periods

### Part 7: Fixed Point Analysis
- **K-Means clustering** to identify potential attractors
- Visualization of fixed points in PCA space
- **Distance to fixed points** analysis over time
- Comparison with Hopfield network dynamics

### Part 8: Representational Dissimilarity Matrix (RDM)
- **Condition-specific** representations (4 conditions: S1P1, S1P2, S2P1, S2P2)
- **Correlation-based** dissimilarity computation
- **Hierarchical clustering** of representational structure
- Visualization of similarity relationships

---

## Output & Visualizations

### Generated Files:

#### 1. **dms_example_trials.png**
Four example trials showing:
- Input signals over time (fixation, stimulus A, stimulus B)
- Sample and probe stimuli
- Match vs. non-match labels
- **Interpretation**: Demonstrates task structure and variability

#### 2. **rnn_training_curves.png**
Two-panel figure:
- Training and validation loss curves
- Training and validation accuracy curves
- **Interpretation**: Shows learning progress and convergence

#### 3. **rnn_trajectories_3d.png**
Three 3D plots:
- Match trial trajectories in PCA space
- Non-match trial trajectories
- Combined overlay
- **Interpretation**: Reveals how network separates conditions in neural state space

#### 4. **rnn_delay_analysis.png**
Four-panel analysis:
- PC1 vs. PC2 during delay period
- PC1 evolution over time
- State space density heatmap
- PC1 variance across task epochs
- **Interpretation**: Shows memory maintenance mechanisms

#### 5. **rnn_attractor_analysis.png**
Two-panel figure:
- State stability boxplots by task epoch
- State speed over time
- **Interpretation**: Quantifies attractor dynamics and stability

#### 6. **rnn_hopfield_comparison.png**
Three-panel analysis:
- Fixed points identified via clustering
- PC1 vs. PC2 with fixed point locations
- Distance to nearest fixed point over time
- **Interpretation**: Tests for attractor-like dynamics

#### 7. **rnn_rdm_analysis.png**
Two-panel figure:
- Representational Dissimilarity Matrix heatmap
- Hierarchical clustering dendrogram
- **Interpretation**: Reveals representational structure and similarity

### Saved Model:
- **best_rnn_dms_model.pth**: PyTorch state dictionary of trained model

### Console Output Example:
```
======================================================================
RNN MEMORY MODEL - DELAYED MATCH-TO-SAMPLE
======================================================================

Using device: cuda

Dataset created:
  Training trials: 2000
  Validation trials: 500
  Test trials: 500
  Trial duration: 1100 ms

Model architecture:
  Input size: 3
  Hidden size: 128
  Output size: 1

Total parameters: 17,025

Training for 100 epochs...

Epoch 10/100
  Train Loss: 0.3421, Train Acc: 85.30%
  Val Loss: 0.2987, Val Acc: 87.60%

[... training continues ...]

Epoch 100/100
  Train Loss: 0.0823, Train Acc: 96.45%
  Val Loss: 0.0891, Val Acc: 95.80%

======================================================================
TRAINING COMPLETE
======================================================================

Best validation accuracy: 96.20%
Test accuracy: 95.60%

ANALYSIS SUMMARY
======================================================================

Model Performance:
  Test accuracy: 95.60%
  Target achieved: YES (≥90%)

Hidden State Analysis:
  Hidden dimension: 128
  PCA variance explained (3 PCs): 67.3%

State Stability:
  Fixation: 0.0234
  Sample: 0.0412
  Delay: 0.0189
  Probe: 0.0398

Attractor Properties:
  Fixed points: 4
  Delay stability ratio: 0.46

RDM Analysis:
  Conditions: 4
  Mean dissimilarity: 0.342

======================================================================
ALL ANALYSES COMPLETE
======================================================================
```

---

## Results

### Typical Performance Metrics:

1. **Classification Accuracy**
   - Training: 96-97%
   - Validation: 95-96%
   - Test: 95-96%
   - Result: Network successfully learns the DMS task

2. **PCA Analysis**
   - First 3 PCs explain approximately 60-70% of variance
   - Clear separation between match and non-match trials
   - Result: Low-dimensional structure in high-dimensional dynamics

3. **State Stability**
   - Delay period shows lower movement than sample/probe
   - Stability ratio (delay/sample): approximately 0.4-0.5
   - Result: Evidence of attractor-like dynamics during memory maintenance

4. **Fixed Points**
   - K-Means identifies 4 distinct clusters
   - Correspond to different memory states
   - Result: Network develops discrete attractor states

5. **Representational Structure**
   - Trials cluster by sample identity
   - RDM shows hierarchical organization
   - Result: Network encodes task-relevant information

---

## Project Structure

```
rnn-memory-model/
│
├── rnn_memory_model.py           # Main analysis script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── LICENSE                        # MIT License
│
├── outputs/                       # Generated figures (created on run)
│   ├── dms_example_trials.png
│   ├── rnn_training_curves.png
│   ├── rnn_trajectories_3d.png
│   ├── rnn_delay_analysis.png
│   ├── rnn_attractor_analysis.png
│   ├── rnn_hopfield_comparison.png
│   └── rnn_rdm_analysis.png
│
├── models/                        # Saved model checkpoints
│   └── best_rnn_dms_model.pth
│
└── docs/                          # Additional documentation
    ├── THEORY.md                  # Theoretical background
    ├── EXPERIMENTS.md             # Experimental design details
    └── INTERPRETATION.md          # Results interpretation guide
```

---

## Mathematical Models

### 1. RNN Dynamics:
```
h(t) = tanh(W_ih * x(t) + W_hh * h(t-1) + b_h)
y(t) = σ(W_ho * h(t) + b_o)
```
Where:
- `h(t)` = hidden state at time t
- `x(t)` = input at time t
- `y(t)` = output (match probability)
- `W_ih`, `W_hh`, `W_ho` = weight matrices
- `σ` = sigmoid activation
- `tanh` = hyperbolic tangent activation

### 2. Binary Cross-Entropy Loss:
```
L = -[y * log(ŷ) + (1-y) * log(1-ŷ)]
```
Where:
- `y` = true label (0 or 1)
- `ŷ` = predicted probability

### 3. State Stability Metric:
```
S = (1/T) * Σ ||h(t+1) - h(t)||₂
```
Where:
- `T` = number of timesteps in epoch
- `||·||₂` = Euclidean norm
- Lower S indicates more stable states

### 4. Representational Dissimilarity:
```
D(i,j) = 1 - corr(r_i, r_j)
```
Where:
- `r_i` = flattened representation for condition i
- `corr` = Pearson correlation coefficient

---

## Future Enhancements

### Planned Features:
- **LSTM/GRU comparison**: Test alternative RNN architectures
- **Attention mechanisms**: Add attention layers for improved performance
- **Multi-task learning**: Train on multiple cognitive tasks simultaneously
- **Biological constraints**: Add Dale's law, sparse connectivity
- **Noise robustness**: Test generalization to noisy inputs
- **Transfer learning**: Pre-train on simpler tasks
- **Interpretability tools**: Saliency maps, gradient-based attribution
- **Real-time visualization**: Interactive trajectory exploration

### Research Extensions:
- Compare with neurophysiological data from prefrontal cortex
- Investigate capacity limits (how many items can be remembered)
- Study catastrophic forgetting with sequential learning
- Analyze the role of different hidden units (selective neurons)
- Test robustness to lesions (unit ablation studies)

---

## Contributing

Contributions are welcome! Here's how you can help:

### Reporting Bugs:
1. Check existing issues first
2. Create a new issue with:
   - Clear description of the problem
   - Steps to reproduce
   - Expected vs. actual behavior
   - System information (OS, Python version, GPU)
   - Error messages or logs

### Suggesting Enhancements:
1. Open an issue describing the feature
2. Explain the scientific motivation
3. Provide implementation suggestions if possible

### Pull Requests:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/NewAnalysis`)
3. Commit changes (`git commit -m 'Add new analysis method'`)
4. Push to branch (`git push origin feature/NewAnalysis`)
5. Open a Pull Request with detailed description

### Code Style:
- Follow PEP 8 guidelines
- Add comprehensive docstrings
- Include comments for complex algorithms
- Update README for new features
- Add tests where applicable

---

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Hassan Farooq

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, subject to the following conditions:

[Full license text...]
```

---


---

## Acknowledgments

- Inspired by classic neuroscience research on working memory (Fuster, Goldman-Rakic)
- RNN dynamics analysis based on work by Sussillo & Barak (2013)
- DMS task design follows paradigms used in primate electrophysiology
- PCA and trajectory analysis techniques from Churchland et al. (2012)
- Special thanks to the PyTorch and computational neuroscience communities

---

## References

### Key Papers:
1. Sussillo, D., & Barak, O. (2013). "Opening the black box: low-dimensional dynamics in high-dimensional recurrent neural networks." *Neural Computation*
2. Mante, V., et al. (2013). "Context-dependent computation by recurrent dynamics in prefrontal cortex." *Nature*
3. Churchland, M. M., et al. (2012). "Neural population dynamics during reaching." *Nature*
4. Funahashi, S., et al. (1989). "Mnemonic coding of visual space in the monkey's dorsolateral prefrontal cortex." *Journal of Neurophysiology*

### Documentation:
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch RNN Tutorial](https://pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Matplotlib Gallery](https://matplotlib.org/stable/gallery/index.html)

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{rnn_memory_model,
  author = hassan farooq,
  title = {RNN Memory Model: Delayed Match-to-Sample Analysis},
  year = {2026},
  url = {https://github.com/hadbierox196/rnn-memory-model}
}
```

---

## Project Stats

![GitHub repo size](https://img.shields.io/github/repo-size/yourusername/rnn-memory-model)
![GitHub code size](https://img.shields.io/github/languages/code-size/yourusername/rnn-memory-model)
![Lines of code](https://img.shields.io/tokei/lines/github/yourusername/rnn-memory-model)
![GitHub last commit](https://img.shields.io/github/last-commit/yourusername/rnn-memory-model)

---

<div align="center">

**Bridging artificial and biological intelligence through computational neuroscience**

[Back to Top](#rnn-memory-model---delayed-match-to-sample-task)

</div>

# ECG Arrhythmia Detection — BiLSTM (AFib Classification)

This repository contains two independent implementations of a Bidirectional LSTM neural network for classifying ECG signals as **Normal** or **Atrial Fibrillation (AFib)**:

- **`matlab/`** — Original implementation in MATLAB using the Deep Learning and Signal Processing Toolboxes
- **`python/`** — Reimplementation in Python/PyTorch using the `wfdb` library to pull data directly from PhysioNet

Both versions train and compare two models: one on raw ECG sequences, one on engineered time-frequency features (instantaneous frequency + spectral entropy).

---

## MATLAB Version

### What It Does

Loads the PhysioNet ECG dataset from a local `.mat` file, visualizes raw signals and time-frequency representations, handles class imbalance via oversampling, then trains and evaluates two BiLSTM classifiers with confusion matrices.

### BiLSTM Architecture

**Model 1 — Raw Signal BiLSTM**
- Input: raw 1-channel ECG sequences (length 1000 samples)
- Architecture: `sequenceInputLayer(1)` → `bilstmLayer(100)` → `fullyConnectedLayer(2)` → `softmax`
- Optimizer: Adam, 10 epochs, mini-batch 150, lr 0.01

**Model 2 — Engineered Feature BiLSTM**
- Input: 2-channel sequences of **instantaneous frequency** and **spectral entropy**, z-score normalized
- Architecture: `sequenceInputLayer(2)` → `bilstmLayer(100)` → `fullyConnectedLayer(2)` → `softmax`
- Optimizer: Adam, 30 epochs, mini-batch 150, lr 0.01
- Features extracted using MATLAB's `instfreq` and `pentropy` at 300 Hz

Model 2 trades raw signal complexity for compact, physiologically meaningful features — more interpretable and faster to train.

### Dataset

**Source**: [PhysioNet](https://physionet.org/) — loaded as `PhysionetData.mat` (not included)

| Class | Count (pre-segment) |
|---|---|
| Normal (N) | 4,937 |
| AFib (A) | 718 |
| **Total** | **5,655** |

Signals are segmented to a fixed length. AFib samples are **oversampled 7×** to balance the training set. Train/test split: 90% / 10% per class.

### Signal Processing Toolbox Features Used

| Function | Purpose |
|---|---|
| `instfreq` | Instantaneous frequency via Hilbert transform |
| `pentropy` | Spectral entropy of the signal |
| `pspectrum` | Spectrogram visualization |

### Requirements

| Requirement | Detail |
|---|---|
| MATLAB | R2019b or later |
| Deep Learning Toolbox | BiLSTM training (`trainNetwork`) |
| Signal Processing Toolbox | `instfreq`, `pentropy`, `pspectrum` |
| Dataset | `PhysionetData.mat` (download from PhysioNet, not included) |

### How to Run

1. Download the PhysioNet ECG dataset and place `PhysionetData.mat` inside the `matlab/` folder.
2. Open MATLAB and navigate to `matlab/`.
3. Run:
   ```matlab
   afib
   ```
4. The script will sequentially:
   - Visualize sample Normal and AFib ECG signals
   - Plot signal length distribution
   - Train Model 1 (raw signals) and display confusion matrices
   - Generate spectrogram, instantaneous frequency, and spectral entropy plots
   - Train Model 2 (engineered features) and display confusion matrices

> **Note**: GPU acceleration is used automatically if available (`ExecutionEnvironment: "auto"`).

### File Structure

```
matlab/
├── afib.m              # Full pipeline: loading, visualization, training, evaluation
└── PhysionetData.mat   # PhysioNet dataset (not included — download separately)
```

---

## Python Version

### What It Does

A full reimplementation of both MATLAB models using PyTorch. Downloads the MIT-BIH Atrial Fibrillation Database directly from PhysioNet via `wfdb`, replicates the same feature engineering and BiLSTM architecture, and outputs weights, metrics, and confusion-matrix plots.

### BiLSTM Architecture (PyTorch)

Same two-model structure as the MATLAB version:

| MATLAB | Python |
|---|---|
| `bilstmLayer(100, 'OutputMode', 'last')` | `nn.LSTM(bidirectional=True)` + last time step |
| `trainingOptions('adam', ...)` | `torch.optim.Adam` + `clip_grad_norm_` |
| `instfreq(x, fs)` | Hilbert transform via `scipy.signal.hilbert` |
| `pentropy(x, fs)` | STFT entropy via `scipy.signal.spectrogram` |
| `repmat(XTrainA, 7, 1)` | `np.repeat(..., 7, axis=0)` |
| `confusionchart(...)` | `seaborn.heatmap` on `sklearn.metrics.confusion_matrix` |

### How to Run

```bash
cd python
pip install -r requirements.txt
python main.py        # downloads data on first run, then trains both models
```

**First run** downloads the AFDB from PhysioNet (~800 MB) into `data/afdb/`. Feature extraction results are cached in `data/cache/` so subsequent runs are fast. Model weights, confusion-matrix PNGs, and a metrics summary are written to `results/`.

> **GPU recommended** for Model 1 (raw sequences of length 2000). Reduce `RAW_SEQ_LEN` in `main.py` for a quicker CPU test.

### File Structure

```
python/
├── data_loader.py   # AFDB download, segmentation, oversampling
├── features.py      # instantaneous frequency + spectral entropy extraction
├── model.py         # BiLSTM architecture (PyTorch nn.Module)
├── train.py         # training loop (Adam, gradient clipping, weight saving)
├── evaluate.py      # accuracy / precision / recall / F1 + confusion-matrix plots
├── main.py          # end-to-end entry point
└── requirements.txt
```

> **Note**: Results (metrics summary, confusion-matrix images) will be added after training completes.

---

## Key Concepts Demonstrated

- Bidirectional LSTM for sequential time-series classification
- Time-frequency feature engineering (instantaneous frequency, spectral entropy)
- Class imbalance handling via oversampling
- Signal visualization: raw waveform, spectrogram, instantaneous frequency, spectral entropy
- Confusion matrix evaluation for binary classification

---

## License

See [LICENSE](LICENSE) for details.

"""
features.py

Time-frequency feature extraction for ECG segments, mirroring the features
computed by MATLAB's instfreq() and pentropy() functions:

  1. Instantaneous Frequency  — rate of phase change of the analytic signal
                                (Hilbert-transform method, same as MATLAB)
  2. Spectral Entropy          — Shannon entropy of the STFT power spectrum
                                at each time frame (equivalent to pentropy)

Both features are resampled to a common sequence length (FEATURE_SEQ_LEN)
so they can be stacked and fed into the 2-channel BiLSTM as a
(FEATURE_SEQ_LEN, 2) input per segment.

Feature caching: extract_features_batch() can save/load a .npy cache file to
avoid recomputing expensive features on repeated runs.
"""

import os
import numpy as np
from scipy.signal import hilbert, spectrogram
from scipy.interpolate import interp1d
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FEATURE_SEQ_LEN  = 900    # output sequence length for both features
SPECTRO_NPERSEG  = 128    # STFT window length (samples)
SPECTRO_NOVERLAP = 64     # STFT overlap (samples); hop = nperseg - noverlap


# ---------------------------------------------------------------------------
# Core feature functions
# ---------------------------------------------------------------------------

def compute_instfreq(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Instantaneous frequency via the Hilbert transform.

    Steps
    -----
    1. Compute the analytic signal using the Hilbert transform.
    2. Extract the instantaneous phase (unwrapped angle of the analytic signal).
    3. Differentiate phase using central differences (np.gradient preserves length).
    4. Convert from radians/sample to Hz.

    Matches MATLAB:  instfreq(signal, fs)

    Parameters
    ----------
    signal : 1-D float array  (one ECG segment)
    fs     : sampling rate (Hz)

    Returns
    -------
    inst_freq : np.ndarray, shape (len(signal),), float32  — frequency in Hz
    """
    analytic  = hilbert(signal)
    phase     = np.unwrap(np.angle(analytic))
    inst_freq = np.gradient(phase) / (2.0 * np.pi) * fs

    # Clip to [0, Nyquist] to remove numerical artefacts at edges
    inst_freq = np.clip(inst_freq, 0.0, fs / 2.0)
    return inst_freq.astype(np.float32)


def compute_spectral_entropy(signal: np.ndarray, fs: float,
                             nperseg:  int = SPECTRO_NPERSEG,
                             noverlap: int = SPECTRO_NOVERLAP) -> np.ndarray:
    """
    Spectral (Shannon) entropy over time, computed via STFT.

    At each time frame the power spectrum is normalised to a probability
    distribution; its Shannon entropy (nats) is then taken.

    Matches MATLAB:  pentropy(signal, fs)

    Parameters
    ----------
    signal   : 1-D float array
    fs       : sampling rate (Hz)
    nperseg  : STFT window length in samples
    noverlap : number of overlapping samples between successive windows

    Returns
    -------
    entropy : np.ndarray, shape (n_frames,), float32
    """
    _, _, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

    # Normalise each column to a probability distribution
    col_sums = Sxx.sum(axis=0, keepdims=True) + 1e-10
    P        = Sxx / col_sums

    # Shannon entropy in nats; eps inside log prevents log(0)
    entropy = -np.sum(P * np.log(P + 1e-10), axis=0)
    return entropy.astype(np.float32)


# ---------------------------------------------------------------------------
# Resizing / interpolation helper
# ---------------------------------------------------------------------------

def _resize_to(arr: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linearly interpolate a 1-D array to exactly `target_len` samples.
    Returns the original array unchanged if it already has the correct length.
    """
    if len(arr) == target_len:
        return arr
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, target_len)
    return interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-segment feature extraction
# ---------------------------------------------------------------------------

def extract_features(signal: np.ndarray, fs: float,
                     target_len: int = FEATURE_SEQ_LEN) -> np.ndarray:
    """
    Extract instantaneous frequency and spectral entropy from one ECG segment,
    resample both to `target_len`, and stack them as a 2-channel sequence.

    Matches MATLAB:
        instfreqTrain = cellfun(@(x)instfreq(x,fs)', XTrain, ...)
        pentropyTrain = cellfun(@(x)pentropy(x,fs)', XTrain, ...)
        XTrain2       = cellfun(@(x,y)[x;y], instfreqTrain, pentropyTrain, ...)

    Parameters
    ----------
    signal     : 1-D ECG segment (SEGMENT_LEN samples)
    fs         : sampling rate (Hz)
    target_len : output sequence length for each feature

    Returns
    -------
    features : np.ndarray, shape (target_len, 2), float32
        [:, 0] — instantaneous frequency
        [:, 1] — spectral entropy
    """
    inst_freq = _resize_to(compute_instfreq(signal, fs), target_len)
    sp_ent    = _resize_to(compute_spectral_entropy(signal, fs), target_len)
    return np.stack([inst_freq, sp_ent], axis=-1)   # (target_len, 2)


# ---------------------------------------------------------------------------
# Batch extraction (with optional caching)
# ---------------------------------------------------------------------------

def extract_features_batch(X: np.ndarray, fs: float,
                           target_len: int = FEATURE_SEQ_LEN,
                           cache_path: str | None = None) -> np.ndarray:
    """
    Apply extract_features() to every row in X.

    Parameters
    ----------
    X          : np.ndarray, shape (N, segment_len)  — raw ECG segments
    fs         : sampling rate (Hz)
    target_len : output sequence length per feature
    cache_path : if provided, save result to this .npy path (or load if it exists)

    Returns
    -------
    features : np.ndarray, shape (N, target_len, 2), float32
    """
    if cache_path and os.path.exists(cache_path):
        print(f"[features] Loading cached features from '{cache_path}' …")
        return np.load(cache_path)

    out = np.zeros((len(X), target_len, 2), dtype=np.float32)

    for i, seg in enumerate(tqdm(X, desc="[features] Extracting", unit="seg")):
        out[i] = extract_features(seg, fs, target_len)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.save(cache_path, out)
        print(f"[features] Features cached → '{cache_path}'")

    return out


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def standardize(X_train: np.ndarray,
                X_test:  np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Z-score normalise X using statistics derived from the training set only
    (prevents data leakage from the test set).

    Matches MATLAB:
        mu = mean(XV, 2);  sg = std(XV, [], 2);
        XTrainSD = cellfun(@(x)(x-mu)./sg, XTrainSD, ...)

    Normalisation axes
    ------------------
    - 2-D input (N, seq_len)      — global mean/std (raw ECG signals)
    - 3-D input (N, seq_len, F)   — per-feature mean/std across N and seq_len,
                                    keeping the F axis separate
    Parameters
    ----------
    X_train, X_test : numpy arrays of the same shape except axis 0

    Returns
    -------
    X_train_norm, X_test_norm : normalised arrays (same shape as inputs)
    """
    if X_train.ndim == 2:
        # Scalar statistics for raw 1-D sequences
        mu = X_train.mean()
        sg = X_train.std() + 1e-8
    else:
        # Per-feature statistics: reduce over samples and time, keep feature axis
        reduce_axes = tuple(range(X_train.ndim - 1))          # e.g. (0, 1) for 3-D
        mu = X_train.mean(axis=reduce_axes, keepdims=True)    # (1, 1, F)
        sg = X_train.std( axis=reduce_axes, keepdims=True) + 1e-8

    X_train_norm = (X_train - mu) / sg
    X_test_norm  = (X_test  - mu) / sg
    return X_train_norm.astype(np.float32), X_test_norm.astype(np.float32)

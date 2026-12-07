"""Benchmark EEG inputs for DV-Mixer (NumPy, SciPy and PyTorch).

Public files: unpack S1.mat ... S35.mat from the Tsinghua Benchmark Dataset
(https://bci.med.tsinghua.edu.cn/download.html). For a single subject:
    trials = load_subject("/path/to/Benchmark", 1, window=0.9)
    time_view, spectral_view, label = trials[0]

The archived loader starts from S<n>_preprocessed.mat (X and y). If using
these latency-aligned files, pass file_format="preprocessed". For public raw
MAT files the front end below reconstructs the manuscript's filter band and
latency; its causal filter convention is explicit because the archived
preprocessing script was unavailable. Returned EEG values keep the input scale.
"""
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from torch.utils.data import Dataset

FS = 250
CHANNELS = ("O1", "Oz", "O2", "PO3", "POz", "PO4", "Pz", "PO5", "PO6")
CHANNEL_INDICES = (60, 61, 62, 54, 55, 56, 47, 53, 57)
NEIGHBORS = ((1, 3), (0, 2, 4), (1, 5), (0, 4, 6, 7), (1, 3, 5, 6),
             (2, 4, 6, 8), (3, 4, 5), (3,), (5,))
WINDOWS = tuple(n / 10 for n in range(6, 13))


def make_views(eeg):
    """Transform aligned float32 trials (N,9,T) to temporal and spectral tensors."""
    eeg = np.ascontiguousarray(eeg, dtype=np.float32)
    if eeg.ndim != 3 or eeg.shape[1] != len(CHANNELS) or eeg.shape[-1] < 1:
        raise ValueError("Expected nonempty time axis and nine ordered electrodes")
    if not np.isfinite(eeg).all():
        raise ValueError("Nonfinite values in EEG")
    lap = np.empty_like(eeg)
    for channel, neighbors in enumerate(NEIGHBORS):
        lap[:, channel] = eeg[:, channel] - eeg[:, neighbors].mean(axis=1)
    spectrum = np.fft.fft(lap, n=1250, axis=-1)[:, :, 40:320] / (eeg.shape[-1] / 2)
    features = np.concatenate((spectrum.real, spectrum.imag), axis=-1)
    return torch.from_numpy(eeg), torch.from_numpy(features.astype(np.float32))


def read_public(path, samples):
    """Return block-major trials and the zero-based target index on the MAT target axis."""
    raw = loadmat(path, variable_names=["data"])["data"]
    if raw.ndim != 4 or raw.shape[0] != 64 or raw.shape[2:] != (40, 6):
        raise ValueError(f"{path}: expected (64, time, 40 targets, 6 blocks), got {raw.shape}")
    raw = raw.swapaxes(2, 3)
    start = 160  # 0.5 s cue + 0.14 s visual latency at 250 Hz
    if raw.shape[1] < start + samples:
        raise ValueError(f"{path}: trial too short for requested window")
    # Filter per trial from the beginning of the cue, with no look-ahead.
    sos = butter(4, (8, 64), btype="bandpass", fs=FS, output="sos")
    selected = raw[list(CHANNEL_INDICES), :start + samples]
    filtered = sosfilt(sos, selected, axis=1)[:, start:]
    trials = filtered.transpose(2, 3, 0, 1).reshape(-1, 9, samples)
    return trials, np.tile(np.arange(40), 6)


def read_preprocessed(path, samples):
    """The archived MAT interface is X[trial,64,time] and zero-based y."""
    data = loadmat(path, variable_names=["X", "y"])
    eeg, labels = data["X"], data["y"].reshape(-1)
    if eeg.ndim != 3 or eeg.shape[:2] != (len(labels), 64) or eeg.shape[2] < samples:
        raise ValueError(f"{path}: expected aligned X shaped (len(y),64,T >= {samples})")
    if len(labels) == 0 or not np.isin(labels, np.arange(40)).all():
        raise ValueError(f"{path}: y must contain class indices in [0,39]")
    return eeg[:, CHANNEL_INDICES, :samples], labels


class TrialViews(Dataset):
    def __init__(self, eeg, labels, augment=False):
        self.time, self.freq = make_views(eeg)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64).reshape(-1))
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        time, freq = self.time[idx], self.freq[idx]
        if self.augment and np.random.random() < 0.5:
            time = time + torch.randn_like(time) * 0.05
            freq = freq + torch.randn_like(freq) * 0.05
        return time, freq, self.labels[idx]


def load_subject(root, subject, window=1.0, *, file_format="public", augment=False):
    """Return trials from a single subject. Enable noise augmentation only for training.

    A DataLoader batches the returned (time, spectrum, label) tuples into
    (B,9,T), (B,9,560), and (B,). The seven paper windows span 0.6 to 1.2 s.
    """
    if subject not in range(1, 36):
        raise ValueError("Benchmark subject IDs range from 1 to 35")
    if window not in WINDOWS:
        raise ValueError(f"Expected one of the seven paper windows: {WINDOWS}")
    root = Path(root)
    samples = round(window * FS)
    if file_format == "preprocessed":
        eeg, labels = read_preprocessed(root / f"S{subject}_preprocessed.mat", samples)
    elif file_format == "public":
        eeg, labels = read_public(root / f"S{subject}.mat", samples)
    else:
        raise ValueError("file_format must be 'public' or 'preprocessed'")
    return TrialViews(eeg, labels, augment)

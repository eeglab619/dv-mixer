# DV-Mixer

Official code for **DV-Mixer: Dual-View Mixing for Zero-Calibration Cross-Subject SSVEP Decoding** (submitted to ICASSP 2027).

This review-stage release includes the PyTorch model, the Benchmark data loader, and a runnable forward-pass example. We will release the full training pipeline and the scripts used to plot the experimental results upon acceptance of the paper.

## Run the example

From the directory containing `pyproject.toml`, use [uv](https://docs.astral.sh/uv/) to install the locked Python 3.11 environment and run the example on CPU:

```sh
uv sync --locked
uv run --locked python main.py
```

The example creates two simulated nine-channel EEG trials, constructs both input views from each trial, and passes them through DV-Mixer. At the default observation length of 1.0 s, the tensor shapes are:

```text
Temporal input:  (2, 9, 250)
Spectral input:  (2, 9, 560)
Output logits:   (2, 40)
```

The script also prints the predicted class indices and the cross-entropy loss for two example labels. These values illustrate the interface using simulated data and randomly initialized weights.

To try a shorter observation, run `uv run --locked python main.py --window 0.6`. The temporal input then has 150 samples. The spectral view retains 560 features because every window uses the same 1,250-point FFT. Supported windows range from 0.6 to 1.2 s in 0.1 s steps.

## Use Benchmark recordings

Unpack the subject files from the [Tsinghua Benchmark Dataset](https://bci.med.tsinghua.edu.cn/download.html) and point `load_subject` to the directory containing `S1.mat`. The following example loads the first subject and runs one batch through the model:

```python
import torch
from torch.utils.data import DataLoader

from benchmark import load_subject
from model import build_model, classification_loss

trials = load_subject("/path/to/Benchmark", subject=1, window=0.9)
time_view, spectral_view, labels = next(iter(DataLoader(trials, batch_size=8)))

model = build_model(time_points=time_view.shape[-1]).eval()
with torch.inference_mode():
    logits = model(time_view, spectral_view)  # (8, 40)
    loss = classification_loss(logits, labels)
```

For archived, latency-aligned `S1_preprocessed.mat` files, pass `file_format="preprocessed"`. These files must contain `X` with shape (trials, 64 channels, samples) and zero-based class labels in `y`. The loader selects and crops these inputs directly. For public recordings, it applies a fourth-order 8–64 Hz Butterworth bandpass from the start of each trial and extracts the window after the 0.5 s cue and 0.14 s visual latency.

## Model interface

- `benchmark.make_views(eeg)` accepts aligned EEG of shape (batch, 9, samples), ordered O1, Oz, O2, PO3, POz, PO4, Pz, PO5, PO6. It returns the waveform and Laplacian-referenced complex spectrum.
- `model.build_model(time_points=T)` builds a decoder for a window of T samples at 250 Hz. The forward method accepts the two views and returns one vector of 40 class logits per trial.
- `model.classification_loss(logits, labels)` computes mean cross-entropy from logits and zero-based class indices.

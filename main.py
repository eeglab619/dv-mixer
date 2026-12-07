"""Run a DV-Mixer forward pass on a batch of simulated EEG trials."""
import argparse

import numpy as np
import torch

from benchmark import CHANNELS, FS, WINDOWS, make_views
from model import build_model, classification_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=float, choices=WINDOWS, default=1.0,
                        help="Observation length in seconds (default: 1.0)")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    samples = round(FS * args.window)
    eeg = rng.standard_normal((2, len(CHANNELS), samples), dtype=np.float32)
    labels = torch.tensor([0, 1], dtype=torch.long)
    time_view, spectral_view = make_views(eeg)

    model = build_model(time_points=samples)
    model.eval()
    with torch.inference_mode():
        logits = model(time_view, spectral_view)
        predictions = logits.argmax(dim=1)
        loss = classification_loss(logits, labels)

    print("Simulated EEG with randomly initialized DV-Mixer weights")
    print(f"Temporal input:  {tuple(time_view.shape)}")
    print(f"Spectral input:  {tuple(spectral_view.shape)}")
    print(f"Output logits:   {tuple(logits.shape)}")
    print(f"Predicted class indices: {predictions.tolist()}")
    print(f"Cross-entropy on example labels: {loss.item():.4f}")


if __name__ == "__main__":
    main()

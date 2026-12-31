"""A small PyTorch network that turns a voice clip into an embedding.

log-mel spectrogram -> 1D convolutions -> mean and std over time -> 128 numbers.
Two clips are compared with the cosine similarity of their embeddings.
"""

from __future__ import annotations

import librosa
import numpy as np
import torch
from torch import nn

SAMPLE_RATE = 16000
N_MELS = 40


def extract_logmel(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Log-mel spectrogram of shape (N_MELS, frames), one frame every 10 ms.

    Each band is centred over the clip, which removes loudness and most of the
    fixed coloration of the microphone.
    """
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=512, hop_length=160, n_mels=N_MELS)
    logmel = np.log(mel + 1e-6)
    return (logmel - logmel.mean(axis=1, keepdims=True)).astype(np.float32)


class SmallSpeakerNet(nn.Module):
    def __init__(self, channels: int = 128, embedding_dim: int = 128) -> None:
        super().__init__()

        def block(inputs: int, kernel: int, dilation: int) -> list[nn.Module]:
            padding = dilation * (kernel - 1) // 2
            return [
                nn.Conv1d(inputs, channels, kernel, dilation=dilation, padding=padding),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
            ]

        self.frames = nn.Sequential(*block(N_MELS, 5, 1), *block(channels, 3, 2), *block(channels, 3, 3))
        self.embedding = nn.Linear(2 * channels, embedding_dim)

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        """(batch, N_MELS, frames) -> (batch, embedding_dim)"""
        x = self.frames(logmel)
        return self.embedding(torch.cat([x.mean(dim=2), x.std(dim=2)], dim=1))


class SpeakerClassifier(nn.Module):
    """Training head: guess which training speaker is talking. Not used for scoring."""

    def __init__(self, network: SmallSpeakerNet, n_speakers: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.network = network
        self.head = nn.Sequential(
            nn.BatchNorm1d(embedding_dim), nn.ReLU(), nn.Dropout(0.3), nn.Linear(embedding_dim, n_speakers)
        )

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        return self.head(self.network(logmel))

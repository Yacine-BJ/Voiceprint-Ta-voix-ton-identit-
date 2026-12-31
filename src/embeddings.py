"""Voice embeddings from ECAPA-TDNN, a pretrained speaker recognition model.

Model: speechbrain/spkrec-ecapa-voxceleb (Apache 2.0), trained by SpeechBrain on
VoxCeleb1 + VoxCeleb2. It is used as it is, without any training on our data.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"  # fixed, so results can be reproduced
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "ecapa_tdnn"  # git-ignored
SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def load_ecapa():
    """Load the model, on the GPU when there is one. The first call downloads about 90 MB."""
    from huggingface_hub import snapshot_download
    from speechbrain.inference.speaker import EncoderClassifier

    if not (MODEL_DIR / "embedding_model.ckpt").exists():
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=MODEL_DIR,
            allow_patterns=["hyperparams.yaml", "*.ckpt", "label_encoder.txt"],
        )
    return EncoderClassifier.from_hparams(
        source=str(MODEL_DIR),
        savedir=str(MODEL_DIR),
        overrides={"pretrained_path": str(MODEL_DIR)},
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )


def to_model_input(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mono float audio between -1 and 1 at 16 kHz, whatever the clip looked like."""
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio / np.iinfo(audio.dtype).max
    audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio


def embed(audio: np.ndarray, sr: int) -> np.ndarray:
    """192 numbers of length 1, so the dot product of two embeddings is their cosine similarity."""
    signal = torch.from_numpy(to_model_input(audio, sr))
    with torch.no_grad():
        embedding = load_ecapa().encode_batch(signal)[0, 0]
    return torch.nn.functional.normalize(embedding, dim=0).cpu().numpy()

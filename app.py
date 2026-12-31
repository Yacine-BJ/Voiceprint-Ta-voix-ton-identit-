from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import numpy as np

from src.embeddings import embed


DB_PATH = Path("data/processed/enrolled_voiceprints.npz")

# Calculated by src/evaluate_ecapa.py, see results/ecapa_tdnn/README.md.
DECISION = json.loads(Path("results/ecapa_tdnn/threshold.json").read_text())
DEFAULT_THRESHOLD = DECISION["threshold"]
THRESHOLD_INFO = (
    f"At {DEFAULT_THRESHOLD}, {DECISION['validation']['different_speakers_accepted']:.1%} of different-speaker "
    f"pairs are wrongly accepted and {DECISION['validation']['same_speaker_rejected']:.1%} of same-speaker "
    "pairs are wrongly rejected (validation set)."
)

# Same minimum as src/preprocessing.py uses for the dataset.
MIN_DURATION_SEC = 0.7

# Older versions of the app stored 120 MFCC values, which cannot be compared.
EMBEDDING_SIZE = 192


def _load_db() -> dict[str, np.ndarray]:
    if not DB_PATH.exists():
        return {}
    data = np.load(DB_PATH, allow_pickle=False)
    return {k: data[k] for k in data.files}


def _save_db(db: dict[str, np.ndarray]) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DB_PATH, **db)


def _embed_clip(audio_tuple: tuple[int, np.ndarray] | None, label: str) -> np.ndarray:
    if audio_tuple is None:
        raise ValueError(f"Add the {label} clip.")
    sr, audio = audio_tuple
    if len(audio) < MIN_DURATION_SEC * sr:
        raise ValueError(f"The {label} clip is too short. Use at least {MIN_DURATION_SEC} seconds.")
    if not np.any(audio):
        raise ValueError(f"The {label} clip is silent.")
    return embed(audio, sr)


def compare_clips(
    first: tuple[int, np.ndarray] | None,
    second: tuple[int, np.ndarray] | None,
    threshold: float,
) -> str:
    """Compare two clips directly. Nothing is saved."""
    try:
        score = float(_embed_clip(first, "first") @ _embed_clip(second, "second"))
    except ValueError as err:
        return f"### {err}"
    verdict = "✅ Same person" if score >= threshold else "❌ Different people"
    return f"## {verdict}\nSimilarity score: **{score:.4f}** (threshold: {threshold:.2f})"


def enroll(speaker_name: str, audio: tuple[int, np.ndarray] | None) -> str:
    name = speaker_name.strip()
    if not name:
        return "Please provide a speaker name."
    try:
        embedding = _embed_clip(audio, "audio")
    except ValueError as err:
        return str(err)
    db = _load_db()
    db[name] = embedding
    _save_db(db)
    return f"Speaker '{name}' enrolled."


def verify(speaker_name: str, audio: tuple[int, np.ndarray] | None, threshold: float) -> str:
    db = _load_db()
    name = speaker_name.strip()
    if name not in db:
        return f"Speaker '{name}' not found in enrolled voiceprints."
    if db[name].shape != (EMBEDDING_SIZE,):
        return f"Speaker '{name}' was enrolled with the old model. Enroll again to replace the voiceprint."
    try:
        score = float(db[name] @ _embed_clip(audio, "audio"))
    except ValueError as err:
        return str(err)
    decision = "MATCH" if score >= threshold else "NO MATCH"
    return f"Score={score:.4f} | Threshold={threshold:.4f} | Decision={decision}"


def delete_speaker(speaker_name: str) -> str:
    db = _load_db()
    name = speaker_name.strip()
    if name not in db:
        return f"Speaker '{name}' not found."
    del db[name]
    _save_db(db)
    return f"Speaker '{name}' deleted."


with gr.Blocks(title="Voiceprint Demo") as demo:
    gr.Markdown("# Voiceprint Demo")

    with gr.Tab("Compare two clips"):
        gr.Markdown("Add one clip on each side to check whether the same person is speaking.")

        with gr.Row():
            second_clip = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Second clip")
            first_clip = gr.Audio(sources=["upload", "microphone"], type="numpy", label="First clip")

        btn_compare = gr.Button("Compare", variant="primary")
        compare_out = gr.Markdown()
        compare_threshold = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            label="Decision threshold",
            info=THRESHOLD_INFO,
        )

        btn_compare.click(
            compare_clips,
            inputs=[first_clip, second_clip, compare_threshold],
            outputs=[compare_out],
        )
        # Clear the old verdict so it never sits next to clips it does not describe.
        gr.on(
            [first_clip.change, second_clip.change, compare_threshold.change],
            lambda: "",
            outputs=[compare_out],
        )

    with gr.Tab("Enrolled speakers"):
        gr.Markdown("Enroll, verify, and delete a voiceprint.")

        name = gr.Textbox(label="Speaker name")
        audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Audio clip")
        threshold = gr.Slider(
            0.0, 1.0, value=DEFAULT_THRESHOLD, step=0.01, label="Decision threshold", info=THRESHOLD_INFO
        )

        out = gr.Textbox(label="Result")

        with gr.Row():
            btn_enroll = gr.Button("Enroll")
            btn_verify = gr.Button("Verify")
            btn_delete = gr.Button("Delete")

        btn_enroll.click(enroll, inputs=[name, audio], outputs=[out])
        btn_verify.click(verify, inputs=[name, audio, threshold], outputs=[out])
        btn_delete.click(delete_speaker, inputs=[name], outputs=[out])


if __name__ == "__main__":
    demo.launch()

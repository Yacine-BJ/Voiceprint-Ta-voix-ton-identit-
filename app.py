from __future__ import annotations

from pathlib import Path

import gradio as gr
import librosa
import numpy as np

from src.features import cosine_similarity, extract_mfcc_stats


DB_PATH = Path("data/processed/enrolled_voiceprints.npz")

# Measured on the 2,000 validation pairs: accepts about 8% of different-speaker
# pairs and 78% of same-speaker pairs.
DEFAULT_THRESHOLD = 0.97

# Same minimum as src/preprocessing.py uses for the dataset.
MIN_DURATION_SEC = 0.7


def _load_db() -> dict[str, np.ndarray]:
    if not DB_PATH.exists():
        return {}
    data = np.load(DB_PATH, allow_pickle=False)
    return {k: data[k] for k in data.files}


def _save_db(db: dict[str, np.ndarray]) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DB_PATH, **db)


def _embed_from_audio(audio_tuple: tuple[int, np.ndarray]) -> np.ndarray:
    sr, audio = audio_tuple
    if audio is None:
        raise ValueError("No audio provided")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    return extract_mfcc_stats(audio, sr)


def _voice_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # Index 0 is the mean of the first MFCC, which mostly reflects loudness.
    # It dominates the vector and makes every voice look alike, so skip it.
    return cosine_similarity(a[1:], b[1:])


def _prepare_clip(audio_tuple: tuple[int, np.ndarray] | None, label: str) -> tuple[int, np.ndarray]:
    if audio_tuple is None:
        raise ValueError(f"Add the {label} clip.")
    sr, audio = audio_tuple
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if len(audio) < MIN_DURATION_SEC * sr:
        raise ValueError(f"The {label} clip is too short. Use at least {MIN_DURATION_SEC} seconds.")
    if not np.any(audio):
        raise ValueError(f"The {label} clip is silent.")
    return sr, audio


def compare_clips(
    first: tuple[int, np.ndarray] | None,
    second: tuple[int, np.ndarray] | None,
    threshold: float,
) -> str:
    """Compare two clips directly. Nothing is saved."""
    try:
        sr_a, a = _prepare_clip(first, "first")
        sr_b, b = _prepare_clip(second, "second")
    except ValueError as err:
        return f"### {err}"

    # MFCCs taken at different sample rates are not comparable: the same voice
    # at 48 kHz and 16 kHz scores as two people. Bring both to the lower rate.
    sr = min(sr_a, sr_b)
    if sr_a != sr:
        a = librosa.resample(a, orig_sr=sr_a, target_sr=sr)
    if sr_b != sr:
        b = librosa.resample(b, orig_sr=sr_b, target_sr=sr)

    score = _voice_similarity(extract_mfcc_stats(a, sr), extract_mfcc_stats(b, sr))
    verdict = "✅ Same person" if score >= threshold else "❌ Different people"
    return f"## {verdict}\nSimilarity score: **{score:.4f}** (threshold: {threshold:.2f})"


def enroll(speaker_name: str, audio: tuple[int, np.ndarray]) -> str:
    if not speaker_name.strip():
        return "Please provide a speaker name."
    emb = _embed_from_audio(audio)
    db = _load_db()
    db[speaker_name.strip()] = emb
    _save_db(db)
    return f"Speaker '{speaker_name}' enrolled."


def verify(speaker_name: str, audio: tuple[int, np.ndarray], threshold: float) -> str:
    db = _load_db()
    name = speaker_name.strip()
    if name not in db:
        return f"Speaker '{name}' not found in enrolled voiceprints."
    emb_new = _embed_from_audio(audio)
    score = _voice_similarity(db[name], emb_new)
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
            info="At 0.97, about 8% of different-speaker pairs are wrongly accepted "
            "and 22% of same-speaker pairs are wrongly rejected (validation set).",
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
        threshold = gr.Slider(0.0, 1.0, value=DEFAULT_THRESHOLD, step=0.01, label="Decision threshold")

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

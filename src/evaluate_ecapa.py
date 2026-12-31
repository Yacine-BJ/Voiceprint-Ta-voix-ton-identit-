"""Score the pretrained ECAPA-TDNN on the same validation pairs and calculate the app's threshold.

The model is not trained here. The threshold comes from the 2,000 validation pairs
(the EER point) and is then checked on the 6,000 training pairs: ECAPA-TDNN has
never seen them and they play no part in choosing the threshold.
The committed outputs hold aggregate numbers only: no audio, no embeddings, no speaker ids.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.compare_baselines import P_TARGET, plot_roc, speaker_balanced_weights, weighted_eer
from src.embeddings import MODEL_ID, MODEL_REVISION, SAMPLE_RATE, embed
from src.evaluation import compute_eer, compute_mindcf

NAME = "ECAPA-TDNN (pretrained)"
PAIR_IDS = ["utterance_id_a", "utterance_id_b"]


def load_app_like(path: str) -> tuple[np.ndarray, int]:
    """The clip as the demo app receives it: 16-bit integers at the file's own sample rate."""
    audio, sr = librosa.load(path, sr=None, mono=True)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16), sr


def embed_clips(records: pd.DataFrame, ids: np.ndarray, app_input: bool = False) -> dict[int, np.ndarray]:
    paths = records.set_index("utterance_id").loc[ids, "audio_path"].tolist()
    load = load_app_like if app_input else lambda path: librosa.load(path, sr=SAMPLE_RATE, mono=True)
    embeddings = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(ids), 256):  # small groups, to keep little audio in memory
            clips = pool.map(load, paths[start : start + 256])
            for i, (audio, sr) in zip(ids[start : start + 256].tolist(), clips):
                embeddings[i] = embed(audio, sr)
    return embeddings


def score_pairs(pairs: pd.DataFrame, embeddings: dict[int, np.ndarray]) -> np.ndarray:
    return np.array([embeddings[a] @ embeddings[b] for a, b in pairs[PAIR_IDS].to_numpy()])


def error_rates(pairs: pd.DataFrame, score: np.ndarray, threshold: float) -> dict[str, float]:
    same = (pairs["label"] == 1).to_numpy()
    return {
        "pairs": len(pairs),
        "different_speakers_accepted": round(float((score[~same] >= threshold).mean()), 4),
        "same_speaker_rejected": round(float((score[same] < threshold).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score ECAPA-TDNN and calculate the decision threshold.")
    parser.add_argument("--records", type=Path, default=Path("data/processed/records.csv"))
    parser.add_argument("--pairs", type=Path, default=Path("data/processed/pairs.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    records = pd.read_csv(args.records)
    pairs = pd.read_csv(args.pairs)
    val = pairs[pairs["split"] == "val"].reset_index(drop=True)
    train = pairs[pairs["split"] == "train"].reset_index(drop=True)
    speakers = records.set_index("utterance_id")["client_id"]
    y = val["label"].to_numpy()

    score = score_pairs(val, embed_clips(records, np.unique(val[PAIR_IDS])))
    eer, threshold = compute_eer(y, score)
    metrics = pd.DataFrame(
        [
            {
                "approach": NAME,
                "eer": eer,
                "eer_threshold": threshold,
                "min_dcf_norm": compute_mindcf(y, score, p_target=P_TARGET)[0] / P_TARGET,
                "roc_auc": roc_auc_score(y, score),
                "eer_speaker_balanced": weighted_eer(y, score, speaker_balanced_weights(val, speakers)),
            }
        ]
    )

    app_threshold = round(threshold, 2)  # the slider in the app moves by 0.01
    app_score = score_pairs(val, embed_clips(records, np.unique(val[PAIR_IDS]), app_input=True))
    train_score = score_pairs(train, embed_clips(records, np.unique(train[PAIR_IDS])))
    decision = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "threshold": app_threshold,
        "method": "EER point on the validation pairs, rounded to 0.01",
        "validation": error_rates(val, score, app_threshold),
        "validation_app_input": error_rates(val, app_score, app_threshold),
        "check_on_training_pairs": error_rates(train, train_score, app_threshold),
    }

    output_dir = args.results_dir / "ecapa_tdnn"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "threshold.json").write_text(json.dumps(decision, indent=2) + "\n")
    fpr, tpr, thresholds = roc_curve(y, score)
    curve = pd.DataFrame({"approach": NAME, "fpr": fpr, "tpr": tpr, "threshold": thresholds})
    curve.round(6).to_csv(output_dir / "roc_curve.csv", index=False)

    # Draw it next to the curves saved by the other approaches.
    baselines, network = args.results_dir / "baselines", args.results_dir / "small_network"
    table = pd.concat([pd.read_csv(baselines / "metrics.csv"), pd.read_csv(network / "metrics.csv"), metrics])
    curves = pd.concat([pd.read_csv(baselines / "roc_curves.csv"), pd.read_csv(network / "roc_curve.csv"), curve])
    plot_roc(curves, table, len(y), output_dir / "roc.png")

    print(table.round(4).to_string(index=False))
    print(json.dumps(decision, indent=2))
    print(f"largest score change with app-like input: {np.abs(app_score - score).max():.4f}")
    print(f"EER on the training pairs: {compute_eer(train['label'].to_numpy(), train_score)[0]:.2%}")
    for label, name in [(1, "same"), (0, "different")]:
        print(name, np.percentile(score[y == label], [0, 1, 5, 50, 95, 99, 100]).round(3))


if __name__ == "__main__":
    main()

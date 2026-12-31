"""Score every classical baseline on the same validation pairs and save the results.

Models are trained on the split=train pairs only. The committed outputs hold
aggregate numbers only: no audio, no voice features, no speaker ids.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation import compute_eer, compute_mindcf
from src.features import cosine_similarity, extract_mfcc_stats

SAMPLE_RATE = 16000
P_TARGET = 0.01

# Label -> line color, in table order.
COLORS = {
    "Cosine, all MFCC stats": "#257de0",
    "Cosine, without loudness (c0 mean)": "#f47230",
    "Logistic regression": "#00b894",
    "SVM (RBF)": "#6a4ce2",
    "Small PyTorch network": "#d94f8a",
    "ECAPA-TDNN (pretrained)": "#191919",
}


def _extract(path: str) -> np.ndarray:
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return extract_mfcc_stats(audio, sr)


def load_features(records: pd.DataFrame, ids: np.ndarray, cache_path: Path) -> dict[int, np.ndarray]:
    """MFCC statistics per utterance, cached locally (data/processed is git-ignored)."""
    names = records.set_index("utterance_id").loc[ids, "file_name"].to_numpy(dtype=str)
    if cache_path.exists():
        cached = np.load(cache_path)
        if np.array_equal(cached["ids"], ids) and np.array_equal(cached["names"], names):
            return dict(zip(ids.tolist(), cached["features"]))

    paths = records.set_index("utterance_id").loc[ids, "audio_path"].tolist()
    with ProcessPoolExecutor() as pool:
        features = np.stack(list(pool.map(_extract, paths, chunksize=32)))
    np.savez(cache_path, ids=ids, names=names, features=features)
    return dict(zip(ids.tolist(), features))


def pair_vectors(pairs: pd.DataFrame, features: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.stack([features[i] for i in pairs["utterance_id_a"]])
    b = np.stack([features[i] for i in pairs["utterance_id_b"]])
    return a, b


def score_baselines(train: pd.DataFrame, val: pd.DataFrame, features: dict[int, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    train_a, train_b = pair_vectors(train, features)
    val_a, val_b = pair_vectors(val, features)
    x_train, x_val = np.abs(train_a - train_b), np.abs(val_a - val_b)
    y_train = train["label"].to_numpy()

    # Same settings as src/verification.py.
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced"))
    svm = CalibratedClassifierCV(
        make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", random_state=seed),
        ),
        method="sigmoid",
        cv=3,
    )
    logistic.fit(x_train, y_train)
    svm.fit(x_train, y_train)

    return {
        "Cosine, all MFCC stats": np.array([cosine_similarity(a, b) for a, b in zip(val_a, val_b)]),
        "Cosine, without loudness (c0 mean)": np.array(
            [cosine_similarity(a[1:], b[1:]) for a, b in zip(val_a, val_b)]
        ),
        "Logistic regression": logistic.predict_proba(x_val)[:, 1],
        "SVM (RBF)": svm.predict_proba(x_val)[:, 1],
    }


def speaker_balanced_weights(val: pd.DataFrame, speakers: pd.Series) -> np.ndarray:
    """Give every speaker the same total weight among the positive pairs."""
    weights = np.ones(len(val))
    positive = (val["label"] == 1).to_numpy()
    owner = val.loc[positive, "utterance_id_a"].map(speakers)
    weights[positive] = 1.0 / owner.map(owner.value_counts()).to_numpy()
    return weights


def weighted_eer(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, score, sample_weight=weights)
    idx = int(np.argmin(np.abs(1 - tpr - fpr)))
    return float((1 - tpr[idx] + fpr[idx]) / 2)


def plot_roc(curves: pd.DataFrame, table: pd.DataFrame, n_pairs: int, path: Path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(7.5, 7), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    ax.plot([0, 100], [100, 0], color=muted, lw=1, ls=":")
    ax.annotate("EER line", (62, 38), xytext=(4, 4), textcoords="offset points", color=muted, fontsize=9)
    for name, curve in curves.groupby("approach", sort=False):
        fpr, tpr = curve["fpr"], curve["tpr"]
        eer = table.loc[table["approach"] == name, "eer"].item()
        ax.plot(100 * fpr, 100 * tpr, color=COLORS[name], lw=2, label=f"{name} (EER {eer:.1%})")
        ax.plot(100 * eer, 100 * (1 - eer), "o", ms=8, color=COLORS[name], mec="#ffffff", mew=2)
    ax.set(xlim=(0, 100), ylim=(0, 100.5), aspect="equal")
    ax.set_xlabel("Different-speaker pairs wrongly accepted (%)", color=muted)
    ax.set_ylabel("Same-speaker pairs correctly accepted (%)", color=muted)
    ax.set_title(f"ROC curves on {n_pairs:,} validation pairs", color=ink, loc="left")
    ax.grid(color=grid, lw=0.8)
    ax.tick_params(colors=muted, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower right", framealpha=1, edgecolor="none", labelcolor=ink)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the classical baselines on the validation pairs.")
    parser.add_argument("--records", type=Path, default=Path("data/processed/records.csv"))
    parser.add_argument("--pairs", type=Path, default=Path("data/processed/pairs.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/baselines"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = pd.read_csv(args.records)
    pairs = pd.read_csv(args.pairs)
    train = pairs[pairs["split"] == "train"].reset_index(drop=True)
    val = pairs[pairs["split"] == "val"].reset_index(drop=True)
    pair_ids = ["utterance_id_a", "utterance_id_b"]
    speakers = records.set_index("utterance_id")["client_id"]

    train_speakers = set(speakers.loc[np.unique(train[pair_ids])])
    val_speakers = set(speakers.loc[np.unique(val[pair_ids])])
    if train_speakers & val_speakers:
        raise RuntimeError("Some speakers appear in both train and validation pairs.")

    features = load_features(records, np.unique(pairs[pair_ids]), args.pairs.parent / "mfcc_stats_cache.npz")
    scores = score_baselines(train, val, features, args.seed)

    y = val["label"].to_numpy()
    weights = speaker_balanced_weights(val, speakers)
    rows = []
    for name, score in scores.items():
        eer, threshold = compute_eer(y, score)
        min_dcf, _ = compute_mindcf(y, score, p_target=P_TARGET)
        rows.append(
            {
                "approach": name,
                "eer": eer,
                "eer_threshold": threshold,
                # Divided by the cost of rejecting everyone, so 1.0 means "no better than that".
                "min_dcf_norm": min_dcf / P_TARGET,
                "roc_auc": roc_auc_score(y, score),
                "eer_speaker_balanced": weighted_eer(y, score, weights),
            }
        )
    table = pd.DataFrame(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.output_dir / "metrics.csv", index=False)
    curves = []
    for name, score in scores.items():
        fpr, tpr, thresholds = roc_curve(y, score)
        curves.append(pd.DataFrame({"approach": name, "fpr": fpr, "tpr": tpr, "threshold": thresholds}))
    curves = pd.concat(curves)
    curves.round(6).to_csv(args.output_dir / "roc_curves.csv", index=False)
    plot_roc(curves, table, len(y), args.output_dir / "roc.png")

    owners = val.loc[val["label"] == 1, "utterance_id_a"].map(speakers).value_counts(normalize=True)
    print(table.round(4).to_string(index=False))
    print(f"train: {len(train)} pairs, {len(train_speakers)} speakers")
    print(f"val: {len(val)} pairs, {int(y.sum())} positive, {len(val_speakers)} speakers")
    print(f"val positives: {len(owners)} speakers, top 1 = {owners.iloc[0]:.1%}, top 5 = {owners.iloc[:5].sum():.1%}")


if __name__ == "__main__":
    main()

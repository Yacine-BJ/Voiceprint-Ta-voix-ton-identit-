from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.evaluation import compute_eer, compute_mindcf
from src.features import cosine_similarity, extract_mfcc_stats


def _load_audio_map(records: pd.DataFrame) -> dict[int, tuple[np.ndarray, int]]:
    out: dict[int, tuple[np.ndarray, int]] = {}
    for row in records.itertuples(index=False):
        y, sr = librosa.load(Path(row.audio_path), sr=16000, mono=True)
        out[int(row.utterance_id)] = (np.asarray(y, dtype=np.float32), int(sr))
    return out


def _build_pair_features(pairs: pd.DataFrame, feat_map: dict[int, np.ndarray]) -> np.ndarray:
    return np.array(
        [
            np.abs(feat_map[int(a)] - feat_map[int(b)])
            for a, b in pairs[["utterance_id_a", "utterance_id_b"]].to_numpy()
        ]
    )


def run(records_path: str, pairs_path: str, metric: str = "svm") -> None:
    records = pd.read_csv(records_path)
    pairs = pd.read_csv(pairs_path)

    train_pairs = pairs[pairs["split"] == "train"].copy()
    val_pairs = pairs[pairs["split"] == "val"].copy()
    if train_pairs.empty or val_pairs.empty:
        raise RuntimeError("pairs.csv must contain both split=train and split=val rows.")

    train_ids = set(train_pairs["utterance_id_a"].astype(int)) | set(train_pairs["utterance_id_b"].astype(int))
    val_ids = set(val_pairs["utterance_id_a"].astype(int)) | set(val_pairs["utterance_id_b"].astype(int))
    used_ids = train_ids | val_ids
    used_records = records[records["utterance_id"].isin(used_ids)].copy()
    audio_map = _load_audio_map(used_records)

    feat_map = {}
    for sid in used_ids:
        x, sr = audio_map[sid]
        feat_map[sid] = extract_mfcc_stats(x, sr)

    if metric == "cosine":
        val_score = np.array(
            [
                cosine_similarity(feat_map[int(a)], feat_map[int(b)])
                for a, b in val_pairs[["utterance_id_a", "utterance_id_b"]].to_numpy()
            ]
        )
    elif metric in {"logistic", "svm"}:
        X_train = _build_pair_features(train_pairs, feat_map)
        y_train = train_pairs["label"].to_numpy().astype(int)
        X_val = _build_pair_features(val_pairs, feat_map)

        if metric == "logistic":
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1500, class_weight="balanced"),
            )
            clf.fit(X_train, y_train)
            val_score = clf.predict_proba(X_val)[:, 1]
        else:
            base = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced"),
            )
            calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            calibrated.fit(X_train, y_train)
            val_score = calibrated.predict_proba(X_val)[:, 1]
    else:
        raise ValueError("metric must be one of: cosine, logistic, svm")

    y_true = val_pairs["label"].to_numpy().astype(int)
    eer, eer_thr = compute_eer(y_true, val_score)
    mindcf, dcf_thr = compute_mindcf(y_true, val_score)

    print(f"metric={metric}")
    print(f"train_pairs={len(train_pairs)}")
    print(f"val_pairs={len(val_pairs)}")
    print(f"val_positive={(y_true == 1).sum()} val_negative={(y_true == 0).sum()}")
    print(f"EER={eer:.4f} at threshold={eer_thr:.4f}")
    print(f"minDCF={mindcf:.4f} at threshold={dcf_thr:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explainable speaker verification baseline.")
    parser.add_argument("--records", default="../data/processed/records.csv")
    parser.add_argument("--pairs", default="../data/processed/pairs.csv")
    parser.add_argument("--metric", choices=["cosine", "logistic", "svm"], default="svm")
    args = parser.parse_args()
    run(args.records, args.pairs, args.metric)


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


def _load_manifest(raw_dir: Path) -> pd.DataFrame:
    manifest_path = raw_dir / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    df = pd.read_csv(manifest_path)
    required_cols = {"file_name", "client_id", "file_size_bytes"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    df = df[df["client_id"].notna() & (df["client_id"] != "unknown")].copy()
    df["audio_path"] = df["file_name"].apply(lambda x: str((raw_dir / x).resolve()))
    df = df[df["audio_path"].apply(lambda p: Path(p).exists())].copy()
    if df.empty:
        raise RuntimeError("No valid audio files found in manifest.")
    return df


def _estimate_duration_seconds(audio_path: Path) -> float:
    return float(librosa.get_duration(path=str(audio_path)))


def build_records(raw_dir: Path, min_duration_sec: float = 0.7) -> pd.DataFrame:
    df = _load_manifest(raw_dir)

    durations = []
    for p in df["audio_path"].tolist():
        durations.append(_estimate_duration_seconds(Path(p)))

    df["duration_sec"] = durations
    df = df[df["duration_sec"] >= min_duration_sec].copy()
    df["recording_bucket"] = pd.cut(
        df["duration_sec"],
        bins=[0.0, 2.0, 4.0, 8.0, np.inf],
        labels=["short", "medium", "long", "very_long"],
        right=False,
    ).astype(str)

    df["utterance_id"] = np.arange(len(df), dtype=int)
    cols = [
        "utterance_id",
        "file_name",
        "audio_path",
        "client_id",
        "file_size_bytes",
        "duration_sec",
        "recording_bucket",
    ]
    return df[cols].reset_index(drop=True)


def split_speakers(records: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    speaker_counts = records.groupby("client_id")["utterance_id"].count().sort_values(ascending=False)
    eligible_speakers = speaker_counts[speaker_counts >= 2].index.to_numpy()
    if len(eligible_speakers) < 2:
        raise RuntimeError("Need at least 2 speakers with >=2 utterances for split and pair generation.")

    rng = np.random.default_rng(seed)
    shuffled = eligible_speakers.copy()
    rng.shuffle(shuffled)

    n_train = int(max(1, min(len(shuffled) - 1, round(len(shuffled) * train_ratio))))
    train_speakers = set(shuffled[:n_train].tolist())
    val_speakers = set(shuffled[n_train:].tolist())

    train_records = records[records["client_id"].isin(train_speakers)].copy()
    val_records = records[records["client_id"].isin(val_speakers)].copy()
    return train_records, val_records


def _sample_positive_pairs(records: pd.DataFrame, max_pairs: int, rng: np.random.Generator) -> pd.DataFrame:
    pairs = []
    for speaker, grp in records.groupby("client_id"):
        utt = grp["utterance_id"].to_numpy(dtype=int)
        if len(utt) < 2:
            continue
        for i in range(len(utt)):
            for j in range(i + 1, len(utt)):
                pairs.append((int(utt[i]), int(utt[j]), 1))

    if not pairs:
        return pd.DataFrame(columns=["utterance_id_a", "utterance_id_b", "label"])

    pairs = np.array(pairs, dtype=object)
    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = pairs[idx]

    return pd.DataFrame(pairs, columns=["utterance_id_a", "utterance_id_b", "label"])


def _sample_negative_pairs(records: pd.DataFrame, max_pairs: int, rng: np.random.Generator) -> pd.DataFrame:
    by_speaker = {spk: grp["utterance_id"].to_numpy(dtype=int) for spk, grp in records.groupby("client_id") if len(grp) > 0}
    speakers = list(by_speaker.keys())
    if len(speakers) < 2:
        return pd.DataFrame(columns=["utterance_id_a", "utterance_id_b", "label"])

    pairs = set()
    attempts = 0
    max_attempts = max_pairs * 20
    while len(pairs) < max_pairs and attempts < max_attempts:
        s1, s2 = rng.choice(speakers, size=2, replace=False)
        u1 = int(rng.choice(by_speaker[s1]))
        u2 = int(rng.choice(by_speaker[s2]))
        a, b = (u1, u2) if u1 <= u2 else (u2, u1)
        pairs.add((a, b, 0))
        attempts += 1

    return pd.DataFrame(list(pairs), columns=["utterance_id_a", "utterance_id_b", "label"])


def build_pairs(records: pd.DataFrame, split_name: str, max_pairs: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    positive = _sample_positive_pairs(records, max_pairs=max_pairs // 2, rng=rng)
    negative = _sample_negative_pairs(records, max_pairs=max_pairs // 2, rng=rng)
    pairs = pd.concat([positive, negative], ignore_index=True)
    if pairs.empty:
        raise RuntimeError(f"No pairs generated for split={split_name}.")

    pairs["split"] = split_name
    pairs = pairs.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return pairs


def build_dataset(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float,
    max_pairs_train: int,
    max_pairs_val: int,
    min_duration_sec: float,
    seed: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = build_records(raw_dir=raw_dir, min_duration_sec=min_duration_sec)
    train_records, val_records = split_speakers(records=records, train_ratio=train_ratio, seed=seed)

    train_pairs = build_pairs(train_records, split_name="train", max_pairs=max_pairs_train, seed=seed)
    val_pairs = build_pairs(val_records, split_name="val", max_pairs=max_pairs_val, seed=seed + 1)

    records_path = output_dir / "records.csv"
    pairs_path = output_dir / "pairs.csv"
    speaker_stats_path = output_dir / "speaker_stats.csv"
    split_stats_path = output_dir / "split_stats.csv"

    records.to_csv(records_path, index=False)
    pd.concat([train_pairs, val_pairs], ignore_index=True).to_csv(pairs_path, index=False)

    speaker_stats = records.groupby("client_id").agg(
        n_utterances=("utterance_id", "count"),
        total_duration_sec=("duration_sec", "sum"),
        mean_duration_sec=("duration_sec", "mean"),
    ).reset_index()
    speaker_stats.to_csv(speaker_stats_path, index=False)

    split_stats = pd.DataFrame(
        [
            {
                "split": "train",
                "n_speakers": train_records["client_id"].nunique(),
                "n_utterances": len(train_records),
                "duration_sec_total": float(train_records["duration_sec"].sum()),
                "duration_sec_mean": float(train_records["duration_sec"].mean()),
                "n_positive_pairs": int((train_pairs["label"] == 1).sum()),
                "n_negative_pairs": int((train_pairs["label"] == 0).sum()),
            },
            {
                "split": "val",
                "n_speakers": val_records["client_id"].nunique(),
                "n_utterances": len(val_records),
                "duration_sec_total": float(val_records["duration_sec"].sum()),
                "duration_sec_mean": float(val_records["duration_sec"].mean()),
                "n_positive_pairs": int((val_pairs["label"] == 1).sum()),
                "n_negative_pairs": int((val_pairs["label"] == 0).sum()),
            },
        ]
    )
    split_stats.to_csv(split_stats_path, index=False)

    print(f"Saved records: {records_path}")
    print(f"Saved pairs: {pairs_path}")
    print(f"Saved speaker stats: {speaker_stats_path}")
    print(f"Saved split stats: {split_stats_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare speaker-disjoint data splits and pairs from local Common Voice subset.")
    parser.add_argument("--raw-dir", default="../data/raw")
    parser.add_argument("--output-dir", default="../data/processed")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--max-pairs-train", type=int, default=6000)
    parser.add_argument("--max-pairs-val", type=int, default=2000)
    parser.add_argument("--min-duration-sec", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_dataset(
        raw_dir=Path(args.raw_dir),
        output_dir=Path(args.output_dir),
        train_ratio=args.train_ratio,
        max_pairs_train=args.max_pairs_train,
        max_pairs_val=args.max_pairs_val,
        min_duration_sec=args.min_duration_sec,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
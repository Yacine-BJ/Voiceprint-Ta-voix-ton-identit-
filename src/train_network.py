"""Train the small PyTorch network and score it on the same validation pairs as the baselines.

- Training: clips of the training speakers only. The network learns to name the speaker.
- 10% of the training speakers are held out as "development" speakers. They choose
  the best epoch, so the validation pairs are scored only once, at the end.
- The committed outputs hold aggregate numbers only: no audio, no embeddings, no speaker ids.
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
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

from src.compare_baselines import COLORS, P_TARGET, plot_roc, speaker_balanced_weights, weighted_eer
from src.evaluation import compute_eer, compute_mindcf
from src.preprocessing import build_pairs
from src.small_network import SAMPLE_RATE, SmallSpeakerNet, SpeakerClassifier, extract_logmel

NAME = "Small PyTorch network"
CROP_FRAMES = 200  # 2 seconds
MAX_FRAMES = 1000  # clips longer than 10 seconds are cut
PAIR_IDS = ["utterance_id_a", "utterance_id_b"]


def _extract(path: str) -> np.ndarray:
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=MAX_FRAMES / 100)
    return extract_logmel(audio)


def load_logmels(records: pd.DataFrame, cache_path: Path) -> dict[int, np.ndarray]:
    """Spectrogram per utterance, cached locally (data/processed is git-ignored)."""
    ids = records["utterance_id"].to_numpy()
    names = records["file_name"].to_numpy(dtype=str)
    if cache_path.exists():
        cached = np.load(cache_path)
        if np.array_equal(cached["ids"], ids) and np.array_equal(cached["names"], names):
            return dict(zip(ids.tolist(), np.split(cached["frames"], cached["cuts"], axis=1)))

    with ProcessPoolExecutor(max_workers=8) as pool:
        logmels = list(pool.map(_extract, records["audio_path"], chunksize=32))
    cuts = np.cumsum([m.shape[1] for m in logmels])[:-1]
    np.savez(cache_path, ids=ids, names=names, frames=np.concatenate(logmels, axis=1), cuts=cuts)
    return dict(zip(ids.tolist(), logmels))


def random_crop(logmel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if logmel.shape[1] < CROP_FRAMES:  # repeat short clips
        logmel = np.tile(logmel, (1, CROP_FRAMES // logmel.shape[1] + 1))
    start = rng.integers(logmel.shape[1] - CROP_FRAMES + 1)
    return logmel[:, start : start + CROP_FRAMES]


def score_pairs(network: SmallSpeakerNet, pairs: pd.DataFrame, logmels: dict[int, np.ndarray], device: str) -> np.ndarray:
    """Cosine similarity between the embeddings of the two whole clips of each pair."""
    network.eval()
    embeddings = {}
    with torch.no_grad():
        for i in np.unique(pairs[PAIR_IDS]).tolist():
            clip = torch.from_numpy(logmels[i]).unsqueeze(0).to(device)
            embeddings[i] = nn.functional.normalize(network(clip), dim=1)[0].cpu().numpy()
    return np.array([embeddings[a] @ embeddings[b] for a, b in pairs[PAIR_IDS].to_numpy()])


def train(
    train_records: pd.DataFrame,
    dev_pairs: pd.DataFrame,
    logmels: dict[int, np.ndarray],
    epochs: int,
    seed: int,
    device: str,
) -> tuple[SmallSpeakerNet, pd.DataFrame]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = train_records["utterance_id"].to_numpy()
    labels, speakers = pd.factorize(train_records["client_id"])

    network = SmallSpeakerNet()
    model = SpeakerClassifier(network, len(speakers)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()

    history, best_eer, best_weights = [], 1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(ids))
        total_loss = correct = seen = 0
        for start in range(0, len(order) - 1, 64):
            batch = order[start : start + 64]
            if len(batch) < 2:  # batch normalization needs two clips
                continue
            x = torch.from_numpy(np.stack([random_crop(logmels[i], rng) for i in ids[batch]])).to(device)
            y = torch.from_numpy(labels[batch]).to(device)
            logits = model(x)
            loss = loss_function(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
            correct += (logits.argmax(dim=1) == y).sum().item()
            seen += len(batch)

        dev_eer, _ = compute_eer(dev_pairs["label"].to_numpy(), score_pairs(network, dev_pairs, logmels, device))
        history.append(
            {"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen, "dev_eer": dev_eer}
        )
        print(f"epoch {epoch:2d}  loss {total_loss / seen:.3f}  accuracy {correct / seen:.1%}  dev EER {dev_eer:.1%}", flush=True)
        if dev_eer < best_eer:
            best_eer = dev_eer
            best_weights = {k: v.detach().clone() for k, v in network.state_dict().items()}

    network.load_state_dict(best_weights)
    return network, pd.DataFrame(history)


def plot_training(history: pd.DataFrame, path: Path) -> None:
    ink, muted, grid, color = "#191919", "#666666", "#e7e7e7", COLORS[NAME]
    best = history.loc[history["dev_eer"].idxmin()]
    panels = [
        ("train_loss", 1, "Training loss"),
        ("train_accuracy", 100, "Training speakers named correctly (%)"),
        ("dev_eer", 100, "EER on held-out training speakers (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor="#ffffff")
    for ax, (column, scale, title) in zip(axes, panels):
        ax.axvline(best["epoch"], color=muted, lw=1, ls=":")
        ax.plot(history["epoch"], scale * history[column], color=color, lw=2)
        ax.plot(best["epoch"], scale * best[column], "o", ms=8, color=color, mec="#ffffff", mew=2)
        ax.set_title(title, color=ink, loc="left", fontsize=11)
        ax.set_xlabel("Epoch", color=muted)
        ax.set_ylim(bottom=0)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=muted, length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle(f"Training curves (dotted line: epoch {best['epoch']:.0f}, the one kept)", color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the small PyTorch network and compare it with the baselines.")
    parser.add_argument("--records", type=Path, default=Path("data/processed/records.csv"))
    parser.add_argument("--pairs", type=Path, default=Path("data/processed/pairs.csv"))
    parser.add_argument("--baselines-dir", type=Path, default=Path("results/baselines"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/small_network"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/small_network.pt"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-clips-per-speaker", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = pd.read_csv(args.records)
    pairs = pd.read_csv(args.pairs)
    val = pairs[pairs["split"] == "val"].reset_index(drop=True)
    speakers = records.set_index("utterance_id")["client_id"]
    train_speakers = np.unique(speakers.loc[np.unique(pairs.loc[pairs["split"] == "train", PAIR_IDS])])
    val_speakers = np.unique(speakers.loc[np.unique(val[PAIR_IDS])])
    if set(train_speakers) & set(val_speakers):
        raise RuntimeError("Some speakers appear in both train and validation pairs.")

    # Hold out 10% of the training speakers, and cap the clips of very frequent speakers.
    shuffled = np.random.default_rng(args.seed).permutation(train_speakers)
    n_dev = len(shuffled) // 10
    capped = records.sample(frac=1.0, random_state=args.seed).groupby("client_id").head(args.max_clips_per_speaker)
    dev_records = capped[capped["client_id"].isin(shuffled[:n_dev])]
    train_records = capped[capped["client_id"].isin(shuffled[n_dev:])]
    dev_pairs = build_pairs(dev_records, split_name="dev", max_pairs=2000, seed=args.seed)
    dev_pairs = dev_pairs.astype({"utterance_id_a": int, "utterance_id_b": int, "label": int})

    needed = set(train_records["utterance_id"]) | set(np.unique(dev_pairs[PAIR_IDS])) | set(np.unique(val[PAIR_IDS]))
    logmels = load_logmels(
        records[records["utterance_id"].isin(needed)], args.pairs.parent / "logmel_cache.npz"
    )

    print(f"device: {device}")
    print(f"train: {len(train_records)} clips, {train_records['client_id'].nunique()} speakers")
    print(f"dev: {len(dev_pairs)} pairs, {dev_records['client_id'].nunique()} speakers")
    network, history = train(train_records, dev_pairs, logmels, args.epochs, args.seed, device)
    print(f"network parameters: {sum(p.numel() for p in network.parameters()):,}")

    y = val["label"].to_numpy()
    score = score_pairs(network, val, logmels, device)
    eer, threshold = compute_eer(y, score)
    row = {
        "approach": NAME,
        "eer": eer,
        "eer_threshold": threshold,
        "min_dcf_norm": compute_mindcf(y, score, p_target=P_TARGET)[0] / P_TARGET,
        "roc_auc": roc_auc_score(y, score),
        "eer_speaker_balanced": weighted_eer(y, score, speaker_balanced_weights(val, speakers)),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), args.checkpoint)
    history.round(4).to_csv(args.output_dir / "training_history.csv", index=False)
    plot_training(history, args.output_dir / "training_curves.png")

    metrics = pd.DataFrame([row])
    metrics.round(4).to_csv(args.output_dir / "metrics.csv", index=False)
    fpr, tpr, thresholds = roc_curve(y, score)
    curve = pd.DataFrame({"approach": NAME, "fpr": fpr, "tpr": tpr, "threshold": thresholds})
    curve.round(6).to_csv(args.output_dir / "roc_curve.csv", index=False)

    # Draw it next to the saved baseline curves.
    table = pd.concat([pd.read_csv(args.baselines_dir / "metrics.csv"), metrics], ignore_index=True)
    curves = pd.concat([pd.read_csv(args.baselines_dir / "roc_curves.csv"), curve], ignore_index=True)
    plot_roc(curves, table, len(y), args.output_dir / "roc.png")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

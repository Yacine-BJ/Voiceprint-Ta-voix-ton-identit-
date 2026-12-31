# Voiceprint

<img src="docs/assets/banner.svg" alt="Voiceprint: are two voice recordings from the same person?" width="100%">

This project estimates whether two voice recordings come from the same person. It
compares classical audio features, a small PyTorch network and a pretrained model
on the same pairs of clips, and includes an app to try it.

**Best result:** the pretrained ECAPA-TDNN model has an equal error rate (EER) of
**1.9%** on 2,000 validation pairs. On 6,000 other pairs, used as a check, it is 4.0%.

> This demo is not a secure authentication system.

## How the app decides

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Two clips become ECAPA-TDNN embeddings, whose similarity is compared with a threshold" width="100%">
</picture>

## Results

Every approach is scored on the same 2,000 validation pairs (1,000 same-speaker,
1,000 different-speaker). No speaker appears in both training and validation.
Lower is better for EER and minDCF, higher is better for ROC AUC.

| Approach | EER | minDCF (normalized) | ROC AUC |
|---|---|---|---|
| Cosine, all MFCC statistics | 18.4% | 0.889 | 0.899 |
| Cosine, without loudness | 15.6% | 0.906 | 0.926 |
| Logistic regression | 13.9% | 0.789 | 0.940 |
| SVM (RBF) | 13.2% | 0.787 | 0.944 |
| Small PyTorch network | 8.1% | 0.443 | 0.974 |
| **ECAPA-TDNN (pretrained)** | **1.9%** | **0.136** | **0.992** |

### All approaches

![ROC curves of all six approaches](results/ecapa_tdnn/roc.png)

A curve closer to the top left corner is better. The dots mark the EER of each approach.
Model source, licence and limits: [ECAPA-TDNN results](results/ecapa_tdnn/README.md).

### Small PyTorch network

![Training curves of the PyTorch network](results/small_network/training_curves.png)

Most of the progress on held-out speakers happens in the first 15 epochs. Two more
training runs gave an EER of 7.9% and 10.1%, so differences of about 2 points between
networks can be chance.

![ROC curves of the PyTorch network and the baselines](results/small_network/roc.png)

Architecture and training details: [PyTorch network results](results/small_network/README.md).
Metric definitions and baselines: [baseline comparison](results/baselines/README.md).

### Limits

- The same-speaker validation pairs come from only 75 speakers, and one of them supplies
  28.8% of the pairs.
- There is no separate test set yet. Thresholds are chosen on the validation pairs.
- Everything was measured on Common Voice clips, not on live microphone recordings.

## Data

The clips are a subset of about 1 GB of Common Voice Scripted Speech 27.0 (English),
downloaded from Mozilla Data Collective.

| | Clips | Speakers |
|---|---|---|
| All usable clips (0.7 seconds or longer) | 30,225 | 1,655 |
| Training split | 24,719 | 1,302 |
| Validation split | 5,479 | 326 |

The clips last 37 hours in total, 4.4 seconds on average. Speakers with a single clip
are in neither split, because they cannot form a same-speaker pair.

Audio, speaker ids, voiceprints and model weights are not in this repository. Voiceprints
are sensitive biometric data: the app stores them only on your computer, when you choose
to enroll, and can delete them.

## Quick start

Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Try the app

```bash
python app.py
```

The app needs no dataset. The first comparison downloads the ECAPA-TDNN model (about 90 MB) to `models/`.

- **Compare two clips**: add one clip on each side. The app shows a similarity score and
  says whether it is the same person. Nothing is saved.
- **Enrolled speakers**: enroll, verify and delete a stored voiceprint.

The default threshold, 0.29, is calculated from the validation pairs:

| Pairs | Different speakers accepted | Same speaker rejected |
|---|---|---|
| 2,000 validation pairs (used to choose it) | 1.5% | 2.4% |
| 6,000 training pairs (check) | 2.5% | 5.1% |

ECAPA-TDNN never learned from the training pairs, so they are a fair check.
Voiceprints enrolled with an older version of the app must be enrolled again.

## Reproduce the results

**1. Download the data.** Put your Mozilla Data Collective API key in a `.env` file as
`MOZILLA_API_KEY=...`, then run the command below. It first deletes any MP3 files
and manifest already in `data/raw/`.

```bash
python -m src.extract_data
```

**2. Build the speaker splits and pairs** in `data/processed/`.

```bash
python -m src.preprocessing --raw-dir data/raw --output-dir data/processed \
  --max-pairs-train 6000 --max-pairs-val 2000 --seed 42
```

**3. Evaluate the approaches, in this order.** Each script writes its scores and charts to `results/`.

```bash
python -m src.compare_baselines
python -m src.train_network
python -m src.evaluate_ecapa
```

The last one also calculates the app's threshold. The network and ECAPA-TDNN use the GPU
when there is one.

## Repository structure

```text
.
├── app.py                     # demo app
├── requirements.txt
├── notebook/EDA_clean.ipynb   # data exploration, without outputs
├── results/                   # scores, charts and notes for each approach
└── src/
    ├── extract_data.py        # download the Common Voice subset
    ├── preprocessing.py       # speaker splits and pairs
    ├── features.py            # MFCC statistics
    ├── evaluation.py          # EER and minDCF
    ├── verification.py        # run one baseline at a time
    ├── compare_baselines.py   # all baselines, table and ROC curves
    ├── small_network.py       # the PyTorch network
    ├── train_network.py       # its training and evaluation
    ├── embeddings.py          # ECAPA-TDNN embeddings, used by the app
    └── evaluate_ecapa.py      # ECAPA-TDNN evaluation and app threshold
```

## Still to do

- Metric learning (contrastive or triplet loss) on a light model
- Robustness study: clip duration, noise, microphones
- Ablation study and analysis of failure cases
- Corpus sheet: source, access, licence, volume, composition and limits
- Test of the app with live microphone recordings

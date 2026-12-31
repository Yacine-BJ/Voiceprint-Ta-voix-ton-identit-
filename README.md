# Voiceprint — Your Voice, Your Identity

Starter repository for speaker verification ("same speaker or not") using:
- **Local Common Voice subset** extracted to `data/raw` with `dataset_manifest.csv`
- **Explainable baseline** (MFCC + cosine similarity / logistic regression / SVM)
- **Core metrics** (EER, minDCF, ROC)
- **Demo app skeleton** (enroll → verify → delete voiceprint)

---

## 1) Project scope (3-week plan)

### Week 1 — Data + classical baseline
- Stream a limited sample from VoxCeleb2 (no full download).
- Build positive and negative pairs from speaker IDs.
- Extract MFCC/acoustic features.
- Train baseline verifier and compute EER.

### Week 2 — Modern embeddings
- Add a pre-trained embedding backend (ECAPA-TDNN via SpeechBrain or similar).
- Compare baseline vs pre-trained embeddings on identical pair splits.
- Add a lightweight metric-learning experiment (contrastive/triplet).

### Week 3 — Robustness + demo
- Evaluate impact of duration/noise/mic conditions.
- Calibrate threshold and report failure cases.
- Finalize interactive app and reproducibility documentation.

---

## 2) Ethical and legal checklist

- Document dataset source, license, and usage terms.
- Keep train/validation/test speaker-disjoint to avoid leakage.
- Treat voiceprints as sensitive biometric data.
- Provide opt-in enrollment and deletion in the demo.
- Do **not** redistribute audio unless license permits it.

---

## 3) Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Build speaker-disjoint splits and verification pairs

```bash
.venv/bin/python -m src.preprocessing \
  --raw-dir data/raw \
  --output-dir data/processed \
  --train-ratio 0.8 \
  --max-pairs-train 6000 \
  --max-pairs-val 2000 \
  --min-duration-sec 0.7 \
  --seed 42
```

Outputs:
- `data/processed/records.csv` (utterance metadata with `client_id`, duration and file path)
- `data/processed/pairs.csv` (positive/negative pairs with `split=train|val`)
- `data/processed/speaker_stats.csv` (speaker imbalance summary)
- `data/processed/split_stats.csv` (split-level duration/pair stats)

Pair protocol:
- **Positive pairs**: same `client_id`
- **Negative pairs**: different `client_id`
- **Leakage control**: speakers are disjoint between train and validation
- **Condition proxy**: duration buckets (`short`, `medium`, `long`, `very_long`) exported in `records.csv`

### Optional: download a few real clips for app testing

```bash
python -m src.download_samples \
  --max-clips 20 \
  --max-scan-samples 50000 \
  --output-dir data/raw/test_clips
```

Outputs:
- WAV files in `data/raw/test_clips/`
- `data/raw/test_clips/downloaded_samples.csv` (clip path + speaker metadata)

### Train and evaluate baseline

```bash
.venv/bin/python -m src.verification \
  --records data/processed/records.csv \
  --pairs data/processed/pairs.csv \
  --metric svm
```

Optional logistic model:

```bash
.venv/bin/python -m src.verification \
  --records data/processed/records.csv \
  --pairs data/processed/pairs.csv \
  --metric logistic
```

Optional cosine baseline:

```bash
.venv/bin/python -m src.verification \
  --records data/processed/records.csv \
  --pairs data/processed/pairs.csv \
  --metric cosine
```

### Train and evaluate the small PyTorch network

```bash
.venv/bin/python -m src.train_network
```

It is scored on the same validation pairs. Results: [comparison table](results/baselines/README.md), [network and training curves](results/small_network/README.md).

### Evaluate the pretrained ECAPA-TDNN and calculate the threshold

```bash
.venv/bin/python -m src.evaluate_ecapa
```

The first run downloads the model (about 90 MB) to `models/`, which is not committed. Results, model source and licence, and how the threshold is chosen: [ECAPA-TDNN results](results/ecapa_tdnn/README.md).

### Launch demo app

```bash
python app.py
```

- **Compare two clips**: add the first clip on the right and the second on the left; the app shows a similarity score and says whether it is the same person. Nothing is saved.
- **Enrolled speakers**: enroll, verify, and delete a stored voiceprint.

The app compares voices with the pretrained ECAPA-TDNN model. Its default threshold, 0.29, is calculated from the 2,000 validation pairs, where 1.5% of different-speaker pairs are wrongly accepted and 2.4% of same-speaker pairs are wrongly rejected. On 6,000 other pairs it makes more mistakes: 2.5% and 5.1%. Details: [ECAPA-TDNN results](results/ecapa_tdnn/README.md).

Voiceprints enrolled with an older version of the app must be enrolled again. This demo is not a secure authentication system.

---

## 4) Repository structure

```text
.
├── app.py
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
└── src/
    ├── preprocessing.py   # local manifest ingestion + split/pair generation
    ├── features.py        # MFCC/stat feature extraction
    ├── verification.py    # baseline training + evaluation run
    ├── small_network.py   # small PyTorch network
    ├── train_network.py   # network training + evaluation
    ├── evaluation.py      # EER/minDCF/ROC utilities
    ├── embeddings.py      # pretrained ECAPA-TDNN embeddings, used by the app
    └── evaluate_ecapa.py  # ECAPA-TDNN evaluation + app threshold
```

---

## 5) What to deliver in final report

- Dataset provenance + licenses + composition stats.
- Pair protocol and leakage prevention strategy.
- Comparison table: classical baseline vs neural baseline vs pre-trained embeddings.
- Ablation studies (duration/noise/normalization/thresholding).
- Validation metrics: EER, minDCF, ROC (+ failure case analysis).
- Demo flow: enroll, verify, delete.
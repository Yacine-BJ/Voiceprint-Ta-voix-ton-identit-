# Pretrained ECAPA-TDNN

ECAPA-TDNN is a neural network built to recognize speakers. It turns a clip into
192 numbers (an embedding). Two clips are compared with the cosine similarity of
their embeddings, like the small PyTorch network.

## Model used

| | |
|---|---|
| Source | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), revision `0f99f2d` |
| Licence | Apache 2.0, as stated on the model page |
| Trained on | VoxCeleb1 + VoxCeleb2 training data, by SpeechBrain |
| Published result | EER of 0.80% on the cleaned VoxCeleb1 test set |
| Our use | As it is: no training or fine-tuning on our data |

## Result

Same 2,000 validation pairs as the other approaches.

| Approach | EER | minDCF (normalized) | ROC AUC | EER, speaker-balanced |
|---|---|---|---|---|
| **ECAPA-TDNN (pretrained)** | **1.9%** | **0.136** | **0.992** | **1.8%** |
| Small PyTorch network | 8.1% | 0.443 | 0.974 | 4.2% |
| SVM (RBF) | 13.2% | 0.787 | 0.944 | 9.6% |

![ROC curves](roc.png)

## Decision threshold of the app

The threshold is **0.29**. `src/evaluate_ecapa.py` calculates it and the app reads
it from `threshold.json`, so it is never typed by hand.

- **Method**: the EER point of the 2,000 validation pairs (0.285), where wrong
  accepts and wrong rejects are about equally frequent, rounded to 0.01.
- **Check**: the threshold is then applied to the 6,000 training pairs. They are a fair
  check here because ECAPA-TDNN never learned from them and they did not choose the threshold.

| Pairs | Different speakers accepted | Same speaker rejected |
|---|---|---|
| Validation, 16 kHz (used to choose it) | 1.5% | 2.4% |
| Validation, as the app receives clips | 1.8% | 2.4% |
| Training pairs (independent check) | 2.5% | 5.1% |

The check is the more realistic estimate. The EER on those pairs is 4.0%, about
twice the validation EER. A higher threshold accepts fewer strangers but rejects
the right person more often.

## Limits

- The validation pairs have few different voices: one speaker supplies 28.8% of
  the same-speaker pairs. See `../baselines/README.md`.
- A few same-speaker pairs score near 0. They were not listened to, so it is not known whether the
  model is wrong or two people share one Common Voice account.
- Tested on Common Voice clips only, not on live microphone recordings.
- VoxCeleb is made of celebrity interviews from YouTube, so the model may work
  less well on voices or languages that are rare there. This was not measured.

## Reproduce

Needs the same `records.csv` and `pairs.csv` as the baselines, and the saved
results of the other approaches.

```bash
.venv/bin/python -m src.evaluate_ecapa
```

It uses the GPU when there is one and takes about 3 minutes on a GTX 1660 Ti.
The first run downloads the model (about 90 MB) to `models/`, which is not committed.

# Baseline comparison

Every approach is scored on the same 2,000 validation pairs (1,000 same-speaker,
1,000 different-speaker). Logistic regression and SVM learn from the 6,000
training pairs, the PyTorch network from 14,547 clips of the training speakers.
ECAPA-TDNN was trained by SpeechBrain on VoxCeleb and learns nothing from our data.
No speaker appears in both training and validation.

| Approach | EER | minDCF (normalized) | ROC AUC | EER, speaker-balanced |
|---|---|---|---|---|
| Cosine, all MFCC statistics | 18.4% | 0.889 | 0.899 | 18.1% |
| Cosine, without loudness (c0 mean) | 15.6% | 0.906 | 0.926 | 15.8% |
| Logistic regression | 13.9% | 0.789 | 0.940 | 10.5% |
| SVM (RBF) | 13.2% | 0.787 | 0.944 | 9.6% |
| [Small PyTorch network](../small_network/README.md) | 8.1% | 0.443 | 0.974 | 4.2% |
| [ECAPA-TDNN (pretrained)](../ecapa_tdnn/README.md) | **1.9%** | **0.136** | **0.992** | **1.8%** |
| Metric learning (light model) | to do | | | |

![ROC curves](roc.png)

All six curves are drawn together in the [ECAPA-TDNN results](../ecapa_tdnn/README.md).
The PyTorch network is described in [its own results](../small_network/README.md).
Two more training runs of it gave an EER of 7.9% and 10.1%.

- **EER**: error rate at the threshold where wrong accepts equal wrong rejects. Lower is better.
- **minDCF**: detection cost with P(target) = 0.01 and both error costs at 1,
  divided by the cost of rejecting everyone (0.01). 1.0 means no better than that.
  `src/verification.py` prints the undivided value, 100 times smaller.
- **Speaker-balanced EER**: each speaker gets the same total weight among the
  same-speaker pairs.

## Limits

- The same-speaker pairs come from only 75 of the 325 validation speakers. One
  speaker supplies 28.8% of them and the top five supply 60.2%, so the plain EER
  mostly describes a few voices.
- The gap between logistic regression and SVM is 0.65 points, too small on this
  set to call the SVM better.
- minDCF at P(target) = 0.01 depends on a handful of wrong accepts among 1,000
  different-speaker pairs, so it is noisy.
- EER and minDCF thresholds are chosen on the validation pairs themselves. A
  separate test set is still needed for an unbiased result.
- Audio is decoded at 16 kHz. Cosine scores depend on the input format: with 48 kHz
  int16 audio, as the demo app can receive, the same cosine measures give 22.7%
  and 14.3%. Compare approaches only at the same input format.

## Reproduce

Needs `data/processed/records.csv` and `pairs.csv` from `src/preprocessing.py`
(Common Voice version, `--max-pairs-train 6000 --max-pairs-val 2000 --seed 42`).

```bash
.venv/bin/python -m src.compare_baselines
```

It writes `metrics.csv`, `roc_curves.csv` and `roc.png` here. MFCC statistics are
cached in `data/processed/`, which is not committed.

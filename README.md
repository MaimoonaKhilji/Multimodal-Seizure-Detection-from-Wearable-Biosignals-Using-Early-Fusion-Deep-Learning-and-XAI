# Explainable Multimodal Focal Seizure Detection on SeizeIT2

Code accompanying the MS thesis **"Multimodal Seizure Detection from Wearable EEG, ECG and EMG with Explainable AI"** by Maimoona Khilji.

This repository contains the full pipeline used in the thesis: preprocessing, window extraction, handcrafted feature engineering, early/late fusion, class-imbalance handling, a CatBoost-based ML branch (M1), a 1D CNN with cross-modal attention (M2), a weighted ensemble (M3), and three explainability analyses (SHAP, Grad-CAM, attention weights).

---

## Overview

Focal epilepsy is the hardest seizure type to detect from wearables. EEG-only systems miss the peripheral signals that accompany seizures, such as ictal tachycardia. This work asks whether combining behind-the-ear **EEG**, **ECG** and **EMG** helps, and whether the resulting models learn physiologically meaningful patterns.

**Research questions**

1. Does multimodal fusion beat EEG-only baselines on SeizeIT2?
2. Does early fusion beat late fusion (i.e. do cross-modal interactions matter)?
3. Does feature-space oversampling (SMOTETomek) improve sensitivity without raising the false alarm rate?
4. Does a cross-modal attention CNN reweight modalities in a physiologically consistent way?
5. Do SHAP, Grad-CAM and attention weights agree with each other?

## Pipeline

```
Raw EDF (EEG, ECG, EMG)
   -> 50 Hz notch + 0.5-60 Hz Butterworth bandpass (MNE-Python)
   -> aligned 2 s windows (512 samples @ 256 Hz), 75% overlap for seizure, 50% for background
   -> branch 1: 71 handcrafted features (EEG 44 + ECG 15 + EMG 12)
        -> SMOTETomek -> CatBoost + calibrated LinearSVC blend -> temporal median filter (M1)
   -> branch 2: raw windows -> per-modality 1D CNN encoders -> cross-modal attention -> classifier (M2)
   -> weighted ensemble of M1 and M2 (M3)
   -> XAI: SHAP (M1), Grad-CAM (M2), attention-weight analysis (M2)
```

## Results

Evaluated on the SeizeIT2 subject-independent validation split (29 patients, 107,957 windows, about 49.6 h of background). Sensitivity and FAR are reported at the threshold that maximises sensitivity subject to **FAR <= 11 alarms/hour**, following the SeizeIT2 benchmark protocol. Sensitivity is window-level.

| Model | Modality | AUROC | AUPR | FAR/hr | Sensitivity |
|---|---|---|---|---|---|
| SVM (SeizeIT2 baseline) | EEG | 0.6995 | 0.0810 | 11.0 | 0.711 |
| ChronoNet (SeizeIT2 baseline) | EEG | 0.7921 | 0.1042 | 100.5 | 0.842 |
| EEG-only ensemble | EEG | 0.8708 | 0.7028 | 10.9 | 0.272 |
| Multimodal late fusion | EEG, ECG, EMG | 0.8790 | 0.7276 | 9.7 | 0.319 |
| C3: early fusion + SMOTE | EEG, ECG, EMG | 0.8937 | 0.7835 | 11.0 | 0.524 |
| **M1**: early fusion + SMOTETomek | EEG, ECG, EMG | 0.9002 | 0.7869 | 9.3 | 0.489 |
| **M2**: CNN + cross-modal attention | EEG, ECG, EMG | 0.8725 | 0.7060 | 6.4 | 0.180 |
| **M3**: ensemble (0.75 M1 + 0.25 M2) | EEG, ECG, EMG | **0.9043** | **0.7928** | 10.7 | 0.442 |

AUROC is threshold-independent and is the primary metric. Sensitivity and FAR describe a single operating point, so low sensitivity values should be read in that context (see the thesis, Section 4.1).

### Key findings

- **Multimodal > EEG-only.** AUROC rises from 0.8708 (EEG) to 0.9043 (M3). Bootstrap 95% CIs (2,000 resamples) exclude zero for each step.
- **Early fusion > late fusion.** 0.8937 vs 0.8790 AUROC, with sensitivity rising from 0.319 to 0.524.
- **ECG matters, EMG barely does.** Dropping EMG costs 0.0045 AUROC; dropping ECG costs 0.0154.
- **Three XAI methods agree.** ECG mean R-R interval (a proxy for ictal tachycardia) is the top SHAP feature. Modality-level SHAP importance is EEG 66.3%, ECG 32.6%, EMG 1.1%. Attention shifts toward ECG (0.400 -> 0.440) and away from EMG during seizure windows, and Grad-CAM peaks at R-peaks in ECG and is flat for EMG.
- **Models are real-time capable.** CatBoost inference is about 0.09 ms per 2 s window on an Apple M3 Pro.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   └── seizeit2_multimodal_pipeline.ipynb   # full pipeline (sections 1-12 + supplementary A-C)
├── figures/                                  # plots used in the thesis
└── results/                                  # CSV outputs (ablation, model comparison, bootstrap CIs)
```

### Notebook sections

| Section | Content |
|---|---|
| 1-2 | Imports, config, caching utilities |
| 3 | Raw EDF -> aligned windows and labels |
| 4 | Feature extraction (EEG 44, ECG 15, EMG 12 -> 71-dim) |
| 5 | Evaluation utilities (AUROC, AUPR, FAR-constrained threshold) |
| 6 | M1: early fusion CatBoost + LinearSVC with SMOTETomek |
| 7 | M2: 1D CNN with cross-modal attention |
| 8 / 8B | M3 ensemble; EEG-only, late-fusion and C3 baselines |
| 9-11 | XAI: SHAP, Grad-CAM, attention weights |
| 12 | Final results table and thesis plots |
| A | Modality ablation |
| B | Window-size experiment (2 / 5 / 10 s) |
| C | CatBoost vs XGBoost vs LightGBM vs Random Forest, bootstrap CIs, compute profiling |

## Getting started

### 1. Environment

Tested with Python 3.13.

```bash
git clone https://github.com/MaimoonaKhilji/Multimodal-Seizure-Detection-from-Wearable-Biosignals-Using-Early-Fusion-Deep-Learning-and-XAI.git
cd Multimodal-Seizure-Detection-from-Wearable-Biosignals-Using-Early-Fusion-Deep-Learning-and-XAI
python -m venv .venv
source .venv/bin/activate       
pip install -r requirements.txt
```

Main dependencies: MNE-Python 1.11, scikit-learn 1.7, imbalanced-learn 0.14, CatBoost 1.2, SHAP, PyTorch 2.11, NumPy, pandas, SciPy, matplotlib, joblib. Section C additionally needs `xgboost` and `lightgbm`.

### 2. Data

The dataset is **not** included. Download SeizeIT2 from OpenNeuro (BIDS format) and note the folder path.

> Bhagubai et al., *SeizeIT2: Wearable dataset of patients with focal epilepsy*, Scientific Data 12(1):1228, 2025.

Expected layout:

```
seizeit2_data/
├── sub-001/
│   └── ses-01/
│       ├── eeg/  *_eeg.edf, *_events.tsv
│       ├── ecg/  *_ecg.edf
│       └── emg/  *_emg.edf
└── ...
```

The standard split is used: **train** = sub-001 to sub-096, **validation** = sub-097 to sub-125 (sub-097 has no ECG and is excluded where ECG is required).

### 3. Point the notebook at your data

In Section 1, set the dataset path:

```python
DATASET_ROOT = Path("/path/to/seizeit2_data")
```

### 4. Run

Open `notebooks/seizeit2_multimodal_pipeline.ipynb` and run the cells in order. Feature matrices, windows and probability scores are cached to `./cache` (parquet / numpy), and results go to `./outputs/final`, so reruns skip the expensive steps.

**Note on compute:** the full dataset is about 11,000 hours of recordings, so window extraction and feature extraction are long-running and memory-heavy. The thesis experiments were run on an Apple M3 Pro (MPS backend); the code also selects CUDA or CPU automatically.

## Reproducibility

- All random operations use seed **42**.
- The train/validation split is subject-independent (no patient appears in both).
- Scaler, imputation medians and SMOTETomek are fitted on training data only; the validation set is never resampled.
- Operating thresholds are selected by sweeping 500 thresholds in [0.01, 0.99] under FAR <= 11/hour.

Small numerical differences are expected across hardware, library versions and backends (e.g. MPS vs CUDA).

## Limitations

- Sensitivity at the FAR <= 11/hour operating point is moderate (M3: 0.442), and 10-11 false alarms per hour is too high for clinical deployment.
- Results are on a single validation split of SeizeIT2, with focal seizures that are mostly non-motor. They may not transfer to generalized or motor seizure types.
- Window-level metrics are reported. Event-level evaluation is not covered.
- The movement (accelerometer/gyroscope) modality was not used because of inconsistent channel counts across subjects.
- M2 inference was not profiled on target edge hardware.

## Citation

If you use this code, please cite the thesis:

```bibtex
@mastersthesis{khilji2026multimodal,
  author = {Khilji, Maimoona},
  title  = {Multimodal Seizure Detection from Wearable EEG, ECG and EMG with Explainable AI},
  school = {Institute of Management Sciences, Peshawar},
  year   = {2026}
}
```

and the dataset paper (Bhagubai et al., 2025) listed above.

## License

No license is currently specified; all rights reserved by the author. The code is shared for thesis review and reference. The SeizeIT2 dataset has its own license and terms of use on OpenNeuro.

## Contact

Maimoona Khilji, maimoon.khilji@gmail.com

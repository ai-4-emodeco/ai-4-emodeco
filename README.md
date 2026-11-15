# Guilt decoding from multimodal physiology

HABS Neuro-AI Hackathon, Université Paris-Saclay, November 2026.

Goal: find which physiological signals tell apart trials where participants felt guilt
(or watched a guilt video) from their other trials.

The original hackathon README is kept in [README_original.md](README_original.md)

## Who did what

Every branch is merged into `main`. All per-trial tables share the keys
`participant_id`, `day`, `start_marker`, so they can be joined.

| Person (branch) | Signals | Notebooks and scripts |
|---|---|---|
| Camille (`Camille`) | EEG | `starting_notebooks/00_session_selection.ipynb`, `01_preprocessing.ipynb`, `02_batch_processing.ipynb`, `03_feature_selection.ipynb`, `03_group_descriptive.ipynb`, `guilt_pipeline.py` |
| Alina (`alina`) | ECG, skin conductance | `starting_notebooks/ECG_GSR/01_physio_eda.ipynb`, `02_physio_guilt_eda.ipynb`, `03_physio_features.ipynb`, `physio_vad.py` |
| Xiaomeng (`XM`) | ECG, breathing | `starting_notebooks/ecg_features_v2.ipynb`, `resp_features_v2.ipynb`, `ecg_resp_parameters.ipynb`, `guilt_labels_analysis.ipynb` |
| Gift (`gift`) | EEG, skin conductance (sweat) | `process.py` |
| Team (all branches) | all of the above | `starting_notebooks/team/variable_relevance.ipynb`, `starting_notebooks/team/gift_gsr_features.py` |

Notes:

- `team/gift_gsr_features.py` runs only the GSR part of Gift's `process.py` (her `extract_gsr_features`).
  EEG in the team analysis comes from Camille's `eeg_features.csv`.
- `team/variable_relevance.ipynb` ranks every team's variables against guilt reported and guilt video.
  Conclusion: EEG, skin conductance and breathing rate are the most relevant; ECG adds little.
- The test split in `splits.csv` is not used in any analysis.

## Order to run

1. `starting_notebooks/00_session_selection.ipynb` (Camille): downloads the data, writes `splits.csv`
2. EEG: Camille's `01` to `03` notebooks
3. ECG + skin conductance: `starting_notebooks/ECG_GSR/01` to `03`
4. XM: `ecg_features_v2.ipynb`, `resp_features_v2.ipynb`
5. Gift GSR: `python starting_notebooks/team/gift_gsr_features.py`
6. `starting_notebooks/team/variable_relevance.ipynb`

Downloaded data (`sample/PREPROCESSED/P*` except P001, `data/`) is ignored by git.
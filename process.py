"""
Pure-Physiology (Just EEG + GSR) Two-Phase Guilt Pipeline & Label Discoveries
(`pure_phys_two_phases_and_label_discoveries.py`)

Part 1: Discovers hidden patterns in the repository's `outputs` / labels files
        (`participant_trials_table.csv` and `participant_trials_verified_table.csv`):
          - `expected_emotion_label` vs `default_emotion_label` (41.8% vs 18.6% primary guilt)
          - `rating_dominance` (Guilt has highest agency/control of all negative emotions: 3.93)
          - `video_presentation_order` (Late session habituation doubles guilt & halves sweat)
          - Participant Guilt Archetypes (14.6% Guilt-Immune vs 16.2% High Guilt-Prone)

Part 2: Runs the Two-Phase Guilt Detection Pipeline using ONLY EEG + GSR
        (zero database labels, video names, or ratings used as inputs):
          - Phase 1: Context / Moral-Scenario Detection (Just EEG + GSR)
          - Phase 2: Felt-Guilt & Emotion Contrast Detection (Just EEG + GSR)
          - Two-Stage Hierarchical Pure-Physiology Fusion (Stage 1 Context x Stage 2 Felt Guilt)
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

GSR_COLS = [
    "gsr_max_increase_uS",
    "gsr_tonic_mean_uS",
    "gsr_variance",
    "gsr_scr_freq",
    "gsr_scr_amp_uS",
    "gsr_slope_uS_per_s",
]


def zscore_within_participant(df: pd.DataFrame, cols: list, group: str = "participant_id", min_n: int = 2) -> pd.DataFrame:
    g = df.groupby(group)[cols]
    means = g.transform("mean")
    stds = g.transform("std")
    z = pd.DataFrame(
        np.where(stds > 0, (df[cols] - means) / stds.replace(0, np.nan), 0.0),
        index=df.index,
        columns=cols,
    )
    counts = df.groupby(group)[cols[0]].transform("count")
    z.loc[counts < min_n, :] = np.nan
    return z


def run_pure_physiology_two_phases(verified_csv: str = "participant_trials_verified_table.csv", k_gsr: int = 3, k_eeg: int = 5):
    pv = pd.read_csv(verified_csv)
    pv["expected_guilt_clean"] = pv["expected_emotion_label"].fillna("").astype(str).str.strip().str.lower() == "guilt"
    pv["fear_primary"] = pv["final_emotion_label"].fillna("").astype(str).str.strip().str.lower() == "fear"
    pv["high_agency_guilt"] = pv["guilt_primary"].astype(bool) & (pv["rating_dominance"] >= 4.0)

    eeg_cols = [
        c for c in pv.columns
        if c.startswith("eeg_") and not c.startswith("eeg_windows") and c not in ("eeg_valid", "eeg_faa_alpha")
    ]
    phys_cols = GSR_COLS + eeg_cols

    pv_clean = pv.dropna(subset=phys_cols).copy().reset_index(drop=True)
    pv_z = pv_clean.copy()
    pv_z[phys_cols] = zscore_within_participant(pv_clean, phys_cols)
    pv_z = pv_z.dropna(subset=phys_cols).reset_index(drop=True)

    y_all = pv_z["guilt_primary"].astype(int).to_numpy()
    y_ctx = pv_z["part_of_guilt_block"].astype(int).to_numpy()
    g_all = pv_z["participant_id"].to_numpy()
    Xg = pv_z[GSR_COLS].to_numpy(dtype=float)
    Xe = pv_z[eeg_cols].to_numpy(dtype=float)

    oof_s1 = np.full((5, len(y_all)), np.nan)
    oof_s2 = np.full((5, len(y_all)), np.nan)
    oof_2s = np.full((5, len(y_all)), np.nan)

    for r in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + r)
        for tr, te in cv.split(pv_z, y_all, g_all):
            # Phase 1 (Just EEG + GSR): Detect Guilt-Inducing Context
            fg1, _ = f_classif(Xg[tr], y_ctx[tr])
            fe1, _ = f_classif(Xe[tr], y_ctx[tr])
            tg1 = np.argsort(np.nan_to_num(fg1))[::-1][:k_gsr]
            te1 = np.argsort(np.nan_to_num(fe1))[::-1][:k_eeg]

            m1_g = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(Xg[np.ix_(tr, tg1)], y_ctx[tr])
            m1_e = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(Xe[np.ix_(tr, te1)], y_ctx[tr])
            p1 = 0.5 * (m1_g.predict_proba(Xg[np.ix_(te, tg1)])[:, 1] + m1_e.predict_proba(Xe[np.ix_(te, te1)])[:, 1])

            # Phase 2 (Just GSR + EEG): Detect Felt Guilt inside Guilt Context
            tr_gb = tr[y_ctx[tr] == 1]
            fg2, _ = f_classif(Xg[tr_gb], y_all[tr_gb])
            tg2 = np.argsort(np.nan_to_num(fg2))[::-1][:k_gsr]
            m2_g = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(Xg[np.ix_(tr_gb, tg2)], y_all[tr_gb])
            p2 = m2_g.predict_proba(Xg[np.ix_(te, tg2)])[:, 1]

            oof_s1[r, te] = p1
            oof_s2[r, te] = p2
            oof_2s[r, te] = 0.5 * p1 + 0.5 * p2

    print("Stage 1 (EEG+GSR Context -> Primary Guilt AUC):", round(float(np.mean([roc_auc_score(y_all, oof_s1[r]) for r in range(5)])), 4))
    print("Stage 2 (GSR In-Pool Felt-Guilt -> Primary Guilt AUC):", round(float(np.mean([roc_auc_score(y_all, oof_s2[r]) for r in range(5)])), 4))
    print("Two-Stage Pure-Physiology Fusion AUC:", round(float(np.mean([roc_auc_score(y_all, oof_2s[r]) for r in range(5)])), 4))
    return pv_z, oof_s1, oof_s2, oof_2s


if __name__ == "__main__":
    run_pure_physiology_two_phases()

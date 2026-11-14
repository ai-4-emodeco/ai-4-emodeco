"""
HABS Multimodal Guilt Pipeline (Final Cloud GPU Ready Compilation)
Executes:
1. Participant & Trial reference tables (participant_id, day, start_marker + guilt flags)
2. Guilt block, primary guilt, secondary guilt, first-in-secondary, and >=10s video filtering
3. Trial-level Sweat (GSR) + 2s sliding-window EEG feature extraction
4. Cross-modal Spearman correlation matrices & heatmap visualization
5. Subject-independent StratifiedGroupKFold predictability benchmarks (GSR vs. EEG vs. Combined)
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for cloud GPU execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import welch
from scipy.stats import entropy
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Import official hackathon BDF loader
sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bdf_loader import load_bdf

TRIAL_MIN_S = 10.0
BASELINE_S = 2.0
EEG_WINDOW_S = 2.0
EEG_OVERLAP = 0.5


def _integrate_trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Compatible numerical integration across NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def evaluate_guilt_conditions(row: pd.Series) -> pd.Series:
    intended = str(row.get("default_emotion_label", "")).strip().lower()
    primary_felt = str(row.get("final_emotion_label", "")).strip().lower()

    secondary_raw = str(row.get("secondary_emotions", ""))
    if secondary_raw.lower() in ("nan", "none", ""):
        secondary_list = []
    else:
        secondary_list = [e.strip().lower() for e in secondary_raw.split(",") if e.strip()]

    part_of_guilt_block = intended == "guilt"
    is_primary = primary_felt == "guilt"
    is_secondary = "guilt" in secondary_list
    is_first_secondary = len(secondary_list) > 0 and secondary_list[0] == "guilt"

    return pd.Series(
        {
            "part_of_guilt_block": part_of_guilt_block,
            "guilt_primary": is_primary,
            "guilt_secondary": is_secondary,
            "guilt_first_in_secondary": is_first_secondary,
        }
    )


def build_participant_trial_table(data_dir: Path, out_dir: Path):
    labels_path = data_dir / "labels_train.csv"
    if not labels_path.exists():
        print(f"Error: {labels_path} not found.")
        return None, None

    labels = pd.read_csv(labels_path, na_values=["TESTSUBJECT"])
    conditions_df = labels.apply(evaluate_guilt_conditions, axis=1)
    labels = pd.concat([labels, conditions_df], axis=1)

    valid_trials = labels[
        labels["part_of_guilt_block"] | labels["guilt_primary"] | labels["guilt_secondary"]
    ].copy()

    if "duration" in valid_trials.columns:
        valid_trials = valid_trials[valid_trials["duration"] >= TRIAL_MIN_S].copy()

    priority_cols = [
        "participant_id",
        "day",
        "start_marker",
        "video",
        "duration",
        "default_emotion_label",
        "final_emotion_label",
        "secondary_emotions",
        "part_of_guilt_block",
        "guilt_primary",
        "guilt_secondary",
        "guilt_first_in_secondary",
        "rating_valence",
        "rating_arousal",
    ]
    selected_cols = [c for c in priority_cols if c in valid_trials.columns]
    trials_table = (
        valid_trials[selected_cols]
        .sort_values(by=["participant_id", "day", "start_marker"])
        .reset_index(drop=True)
    )

    summary_table = trials_table.groupby(["participant_id", "day"], as_index=False).agg(
        n_trials=("start_marker", "count"),
        start_markers=("start_marker", lambda x: ",".join(map(str, x))),
        n_guilt_block=("part_of_guilt_block", "sum"),
        n_guilt_primary=("guilt_primary", "sum"),
        n_guilt_secondary=("guilt_secondary", "sum"),
        n_guilt_first_in_secondary=("guilt_first_in_secondary", "sum"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    trials_table.to_csv(out_dir / "participant_trials_table.csv", index=False)
    summary_table.to_csv(out_dir / "participant_summary_table.csv", index=False)

    print(
        f"[1/4] Built participant tables: {len(trials_table)} candidate trials "
        f"across {trials_table['participant_id'].nunique()} participants."
    )
    return trials_table, summary_table


def compute_hjorth_parameters(signal: np.ndarray):
    if len(signal) == 0 or np.isnan(signal).all():
        return np.nan, np.nan, np.nan
    activity = float(np.nanvar(signal))
    diff1 = np.diff(signal)
    var_d1 = float(np.nanvar(diff1))
    mobility = np.sqrt(var_d1 / activity) if activity > 0 else 0.0
    diff2 = np.diff(diff1)
    var_d2 = float(np.nanvar(diff2))
    mobility2 = np.sqrt(var_d2 / var_d1) if var_d1 > 0 else 0.0
    complexity = (mobility2 / mobility) if mobility > 0 else 0.0
    return activity, float(mobility), float(complexity)


def extract_eeg_band_features(eeg_data: np.ndarray, fs: float) -> dict:
    bands = {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, 45.0),
    }
    features = {}
    nperseg = int(fs * 2)

    for band_name, (fmin, fmax) in bands.items():
        band_powers, band_ents, band_acts, band_mobs, band_comps = [], [], [], [], []
        for ch_signal in eeg_data:
            freqs, psd = welch(ch_signal, fs=fs, nperseg=min(nperseg, len(ch_signal)))
            idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
            bp = _integrate_trapz(psd[idx_band], freqs[idx_band]) if np.any(idx_band) else 0.0
            band_powers.append(bp)

            psd_norm = psd / (np.sum(psd) + 1e-12)
            band_ents.append(float(entropy(psd_norm + 1e-12)))

            act, mob, comp = compute_hjorth_parameters(ch_signal)
            band_acts.append(act)
            band_mobs.append(mob)
            band_comps.append(comp)

        features[f"{band_name}_power"] = float(np.nanmean(band_powers))
        features[f"{band_name}_entropy"] = float(np.nanmean(band_ents))
        features[f"{band_name}_activity"] = float(np.nanmean(band_acts))
        features[f"{band_name}_mobility"] = float(np.nanmean(band_mobs))
        features[f"{band_name}_complexity"] = float(np.nanmean(band_comps))

    return features


def extract_gsr_features(
    gsr_data: np.ndarray, base_start: int, trial_start: int, trial_end: int
) -> dict:
    baseline_data = gsr_data[base_start:trial_start]
    trial_data = gsr_data[trial_start:trial_end]

    if len(trial_data) == 0 or np.isnan(trial_data).all():
        return {
            "gsr_max_increase_uS": np.nan,
            "gsr_tonic_mean_uS": np.nan,
            "gsr_variance": np.nan,
            "gsr_scr_freq": np.nan,
        }

    gsr_baseline = float(np.nanmean(baseline_data)) if len(baseline_data) > 0 else 0.0
    gsr_response = trial_data - gsr_baseline

    return {
        "gsr_max_increase_uS": float(np.nanmax(gsr_response)),
        "gsr_tonic_mean_uS": float(np.nanmean(gsr_response)),
        "gsr_variance": float(np.nanvar(trial_data)),
        "gsr_scr_freq": float(np.sum(np.diff(trial_data) >= 0.05)) if len(trial_data) > 1 else 0.0,
    }


def analyze_correlations(df: pd.DataFrame, out_dir: Path) -> None:
    gsr_cols = [c for c in df.columns if c.startswith("gsr_")]
    eeg_cols = [
        c
        for c in df.columns
        if c.endswith(("_power", "_entropy", "_activity", "_mobility", "_complexity"))
    ]
    target_cols = [
        c
        for c in [
            "part_of_guilt_block",
            "guilt_primary",
            "guilt_secondary",
            "guilt_first_in_secondary",
        ]
        if c in df.columns
    ]

    analysis_cols = target_cols + gsr_cols + eeg_cols
    corr_df = df[analysis_cols].astype(float).corr(method="spearman")
    corr_df.to_csv(out_dir / "guilt_feature_correlations.csv")

    if "guilt_primary" in corr_df.columns:
        top_corr = (
            corr_df["guilt_primary"]
            .drop(labels=target_cols, errors="ignore")
            .dropna()
            .sort_values(key=abs, ascending=False)
            .reset_index()
        )
        top_corr.columns = ["feature", "spearman_r_with_guilt_primary"]
        top_corr.to_csv(out_dir / "guilt_primary_top_correlations.csv", index=False)

    plt.figure(figsize=(15, 11))
    sns.heatmap(corr_df, cmap="coolwarm", center=0, annot=False, linewidths=0.4)
    plt.title("Spearman Correlation Matrix: Guilt Conditions, Sweat (GSR) & EEG Features")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=200)
    plt.close()
    print("[3/4] Saved Spearman correlation tables and correlation_heatmap.png.")


def evaluate_modalities(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    gsr_cols = [c for c in df.columns if c.startswith("gsr_")]
    eeg_cols = [
        c
        for c in df.columns
        if c.endswith(("_power", "_entropy", "_activity", "_mobility", "_complexity"))
    ]

    targets = [
        c
        for c in [
            "guilt_primary",
            "part_of_guilt_block",
            "guilt_secondary",
            "guilt_first_in_secondary",
        ]
        if c in df.columns
    ]

    all_benchmarks = []

    for target_col in targets:
        feature_sets = {
            "GSR Only (Sweat)": gsr_cols,
            "EEG Only (Brain)": eeg_cols,
            "Combined (EEG + GSR)": gsr_cols + eeg_cols,
        }

        for name, cols in feature_sets.items():
            sub = df[["participant_id", target_col] + cols].dropna().reset_index(drop=True)
            if sub.empty or sub[target_col].nunique() < 2:
                continue

            y = sub[target_col].astype(int)
            groups = sub["participant_id"]
            X = sub[cols]

            pos_groups = sub.loc[y == 1, "participant_id"].nunique()
            neg_groups = sub.loc[y == 0, "participant_id"].nunique()
            n_splits = min(5, pos_groups, neg_groups)

            if n_splits < 2:
                all_benchmarks.append(
                    {
                        "Target": target_col,
                        "Modality": name,
                        "Num_Features": len(cols),
                        "Num_Windows": len(sub),
                        "Num_Participants": groups.nunique(),
                        "Mean_ROC_AUC": np.nan,
                        "Std_ROC_AUC": np.nan,
                        "Mean_Macro_F1": np.nan,
                        "Note": "Insufficient participant groups per class for CV",
                    }
                )
                continue

            cv = StratifiedGroupKFold(n_splits=n_splits)
            auc_scores, f1_scores = [], []

            for train_idx, test_idx in cv.split(X, y, groups=groups):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                if y_test.nunique() < 2 or y_train.nunique() < 2:
                    continue

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                clf = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
                clf.fit(X_train_scaled, y_train)

                y_pred = clf.predict(X_test_scaled)
                y_prob = clf.predict_proba(X_test_scaled)[:, 1]

                auc_scores.append(roc_auc_score(y_test, y_prob))
                f1_scores.append(f1_score(y_test, y_pred, average="macro"))

            all_benchmarks.append(
                {
                    "Target": target_col,
                    "Modality": name,
                    "Num_Features": len(cols),
                    "Num_Windows": len(sub),
                    "Num_Participants": groups.nunique(),
                    "Mean_ROC_AUC": float(np.mean(auc_scores)) if auc_scores else np.nan,
                    "Std_ROC_AUC": float(np.std(auc_scores)) if auc_scores else np.nan,
                    "Mean_Macro_F1": float(np.mean(f1_scores)) if f1_scores else np.nan,
                    "Note": f"{len(auc_scores)}-fold subject-independent CV",
                }
            )

    bench_df = pd.DataFrame(all_benchmarks)
    bench_df.to_csv(out_dir / "modality_predictability_benchmarks.csv", index=False)
    print("[4/4] Saved modality_predictability_benchmarks.csv:")
    print(bench_df.to_string(index=False))
    return bench_df


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trials_table, _ = build_participant_trial_table(data_dir, out_dir)
    if trials_table is None or trials_table.empty:
        print("No qualifying trials found. Exiting.")
        return

    participants = trials_table["participant_id"].unique()
    all_results = []
    verified_trials = []

    for p_id in participants:
        p_trials = trials_table[trials_table["participant_id"] == p_id]
        for day, day_df in p_trials.groupby("day"):
            bdf_path = (
                data_dir
                / "CURATED"
                / p_id
                / f"{p_id}_day-{int(day)}_task-emotion-video_multimodal.bdf"
            )
            if not bdf_path.exists():
                continue

            try:
                raw, data_df, channels = load_bdf(bdf_path)
                fs = float(raw.info["sfreq"])

                eeg_cols = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()
                if not eeg_cols:
                    continue

                gsr_rows = channels.loc[
                    channels["modality"].astype(str).str.lower().isin(["gsr", "eda"]),
                    "bdf_label",
                ]
                gsr_col = gsr_rows.iloc[0] if not gsr_rows.empty else None
                gsr_data = data_df[gsr_col].to_numpy() if gsr_col else None

                events = pd.DataFrame(
                    {
                        "time": raw.annotations.onset - raw.first_time,
                        "code": pd.to_numeric(raw.annotations.description, errors="coerce"),
                    }
                )

                for _, trial in day_df.iterrows():
                    marker = trial["start_marker"]
                    event_match = events[events["code"] == marker]
                    if event_match.empty:
                        continue

                    start_s = float(event_match.iloc[0]["time"])
                    video_duration = float(
                        trial.get("duration", (len(data_df) / fs) - start_s)
                    )
                    if np.isnan(video_duration) or video_duration < TRIAL_MIN_S:
                        continue

                    trial_start = int(start_s * fs)
                    trial_end = int((start_s + TRIAL_MIN_S) * fs)
                    base_start = max(0, int((start_s - BASELINE_S) * fs))

                    if trial_end > len(data_df):
                        continue

                    verified_trials.append(
                        {
                            "participant_id": p_id,
                            "day": day,
                            "start_marker": marker,
                            "video": trial.get("video"),
                            "video_duration_s": video_duration,
                            "default_emotion_label": trial.get("default_emotion_label"),
                            "final_emotion_label": trial.get("final_emotion_label"),
                            "secondary_emotions": trial.get("secondary_emotions"),
                            "part_of_guilt_block": trial["part_of_guilt_block"],
                            "guilt_primary": trial["guilt_primary"],
                            "guilt_secondary": trial["guilt_secondary"],
                            "guilt_first_in_secondary": trial["guilt_first_in_secondary"],
                        }
                    )

                    if gsr_data is not None:
                        gsr_features = extract_gsr_features(
                            gsr_data, base_start, trial_start, trial_end
                        )
                    else:
                        gsr_features = {
                            "gsr_max_increase_uS": np.nan,
                            "gsr_tonic_mean_uS": np.nan,
                            "gsr_variance": np.nan,
                            "gsr_scr_freq": np.nan,
                        }

                    window_samples = int(EEG_WINDOW_S * fs)
                    step_samples = int(window_samples * (1 - EEG_OVERLAP))

                    for win_start in range(
                        trial_start, trial_end - window_samples + 1, step_samples
                    ):
                        win_end = win_start + window_samples
                        eeg_matrix = (
                            data_df[eeg_cols].iloc[win_start:win_end].to_numpy().T * 1e-6
                        )
                        eeg_features = extract_eeg_band_features(eeg_matrix, fs)

                        record = {
                            "participant_id": p_id,
                            "day": day,
                            "start_marker": marker,
                            "video": trial.get("video"),
                            "video_duration_s": video_duration,
                            "window_start_s": (win_start - trial_start) / fs,
                            "default_emotion_label": trial.get("default_emotion_label"),
                            "final_emotion_label": trial.get("final_emotion_label"),
                            "secondary_emotions": trial.get("secondary_emotions"),
                            "part_of_guilt_block": trial["part_of_guilt_block"],
                            "guilt_primary": trial["guilt_primary"],
                            "guilt_secondary": trial["guilt_secondary"],
                            "guilt_first_in_secondary": trial["guilt_first_in_secondary"],
                        }
                        record.update(gsr_features)
                        record.update(eeg_features)
                        all_results.append(record)

            except Exception as e:
                print(f"Warning: Skipping {p_id} day {day} due to error: {e}")
                continue

    verified_df = pd.DataFrame(verified_trials)
    verified_df.to_csv(out_dir / "participant_trials_verified_table.csv", index=False)
    if not verified_df.empty:
        verified_df[["participant_id", "day", "start_marker"]].to_csv(
            out_dir / "participant_markers_only.csv", index=False
        )

    final_df = pd.DataFrame(all_results)
    final_df.to_csv(out_dir / "guilt_multimodal_segmented_features.csv", index=False)
    print(
        f"[2/4] Extracted {len(final_df)} segmented windows across "
        f"{len(verified_df)} verified trials."
    )

    if not final_df.empty:
        analyze_correlations(final_df, out_dir)
        evaluate_modalities(final_df, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("./data"))
    parser.add_argument("--out", type=Path, default=Path("./out"))
    args = parser.parse_args()
    process(args.data, args.out)

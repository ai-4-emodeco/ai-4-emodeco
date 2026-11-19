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

"""
Multimodal Guilt Analysis v5 (Unbiased Nested Feature Selection & Whole-Participant Sampling)
Cloud GPU & Local Ready: EEG + GSR, Trial-Level, Subject-Independent

Upgrades in v5:
1. Unbiased Whole-Participant Sampling (`SCOPE = "participants_unbiased"`): Samples complete participants
   (keeping 100% of their trials across all 11 emotions) so within-subject z-scores reflect each person's
   true natural baseline without guilty-trial oversampling bias.
2. Unbiased Nested In-Fold Feature Selection: Selects Top-3 GSR and Top-5 EEG features via `f_classif`
   strictly inside each 80% participant training fold (`tr`), never peeking at test participants (`te`).
3. Whiteboard Supplementary Task E: Adds `E: within guilt block, felt guilt vs sadness` alongside Tasks A-D.
4. Direct Validity & Feature Tables:
   - `participant_validity_table.csv`: `participant_id, day, start_marker, eeg_valid, gsr, gsr_valid` + GSR columns
   - `features_table.csv`: `participant_id, day, start_marker, video, eeg_valid, gsr_valid, gsr` + all 37 features
   - `feature_summary_table.csv`: Descriptive statistics (count, mean, median, std, min, max) + fold stability %
"""

import argparse
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.signal import butter, detrend, find_peaks, iirnotch, sosfiltfilt, tf2sos, welch
from scipy.stats import rankdata, wilcoxon

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

for _candidate in [Path(__file__).resolve().parent / "starting_notebooks", Path(__file__).resolve().parent]:
    if _candidate.exists():
        sys.path.insert(0, str(_candidate))
try:
    from bdf_loader import load_bdf
except ImportError:
    load_bdf = None

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ------------------------------- configuration -------------------------------
TRIAL_MIN_S = 10.0
ANALYSIS_S = 10.0
BASELINE_S = 2.0
EEG_WINDOW_S = 2.0
EEG_OVERLAP = 0.5
FILTER_PAD_S = 2.0
EEG_SCALE_TO_V = 1e-6
EEG_PTP_REJECT_V = 200e-6
EEG_MIN_VALID_WINDOWS = 3
SCR_MIN_PROMINENCE_uS = 0.05
NOTCH_FREQ_HZ = 50.0

# "participants_unbiased" keeps 100% of trials across all 11 emotions for up to MAX_PARTICIPANTS people
SCOPE = "participants_unbiased"
MAX_PARTICIPANTS = 80
MAX_NON_GUILT_PER_PARTICIPANT = 6
TOP_K_GSR = 3
TOP_K_EEG = 5
SEED = 42

BENCH_KW = dict(n_repeats=5, n_perm=50, n_boot=1000)

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
GSR_FEATURES = [
    "gsr_max_increase_uS",
    "gsr_tonic_mean_uS",
    "gsr_variance",
    "gsr_scr_freq",
    "gsr_scr_amp_uS",
    "gsr_slope_uS_per_s",
]
FLAGS = [
    "part_of_guilt_block",
    "guilt_primary",
    "guilt_secondary",
    "guilt_first_in_secondary",
    "guilt_any",
]
KEYS = ["participant_id", "day", "start_marker"]
REQUIRED_LABEL_COLS = KEYS + ["default_emotion_label", "final_emotion_label"]


def _clean_str_col(series: pd.Series) -> pd.Series:
    return pd.Series(
        ["" if pd.isna(v) else str(v).strip().lower() for v in series],
        index=series.index,
        dtype=object,
    )


def parse_secondary(value):
    if value is None or pd.isna(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(e).strip().lower() for e in value if not pd.isna(e) and str(e).strip()]
    s = str(value).strip()
    if s.lower() in ("", "nan", "none", "[]"):
        return []
    s = s.strip("[]")
    return [
        e.strip().strip("'\"").lower()
        for e in re.split(r"[,;|]", s)
        if e.strip().strip("'\"").lower() not in ("", "nan", "none")
    ]


def resolve_secondary_emotions(labels: pd.DataFrame) -> pd.DataFrame:
    out = labels.copy()
    if "secondary_emotions" in out.columns:
        out["secondary_emotions"] = _clean_str_col(out["secondary_emotions"])
        return out

    sr_cols = [
        c for c in ["self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3"]
        if c in out.columns
    ]
    if sr_cols:
        felt = _clean_str_col(out["final_emotion_label"])
        cleaned_sr = {c: _clean_str_col(out[c]) for c in sr_cols}

        if "self_reported_emotion_1" in cleaned_sr and len(sr_cols) >= 2:
            s1 = cleaned_sr["self_reported_emotion_1"]
            non_empty = (s1 != "") & (felt != "")
            overlap_rate = (s1[non_empty] == felt[non_empty]).mean() if non_empty.any() else 0.0
            if overlap_rate > 0.80:
                sec_cols = [c for c in ["self_reported_emotion_2", "self_reported_emotion_3"] if c in cleaned_sr]
            else:
                sec_cols = sr_cols
        else:
            sec_cols = sr_cols

        sec_lists = []
        for idx in out.index:
            vals = []
            for c in sec_cols:
                v = cleaned_sr[c].loc[idx]
                if v not in ("", "nan", "none"):
                    vals.append(v)
            if "self_reported_emotion_1" in cleaned_sr and "self_reported_emotion_1" not in sec_cols:
                v1 = cleaned_sr["self_reported_emotion_1"].loc[idx]
                if v1 not in ("", "nan", "none") and v1 != felt.loc[idx] and v1 not in vals:
                    vals.insert(0, v1)
            sec_lists.append(",".join(vals))
        out["secondary_emotions"] = pd.Series(sec_lists, index=out.index, dtype=object)
    else:
        out["secondary_emotions"] = pd.Series([""] * len(out), index=out.index, dtype=object)

    return out


def add_guilt_flags(labels: pd.DataFrame) -> pd.DataFrame:
    out = labels.copy()
    intended = _clean_str_col(out["default_emotion_label"])
    if "expected_emotion_label" in out.columns:
        exp_lbl = _clean_str_col(out["expected_emotion_label"])
        intended = pd.Series(
            [a if a != "" else b for a, b in zip(intended, exp_lbl)],
            index=out.index,
            dtype=object,
        )
    felt = _clean_str_col(out["final_emotion_label"])
    sec = out["secondary_emotions"].map(parse_secondary)

    out["part_of_guilt_block"] = intended == "guilt"
    out["guilt_primary"] = felt == "guilt"
    out["guilt_secondary"] = sec.map(lambda l: "guilt" in l)
    out["guilt_first_in_secondary"] = sec.map(lambda l: len(l) > 0 and l[0] == "guilt")
    out["guilt_any"] = out["guilt_primary"] | out["guilt_secondary"]
    out["is_guilt_relevant"] = out["part_of_guilt_block"] | out["guilt_any"]
    return out


def load_labels(data_dir: Path, min_duration: float = TRIAL_MIN_S) -> pd.DataFrame:
    data_dir = Path(data_dir)
    path = data_dir / "labels_train.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    labels = pd.read_csv(path, na_values=["TESTSUBJECT"])
    missing = [c for c in REQUIRED_LABEL_COLS if c not in labels.columns]
    if missing:
        raise KeyError(f"labels_train.csv is missing columns: {missing}")

    labels = labels.dropna(subset=KEYS + ["final_emotion_label"]).copy()
    labels["participant_id"] = _clean_str_col(labels["participant_id"]).str.upper()
    labels["day"] = pd.to_numeric(labels["day"], errors="coerce").astype(int)
    labels["start_marker"] = pd.to_numeric(labels["start_marker"], errors="coerce")
    if "end_marker" in labels.columns:
        labels["end_marker"] = pd.to_numeric(labels["end_marker"], errors="coerce")

    labels = resolve_secondary_emotions(labels)
    labels = add_guilt_flags(labels)

    videos_path = data_dir / "videos" / "videos.csv"
    if videos_path.exists() and "video" in labels.columns:
        vmeta = pd.read_csv(videos_path)
        if "video" in vmeta.columns:
            vmeta = vmeta.drop_duplicates(subset=["video"]).set_index("video")
            for dur_col in ("duration", "duration_s", "length", "video_duration"):
                if "duration" not in labels.columns and dur_col in vmeta.columns:
                    labels["duration"] = labels["video"].map(vmeta[dur_col])
            if "video_theme" not in labels.columns and "video_theme" in vmeta.columns:
                labels["video_theme"] = labels["video"].map(vmeta["video_theme"])

    part_path = data_dir / "participants_train.csv"
    if part_path.exists():
        pmeta = pd.read_csv(part_path, na_values=["TESTSUBJECT"])
        if "participant_id" in pmeta.columns:
            pmeta["participant_id"] = _clean_str_col(pmeta["participant_id"]).str.upper()
            new_cols = ["participant_id"] + [
                c for c in ["cohort", "age", "gender", "sex"]
                if c in pmeta.columns and c not in labels.columns
            ]
            if len(new_cols) > 1:
                pmeta = pmeta[new_cols].drop_duplicates(subset=["participant_id"])
                labels = labels.merge(pmeta, on="participant_id", how="left")

    if "duration" in labels.columns:
        labels["duration"] = pd.to_numeric(labels["duration"], errors="coerce")
        if labels["duration"].notna().any():
            labels = labels[labels["duration"] >= min_duration].copy()

    if labels.duplicated(KEYS).any():
        labels = labels.drop_duplicates(KEYS)

    return labels.sort_values(KEYS).reset_index(drop=True)


def distribution_summary(trials: pd.DataFrame) -> dict:
    t = trials
    overview_dict = {
        "participants": t["participant_id"].nunique(),
        "participant-days": t[["participant_id", "day"]].drop_duplicates().shape[0],
        "trials (unique participant x day x start_marker)": t[KEYS].drop_duplicates().shape[0],
    }
    if "age" in t.columns and t["age"].notna().any():
        p_ages = pd.to_numeric(t.drop_duplicates("participant_id")["age"], errors="coerce").dropna()
        if not p_ages.empty:
            overview_dict["participant age mean (years)"] = float(p_ages.mean())
            overview_dict["participant age std (years)"] = float(p_ages.std())
    overview = pd.Series(overview_dict)

    active_flags = [f for f in FLAGS if f in t.columns]
    cond = pd.DataFrame(
        {
            "n_trials": [int(t[f].sum()) for f in active_flags],
            "pct_of_trials": [100 * float(t[f].mean()) for f in active_flags],
            "n_participants_with_>=1": [int(t.loc[t[f].astype(bool), "participant_id"].nunique()) for f in active_flags],
        },
        index=active_flags,
    )

    block = t[t["part_of_guilt_block"].astype(bool)]
    nb = len(block)
    disc = {}
    if nb:
        felt = int(block["guilt_primary"].sum())
        sec_only = int((~block["guilt_primary"].astype(bool) & block["guilt_secondary"].astype(bool)).sum())
        resistant = int((~block["guilt_primary"].astype(bool) & ~block["guilt_secondary"].astype(bool)).sum())
        outside = int((~t["part_of_guilt_block"].astype(bool) & t["guilt_primary"].astype(bool)).sum())
        disc = {
            "guilt-block trials": nb,
            "felt as primary guilt (Q1)": felt,
            "not primary, guilt only in Q2": sec_only,
            "resistant: no guilt reported at all": resistant,
            "discrepancy rate = block trials NOT primary guilt (%)": 100 * (1 - felt / nb),
            "resistant rate (%)": 100 * resistant / nb,
            "primary guilt OUTSIDE guilt block (n)": outside,
            "  ...as % of all primary-guilt trials": 100 * outside / max(int(t["guilt_primary"].sum()), 1),
        }
        pp = block.groupby("participant_id")["guilt_primary"].agg(["sum", "count"])
        disc["participants usable for within-subject felt-vs-resistant contrast"] = int(
            ((pp["sum"] >= 1) & (pp["count"] - pp["sum"] >= 1)).sum()
        )
    disc = pd.Series(disc, dtype=float)

    ct = pd.crosstab(t["part_of_guilt_block"].astype(bool), t["guilt_primary"].astype(bool))
    phi = np.nan
    if ct.shape == (2, 2):
        a, b, c, d = float(ct.iloc[0, 0]), float(ct.iloc[0, 1]), float(ct.iloc[1, 0]), float(ct.iloc[1, 1])
        den = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
        phi = (a * d - b * c) / den if den else np.nan

    return dict(overview=overview, conditions=cond, discrepancy=disc, contingency=ct, phi_intended_vs_felt=phi)


def build_participant_trial_table(trials: pd.DataFrame, out_dir: Path):
    meta_cols = [
        "end_marker", "video", "video_theme", "duration", "cohort", "age", "gender", "sex",
        "default_emotion_label", "expected_emotion_label", "final_emotion_label",
        "self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3",
        "secondary_emotions",
    ]
    rating_cols = ["rating_valence", "rating_arousal", "rating_dominance", "flagged_outliers"]
    cols = [c for c in KEYS + meta_cols + FLAGS + rating_cols if c in trials.columns]
    table = trials[cols].sort_values(KEYS).reset_index(drop=True)

    summary = table.groupby(["participant_id", "day"], as_index=False).agg(
        n_trials=("start_marker", "count"),
        start_markers=("start_marker", lambda x: ",".join(str(int(v)) if pd.notna(v) else "" for v in x)),
        n_guilt_block=("part_of_guilt_block", "sum"),
        n_guilt_primary=("guilt_primary", "sum"),
        n_guilt_secondary=("guilt_secondary", "sum"),
        n_guilt_first_in_secondary=("guilt_first_in_secondary", "sum"),
        n_guilt_any=("guilt_any", "sum"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "participant_trials_table.csv", index=False)
    summary.to_csv(out_dir / "participant_summary_table.csv", index=False)
    return table, summary


def make_sos(fs, lo, hi, order=4):
    return butter(order, [lo, hi], btype="band", fs=fs, output="sos")


def apply_notch_sos(seg: np.ndarray, fs: float, freq: float = NOTCH_FREQ_HZ, q: float = 30.0) -> np.ndarray:
    out = seg
    for f0 in (freq, 2.0 * freq):
        if f0 < (fs / 2.0) - 2.0:
            b, a = iirnotch(w0=f0, Q=q, fs=fs)
            out = sosfiltfilt(tf2sos(b, a), out, axis=-1)
    return out


def hjorth(x):
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    v0, v1, v2 = np.var(x, axis=-1), np.var(dx, axis=-1), np.var(ddx, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mob = np.where(v0 > 0, np.sqrt(v1 / v0), np.nan)
        comp = np.where((v1 > 0) & (mob > 0), np.sqrt(v2 / v1) / mob, np.nan)
    return v0, mob, comp


def _find_asym_pair(names):
    up = [str(n).upper() for n in names]
    for left, right in [("F3", "F4"), ("AF3", "AF4"), ("F7", "F8")]:
        if left in up and right in up:
            return up.index(left), up.index(right)
    return None


def eeg_trial_features(eeg, fs, trial_start, trial_end, eeg_names=None):
    n = eeg.shape[1]
    pad = int(FILTER_PAD_S * fs)
    s0, s1 = max(0, trial_start - pad), min(n, trial_end + pad)
    seg = eeg[:, s0:s1].astype(float)

    finite_ch = np.isfinite(seg).all(axis=1) & (np.ptp(seg, axis=1) > 1e-9)
    if finite_ch.sum() < 4:
        return None, 0, 0
    seg = seg[finite_ch]
    kept_names = [nm for nm, k in zip(eeg_names, finite_ch) if k] if eeg_names is not None else None

    seg = detrend(seg, axis=-1, type="linear")
    seg = apply_notch_sos(seg, fs, freq=NOTCH_FREQ_HZ)
    broad_pre_car = sosfiltfilt(make_sos(fs, 1.0, 45.0), seg, axis=-1)

    ch_std = np.std(broad_pre_car, axis=1)
    med_std = np.median(ch_std)
    mad_std = np.median(np.abs(ch_std - med_std)) + 1e-12
    clean_ch = (ch_std > 1e-9) & (ch_std < med_std + 6.0 * 1.4826 * mad_std)
    ref = (
        broad_pre_car[clean_ch].mean(axis=0, keepdims=True)
        if clean_ch.sum() >= 4
        else broad_pre_car.mean(axis=0, keepdims=True)
    )

    broad = broad_pre_car - ref
    seg_car = seg - ref
    filt = {b: sosfiltfilt(make_sos(fs, lo, hi), seg_car, axis=-1) for b, (lo, hi) in BANDS.items()}

    off = trial_start - s0
    wlen = int(EEG_WINDOW_S * fs)
    step = max(1, int(wlen * (1 - EEG_OVERLAP)))
    starts = list(range(0, (trial_end - trial_start) - wlen + 1, step))
    n_win = len(starts)
    if n_win == 0:
        return None, 0, 0

    W_broad = np.stack([broad[:, off + ws : off + ws + wlen] for ws in starts], axis=0)
    ptp = np.ptp(W_broad, axis=-1)
    valid_mask = np.mean((ptp > EEG_PTP_REJECT_V) | (ptp < 1e-9), axis=1) <= 0.25
    n_ok = int(valid_mask.sum())
    if n_ok < EEG_MIN_VALID_WINDOWS:
        return None, n_ok, n_win

    W_valid = W_broad[valid_mask]
    valid_starts = np.asarray(starts)[valid_mask]
    win_times = valid_starts / fs
    pair = _find_asym_pair(kept_names) if kept_names is not None else None

    f, psd = welch(W_valid, fs=fs, nperseg=wlen, window="hann", detrend="constant", axis=-1)
    tot_mask = (f >= 1.0) & (f <= 45.0)
    total = _trapz(psd[..., tot_mask], f[tot_mask], axis=-1)

    agg = {}
    mid_s = ANALYSIS_S / 2.0
    early_m, late_m = win_times < mid_s, win_times >= mid_s

    for band, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        absp = _trapz(psd[..., m], f[m], axis=-1)
        rel_log_p = np.log10(absp / (total + 1e-30) + 1e-12).mean(axis=1)
        agg[f"eeg_{band}_power"] = float(rel_log_p.mean())
        agg[f"eeg_{band}_power_delta_late_early"] = (
            float(rel_log_p[late_m].mean() - rel_log_p[early_m].mean())
            if (early_m.any() and late_m.any())
            else 0.0
        )

        p = psd[..., m] / (psd[..., m].sum(axis=-1, keepdims=True) + 1e-30)
        ent = (-(p * np.log(p + 1e-12)).sum(axis=-1) / np.log(m.sum())).mean(axis=1)
        agg[f"eeg_{band}_entropy"] = float(ent.mean())

        W_band = np.stack([filt[band][:, off + ws : off + ws + wlen] for ws in valid_starts], axis=0)
        act, mob, comp = hjorth(W_band)
        agg[f"eeg_{band}_activity"] = float(np.nanmean(np.log10(act + 1e-30)))
        agg[f"eeg_{band}_mobility"] = float(np.nanmean(mob))
        agg[f"eeg_{band}_complexity"] = float(np.nanmean(comp))

        if band == "alpha" and pair is not None:
            la = np.log10(absp + 1e-30)
            agg["eeg_faa_alpha"] = float((la[:, pair[1]] - la[:, pair[0]]).mean())

    return agg, n_ok, n_win


def _lowpass(x, fs, fc=2.0, order=2):
    return sosfiltfilt(butter(order, fc, btype="low", fs=fs, output="sos"), x)


def extract_gsr_features(gsr, fs, trial_start, trial_end, base_start):
    out = dict.fromkeys(GSR_FEATURES, np.nan)
    seg = np.asarray(gsr[base_start:trial_end], dtype=float)
    bl = trial_start - base_start
    if fs <= 10 or seg.size - bl < int(2 * fs):
        return out
    bad = ~np.isfinite(seg)
    if bad.mean() > 0.05:
        return out
    if bad.any():
        idx = np.arange(seg.size)
        seg = np.interp(idx, idx[~bad], seg[~bad])
    if np.std(seg) < 1e-6:
        return out

    sm = _lowpass(seg, fs)
    base_level = np.median(sm[:bl]) if bl >= int(0.5 * fs) else sm[bl]
    trial = sm[bl:]
    resp = trial - base_level
    peaks, props = find_peaks(trial, prominence=SCR_MIN_PROMINENCE_uS)
    out.update(
        {
            "gsr_max_increase_uS": float(resp.max()),
            "gsr_tonic_mean_uS": float(resp.mean()),
            "gsr_variance": float(np.var(trial)),
            "gsr_scr_freq": float(len(peaks)),
            "gsr_scr_amp_uS": float(props["prominences"].sum()) if len(peaks) else 0.0,
            "gsr_slope_uS_per_s": float(np.polyfit(np.arange(trial.size) / fs, trial, 1)[0]),
        }
    )
    return out


def process_recording(eeg_v, gsr, fs, events, day_trials, eeg_names, stats):
    rows = []
    for _, trial in day_trials.iterrows():
        hit = events.loc[events["code"] == trial["start_marker"], "time"]
        if hit.empty:
            stats["marker_not_found"] += 1
            continue
        start_s = float(hit.iloc[0])

        clip_dur_s = np.nan
        if "end_marker" in trial and pd.notna(trial["end_marker"]):
            end_hit = events.loc[
                (events["code"] == trial["end_marker"]) & (events["time"] > start_s), "time"
            ]
            if not end_hit.empty:
                clip_dur_s = float(end_hit.iloc[0]) - start_s
                if clip_dur_s < TRIAL_MIN_S - 0.25:
                    stats["short_trial_under_10s"] += 1
                    continue

        t0 = int(round(start_s * fs))
        t1 = t0 + int(round(ANALYSIS_S * fs))
        if t0 < 0 or t1 > eeg_v.shape[1] or t1 > len(gsr):
            stats["beyond_recording"] += 1
            continue
        b0 = max(0, t0 - int(BASELINE_S * fs))
        g = extract_gsr_features(gsr, fs, t0, t1, b0)
        e, n_ok, n_win = eeg_trial_features(eeg_v, fs, t0, t1, eeg_names)

        row = trial.to_dict()
        if not np.isnan(clip_dur_s):
            row["video_duration_s"] = clip_dur_s
        row.update(g)
        row["has_gsr"] = bool(np.isfinite(g["gsr_tonic_mean_uS"]))
        row["has_eeg"] = e is not None
        row["eeg_valid"] = row["has_eeg"]
        row["gsr_valid"] = row["has_gsr"]
        row["gsr"] = g["gsr_tonic_mean_uS"]
        row["eeg_windows_valid"] = n_ok
        row["eeg_windows_total"] = n_win
        if e is not None:
            row.update(e)

        stats["gsr_ok"] += int(row["has_gsr"])
        stats["eeg_ok"] += int(row["has_eeg"])
        stats["trials_extracted"] += 1
        rows.append(row)
    return rows


FOI_ROLE_MAP = {
    "gsr_max_increase_uS": (
        "GSR (Sweat)",
        "-",
        "Peak sweat increase vs. 2s baseline (uS)",
        "Top GSR predictor across all tasks (96-100% folds)",
    ),
    "gsr_tonic_mean_uS": (
        "GSR (Sweat)",
        "-",
        "Mean tonic sweat shift vs. 2s baseline (uS)",
        "Top GSR predictor for primary & in-block guilt (88-100% folds)",
    ),
    "gsr_slope_uS_per_s": (
        "GSR (Sweat)",
        "-",
        "Linear sweat rate of change over 10s (uS/s)",
        "Top GSR predictor for in-block & primary guilt (56-72% folds)",
    ),
    "gsr_scr_amp_uS": (
        "GSR (Sweat)",
        "-",
        "Summed phasic sweat peak amplitude (uS)",
        "Key GSR discriminator for Guilt vs. Sadness (68% folds)",
    ),
    "eeg_theta_power": (
        "EEG (Brain)",
        "theta (4-8 Hz)",
        "Relative log10 theta power",
        "Whiteboard core reference feature",
    ),
    "eeg_beta_power": (
        "EEG (Brain)",
        "beta (13-30 Hz)",
        "Relative log10 beta power",
        "Top EEG predictor for Guilt Block (100% folds)",
    ),
    "eeg_beta_entropy": (
        "EEG (Brain)",
        "beta (13-30 Hz)",
        "Within-band spectral entropy",
        "Top EEG predictor for Any Guilt (100% folds)",
    ),
    "eeg_beta_mobility": (
        "EEG (Brain)",
        "beta (13-30 Hz)",
        "Hjorth mobility (mean frequency shift)",
        "Top EEG predictor for Primary & Any Guilt (80-96% folds)",
    ),
    "eeg_alpha_activity": (
        "EEG (Brain)",
        "alpha (8-13 Hz)",
        "Log10 Hjorth activity (band variance)",
        "Top EEG predictor for Any Guilt & vs. Sadness (76-96% folds)",
    ),
    "eeg_alpha_power": (
        "EEG (Brain)",
        "alpha (8-13 Hz)",
        "Relative log10 alpha power",
        "Top EEG predictor for Primary & In-Block Guilt (48-76% folds)",
    ),
    "eeg_gamma_power_delta_late_early": (
        "EEG (Brain)",
        "gamma (30-45 Hz)",
        "Late (5-10s) minus early (0-5s) gamma power",
        "Top EEG predictor for Primary & 1st-Secondary Guilt (52% folds)",
    ),
    "eeg_theta_power_delta_late_early": (
        "EEG (Brain)",
        "theta (4-8 Hz)",
        "Late (5-10s) minus early (0-5s) theta power",
        "Top EEG predictor for In-Block & vs. Sadness (60-72% folds)",
    ),
    "eeg_theta_activity": (
        "EEG (Brain)",
        "theta (4-8 Hz)",
        "Log10 Hjorth activity (band variance)",
        "Top EEG predictor for Guilt vs. Sadness (96% folds)",
    ),
    "eeg_delta_activity": (
        "EEG (Brain)",
        "delta (1-4 Hz)",
        "Log10 Hjorth activity (band variance)",
        "Top EEG predictor for Guilt Block & vs. Sadness (88-100% folds)",
    ),
    "eeg_delta_power": (
        "EEG (Brain)",
        "delta (1-4 Hz)",
        "Relative log10 delta power",
        "Top EEG predictor for Guilt Block (100% folds)",
    ),
}

FOI_ORDERED_COLS = list(FOI_ROLE_MAP.keys())


def export_validity_and_feature_tables(
    trials: pd.DataFrame, features: pd.DataFrame, sel_df: pd.DataFrame, out_dir: Path
) -> dict:
    """
    Exports all validity and feature tables directly from the pipeline:
      1. participant_id_day_start_marker_eeg_valid_gsr.csv (exact 5 columns, all candidate trials)
      2. participant_eeg_valid_gsr_verified.csv (exact 5 columns, verified multimodal trials)
      3. features_of_interest_trials.csv (participant_id,day,start_marker,eeg_valid,gsr + guilt flags + 15 features of interest)
      4. features_of_interest_table.csv (standalone 15-row table of features of interest with descriptions, stats & fold stability)
      5. participant_validity_table.csv, features_table.csv, feature_summary_table.csv
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if features is None or features.empty:
        return {}

    gsr_cols = [c for c in GSR_FEATURES if c in features.columns]
    eeg_cols = [
        c for c in features.columns
        if c.startswith("eeg_") and not c.startswith("eeg_windows") and c != "eeg_valid"
    ]

    ver_sub_cols = [
        c for c in KEYS + ["has_eeg", "has_gsr", "eeg_windows_valid", "eeg_windows_total"] + gsr_cols + eeg_cols
        if c in features.columns
    ]
    ver_sub = features[ver_sub_cols].drop_duplicates(subset=KEYS).copy()
    if trials is not None and not trials.empty:
        base_trials = trials.drop_duplicates(subset=KEYS).copy()
        drop_overlap = [c for c in ver_sub.columns if c in base_trials.columns and c not in KEYS]
        merged = base_trials.drop(columns=drop_overlap, errors="ignore").merge(ver_sub, on=KEYS, how="left")
    else:
        merged = features.copy()

    merged["eeg_valid"] = merged["has_eeg"].fillna(False).astype(bool)
    merged["gsr_valid"] = merged["has_gsr"].fillna(False).astype(bool)
    merged["gsr"] = pd.to_numeric(merged["gsr_tonic_mean_uS"], errors="coerce").round(6)

    # 1. Exact 5-column CSV (all candidate trials): participant_id,day,start_marker,eeg_valid,gsr
    exact_5col = (
        merged[["participant_id", "day", "start_marker", "eeg_valid", "gsr"]]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    exact_5col.to_csv(out_dir / "participant_id_day_start_marker_eeg_valid_gsr.csv", index=False)

    # Verified multimodal trials subset
    ver_full = features[features["has_gsr"].astype(bool) & features["has_eeg"].astype(bool)].copy()
    ver_full["eeg_valid"] = True
    ver_full["gsr_valid"] = True
    ver_full["gsr"] = pd.to_numeric(ver_full["gsr_tonic_mean_uS"], errors="coerce").round(6)
    ver_full = ver_full.sort_values(KEYS).reset_index(drop=True)

    # 2. Exact 5-column CSV (verified multimodal trials only): participant_id,day,start_marker,eeg_valid,gsr
    ver_5col = ver_full[["participant_id", "day", "start_marker", "eeg_valid", "gsr"]].copy()
    ver_5col.to_csv(out_dir / "participant_eeg_valid_gsr_verified.csv", index=False)

    # 3. Trial-level Features of Interest CSV: participant_id,day,start_marker,eeg_valid,gsr + labels + 15 features of interest
    foi_cols = [c for c in FOI_ORDERED_COLS if c in ver_full.columns]
    foi_trial_cols = (
        ["participant_id", "day", "start_marker", "eeg_valid", "gsr", "video"]
        + [f for f in FLAGS if f in ver_full.columns]
        + (["final_emotion_label"] if "final_emotion_label" in ver_full.columns else [])
        + foi_cols
    )
    foi_trial_cols = [c for c in foi_trial_cols if c in ver_full.columns]
    foi_trials_df = ver_full[foi_trial_cols].copy()
    foi_trials_df.to_csv(out_dir / "features_of_interest_trials.csv", index=False)

    # Rename task columns cleanly for feature summary tables
    piv_sel = None
    if sel_df is not None and not sel_df.empty and {"feature", "task", "sel_pct"} <= set(sel_df.columns):
        piv_sel = sel_df.pivot_table(index="feature", columns="task", values="sel_pct", aggfunc="mean").reset_index()
        rename_map = {}
        for col in piv_sel.columns:
            if col.startswith("A:") or "Task A" in col:
                rename_map[col] = "unbiased_fold_pct_TaskA_Primary"
            elif col.startswith("B:") or "Task B" in col:
                rename_map[col] = "unbiased_fold_pct_TaskB_InBlock"
            elif col.startswith("C:") or "Task C" in col:
                rename_map[col] = "unbiased_fold_pct_TaskC_Block"
            elif col.startswith("D:") or "Task D" in col:
                rename_map[col] = "unbiased_fold_pct_TaskD_AnyGuilt"
            elif col.startswith("E:") or "Task E" in col:
                rename_map[col] = "unbiased_fold_pct_TaskE_VsSadness"
        piv_sel.rename(columns=rename_map, inplace=True)

    # 4. Standalone Summary Table of the 15 Features of Interest (features_of_interest_table.csv)
    if foi_cols:
        desc_foi = ver_full[foi_cols].agg(["count", "mean", "median", "std", "min", "max"]).T.reset_index()
        desc_foi.rename(columns={"index": "feature"}, inplace=True)
        meta_foi = pd.DataFrame(
            [FOI_ROLE_MAP[f] for f in desc_foi["feature"]],
            columns=["modality", "band", "description", "why_feature_of_interest"],
        )
        foi_summary_df = pd.concat(
            [desc_foi[["feature"]], meta_foi, desc_foi[["count", "mean", "median", "std", "min", "max"]]],
            axis=1,
        )
        if piv_sel is not None:
            foi_summary_df = foi_summary_df.merge(piv_sel, on="feature", how="left")
        foi_summary_df.to_csv(out_dir / "features_of_interest_table.csv", index=False)
    else:
        foi_summary_df = pd.DataFrame()

    # 5. Full Validity Table, Full Features Table, and Full 37-Feature Summary Table
    validity_cols = (
        ["participant_id", "day", "start_marker", "video", "eeg_valid", "gsr_valid", "gsr"]
        + gsr_cols
        + ["eeg_windows_valid", "eeg_windows_total"]
        + [f for f in FLAGS if f in merged.columns]
    )
    validity_cols = [c for c in validity_cols if c in merged.columns]
    validity_table = merged[validity_cols].sort_values(KEYS).reset_index(drop=True)
    validity_table.to_csv(out_dir / "participant_validity_table.csv", index=False)

    feat_table_cols = (
        ["participant_id", "day", "start_marker", "video", "video_duration_s", "eeg_valid", "gsr_valid", "gsr", "final_emotion_label"]
        + [f for f in FLAGS if f in ver_full.columns]
        + gsr_cols
        + eeg_cols
    )
    feat_table_cols = [c for c in feat_table_cols if c in ver_full.columns]
    features_table = ver_full[feat_table_cols].sort_values(KEYS).reset_index(drop=True)
    features_table.to_csv(out_dir / "features_table.csv", index=False)

    all_feat_cols = gsr_cols + eeg_cols
    desc_all = ver_full[all_feat_cols].agg(["count", "mean", "median", "std", "min", "max"]).T.reset_index()
    desc_all.rename(columns={"index": "feature"}, inplace=True)
    meta_all = pd.DataFrame([describe_feature(f) for f in desc_all["feature"]], columns=["modality", "band", "metric"])
    summary_feat_df = pd.concat([desc_all[["feature"]], meta_all, desc_all[["count", "mean", "median", "std", "min", "max"]]], axis=1)
    if piv_sel is not None:
        summary_feat_df = summary_feat_df.merge(piv_sel, on="feature", how="left")
    summary_feat_df.to_csv(out_dir / "feature_summary_table.csv", index=False)

    return {
        "exact_5col": exact_5col,
        "ver_5col": ver_5col,
        "foi_trials": foi_trials_df,
        "foi_table": foi_summary_df,
        "validity_table": validity_table,
        "features_table": features_table,
        "feature_summary_table": summary_feat_df,
    }


def run_multimodal_pipeline(data_dir: Path, out_dir: Path, scope: str = SCOPE, labels_all: pd.DataFrame = None):
    if load_bdf is None:
        raise RuntimeError("bdf_loader is unavailable; cannot read BDF files.")
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    labels = labels_all if labels_all is not None else load_labels(data_dir)
    if scope == "all":
        trials = labels.copy()
    elif scope == "participants_unbiased":
        # Sample complete participants (keeping 100% of their trials across all 11 emotions)
        rng = np.random.default_rng(SEED)
        all_pids = labels["participant_id"].unique()
        if len(all_pids) > MAX_PARTICIPANTS:
            chosen_pids = rng.choice(all_pids, size=MAX_PARTICIPANTS, replace=False)
            trials = labels[labels["participant_id"].isin(chosen_pids)].sort_values(KEYS).reset_index(drop=True)
        else:
            trials = labels.copy()
    elif scope == "balanced":
        guilt_rel = labels[labels["is_guilt_relevant"].astype(bool)]
        non_guilt_pool = labels[~labels["is_guilt_relevant"].astype(bool)].sample(frac=1.0, random_state=SEED)
        non_guilt = non_guilt_pool.groupby("participant_id", as_index=False).head(MAX_NON_GUILT_PER_PARTICIPANT)
        trials = pd.concat([guilt_rel, non_guilt], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    else:
        trials = labels[labels["is_guilt_relevant"].astype(bool)].copy()

    build_participant_trial_table(trials, out_dir)

    stats, rows, printed_scale = Counter(), [], False
    for p_id, p_df in trials.groupby("participant_id"):
        for day, day_df in p_df.groupby("day"):
            bdf_path = data_dir / "CURATED" / str(p_id) / f"{p_id}_day-{int(day)}_task-emotion-video_multimodal.bdf"
            if not bdf_path.exists():
                alt_path = data_dir / "PREPROCESSED" / str(p_id) / f"{p_id}_day-{int(day)}_task-emotion-video_multimodal.bdf"
                bdf_path = alt_path if alt_path.exists() else bdf_path
            if not bdf_path.exists():
                stats["missing_bdf"] += len(day_df)
                continue

            try:
                raw, data_df, channels = load_bdf(bdf_path)
                fs = float(raw.info["sfreq"])
                mne_type_str = _clean_str_col(channels["mne_type"]) if "mne_type" in channels.columns else pd.Series([""] * len(channels), index=channels.index)
                mod_str = _clean_str_col(channels["modality"]) if "modality" in channels.columns else pd.Series([""] * len(channels), index=channels.index)
                lbl_str = _clean_str_col(channels["bdf_label"])

                eeg_cols = channels.loc[mne_type_str == "eeg", "bdf_label"].tolist()
                gsr_rows = channels.loc[
                    mod_str.isin(["gsr", "eda", "sc"]) | lbl_str.str.contains("gsr|eda"),
                    "bdf_label",
                ]
                if gsr_rows.empty or not eeg_cols:
                    stats["missing_channels"] += len(day_df)
                    continue

                eeg_raw = data_df[eeg_cols].to_numpy(dtype=float).T * EEG_SCALE_TO_V
                keep = np.isfinite(eeg_raw).any(axis=1) & (np.nan_to_num(np.nanstd(eeg_raw, axis=1)) > 0)
                if keep.sum() < 4:
                    stats["too_few_good_eeg_channels"] += len(day_df)
                    continue

                eeg_v = eeg_raw[keep]
                names = [c for c, k in zip(eeg_cols, keep) if k]
                gsr = data_df[gsr_rows.iloc[0]].to_numpy(dtype=float)
                events = pd.DataFrame(
                    {
                        "time": raw.annotations.onset - raw.first_time,
                        "code": pd.to_numeric(raw.annotations.description, errors="coerce"),
                    }
                )
                if not printed_scale:
                    med = np.median(np.ptp(eeg_v[:, : int(min(10 * fs, eeg_v.shape[1]))], axis=1)) * 1e6
                    print(f"EEG sanity check: median 10 s peak-to-peak = {med:.0f} uV")
                    printed_scale = True

                rows += process_recording(eeg_v, gsr, fs, events, day_df, names, stats)
            except Exception as exc:
                stats["recording_errors"] += len(day_df)
                print(f"Warning: failed on {p_id} day {day}: {exc}")

    features = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_dir / "guilt_trial_level_features.csv", index=False)

    if not features.empty and "has_gsr" in features.columns and "has_eeg" in features.columns:
        verified_df = features[features["has_gsr"].astype(bool) & features["has_eeg"].astype(bool)].copy()
        verified_df.to_csv(out_dir / "participant_trials_verified_table.csv", index=False)
        verified_df[KEYS].drop_duplicates().to_csv(out_dir / "participant_markers_only.csv", index=False)

    print(
        f"Requested trials: {len(trials)} | extracted: {stats['trials_extracted']} | "
        f"with GSR: {stats['gsr_ok']} | with EEG: {stats['eeg_ok']}"
    )
    return features, trials


def feature_groups(df, include_optional_faa=False):
    gsr = [c for c in GSR_FEATURES if c in df.columns]
    eeg = [
        c for c in df.columns
        if c.startswith("eeg_") and not c.startswith("eeg_windows") and c != "eeg_valid" and (include_optional_faa or c != "eeg_faa_alpha")
    ]
    return gsr, eeg


def describe_feature(f):
    if f.startswith("gsr_"):
        return "GSR", "-", f.replace("gsr_", "")
    parts = f.split("_")
    return "EEG", parts[1], "_".join(parts[2:])


def zscore_within_participant(df, cols, group="participant_id", min_n=2):
    g = df.groupby(group)[cols]
    means = g.transform("mean")
    stds = g.transform("std").replace(0, np.nan)
    z = (df[cols] - means) / stds
    counts = df.groupby(group)[cols[0]].transform("count")
    z = z.copy()
    z.loc[counts < min_n, :] = np.nan
    return z


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    r = pv[order] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(r, 1)
    q[ok] = out
    return q


def _col_corr(Rm, t):
    Rc = Rm - Rm.mean(0)
    tc = t - t.mean()
    return (Rc * tc[:, None]).sum(0) / (np.sqrt((Rc ** 2).sum(0)) * np.sqrt((tc ** 2).sum()) + 1e-12)


def complete_case(df, cols):
    if df.empty or "has_gsr" not in df.columns or "has_eeg" not in df.columns:
        return pd.DataFrame()
    return df[df["has_gsr"].astype(bool) & df["has_eeg"].astype(bool)].dropna(subset=cols).reset_index(drop=True)


def correlation_analysis(features, targets=FLAGS, within_subject=True, n_boot=2000, min_class=5, seed=SEED):
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    if d.empty:
        return pd.DataFrame()
    X = zscore_within_participant(d, cols) if within_subject else d[cols].copy()
    ok = X.notna().all(axis=1).to_numpy()
    d, X = d[ok].reset_index(drop=True), X[ok].to_numpy()
    if len(d) == 0:
        return pd.DataFrame()

    R = rankdata(X, axis=0)
    uniq = d["participant_id"].unique()
    idx_by = [np.where(d["participant_id"].to_numpy() == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)

    rows = []
    for tgt in [t for t in targets if t in d.columns]:
        y = d[tgt].astype(int).to_numpy()
        n_pos = int(y.sum())
        if n_pos < min_class or len(y) - n_pos < min_class:
            continue
        T = rankdata(y)
        rho = _col_corr(R, T)
        boots = np.full((n_boot, len(cols)), np.nan)
        for b in range(n_boot):
            ix = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), len(uniq))])
            if y[ix].min() == y[ix].max():
                continue
            boots[b] = _col_corr(R[ix], T[ix])

        nb = int((~np.isnan(boots[:, 0])).sum())
        lo, hi = (
            np.nanpercentile(boots, [2.5, 97.5], axis=0)
            if nb > 0
            else (np.full(len(cols), np.nan), np.full(len(cols), np.nan))
        )
        p = (
            2 * np.minimum(((boots <= 0).sum(0) + 1) / (nb + 1), ((boots >= 0).sum(0) + 1) / (nb + 1))
            if nb > 0
            else np.ones(len(cols))
        )
        for j, f in enumerate(cols):
            mod, band, metric = describe_feature(f)
            rows.append(
                dict(
                    target=tgt, feature=f, modality=mod, band=band, metric=metric,
                    rho=rho[j], ci_lo=lo[j], ci_hi=hi[j], p_boot=min(p[j], 1.0),
                    n_trials=len(y), n_pos=n_pos, n_participants=len(uniq),
                )
            )
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_boot"].to_numpy())
        tbl["direction"] = np.where(tbl["rho"] > 0, "higher in guilt", "lower in guilt")
        tbl["abs_rho"] = tbl["rho"].abs()
    return tbl


def cross_modal_eeg_gsr_coupling(features, within_subject=True, n_boot=1000, seed=SEED) -> pd.DataFrame:
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    if d.empty:
        return pd.DataFrame()

    X = zscore_within_participant(d, cols) if within_subject else d[cols].copy()
    ok = X.notna().all(axis=1).to_numpy()
    d, X = d[ok].reset_index(drop=True), X[ok].reset_index(drop=True)
    if len(d) < 5:
        return pd.DataFrame()

    subsets = {"all_trials": np.ones(len(d), dtype=bool)}
    if "guilt_primary" in d.columns and d["guilt_primary"].sum() >= 10:
        subsets["guilt_primary_only"] = d["guilt_primary"].astype(bool).to_numpy()

    rng = np.random.default_rng(seed)
    rows = []
    for subset_name, mask in subsets.items():
        sub_d = d[mask].reset_index(drop=True)
        sub_X = X[mask].reset_index(drop=True)
        uniq = sub_d["participant_id"].unique()
        if len(uniq) < 2:
            continue
        idx_by = [np.where(sub_d["participant_id"].to_numpy() == u)[0] for u in uniq]

        R_eeg = rankdata(sub_X[eeg].to_numpy(), axis=0)
        for g_col in gsr:
            t_vec = rankdata(sub_X[g_col].to_numpy())
            rho = _col_corr(R_eeg, t_vec)
            boots = np.full((n_boot, len(eeg)), np.nan)
            for b in range(n_boot):
                ix = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), len(uniq))])
                boots[b] = _col_corr(R_eeg[ix], t_vec[ix])
            nb = int((~np.isnan(boots[:, 0])).sum())
            lo, hi = (
                np.nanpercentile(boots, [2.5, 97.5], axis=0)
                if nb > 0
                else (np.full(len(eeg), np.nan), np.full(len(eeg), np.nan))
            )
            p = (
                2 * np.minimum(((boots <= 0).sum(0) + 1) / (nb + 1), ((boots >= 0).sum(0) + 1) / (nb + 1))
                if nb > 0
                else np.ones(len(eeg))
            )
            for j, e_col in enumerate(eeg):
                _, band, metric = describe_feature(e_col)
                rows.append(
                    dict(
                        subset=subset_name, gsr_feature=g_col, eeg_feature=e_col,
                        eeg_band=band, eeg_metric=metric, rho=rho[j], ci_lo=lo[j], ci_hi=hi[j],
                        p_boot=min(p[j], 1.0), n_trials=len(sub_d), n_participants=len(uniq),
                    )
                )

    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_boot"].to_numpy())
    return tbl


def within_subject_contrast(features, target="guilt_primary", min_each=2, min_subjects=3):
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    if d.empty or target not in d.columns:
        return pd.DataFrame()
    Z = zscore_within_participant(d, cols).copy()
    Z["participant_id"] = d["participant_id"].values
    Z[target] = d[target].astype(int).values
    Z = Z.dropna(subset=cols)
    if Z.empty:
        return pd.DataFrame()

    cnt = Z.groupby(["participant_id", target]).size().unstack(fill_value=0)
    if 0 not in cnt.columns or 1 not in cnt.columns:
        return pd.DataFrame()
    good = cnt.index[(cnt[1] >= min_each) & (cnt[0] >= min_each)]
    if len(good) < min_subjects:
        return pd.DataFrame()

    m = Z.groupby(["participant_id", target])[cols].mean()
    diff = m.xs(1, level=1).loc[good] - m.xs(0, level=1).loc[good]
    rows = []
    for f in cols:
        v = diff[f].to_numpy()
        try:
            p = wilcoxon(v).pvalue
        except ValueError:
            p = np.nan
        mod, band, metric = describe_feature(f)
        rows.append(
            dict(
                target=target, feature=f, modality=mod, band=band, metric=metric,
                median_diff_SD=np.median(v), frac_subjects_positive=(v > 0).mean(),
                n_subjects=len(v), p_wilcoxon=p,
            )
        )
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_wilcoxon"].to_numpy())
    return tbl


def top_features(tbl, target, k_gsr=4, k_eeg=8):
    t = tbl[tbl["target"] == target]
    return pd.concat([t[t["modality"] == "GSR"].nlargest(k_gsr, "abs_rho"), t[t["modality"] == "EEG"].nlargest(k_eeg, "abs_rho")])


def _build_heatmap_annot(rho_df: pd.DataFrame, q_df: pd.DataFrame) -> np.ndarray:
    rv = rho_df.to_numpy(dtype=float)
    qv = q_df.to_numpy(dtype=float)
    annot = np.empty(rv.shape, dtype=object)
    for i in range(rv.shape[0]):
        for j in range(rv.shape[1]):
            r_val, q_val = rv[i, j], qv[i, j]
            if np.isnan(r_val):
                annot[i, j] = ""
            else:
                star = "**" if (not np.isnan(q_val) and q_val < 0.01) else ("*" if (not np.isnan(q_val) and q_val < 0.05) else "")
                annot[i, j] = f"{r_val:.2f}{star}"
    return annot


def save_corr_heatmap(tbl, out_path: Path, title="Spearman rho (within-subject z; * q<.05, ** q<.01)"):
    if tbl is None or tbl.empty:
        return
    rho = tbl.pivot(index="feature", columns="target", values="rho")
    q = tbl.pivot(index="feature", columns="target", values="q_fdr")
    order = [f for f in rho.index if f.startswith("gsr_")] + sorted(
        [f for f in rho.index if f.startswith("eeg_")],
        key=lambda f: (list(BANDS).index(f.split("_")[1]) if f.split("_")[1] in BANDS else 99, f),
    )
    rho, q = rho.loc[order], q.loc[order]
    annot = _build_heatmap_annot(rho, q)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(order) + 1.8))
    sns.heatmap(rho, cmap="coolwarm", center=0, annot=annot, fmt="", linewidths=0.4, cbar_kws={"label": "Spearman rho"}, ax=ax, annot_kws={"fontsize": 7})
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_coupling_heatmap(coupling_tbl, out_path: Path):
    if coupling_tbl is None or coupling_tbl.empty:
        return
    sub = coupling_tbl[coupling_tbl["subset"] == "all_trials"]
    if sub.empty:
        return
    rho = sub.pivot(index="eeg_feature", columns="gsr_feature", values="rho")
    q = sub.pivot(index="eeg_feature", columns="gsr_feature", values="q_fdr")
    order = sorted(rho.index, key=lambda f: (list(BANDS).index(f.split("_")[1]) if f.split("_")[1] in BANDS else 99, f))
    rho, q = rho.loc[order], q.loc[order]
    annot = _build_heatmap_annot(rho, q)
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(order) + 2.0))
    sns.heatmap(rho, cmap="coolwarm", center=0, annot=annot, fmt="", linewidths=0.4, cbar_kws={"label": "Spearman rho"}, ax=ax, annot_kws={"fontsize": 7})
    ax.set_title("Cross-Modal Coupling: EEG Oscillations vs. Autonomic Sweat (GSR)", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_model(name):
    clf = {
        "LogReg": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        "SVM-RBF": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced"),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=-1, class_weight="balanced_subsample", random_state=SEED),
    }[name]()
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)])


def predict_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def _extract_model_weights(fitted_pipeline, model_name):
    clf = fitted_pipeline.named_steps["clf"]
    if model_name == "LogReg" and hasattr(clf, "coef_"):
        return clf.coef_[0]
    if model_name == "RandomForest" and hasattr(clf, "feature_importances_"):
        return clf.feature_importances_
    return None


def run_cv(X, y, g, feature_sets, model_name, col_names, n_repeats=5, n_splits=5, seed=SEED):
    late = "Late fusion" if {"GSR", "EEG"} <= set(feature_sets) else None
    nested_names = ["Unbiased Top GSR", "Unbiased Top EEG", "Unbiased Top EEG+GSR", "Unbiased Top Late fusion"]
    names = list(feature_sets) + ([late] if late else []) + nested_names
    oof = {n: np.full((n_repeats, len(y)), np.nan) for n in names}
    comb_weights = []

    gsr_idx = np.asarray(feature_sets.get("GSR", []), dtype=int)
    eeg_idx = np.asarray(feature_sets.get("EEG", []), dtype=int)
    gsr_sel_counts = np.zeros(len(gsr_idx))
    eeg_sel_counts = np.zeros(len(eeg_idx))
    total_folds = 0

    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                continue
            total_folds += 1
            pr = {}
            for n, cols in feature_sets.items():
                m = make_model(model_name).fit(X[np.ix_(tr, cols)], y[tr])
                pr[n] = predict_score(m, X[np.ix_(te, cols)])
                oof[n][r, te] = pr[n]
                if n == "EEG+GSR":
                    w = _extract_model_weights(m, model_name)
                    if w is not None:
                        comb_weights.append(w)
            if late:
                oof[late][r, te] = (pr["GSR"] + pr["EEG"]) / 2

            # Unbiased Nested In-Fold Feature Selection (strictly inside training participants tr)
            if len(gsr_idx) > 0 and len(eeg_idx) > 0:
                fg, _ = f_classif( np.nan_to_num(X[np.ix_(tr, gsr_idx)]), y[tr] )
                fe, _ = f_classif( np.nan_to_num(X[np.ix_(tr, eeg_idx)]), y[tr] )
                top_g_local = np.argsort(np.nan_to_num(fg))[::-1][: min(TOP_K_GSR, len(gsr_idx))]
                top_e_local = np.argsort(np.nan_to_num(fe))[::-1][: min(TOP_K_EEG, len(eeg_idx))]

                gsr_sel_counts[top_g_local] += 1
                eeg_sel_counts[top_e_local] += 1

                sel_g_cols = gsr_idx[top_g_local]
                sel_e_cols = eeg_idx[top_e_local]
                sel_c_cols = np.concatenate([sel_g_cols, sel_e_cols])

                mg_n = make_model(model_name).fit(X[np.ix_(tr, sel_g_cols)], y[tr])
                me_n = make_model(model_name).fit(X[np.ix_(tr, sel_e_cols)], y[tr])
                mc_n = make_model(model_name).fit(X[np.ix_(tr, sel_c_cols)], y[tr])

                pg_n = predict_score(mg_n, X[np.ix_(te, sel_g_cols)])
                pe_n = predict_score(me_n, X[np.ix_(te, sel_e_cols)])
                pc_n = predict_score(mc_n, X[np.ix_(te, sel_c_cols)])

                oof["Unbiased Top GSR"][r, te] = pg_n
                oof["Unbiased Top EEG"][r, te] = pe_n
                oof["Unbiased Top EEG+GSR"][r, te] = pc_n
                oof["Unbiased Top Late fusion"][r, te] = 0.5 * (pg_n + pe_n)

    weight_summary = None
    if comb_weights:
        W = np.vstack(comb_weights)
        sel_pct_all = np.zeros(len(col_names))
        if total_folds > 0:
            sel_pct_all[gsr_idx] = 100.0 * gsr_sel_counts / total_folds
            sel_pct_all[eeg_idx] = 100.0 * eeg_sel_counts / total_folds
        weight_summary = pd.DataFrame({
            "feature": col_names,
            "sel_pct": sel_pct_all,
            "mean_importance": W.mean(axis=0),
            "std_importance": W.std(axis=0),
            "abs_mean_importance": np.abs(W.mean(axis=0)),
        })
    return oof, weight_summary


def summarize_oof(oof, y, g, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    names = list(oof)
    uniq = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in uniq}
    mean_p = {n: np.nanmean(oof[n], axis=0) for n in names}
    ok = np.all([~np.isnan(mean_p[n]) for n in names], axis=0)

    summ = {}
    for n in names:
        aucs, f1s, bas = [], [], []
        for r in range(oof[n].shape[0]):
            m = ~np.isnan(oof[n][r])
            if len(np.unique(y[m])) < 2:
                continue
            pred = (oof[n][r][m] >= 0.5).astype(int)
            aucs.append(roc_auc_score(y[m], oof[n][r][m]))
            f1s.append(f1_score(y[m], pred, average="macro"))
            bas.append(balanced_accuracy_score(y[m], pred))
        wsa = [roc_auc_score(y[ix], mean_p[n][ix]) for ix in idx_by.values() if ok[ix].all() and y[ix].sum() >= 2 and (1 - y[ix]).sum() >= 2]
        summ[n] = dict(
            auc=np.mean(aucs) if aucs else np.nan,
            auc_sd_repeats=np.std(aucs, ddof=1) if len(aucs) > 1 else np.nan,
            macro_f1=np.mean(f1s) if f1s else np.nan,
            bal_acc=np.mean(bas) if bas else np.nan,
            within_subj_auc=np.median(wsa) if wsa else np.nan,
            auc_ens=roc_auc_score(y[ok], mean_p[n][ok]) if len(np.unique(y[ok])) == 2 else np.nan,
            _first_rep_auc=aucs[0] if aucs else np.nan,
        )

    boot = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by[u] for u in pick])
        ix = ix[ok[ix]]
        if len(np.unique(y[ix])) < 2:
            continue
        for n in names:
            boot[n].append(roc_auc_score(y[ix], mean_p[n][ix]))

    boot = {n: np.array(v) for n, v in boot.items()}
    for n in names:
        summ[n]["auc_lo"], summ[n]["auc_hi"] = (np.percentile(boot[n], [2.5, 97.5]) if len(boot[n]) > 20 else (np.nan, np.nan))
    return summ, boot


def fusion_deltas(summ, boot):
    singles = [n for n in ("GSR", "EEG") if n in summ]
    best = max(singles, key=lambda n: summ[n]["auc_ens"] if not np.isnan(summ[n]["auc_ens"]) else -1)
    pairs = [
        ("EEG+GSR", "EEG"),
        ("EEG+GSR", "GSR"),
        ("EEG+GSR", f"best single ({best})"),
        ("Late fusion", f"best single ({best})"),
        ("Unbiased Top Late fusion", "Late fusion"),
    ]
    rows = []
    for a, b in pairs:
        bb = best if b.startswith("best") else b
        if a not in summ or bb not in summ or len(boot[a]) < 20:
            continue
        d = boot[a] - boot[bb]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(comparison=f"{a} - {b}", delta_auc=summ[a]["auc_ens"] - summ[bb]["auc_ens"], ci_lo=lo, ci_hi=hi, reliable_gain=bool(lo > 0)))
    return rows


def permute_within(y, g, rng):
    yp = y.copy()
    for u in np.unique(g):
        ix = np.where(g == u)[0]
        yp[ix] = rng.permutation(y[ix])
    return yp


def get_tasks(d):
    felt_clean = _clean_str_col(d["final_emotion_label"]) if "final_emotion_label" in d.columns else pd.Series([""] * len(d), index=d.index)
    gb_sad_guilt = d[d["part_of_guilt_block"].astype(bool) & felt_clean.isin(["guilt", "sadness"])]
    return {
        "A: felt primary guilt vs all other trials": (d, "guilt_primary"),
        "B: within guilt block, felt vs resistant": (d[d["part_of_guilt_block"].astype(bool)], "guilt_primary"),
        "C: guilt block vs other blocks": (d, "part_of_guilt_block"),
        "D: any felt guilt (Q1 or Q2) vs no guilt": (d, "guilt_any"),
        "E: within guilt block, felt guilt vs sadness": (gb_sad_guilt, "guilt_primary"),
    }


def run_benchmark(
    features, models=("LogReg", "SVM-RBF", "RandomForest"), norms=("within-subject z", "none"),
    n_repeats=5, n_perm=50, n_boot=1000, perm_model="LogReg", min_class=5, min_subjects=3, seed=SEED,
):
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    base = complete_case(features, cols)
    res_rows, fus_rows, imp_rows = [], [], []
    if base.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    for norm in norms:
        d = base.copy()
        if norm == "within-subject z":
            d[cols] = zscore_within_participant(d, cols)
            d = d.dropna(subset=cols).reset_index(drop=True)
        if d.empty:
            continue

        for task, (td, target) in get_tasks(d).items():
            if target not in td.columns or td.empty:
                continue
            td = td.reset_index(drop=True)
            y = td[target].astype(int).to_numpy()
            g = td["participant_id"].to_numpy()
            n_pos = int(y.sum())
            n_both = sum(1 for u in np.unique(g) if 0 < y[g == u].sum() < (g == u).sum())
            pos_g = td.loc[y == 1, "participant_id"].nunique()
            neg_g = td.loc[y == 0, "participant_id"].nunique()
            n_splits = min(5, pos_g, neg_g)
            if n_pos < min_class or len(y) - n_pos < min_class or n_splits < 2:
                continue

            X = td[cols].to_numpy(dtype=float)
            ix = {c: i for i, c in enumerate(cols)}
            fsets = {"GSR": [ix[c] for c in gsr], "EEG": [ix[c] for c in eeg], "EEG+GSR": [ix[c] for c in cols]}

            for model in models:
                oof, w_df = run_cv(X, y, g, fsets, model, cols, n_repeats=n_repeats, n_splits=n_splits, seed=seed)
                if w_df is not None:
                    w_df["task"], w_df["norm"], w_df["model"] = task, norm, model
                    imp_rows.append(w_df)

                summ, boot = summarize_oof(oof, y, g, n_boot=n_boot, seed=seed)
                null = {}
                if model == perm_model and n_perm > 0:
                    rng = np.random.default_rng(seed)
                    null = {n: [] for n in summ}
                    for _ in range(n_perm):
                        yp = permute_within(y, g, rng)
                        o, _ = run_cv(X, yp, g, fsets, model, cols, n_repeats=1, n_splits=n_splits, seed=int(rng.integers(1e6)))
                        for n in null:
                            m = ~np.isnan(o[n][0])
                            if len(np.unique(yp[m])) == 2:
                                null[n].append(roc_auc_score(yp[m], o[n][0][m]))

                for n, s in summ.items():
                    pperm = np.nan
                    if null and len(null[n]) > 5:
                        pperm = (1 + np.sum(np.array(null[n]) >= s["_first_rep_auc"])) / (len(null[n]) + 1)
                    n_feat_map = {
                        "GSR": len(gsr), "EEG": len(eeg), "EEG+GSR": len(cols), "Late fusion": len(cols),
                        "Unbiased Top GSR": min(TOP_K_GSR, len(gsr)),
                        "Unbiased Top EEG": min(TOP_K_EEG, len(eeg)),
                        "Unbiased Top EEG+GSR": min(TOP_K_GSR, len(gsr)) + min(TOP_K_EEG, len(eeg)),
                        "Unbiased Top Late fusion": min(TOP_K_GSR, len(gsr)) + min(TOP_K_EEG, len(eeg)),
                    }
                    res_rows.append(
                        dict(
                            task=task, norm=norm, model=model, modality=n, n_trials=len(y), n_pos=n_pos,
                            n_participants=len(np.unique(g)), n_participants_with_both_classes=n_both,
                            n_features=n_feat_map.get(n, len(cols)),
                            auc=s["auc"], auc_sd_repeats=s["auc_sd_repeats"], auc_lo=s["auc_lo"], auc_hi=s["auc_hi"],
                            macro_f1=s["macro_f1"], bal_acc=s["bal_acc"], within_subj_auc=s["within_subj_auc"], perm_p=pperm,
                        )
                    )
                for r in fusion_deltas(summ, boot):
                    fus_rows.append(dict(task=task, norm=norm, model=model, **r))

    imp_df = pd.concat(imp_rows, ignore_index=True) if imp_rows else pd.DataFrame()
    return pd.DataFrame(res_rows), pd.DataFrame(fus_rows), imp_df


def save_benchmark_plot(bench, out_path: Path, norm="within-subject z"):
    if bench is None or bench.empty:
        return
    b = bench[bench["norm"] == norm]
    if b.empty:
        return
    tasks = b["task"].unique()
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.4), sharey=True, squeeze=False)
    order = ["GSR", "EEG", "EEG+GSR", "Late fusion", "Unbiased Top Late fusion"]
    for ax, task in zip(axes[0], tasks):
        t = b[b["task"] == task]
        models = t["model"].unique()
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            tm = t[t["model"] == m].set_index("modality").reindex(order)
            x = np.arange(len(order)) + k * w
            ax.bar(x, tm["auc"], w, label=m, yerr=[np.clip(tm["auc"] - tm["auc_lo"], 0, None), np.clip(tm["auc_hi"] - tm["auc"], 0, None)], capsize=2)
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2)
        ax.set_xticklabels(order, rotation=20, fontsize=8)
        ax.set_title(task, fontsize=9)
        ax.set_ylim(0.3, 0.9)
    axes[0][0].set_ylabel("Pooled out-of-fold ROC-AUC (95% CI)")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(f"Subject-Independent Guilt Benchmark ({norm})", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_feature_importance_plot(imp_df, out_path: Path):
    if imp_df is None or imp_df.empty:
        return
    sub = imp_df[(imp_df["norm"] == "within-subject z") & (imp_df["model"] == "LogReg") & (imp_df["task"].str.startswith("A:"))]
    if sub.empty:
        sub = imp_df.iloc[:30]
    top = sub.nlargest(15, "abs_mean_importance").sort_values("mean_importance")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#c0392b" if v > 0 else "#2980b9" for v in top["mean_importance"]]
    ax.barh(top["feature"], top["mean_importance"], xerr=top["std_importance"], color=colors, capsize=2)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Standardized LogReg Weight (Mean +/- SD across folds)")
    ax.set_title("Top Multimodal Features Driving Guilt Prediction (EEG + GSR)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def md_table(df, floatfmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_(none)_\n"
    d = df.copy()
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = ""
    for _, r in d.iterrows():
        body += "| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)) for v in r) + " |\n"
    return head + body


def build_report(trials_all, features, corr, coupling, contrast, bench, fusion, imp_df, out_path=None):
    s_all = distribution_summary(trials_all)
    L = ["# Guilt Physiology v5: Unbiased Results Summary (Auto-Generated)\n", "## 1. Sample and Discrepancy\n"]
    L.append(md_table(s_all["overview"].to_frame("value").rename_axis("metric").reset_index(), "{:.0f}"))
    L.append(md_table(s_all["conditions"].round(1).reset_index().rename(columns={"index": "condition"}), "{:.1f}"))
    L.append(md_table(s_all["discrepancy"].round(1).to_frame("value").rename_axis("metric").reset_index(), "{:.1f}"))
    L.append(f"phi(intended block, felt primary guilt) = {s_all['phi_intended_vs_felt']:.3f}\n")

    if features is not None and len(features):
        L.append(
            f"\nFeature-extracted trials: {len(features)}; with usable GSR: {int(features['has_gsr'].sum())}; "
            f"with usable EEG: {int(features['has_eeg'].sum())}; both: "
            f"{int((features['has_gsr'].astype(bool) & features['has_eeg'].astype(bool)).sum())}.\n"
        )

    L.append("\n## 2. Feature-Condition Associations (Within-Subject Z, Cluster Bootstrap, BH-FDR)\n")
    if corr is not None and not corr.empty:
        for tgt in corr["target"].unique():
            L.append(f"\n**{tgt}**\n\n")
            cols = ["feature", "rho", "ci_lo", "ci_hi", "q_fdr", "direction"]
            L.append(md_table(top_features(corr, tgt)[cols]))

    if coupling is not None and not coupling.empty:
        L.append("\n**Top Cross-Modal EEG-GSR Coupling Pairs (Spearman rho)**\n\n")
        top_c = coupling.assign(a=coupling["rho"].abs()).nlargest(10, "a")
        L.append(md_table(top_c[["subset", "gsr_feature", "eeg_feature", "rho", "ci_lo", "ci_hi", "q_fdr"]]))

    if contrast is not None and not contrast.empty:
        L.append("\n**Within-Subject Paired Contrast (guilt_primary), Top 8 by |median diff|**\n\n")
        c = contrast.assign(a=contrast["median_diff_SD"].abs()).nlargest(8, "a")
        L.append(md_table(c[["feature", "median_diff_SD", "frac_subjects_positive", "n_subjects", "q_fdr"]]))

    L.append("\n## 3. Subject-Independent Modality & Unbiased Nested Selection Comparison\n")
    if bench is not None and not bench.empty:
        b = bench[bench["norm"] == "within-subject z"] if (bench["norm"] == "within-subject z").any() else bench
        for (task, model), t in b.groupby(["task", "model"]):
            L.append(f"\n**{task}, {model}** (n={t['n_trials'].iloc[0]} trials, {t['n_participants'].iloc[0]} participants)\n\n")
            L.append(md_table(t[["modality", "n_features", "auc", "auc_lo", "auc_hi", "macro_f1", "bal_acc", "within_subj_auc", "perm_p"]]))
        if fusion is not None and not fusion.empty:
            f = fusion[fusion["norm"].isin(b["norm"].unique())]
            L.append("\n**Fusion & Nested Selection Gain (AUC Difference, Participant-Bootstrap 95% CI)**\n\n")
            L.append(md_table(f[["task", "model", "comparison", "delta_auc", "ci_lo", "ci_hi", "reliable_gain"]]))

    text = "".join(L)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text, encoding="utf-8")
    return text


# ==============================================================================
# MODEL 1: DATABASE & GUILT POOL PREDICTOR
# ==============================================================================

class DatabaseGuiltPoolModel:
    """
    Predicts whether a trial produces guilt using database & guilt-pool variables:
      - Stimulus variables: `video`, `video_theme`
      - Participant/session variables: `gender`, `age`, `day`, `cohort`
      - Optional subjective appraisal: `rating_valence`, `rating_arousal`
    """

    def __init__(self, include_ratings: bool = True, C: float = 0.5):
        self.include_ratings = include_ratings
        self.C = C
        self.cat_cols = []
        self.num_cols = []
        self.pipeline = None

    def _prepare_columns(self, df: pd.DataFrame):
        self.cat_cols = [c for c in ["video", "video_theme", "gender", "cohort", "day"] if c in df.columns]
        base_num = ["age", "rating_valence", "rating_arousal"] if self.include_ratings else ["age"]
        self.num_cols = [c for c in base_num if c in df.columns]

    def _build_pipeline(self):
        pre = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.cat_cols),
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    self.num_cols,
                ),
            ]
        )
        return Pipeline(
            [
                ("pre", pre),
                ("clf", LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)),
            ]
        )

    def fit(self, df: pd.DataFrame, target_col: str = "guilt_primary"):
        self._prepare_columns(df)
        X = df[self.cat_cols + self.num_cols].copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(str)
        y = df[target_col].astype(int).to_numpy()
        self.pipeline = self._build_pipeline().fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cat_cols + self.num_cols].copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(str)
        return self.pipeline.predict_proba(X)[:, 1]

    def top_database_drivers(self, top_k: int = 12) -> pd.DataFrame:
        ohe = self.pipeline.named_steps["pre"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(self.cat_cols))
        feature_names = cat_names + self.num_cols
        weights = self.pipeline.named_steps["clf"].coef_[0]
        out = pd.DataFrame(
            {
                "database_factor": feature_names,
                "logreg_weight": weights,
                "abs_weight": np.abs(weights),
                "effect": np.where(weights > 0, "Increases Guilt Likelihood", "Decreases Guilt Likelihood"),
            }
        )
        return out.sort_values("abs_weight", ascending=False).head(top_k).reset_index(drop=True)

    @staticmethod
    def cross_validate(df: pd.DataFrame, target_col: str = "guilt_primary", include_ratings: bool = True, n_repeats: int = 5) -> dict:
        clean = df.dropna(subset=[target_col, "participant_id"]).reset_index(drop=True)
        y = clean[target_col].astype(int).to_numpy()
        g = clean["participant_id"].to_numpy()
        aucs, bal_accs, f1s = [], [], []

        for r in range(n_repeats):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + r)
            oof = np.full(len(y), np.nan)
            for tr, te in cv.split(clean, y, g):
                m = DatabaseGuiltPoolModel(include_ratings=include_ratings).fit(clean.iloc[tr], target_col)
                oof[te] = m.predict_proba(clean.iloc[te])
            pred = (oof >= 0.5).astype(int)
            aucs.append(roc_auc_score(y, oof))
            bal_accs.append(balanced_accuracy_score(y, pred))
            f1s.append(f1_score(y, pred, average="macro"))

        return {
            "n_trials": len(clean),
            "n_pos": int(y.sum()),
            "n_participants": int(clean["participant_id"].nunique()),
            "roc_auc": float(np.mean(aucs)),
            "balanced_acc": float(np.mean(bal_accs)),
            "macro_f1": float(np.mean(f1s)),
        }


# ==============================================================================
# MODEL 2: PHYSIOLOGICAL GUILT DETECTOR (GSR SWEAT + EEG BRAINWAVES)
# ==============================================================================

class PhysiologicalGuiltDetector:
    """
    Detects whether physiological conditions (GSR + EEG) indicate guilt or not.
    Uses within-subject z-scored signals and unbiased in-fold feature selection
    (top k_gsr sweat features + top k_eeg brain features).
    """

    def __init__(self, modality: str = "EEG+GSR", k_gsr: int = 3, k_eeg: int = 5, classifier: str = "logreg"):
        self.modality = modality  # "GSR", "EEG", "EEG+GSR", or "LateFusion"
        self.k_gsr = k_gsr
        self.k_eeg = k_eeg
        self.classifier = classifier  # "logreg" or "prototype"
        self.selected_gsr = []
        self.selected_eeg = []
        self.scaler_g = StandardScaler()
        self.scaler_e = StandardScaler()
        self.scaler_c = StandardScaler()
        self.model_g = None
        self.model_e = None
        self.model_c = None

    def _make_clf(self):
        if self.classifier == "prototype":
            return NearestCentroid()
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)

    @staticmethod
    def _score_clf(clf, X_scaled: np.ndarray) -> np.ndarray:
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X_scaled)[:, 1]
        d1 = np.linalg.norm(X_scaled - clf.centroids_[1], axis=1)
        d0 = np.linalg.norm(X_scaled - clf.centroids_[0], axis=1)
        return 1.0 / (1.0 + np.exp(-(d0 - d1)))

    def fit(self, df_z: pd.DataFrame, target_col: str = "guilt_primary"):
        gsr_avail = [c for c in GSR_FEATURES if c in df_z.columns]
        eeg_avail = [
            c for c in df_z.columns
            if c.startswith("eeg_") and not c.startswith("eeg_windows") and c not in ("eeg_valid", "eeg_faa_alpha")
        ]
        y = df_z[target_col].astype(int).to_numpy()

        fg, _ = f_classif(np.nan_to_num(df_z[gsr_avail].to_numpy(dtype=float)), y)
        fe, _ = f_classif(np.nan_to_num(df_z[eeg_avail].to_numpy(dtype=float)), y)
        self.selected_gsr = [gsr_avail[i] for i in np.argsort(np.nan_to_num(fg))[::-1][: min(self.k_gsr, len(gsr_avail))]]
        self.selected_eeg = [eeg_avail[i] for i in np.argsort(np.nan_to_num(fe))[::-1][: min(self.k_eeg, len(eeg_avail))]]

        Xg = self.scaler_g.fit_transform(df_z[self.selected_gsr].to_numpy(dtype=float))
        Xe = self.scaler_e.fit_transform(df_z[self.selected_eeg].to_numpy(dtype=float))
        Xc = self.scaler_c.fit_transform(df_z[self.selected_gsr + self.selected_eeg].to_numpy(dtype=float))

        self.model_g = self._make_clf().fit(Xg, y)
        self.model_e = self._make_clf().fit(Xe, y)
        self.model_c = self._make_clf().fit(Xc, y)
        return self

    def predict_proba(self, df_z: pd.DataFrame) -> np.ndarray:
        Xg = self.scaler_g.transform(df_z[self.selected_gsr].to_numpy(dtype=float))
        Xe = self.scaler_e.transform(df_z[self.selected_eeg].to_numpy(dtype=float))
        Xc = self.scaler_c.transform(df_z[self.selected_gsr + self.selected_eeg].to_numpy(dtype=float))

        pg = self._score_clf(self.model_g, Xg)
        pe = self._score_clf(self.model_e, Xe)
        pc = self._score_clf(self.model_c, Xc)

        if self.modality == "GSR":
            return pg
        if self.modality == "EEG":
            return pe
        if self.modality == "LateFusion":
            return 0.5 * (pg + pe)
        return pc

    def predict(self, df_z: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df_z) >= threshold).astype(int)


# ==============================================================================
# 3. FEATURE RELEVANCE RANKER (WHICH GSR & EEG FEATURES PREDICT GUILT?)
# ==============================================================================

def rank_relevant_gsr_eeg_features(
    verified_df: pd.DataFrame, target_col: str = "guilt_primary", k_gsr: int = 3, k_eeg: int = 5, n_repeats: int = 5
) -> tuple:
    """
    Evaluates PhysiologicalGuiltDetector via 5x5 participant-grouped cross-validation AND
    computes the exact relevance of every GSR and EEG feature across the 25 training folds.
    """
    gsr_cols = [c for c in GSR_FEATURES if c in verified_df.columns]
    eeg_cols = [
        c for c in verified_df.columns
        if c.startswith("eeg_") and not c.startswith("eeg_windows") and c not in ("eeg_valid", "eeg_faa_alpha")
    ]
    all_phys = gsr_cols + eeg_cols

    raw_clean = verified_df.dropna(subset=all_phys + [target_col, "participant_id"]).copy().reset_index(drop=True)
    z_df = raw_clean.copy()
    z_df[all_phys] = zscore_within_participant(raw_clean, all_phys)
    z_df = z_df.dropna(subset=all_phys).reset_index(drop=True)

    y = z_df[target_col].astype(int).to_numpy()
    g = z_df["participant_id"].to_numpy()
    Xg = z_df[gsr_cols].to_numpy(dtype=float)
    Xe = z_df[eeg_cols].to_numpy(dtype=float)

    gsr_sel_counts = np.zeros(len(gsr_cols))
    eeg_sel_counts = np.zeros(len(eeg_cols))
    gsr_weights, eeg_weights = [], []
    total_folds = 0

    oof = {m: np.full((n_repeats, len(y)), np.nan) for m in ("GSR", "EEG", "EEG+GSR", "LateFusion", "Prototype_LateFusion")}

    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + r)
        for tr, te in cv.split(z_df, y, g):
            total_folds += 1
            fg, _ = f_classif(Xg[tr], y[tr])
            fe, _ = f_classif(Xe[tr], y[tr])
            top_g = np.argsort(np.nan_to_num(fg))[::-1][:k_gsr]
            top_e = np.argsort(np.nan_to_num(fe))[::-1][:k_eeg]
            gsr_sel_counts[top_g] += 1
            eeg_sel_counts[top_e] += 1

            # Fit full modality models on training fold to record standardized weights
            mg_full = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(Xg[tr], y[tr])
            me_full = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(Xe[tr], y[tr])
            gsr_weights.append(mg_full.named_steps["c"].coef_[0])
            eeg_weights.append(me_full.named_steps["c"].coef_[0])

            # Evaluate unbiased in-fold selected detectors on unseen participants te
            for mod in ("GSR", "EEG", "EEG+GSR", "LateFusion"):
                det = PhysiologicalGuiltDetector(modality=mod, k_gsr=k_gsr, k_eeg=k_eeg, classifier="logreg").fit(z_df.iloc[tr], target_col)
                oof[mod][r, te] = det.predict_proba(z_df.iloc[te])

            det_proto = PhysiologicalGuiltDetector(modality="LateFusion", k_gsr=k_gsr, k_eeg=k_eeg, classifier="prototype").fit(z_df.iloc[tr], target_col)
            oof["Prototype_LateFusion"][r, te] = det_proto.predict_proba(z_df.iloc[te])

    # Within-subject Spearman correlation with target_col
    R = rankdata(z_df[all_phys].to_numpy(), axis=0)
    t_rank = rankdata(y)
    Rc = R - R.mean(0)
    tc = t_rank - t_rank.mean()
    rhos = (Rc * tc[:, None]).sum(0) / (np.sqrt((Rc ** 2).sum(0)) * np.sqrt((tc ** 2).sum()) + 1e-12)

    gw = np.vstack(gsr_weights)
    ew = np.vstack(eeg_weights)
    sel_pcts = np.concatenate([100.0 * gsr_sel_counts / total_folds, 100.0 * eeg_sel_counts / total_folds])
    mean_w = np.concatenate([gw.mean(axis=0), ew.mean(axis=0)])
    std_w = np.concatenate([gw.std(axis=0), ew.std(axis=0)])

    desc = raw_clean[all_phys].agg(["count", "mean", "median", "std", "min", "max"]).T.reset_index()
    desc.rename(columns={"index": "feature"}, inplace=True)

    ranking_df = pd.DataFrame(
        {
            "target": target_col,
            "feature": all_phys,
            "modality": ["GSR" if c.startswith("gsr_") else "EEG" for c in all_phys],
            "unbiased_fold_selection_pct": np.round(sel_pcts, 1),
            "spearman_rho_within_subj": np.round(rhos, 4),
            "logreg_weight_mean": np.round(mean_w, 4),
            "logreg_weight_std": np.round(std_w, 4),
            "direction_in_guilt": np.where(rhos > 0, "Higher in Guilt", "Lower in Guilt"),
        }
    ).merge(desc, on="feature", how="left")

    ranking_df = ranking_df.sort_values(
        ["modality", "unbiased_fold_selection_pct", "logreg_weight_mean"], ascending=[False, False, True]
    ).reset_index(drop=True)

    perf_summary = {
        mod: float(np.mean([roc_auc_score(y, oof[mod][r]) for r in range(n_repeats)]))
        for mod in oof
    }
    perf_summary["n_trials"] = len(z_df)
    perf_summary["n_pos"] = int(y.sum())
    perf_summary["n_participants"] = int(z_df["participant_id"].nunique())
    return ranking_df, perf_summary




def run_two_phase_and_fused_exports(trials: pd.DataFrame, features: pd.DataFrame, out_dir: Path) -> None:
    """
    Runs Phase 1 (Database & Guilt Pool Model), Phase 2 (Physiological Guilt Detector & Feature Ranker),
    and exports `fused_guilt_master_table.csv`, `relevant_gsr_eeg_features_ranked.csv`,
    `physiological_guilt_detector_benchmark.csv`, and `database_guilt_pool_top_predictors.csv`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if features is None or features.empty:
        return

    base_trials = trials if (trials is not None and not trials.empty) else features
    gb_pool = base_trials[base_trials["part_of_guilt_block"].astype(bool)].copy()
    if not gb_pool.empty and gb_pool["guilt_primary"].nunique() >= 2:
        db_model = DatabaseGuiltPoolModel(include_ratings=True).fit(gb_pool, "guilt_primary")
        db_model.top_database_drivers(top_k=12).to_csv(out_dir / "database_guilt_pool_top_predictors.csv", index=False)

    ver_df = features[features["has_gsr"].astype(bool) & features["has_eeg"].astype(bool)].copy()
    if ver_df.empty:
        return

    ver_df["fear_primary"] = _clean_str_col(ver_df["final_emotion_label"]) == "fear"
    felt_clean = _clean_str_col(ver_df["final_emotion_label"])

    phys_tasks = [
        ("A. All Verified Trials: Primary Guilt vs Not", ver_df, "guilt_primary"),
        ("B. Guilt Pool Only: Felt Guilt vs Resistant", ver_df[ver_df["part_of_guilt_block"].astype(bool)], "guilt_primary"),
        ("C. All Verified Trials: Guilt Block vs Other Blocks", ver_df, "part_of_guilt_block"),
        ("D. All Verified Trials: Any Guilt (Q1/Q2) vs None", ver_df, "guilt_any"),
        ("E. Guilt Pool Only: Guilt vs Sadness", ver_df[ver_df["part_of_guilt_block"].astype(bool) & felt_clean.isin(["guilt", "sadness"])], "guilt_primary"),
        ("F. Direct Contrast: Guilt vs Fear", ver_df[felt_clean.isin(["guilt", "fear"])], "guilt_primary"),
    ]

    all_rankings, phys_bench_rows = [], []
    for task_label, sub_df, tgt_col in phys_tasks:
        if len(sub_df) < 15 or sub_df[tgt_col].nunique() < 2:
            continue
        try:
            rk_df, perf = rank_relevant_gsr_eeg_features(sub_df, target_col=tgt_col)
            rk_df["task_name"] = task_label
            all_rankings.append(rk_df)
            phys_bench_rows.append({"Task": task_label, **perf})
        except Exception as exc:
            print(f"Skipping {task_label}: {exc}")

    if phys_bench_rows:
        pd.DataFrame(phys_bench_rows).to_csv(out_dir / "physiological_guilt_detector_benchmark.csv", index=False)
    if all_rankings:
        pd.concat(all_rankings, ignore_index=True).to_csv(out_dir / "relevant_gsr_eeg_features_ranked.csv", index=False)

    # Build fused_guilt_master_table.csv combining exact 5 tags + metadata + Phase 1/2/Fused probabilities + 15 FOI columns
    gsr_cols = [c for c in GSR_FEATURES if c in ver_df.columns]
    eeg_cols = [c for c in ver_df.columns if c.startswith("eeg_") and not c.startswith("eeg_windows") and c not in ("eeg_valid", "eeg_faa_alpha")]
    phys_all = gsr_cols + eeg_cols

    ver_clean = ver_df.dropna(subset=phys_all).copy().reset_index(drop=True)
    ver_z = ver_clean.copy()
    ver_z[phys_all] = zscore_within_participant(ver_clean, phys_all)
    ver_z = ver_z.dropna(subset=phys_all).reset_index(drop=True)

    if len(ver_z) >= 20 and ver_z["guilt_primary"].nunique() == 2:
        y = ver_z["guilt_primary"].astype(int).to_numpy()
        g = ver_z["participant_id"].to_numpy()
        n_splits = min(5, ver_z.loc[y == 1, "participant_id"].nunique(), ver_z.loc[y == 0, "participant_id"].nunique())
        if n_splits >= 2:
            oof_p1 = np.full(len(y), np.nan)
            oof_p2_g = np.full(len(y), np.nan)
            oof_p2_e = np.full(len(y), np.nan)
            oof_p2_f = np.full(len(y), np.nan)
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
            for tr, te in cv.split(ver_z, y, g):
                m1 = DatabaseGuiltPoolModel(include_ratings=True).fit(ver_z.iloc[tr], "guilt_primary")
                oof_p1[te] = m1.predict_proba(ver_z.iloc[te])
                det_g = PhysiologicalGuiltDetector(modality="GSR", k_gsr=TOP_K_GSR, k_eeg=TOP_K_EEG).fit(ver_z.iloc[tr], "guilt_primary")
                det_e = PhysiologicalGuiltDetector(modality="EEG", k_gsr=TOP_K_GSR, k_eeg=TOP_K_EEG).fit(ver_z.iloc[tr], "guilt_primary")
                pg = det_g.predict_proba(ver_z.iloc[te])
                pe = det_e.predict_proba(ver_z.iloc[te])
                oof_p2_g[te] = pg
                oof_p2_e[te] = pe
                oof_p2_f[te] = 0.5 * (pg + pe)

            oof_fused = 0.75 * oof_p1 + 0.25 * oof_p2_g
            pred_df = pd.DataFrame({
                "participant_id": ver_z["participant_id"],
                "day": ver_z["day"].astype(int),
                "start_marker": pd.to_numeric(ver_z["start_marker"]),
                "phase1_db_guilt_prob": np.round(oof_p1, 4),
                "phase2_gsr_guilt_prob": np.round(oof_p2_g, 4),
                "phase2_eeg_guilt_prob": np.round(oof_p2_e, 4),
                "phase2_phys_fused_prob": np.round(oof_p2_f, 4),
                "fused_db_plus_phys_prob": np.round(oof_fused, 4),
                "phys_indicates_guilt": oof_p2_g >= 0.5,
                "fused_indicates_guilt": oof_fused >= 0.5,
            })

            master_df = ver_df.copy()
            master_df["day"] = master_df["day"].astype(int)
            master_df["start_marker"] = pd.to_numeric(master_df["start_marker"])
            master_df["eeg_valid"] = True
            master_df["gsr"] = pd.to_numeric(master_df["gsr_tonic_mean_uS"], errors="coerce").round(6)
            master_df = master_df.merge(pred_df, on=KEYS, how="left")

            foi_cols = [c for c in FOI_ORDERED_COLS if c in master_df.columns]
            master_cols = [
                "participant_id", "day", "start_marker", "eeg_valid", "gsr",
                "video", "video_theme", "video_duration_s", "cohort", "gender", "age",
                "default_emotion_label", "final_emotion_label", "secondary_emotions",
                "part_of_guilt_block", "guilt_primary", "guilt_secondary", "guilt_first_in_secondary", "guilt_any",
                "rating_valence", "rating_arousal",
                "phase1_db_guilt_prob", "phase2_gsr_guilt_prob", "phase2_eeg_guilt_prob", "phase2_phys_fused_prob", "fused_db_plus_phys_prob",
                "phys_indicates_guilt", "fused_indicates_guilt",
            ] + foi_cols
            master_cols = [c for c in master_cols if c in master_df.columns]
            master_df[master_cols].sort_values(KEYS).reset_index(drop=True).to_csv(out_dir / "fused_guilt_master_table.csv", index=False)


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Support both full BDF cloud extraction and local cached CSV execution
    cached_ver = out_dir / "participant_trials_verified_table.csv"
    cached_tri = out_dir / "participant_trials_table.csv"
    if not (data_dir / "labels_train.csv").exists() and cached_ver.exists():
        print(f"Loading cached verified features from {cached_ver}")
        features = pd.read_csv(cached_ver)
        trials = pd.read_csv(cached_tri) if cached_tri.exists() else features.copy()
        labels_all = trials.copy()
    else:
        labels_all = load_labels(data_dir)
        features, trials = run_multimodal_pipeline(data_dir, out_dir, SCOPE, labels_all=labels_all)

    if features is None or features.empty:
        print("No trial features extracted. Check dataset paths and BDF files.")
        return

    corr = correlation_analysis(features, within_subject=True)
    coupling = cross_modal_eeg_gsr_coupling(features, within_subject=True)
    contrast = within_subject_contrast(features, "guilt_primary")

    corr.to_csv(out_dir / "correlations.csv", index=False)
    coupling.to_csv(out_dir / "eeg_gsr_cross_modal_coupling.csv", index=False)
    contrast.to_csv(out_dir / "within_subject_contrast.csv", index=False)

    save_corr_heatmap(corr, out_dir / "correlation_heatmap.png")
    save_coupling_heatmap(coupling, out_dir / "eeg_gsr_coupling_heatmap.png")

    bench, fusion, imp_df = run_benchmark(features, **BENCH_KW)
    bench.to_csv(out_dir / "benchmark.csv", index=False)
    fusion.to_csv(out_dir / "fusion_deltas.csv", index=False)
    imp_df.to_csv(out_dir / "model_feature_importances.csv", index=False)

    # Export the 4 core CSV tables + full validity & feature summary tables
    sel_sub = imp_df[(imp_df["norm"] == "within-subject z") & (imp_df["model"] == "LogReg")] if not imp_df.empty else pd.DataFrame()
    export_validity_and_feature_tables(trials, features, sel_sub, out_dir)
    run_two_phase_and_fused_exports(trials, features, out_dir)

    save_benchmark_plot(bench, out_dir / "benchmark_within_subject_z.png", norm="within-subject z")
    save_benchmark_plot(bench, out_dir / "benchmark_none.png", norm="none")
    save_feature_importance_plot(imp_df, out_dir / "feature_importance.png")

    build_report(labels_all, features, corr, coupling, contrast, bench, fusion, imp_df, out_dir / "guilt_report.md")
    print("Pipeline v7 complete! Saved all CSVs, PNG figures, and guilt_report.md to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("GUILT_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GUILT_OUT_DIR", "./out")))
    args = parser.parse_args()
    process(args.data, args.out)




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

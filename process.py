"""
Multimodal Guilt Analysis v4 (Cloud GPU & Local Ready): EEG + GSR, Trial-Level, Subject-Independent

Upgrades over v3:
1. Cloud-GPU CLI & Pipeline Entrypoint (`process.py --data ./data --out ./out`) + headless PNG figure exports.
2. Signal Hygiene Fix: Applies 50 Hz power-line notch + 1-45 Hz bandpass + MAD bad-channel rejection BEFORE
   Common Average Reference (CAR) so DC offsets / mains noise do not bleed across channels.
3. Optional-Feature NaN Fix: Separates `eeg_faa_alpha` from core complete-case filtering so participants
   without F3/F4/AF3/AF4/F7/F8 channels are never silently dropped.
4. Trial-Level Temporal Trajectory: Adds late-vs-early (5-10s minus 0-5s) EEG band power shift features
   while maintaining strictly 1 row per trial (zero pseudo-replication).
5. Cohort & Clip Metadata Integration: Joins `videos/videos.csv` (for clip duration & theme) and
   `participants_train.csv` (cohort, age, gender demographics) when present.
6. Direct EEG-GSR Cross-Modal Coupling: Computes participant-clustered Spearman correlations + BH-FDR
   between autonomic sweat responses and cortical EEG bands (`eeg_gsr_cross_modal_coupling.csv`).
7. Model Interpretability & Task D: Extracts standardized LogReg weights & RandomForest importances
   (`model_feature_importances.csv`) and adds Task D (any felt guilt in Q1 or Q2 vs. no guilt).
8. Exports verified `participant_id, day, start_marker` lookup tables (`participant_markers_only.csv`
   and `participant_trials_verified_table.csv`).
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Official hackathon BDF loader
for _candidate in [Path(__file__).resolve().parent / "starting_notebooks", Path(__file__).resolve().parent]:
    if _candidate.exists():
        sys.path.insert(0, str(_candidate))
try:
    from bdf_loader import load_bdf
except ImportError:
    load_bdf = None

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ------------------------------- configuration -------------------------------
TRIAL_MIN_S = 10.0        # minimum video duration
ANALYSIS_S = 10.0         # analysed window from video onset
BASELINE_S = 2.0          # pre-onset baseline for GSR
EEG_WINDOW_S = 2.0
EEG_OVERLAP = 0.5
FILTER_PAD_S = 2.0        # context either side of the trial to reduce filter edge effects
EEG_SCALE_TO_V = 1e-6     # loader returns microvolts
EEG_PTP_REJECT_V = 200e-6 # reject window if >25% of channels exceed this peak-to-peak range
EEG_MIN_VALID_WINDOWS = 3
SCR_MIN_PROMINENCE_uS = 0.05
NOTCH_FREQ_HZ = 50.0      # European 50 Hz mains power-line frequency (HABS / Orsay)
SCOPE = "all"             # "all" = every labelled trial >= 10 s; "guilt_relevant" = guilt-only subset
FORCE_RECOMPUTE = True
SEED = 42

# Full publication-grade benchmark budget
BENCH_KW = dict(n_repeats=5, n_perm=100, n_boot=1000)

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
EEG_METRICS = ["power", "entropy", "activity", "mobility", "complexity"]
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
REQUIRED_LABEL_COLS = KEYS + ["default_emotion_label", "final_emotion_label", "secondary_emotions"]


# ==============================================================================
# 1. LABELS, METADATA JOINS, GUILT CONDITIONS & SAMPLE SUMMARY
# ==============================================================================

def parse_secondary(value):
    """'sadness, guilt' -> ['sadness', 'guilt']; NaN/None/'' -> []."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    if s.lower() in ("", "nan", "none"):
        return []
    return [e.strip().lower() for e in re.split(r"[,;|]", s) if e.strip()]


def add_guilt_flags(labels: pd.DataFrame) -> pd.DataFrame:
    out = labels.copy()
    intended = out["default_emotion_label"].astype(str).str.strip().str.lower()
    felt = out["final_emotion_label"].astype(str).str.strip().str.lower()
    sec = out["secondary_emotions"].map(parse_secondary)
    out["part_of_guilt_block"] = intended.eq("guilt")
    out["guilt_primary"] = felt.eq("guilt")
    out["guilt_secondary"] = sec.map(lambda l: "guilt" in l)
    out["guilt_first_in_secondary"] = sec.map(lambda l: len(l) > 0 and l[0] == "guilt")
    out["guilt_any"] = out["guilt_primary"] | out["guilt_secondary"]
    out["is_guilt_relevant"] = out["part_of_guilt_block"] | out["guilt_any"]
    return out


def load_labels(data_dir: Path, min_duration: float = TRIAL_MIN_S) -> pd.DataFrame:
    """Load all labelled trials >= min_duration, joining clip & participant metadata if available."""
    data_dir = Path(data_dir)
    path = data_dir / "labels_train.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    labels = pd.read_csv(path, na_values=["TESTSUBJECT"])
    missing = [c for c in REQUIRED_LABEL_COLS if c not in labels.columns]
    if missing:
        raise KeyError(f"labels_train.csv is missing columns: {missing}")

    # Drop held-out TESTSUBJECT rows lacking emotion labels
    labels = labels.dropna(subset=KEYS + ["final_emotion_label"]).copy()
    labels["day"] = pd.to_numeric(labels["day"]).astype(int)
    labels["start_marker"] = pd.to_numeric(labels["start_marker"])
    labels = add_guilt_flags(labels)

    # Join videos/videos.csv if available for clip duration & theme
    videos_path = data_dir / "videos" / "videos.csv"
    if videos_path.exists() and "video" in labels.columns:
        vmeta = pd.read_csv(videos_path)
        if "video" in vmeta.columns:
            vmeta = vmeta.drop_duplicates(subset=["video"]).set_index("video")
            if "duration" not in labels.columns and "duration" in vmeta.columns:
                labels["duration"] = labels["video"].map(vmeta["duration"])
            if "video_theme" not in labels.columns and "video_theme" in vmeta.columns:
                labels["video_theme"] = labels["video"].map(vmeta["video_theme"])

    # Join participants_train.csv if available for cohort, age, gender
    part_path = data_dir / "participants_train.csv"
    if part_path.exists():
        pmeta = pd.read_csv(part_path, na_values=["TESTSUBJECT"])
        if "participant_id" in pmeta.columns:
            demo_cols = [c for c in ["participant_id", "cohort", "age", "gender", "sex"] if c in pmeta.columns]
            pmeta = pmeta[demo_cols].drop_duplicates(subset=["participant_id"])
            labels = labels.merge(pmeta, on="participant_id", how="left")

    if "duration" in labels.columns:
        n0 = len(labels)
        labels = labels[labels["duration"] >= min_duration].copy()
        print(f"Duration filter (>= {min_duration}s): kept {len(labels)}/{n0} trials")
    else:
        print("Note: no 'duration' column in labels; enforcing 10s length during BDF extraction.")

    dup = labels.duplicated(KEYS).sum()
    if dup:
        print(f"WARNING: {dup} duplicated (participant_id, day, start_marker) rows; keeping first.")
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
        p_ages = t.drop_duplicates("participant_id")["age"].dropna()
        overview_dict["participant age mean (years)"] = float(p_ages.mean())
        overview_dict["participant age std (years)"] = float(p_ages.std())
    overview = pd.Series(overview_dict)

    active_flags = [f for f in FLAGS if f in t.columns]
    cond = pd.DataFrame(
        {
            "n_trials": [int(t[f].sum()) for f in active_flags],
            "pct_of_trials": [100 * t[f].mean() for f in active_flags],
            "n_participants_with_>=1": [t.loc[t[f], "participant_id"].nunique() for f in active_flags],
        },
        index=active_flags,
    )

    block = t[t["part_of_guilt_block"]]
    nb = len(block)
    disc = {}
    if nb:
        felt = int(block["guilt_primary"].sum())
        sec_only = int((~block["guilt_primary"] & block["guilt_secondary"]).sum())
        resistant = int((~block["guilt_primary"] & ~block["guilt_secondary"]).sum())
        outside = int((~t["part_of_guilt_block"] & t["guilt_primary"]).sum())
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

    ct = pd.crosstab(
        t["part_of_guilt_block"],
        t["guilt_primary"],
        rownames=["intended guilt block"],
        colnames=["felt primary guilt"],
    )
    phi = np.nan
    if ct.shape == (2, 2):
        a, b, c, d = ct.iloc[0, 0], ct.iloc[0, 1], ct.iloc[1, 0], ct.iloc[1, 1]
        den = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
        phi = (a * d - b * c) / den if den else np.nan

    per_video = None
    if "video" in t.columns and nb:
        per_video = (
            block.groupby("video")["guilt_primary"]
            .agg(n="count", pct_felt=lambda s: 100 * s.mean())
            .sort_values("pct_felt", ascending=False)
        )

    return dict(
        overview=overview,
        conditions=cond,
        discrepancy=disc,
        contingency=ct,
        phi_intended_vs_felt=phi,
        per_video=per_video,
    )


def build_participant_trial_table(trials: pd.DataFrame, out_dir: Path):
    meta_cols = [
        "video",
        "video_theme",
        "duration",
        "cohort",
        "age",
        "gender",
        "sex",
        "default_emotion_label",
        "final_emotion_label",
        "secondary_emotions",
    ]
    cols = [c for c in KEYS + meta_cols + FLAGS + ["rating_valence", "rating_arousal"] if c in trials.columns]
    table = trials[cols].sort_values(KEYS).reset_index(drop=True)

    summary = table.groupby(["participant_id", "day"], as_index=False).agg(
        n_trials=("start_marker", "count"),
        start_markers=("start_marker", lambda x: ",".join(map(str, x))),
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


# ==============================================================================
# 2. SIGNAL PREPROCESSING & FEATURE EXTRACTION (EEG + GSR)
# ==============================================================================

def make_sos(fs, lo, hi, order=4):
    if hi >= fs / 2:
        raise ValueError(f"Band {lo}-{hi} Hz needs fs > {2 * hi} Hz (got {fs}).")
    return butter(order, [lo, hi], btype="band", fs=fs, output="sos")


def apply_notch_sos(seg: np.ndarray, fs: float, freq: float = NOTCH_FREQ_HZ, q: float = 30.0) -> np.ndarray:
    """Zero-phase notch filter for 50 Hz mains (and 100 Hz harmonic if below Nyquist)."""
    out = seg
    for f0 in (freq, 2.0 * freq):
        if f0 < (fs / 2.0) - 2.0:
            b, a = iirnotch(w0=f0, Q=q, fs=fs)
            sos = tf2sos(b, a)
            out = sosfiltfilt(sos, out, axis=-1)
    return out


def hjorth(x):
    """Hjorth activity, mobility, complexity along the last axis (vectorised over channels)."""
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    v0, v1, v2 = np.var(x, -1), np.var(dx, -1), np.var(ddx, -1)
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
    """
    eeg: (n_ch, n_samples) in volts.
    Order of operations:
      1. Linear detrend + 50 Hz notch + 1-45 Hz broadband filter BEFORE CAR
      2. MAD bad-channel rejection + Common Average Reference (CAR)
      3. Zero-phase band-pass per frequency band
      4. 2 s windows (50% overlap) with peak-to-peak artifact rejection
      5. Trial-level mean + late-vs-early temporal shift (1 row per trial)
    """
    n = eeg.shape[1]
    pad = int(FILTER_PAD_S * fs)
    s0, s1 = max(0, trial_start - pad), min(n, trial_end + pad)
    seg = eeg[:, s0:s1].astype(float)
    if not np.isfinite(seg).all():
        return None, 0, 0

    # 1. Remove DC trend, 50 Hz power-line noise, and slow drifts BEFORE CAR
    seg = detrend(seg, axis=-1, type="linear")
    seg = apply_notch_sos(seg, fs, freq=NOTCH_FREQ_HZ)
    broad_pre_car = sosfiltfilt(make_sos(fs, 1.0, 45.0), seg, axis=-1)

    # 2. Exclude extreme-variance outlier channels before computing Common Average Reference
    ch_std = np.std(broad_pre_car, axis=1)
    med_std = np.median(ch_std)
    mad_std = np.median(np.abs(ch_std - med_std)) + 1e-12
    clean_ch = (ch_std > 1e-9) & (ch_std < med_std + 6.0 * 1.4826 * mad_std)
    if clean_ch.sum() >= 4:
        ref = broad_pre_car[clean_ch].mean(axis=0, keepdims=True)
    else:
        ref = broad_pre_car.mean(axis=0, keepdims=True)

    broad = broad_pre_car - ref
    seg_car = seg - ref
    filt = {b: sosfiltfilt(make_sos(fs, lo, hi), seg_car, axis=-1) for b, (lo, hi) in BANDS.items()}

    off = trial_start - s0
    wlen = int(EEG_WINDOW_S * fs)
    step = max(1, int(wlen * (1 - EEG_OVERLAP)))
    pair = _find_asym_pair(eeg_names) if eeg_names is not None else None

    win_feats, win_times, n_win = [], [], 0
    for ws in range(0, (trial_end - trial_start) - wlen + 1, step):
        n_win += 1
        a, b = off + ws, off + ws + wlen
        w = broad[:, a:b]
        ptp = np.ptp(w, axis=1)
        if np.mean((ptp > EEG_PTP_REJECT_V) | (ptp < 1e-9)) > 0.25:
            continue

        f, psd = welch(w, fs=fs, nperseg=wlen, window="hann", detrend="constant", axis=-1)
        tot_mask = (f >= 1.0) & (f <= 45.0)
        total = _trapz(psd[:, tot_mask], f[tot_mask], axis=-1)

        feat = {}
        for band, (lo, hi) in BANDS.items():
            m = (f >= lo) & (f < hi)
            absp = _trapz(psd[:, m], f[m], axis=-1)
            feat[f"eeg_{band}_power"] = np.mean(np.log10(absp / (total + 1e-30) + 1e-12))
            p = psd[:, m] / (psd[:, m].sum(-1, keepdims=True) + 1e-30)
            ent = -(p * np.log(p + 1e-12)).sum(-1) / np.log(m.sum())
            feat[f"eeg_{band}_entropy"] = np.mean(ent)

            act, mob, comp = hjorth(filt[band][:, a:b])
            feat[f"eeg_{band}_activity"] = np.nanmean(np.log10(act + 1e-30))
            feat[f"eeg_{band}_mobility"] = np.nanmean(mob)
            feat[f"eeg_{band}_complexity"] = np.nanmean(comp)

            if band == "alpha" and pair is not None:
                la = np.log10(absp + 1e-30)
                feat["eeg_faa_alpha"] = float(la[pair[1]] - la[pair[0]])

        win_feats.append(feat)
        win_times.append(ws / fs)

    if len(win_feats) < EEG_MIN_VALID_WINDOWS:
        return None, len(win_feats), n_win

    wdf = pd.DataFrame(win_feats)
    agg = wdf.mean().to_dict()

    # Temporal trajectory: second half (5-10s) minus first half (0-5s) of trial
    mid_s = ANALYSIS_S / 2.0
    wt = np.asarray(win_times)
    early_mask = wt < mid_s
    late_mask = wt >= mid_s
    for band in BANDS:
        col = f"eeg_{band}_power"
        if early_mask.any() and late_mask.any():
            agg[f"eeg_{band}_power_delta_late_early"] = float(
                wdf.loc[late_mask, col].mean() - wdf.loc[early_mask, col].mean()
            )
        else:
            agg[f"eeg_{band}_power_delta_late_early"] = 0.0

    return agg, len(win_feats), n_win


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
    if np.std(seg) < 1e-6:  # flat / disconnected sensor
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


# ==============================================================================
# 3. MULTIMODAL EXTRACTION PIPELINE (ONE ROW PER TRIAL)
# ==============================================================================

def process_recording(eeg_v, gsr, fs, events, day_trials, eeg_names, stats):
    rows = []
    for _, trial in day_trials.iterrows():
        hit = events.loc[events["code"] == trial["start_marker"], "time"]
        if hit.empty:
            stats["marker_not_found"] += 1
            continue
        t0 = int(round(float(hit.iloc[0]) * fs))
        t1 = t0 + int(round(ANALYSIS_S * fs))
        if t0 < 0 or t1 > eeg_v.shape[1] or t1 > len(gsr):
            stats["beyond_recording"] += 1
            continue
        b0 = max(0, t0 - int(BASELINE_S * fs))
        g = extract_gsr_features(gsr, fs, t0, t1, b0)
        e, n_ok, n_win = eeg_trial_features(eeg_v, fs, t0, t1, eeg_names)

        row = trial.to_dict()
        row.update(g)
        row["has_gsr"] = bool(np.isfinite(g["gsr_tonic_mean_uS"]))
        row["has_eeg"] = e is not None
        row["eeg_windows_valid"] = n_ok
        row["eeg_windows_total"] = n_win
        if e is not None:
            row.update(e)

        stats["gsr_ok"] += int(row["has_gsr"])
        stats["eeg_ok"] += int(row["has_eeg"])
        stats["trials_extracted"] += 1
        rows.append(row)
    return rows


def run_multimodal_pipeline(data_dir: Path, out_dir: Path, scope: str = SCOPE):
    if load_bdf is None:
        raise RuntimeError("bdf_loader is unavailable; cannot read BDF files.")
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    labels = load_labels(data_dir)
    trials = labels if scope == "all" else labels[labels["is_guilt_relevant"]].copy()
    build_participant_trial_table(trials, out_dir)

    stats, rows, printed_scale = Counter(), [], False
    for p_id, p_df in trials.groupby("participant_id"):
        for day, day_df in p_df.groupby("day"):
            bdf_path = data_dir / "CURATED" / p_id / f"{p_id}_day-{int(day)}_task-emotion-video_multimodal.bdf"
            if not bdf_path.exists():
                alt_path = data_dir / "PREPROCESSED" / p_id / f"{p_id}_day-{int(day)}_task-emotion-video_multimodal.bdf"
                bdf_path = alt_path if alt_path.exists() else bdf_path
            if not bdf_path.exists():
                stats["missing_bdf"] += len(day_df)
                continue

            try:
                raw, data_df, channels = load_bdf(bdf_path)
                fs = float(raw.info["sfreq"])
                eeg_cols = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()
                gsr_rows = channels.loc[
                    channels["modality"].astype(str).str.lower().isin(["gsr", "eda", "sc"]),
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

    # Export verified trial tables & standalone (participant_id, day, start_marker) lookup
    if not features.empty:
        verified_df = features[features["has_gsr"] & features["has_eeg"]].copy()
        verified_df.to_csv(out_dir / "participant_trials_verified_table.csv", index=False)
        verified_df[KEYS].drop_duplicates().to_csv(out_dir / "participant_markers_only.csv", index=False)

    print(
        f"Requested trials: {len(trials)} | extracted: {stats['trials_extracted']} | "
        f"with GSR: {stats['gsr_ok']} | with EEG: {stats['eeg_ok']}"
    )
    print("Drop reasons:", {k: v for k, v in stats.items() if k not in ("trials_extracted", "gsr_ok", "eeg_ok")})
    return features, trials


# ==============================================================================
# 4. CORRELATIONS, CROSS-MODAL EEG-GSR COUPLING & WITHIN-SUBJECT CONTRAST
# ==============================================================================

def feature_groups(df, include_optional_faa=False):
    gsr = [c for c in GSR_FEATURES if c in df.columns]
    eeg = [
        c
        for c in df.columns
        if c.startswith("eeg_")
        and not c.startswith("eeg_windows")
        and (include_optional_faa or c != "eeg_faa_alpha")
    ]
    return gsr, eeg


def describe_feature(f):
    if f.startswith("gsr_"):
        return "GSR", "-", f.replace("gsr_", "")
    parts = f.split("_")
    return "EEG", parts[1], "_".join(parts[2:])


def zscore_within_participant(df, cols, group="participant_id", min_n=5):
    g = df.groupby(group)[cols]
    z = (df[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    z[df.groupby(group)[cols[0]].transform("count") < min_n] = np.nan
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
    return df[df["has_gsr"] & df["has_eeg"]].dropna(subset=cols).reset_index(drop=True)


def correlation_analysis(
    features, targets=FLAGS, within_subject=True, n_boot=2000, min_class=10, seed=SEED
):
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    X = zscore_within_participant(d, cols) if within_subject else d[cols].copy()
    ok = X.notna().all(axis=1).to_numpy()
    d, X = d[ok].reset_index(drop=True), X[ok].to_numpy()

    R = rankdata(X, axis=0)
    uniq = d["participant_id"].unique()
    idx_by = [np.where(d["participant_id"].to_numpy() == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)

    rows = []
    for tgt in [t for t in targets if t in d.columns]:
        y = d[tgt].astype(int).to_numpy()
        n_pos = int(y.sum())
        if n_pos < min_class or len(y) - n_pos < min_class:
            print(f"[corr] skipping {tgt}: n_pos={n_pos}, n_neg={len(y) - n_pos}")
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
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        p = 2 * np.minimum(
            ((boots <= 0).sum(0) + 1) / (nb + 1),
            ((boots >= 0).sum(0) + 1) / (nb + 1),
        )
        for j, f in enumerate(cols):
            mod, band, metric = describe_feature(f)
            rows.append(
                dict(
                    target=tgt,
                    feature=f,
                    modality=mod,
                    band=band,
                    metric=metric,
                    rho=rho[j],
                    ci_lo=lo[j],
                    ci_hi=hi[j],
                    p_boot=min(p[j], 1.0),
                    n_trials=len(y),
                    n_pos=n_pos,
                    n_participants=len(uniq),
                )
            )
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_boot"].to_numpy())
        tbl["direction"] = np.where(tbl["rho"] > 0, "higher in guilt", "lower in guilt")
        tbl["abs_rho"] = tbl["rho"].abs()
    return tbl


def cross_modal_eeg_gsr_coupling(
    features, within_subject=True, n_boot=1000, seed=SEED
) -> pd.DataFrame:
    """Direct Spearman coupling between autonomic GSR metrics and cortical EEG features."""
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    if d.empty:
        return pd.DataFrame()

    X = zscore_within_participant(d, cols) if within_subject else d[cols].copy()
    ok = X.notna().all(axis=1).to_numpy()
    d = d[ok].reset_index(drop=True)
    X = X[ok].reset_index(drop=True)

    subsets = {"all_trials": np.ones(len(d), dtype=bool)}
    if "guilt_primary" in d.columns and d["guilt_primary"].sum() >= 15:
        subsets["guilt_primary_only"] = d["guilt_primary"].astype(bool).to_numpy()

    rng = np.random.default_rng(seed)
    rows = []
    for subset_name, mask in subsets.items():
        sub_d = d[mask].reset_index(drop=True)
        sub_X = X[mask].reset_index(drop=True)
        uniq = sub_d["participant_id"].unique()
        if len(uniq) < 5:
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
            lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
            p = 2 * np.minimum(
                ((boots <= 0).sum(0) + 1) / (nb + 1),
                ((boots >= 0).sum(0) + 1) / (nb + 1),
            )
            for j, e_col in enumerate(eeg):
                _, band, metric = describe_feature(e_col)
                rows.append(
                    dict(
                        subset=subset_name,
                        gsr_feature=g_col,
                        eeg_feature=e_col,
                        eeg_band=band,
                        eeg_metric=metric,
                        rho=rho[j],
                        ci_lo=lo[j],
                        ci_hi=hi[j],
                        p_boot=min(p[j], 1.0),
                        n_trials=len(sub_d),
                        n_participants=len(uniq),
                    )
                )

    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_boot"].to_numpy())
    return tbl


def within_subject_contrast(features, target="guilt_primary", min_each=2, min_subjects=6):
    """Per-participant mean(z-feature | target=1) - mean(z-feature | target=0); Wilcoxon across participants."""
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    d = complete_case(features, cols)
    Z = zscore_within_participant(d, cols)
    Z[["participant_id", target]] = d[["participant_id", target]]
    Z = Z.dropna(subset=cols)
    Z[target] = Z[target].astype(int)

    cnt = Z.groupby(["participant_id", target]).size().unstack(fill_value=0)
    good = cnt.index[(cnt.get(1, 0) >= min_each) & (cnt.get(0, 0) >= min_each)]
    m = Z.groupby(["participant_id", target])[cols].mean()

    rows = []
    if len(good) >= min_subjects:
        diff = m.xs(1, level=1).loc[good] - m.xs(0, level=1).loc[good]
        for f in cols:
            v = diff[f].to_numpy()
            try:
                p = wilcoxon(v).pvalue
            except ValueError:
                p = np.nan
            mod, band, metric = describe_feature(f)
            rows.append(
                dict(
                    target=target,
                    feature=f,
                    modality=mod,
                    band=band,
                    metric=metric,
                    median_diff_SD=np.median(v),
                    frac_subjects_positive=(v > 0).mean(),
                    n_subjects=len(v),
                    p_wilcoxon=p,
                )
            )
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl["q_fdr"] = bh_fdr(tbl["p_wilcoxon"].to_numpy())
    return tbl


def top_features(tbl, target, k_gsr=4, k_eeg=8):
    t = tbl[tbl["target"] == target]
    return pd.concat(
        [
            t[t["modality"] == "GSR"].nlargest(k_gsr, "abs_rho"),
            t[t["modality"] == "EEG"].nlargest(k_eeg, "abs_rho"),
        ]
    )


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
    stars = q.map(lambda v: "**" if v < 0.01 else "*" if v < 0.05 else "")
    annot = rho.round(2).astype(str) + stars
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(order) + 1.8))
    sns.heatmap(
        rho,
        cmap="coolwarm",
        center=0,
        annot=annot,
        fmt="",
        linewidths=0.4,
        cbar_kws={"label": "Spearman rho"},
        ax=ax,
        annot_kws={"fontsize": 7},
    )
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
    order = sorted(
        rho.index,
        key=lambda f: (list(BANDS).index(f.split("_")[1]) if f.split("_")[1] in BANDS else 99, f),
    )
    rho, q = rho.loc[order], q.loc[order]
    stars = q.map(lambda v: "**" if v < 0.01 else "*" if v < 0.05 else "")
    annot = rho.round(2).astype(str) + stars
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(order) + 2.0))
    sns.heatmap(
        rho,
        cmap="coolwarm",
        center=0,
        annot=annot,
        fmt="",
        linewidths=0.4,
        cbar_kws={"label": "Spearman rho"},
        ax=ax,
        annot_kws={"fontsize": 7},
    )
    ax.set_title("Cross-Modal Coupling: EEG Oscillations vs. Autonomic Sweat (GSR)", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ==============================================================================
# 5. SUBJECT-INDEPENDENT PREDICTABILITY BENCHMARK & INTERPRETABILITY
# ==============================================================================

def make_model(name):
    clf = {
        "LogReg": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        "SVM-RBF": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced"),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=SEED,
        ),
    }[name]()
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", clf),
        ]
    )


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
    names = list(feature_sets) + ([late] if late else [])
    oof = {n: np.full((n_repeats, len(y)), np.nan) for n in names}
    comb_weights = []

    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                continue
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

    weight_summary = None
    if comb_weights:
        W = np.vstack(comb_weights)
        weight_summary = pd.DataFrame(
            {
                "feature": col_names,
                "mean_importance": W.mean(axis=0),
                "std_importance": W.std(axis=0),
                "abs_mean_importance": np.abs(W.mean(axis=0)),
            }
        )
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
        wsa = [
            roc_auc_score(y[ix], mean_p[n][ix])
            for ix in idx_by.values()
            if ok[ix].all() and y[ix].sum() >= 2 and (1 - y[ix]).sum() >= 2
        ]
        summ[n] = dict(
            auc=np.mean(aucs),
            auc_sd_repeats=np.std(aucs, ddof=1) if len(aucs) > 1 else np.nan,
            macro_f1=np.mean(f1s),
            bal_acc=np.mean(bas),
            within_subj_auc=np.median(wsa) if wsa else np.nan,
            auc_ens=roc_auc_score(y[ok], mean_p[n][ok]),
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
        summ[n]["auc_lo"], summ[n]["auc_hi"] = (
            np.percentile(boot[n], [2.5, 97.5]) if len(boot[n]) > 20 else (np.nan, np.nan)
        )
    return summ, boot


def fusion_deltas(summ, boot):
    singles = [n for n in ("GSR", "EEG") if n in summ]
    best = max(singles, key=lambda n: summ[n]["auc_ens"])
    pairs = [
        ("EEG+GSR", "EEG"),
        ("EEG+GSR", "GSR"),
        ("EEG+GSR", f"best single ({best})"),
        ("Late fusion", f"best single ({best})"),
    ]
    rows = []
    for a, b in pairs:
        bb = best if b.startswith("best") else b
        if a not in summ or bb not in summ or len(boot[a]) < 20:
            continue
        d = boot[a] - boot[bb]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(
            dict(
                comparison=f"{a} - {b}",
                delta_auc=summ[a]["auc_ens"] - summ[bb]["auc_ens"],
                ci_lo=lo,
                ci_hi=hi,
                reliable_gain=bool(lo > 0),
            )
        )
    return rows


def permute_within(y, g, rng):
    yp = y.copy()
    for u in np.unique(g):
        ix = np.where(g == u)[0]
        yp[ix] = rng.permutation(y[ix])
    return yp


def get_tasks(d):
    return {
        "A: felt primary guilt vs all other trials": (d, "guilt_primary"),
        "B: within guilt block, felt vs resistant": (d[d["part_of_guilt_block"]], "guilt_primary"),
        "C: guilt block vs other blocks": (d, "part_of_guilt_block"),
        "D: any felt guilt (Q1 or Q2) vs no guilt": (d, "guilt_any"),
    }


def run_benchmark(
    features,
    models=("LogReg", "SVM-RBF", "RandomForest"),
    norms=("within-subject z", "none"),
    n_repeats=5,
    n_perm=100,
    n_boot=1000,
    perm_model="LogReg",
    min_class=20,
    min_subjects=6,
    seed=SEED,
):
    gsr, eeg = feature_groups(features, include_optional_faa=False)
    cols = gsr + eeg
    base = complete_case(features, cols)
    res_rows, fus_rows, imp_rows = [], [], []

    for norm in norms:
        d = base.copy()
        if norm == "within-subject z":
            d[cols] = zscore_within_participant(d, cols)
            d = d.dropna(subset=cols).reset_index(drop=True)

        for task, (td, target) in get_tasks(d).items():
            if target not in td.columns:
                continue
            td = td.reset_index(drop=True)
            y = td[target].astype(int).to_numpy()
            g = td["participant_id"].to_numpy()
            n_pos = int(y.sum())
            n_both = sum(1 for u in np.unique(g) if 0 < y[g == u].sum() < (g == u).sum())
            if n_pos < min_class or len(y) - n_pos < min_class or len(np.unique(g)) < min_subjects:
                print(
                    f"[bench] skipping '{task}' ({norm}): n_pos={n_pos}, n_neg={len(y) - n_pos}, "
                    f"participants={len(np.unique(g))}"
                )
                continue

            X = td[cols].to_numpy(dtype=float)
            ix = {c: i for i, c in enumerate(cols)}
            fsets = {
                "GSR": [ix[c] for c in gsr],
                "EEG": [ix[c] for c in eeg],
                "EEG+GSR": [ix[c] for c in cols],
            }

            for model in models:
                oof, w_df = run_cv(X, y, g, fsets, model, cols, n_repeats=n_repeats, seed=seed)
                if w_df is not None:
                    w_df["task"] = task
                    w_df["norm"] = norm
                    w_df["model"] = model
                    imp_rows.append(w_df)

                summ, boot = summarize_oof(oof, y, g, n_boot=n_boot, seed=seed)
                null = {}
                if model == perm_model and n_perm > 0:
                    rng = np.random.default_rng(seed)
                    null = {n: [] for n in summ}
                    for _ in range(n_perm):
                        yp = permute_within(y, g, rng)
                        o, _ = run_cv(
                            X, yp, g, fsets, model, cols, n_repeats=1, seed=int(rng.integers(1e6))
                        )
                        for n in null:
                            m = ~np.isnan(o[n][0])
                            if len(np.unique(yp[m])) == 2:
                                null[n].append(roc_auc_score(yp[m], o[n][0][m]))

                for n, s in summ.items():
                    pperm = np.nan
                    if null and len(null[n]) > 5:
                        pperm = (1 + np.sum(np.array(null[n]) >= s["_first_rep_auc"])) / (
                            len(null[n]) + 1
                        )
                    res_rows.append(
                        dict(
                            task=task,
                            norm=norm,
                            model=model,
                            modality=n,
                            n_trials=len(y),
                            n_pos=n_pos,
                            n_participants=len(np.unique(g)),
                            n_participants_with_both_classes=n_both,
                            n_features=len(fsets[n]) if n in fsets else len(cols),
                            auc=s["auc"],
                            auc_sd_repeats=s["auc_sd_repeats"],
                            auc_lo=s["auc_lo"],
                            auc_hi=s["auc_hi"],
                            macro_f1=s["macro_f1"],
                            bal_acc=s["bal_acc"],
                            within_subj_auc=s["within_subj_auc"],
                            perm_p=pperm,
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
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.2), sharey=True, squeeze=False)
    order = ["GSR", "EEG", "EEG+GSR", "Late fusion"]
    for ax, task in zip(axes[0], tasks):
        t = b[b["task"] == task]
        models = t["model"].unique()
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            tm = t[t["model"] == m].set_index("modality").reindex(order)
            x = np.arange(len(order)) + k * w
            ax.bar(
                x,
                tm["auc"],
                w,
                label=m,
                yerr=[
                    np.clip(tm["auc"] - tm["auc_lo"], 0, None),
                    np.clip(tm["auc_hi"] - tm["auc"], 0, None),
                ],
                capsize=2,
            )
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2)
        ax.set_xticklabels(order, rotation=15)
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
    sub = imp_df[
        (imp_df["norm"] == "within-subject z")
        & (imp_df["model"] == "LogReg")
        & (imp_df["task"].str.startswith("A:"))
    ]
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


# ==============================================================================
# 6. AUTO-GENERATED MARKDOWN REPORT
# ==============================================================================

def md_table(df, floatfmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_(none)_\n"
    d = df.copy()
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = ""
    for _, r in d.iterrows():
        body += (
            "| "
            + " | ".join(
                floatfmt.format(v)
                if isinstance(v, (float, np.floating)) and not pd.isna(v)
                else ("" if pd.isna(v) else str(v))
                for v in r
            )
            + " |\n"
        )
    return head + body


def build_report(trials_all, features, corr, coupling, contrast, bench, fusion, imp_df, out_path=None):
    s_all = distribution_summary(trials_all)
    L = ["# Guilt Physiology v4: Results Summary (Auto-Generated)\n", "## 1. Sample and Discrepancy\n"]
    L.append(md_table(s_all["overview"].to_frame("value").rename_axis("metric").reset_index(), "{:.0f}"))
    L.append(md_table(s_all["conditions"].round(1).reset_index().rename(columns={"index": "condition"}), "{:.1f}"))
    L.append(md_table(s_all["discrepancy"].round(1).to_frame("value").rename_axis("metric").reset_index(), "{:.1f}"))
    L.append(f"phi(intended block, felt primary guilt) = {s_all['phi_intended_vs_felt']:.3f}\n")

    if features is not None and len(features):
        L.append(
            f"\nFeature-extracted trials: {len(features)}; with usable GSR: {int(features['has_gsr'].sum())}; "
            f"with usable EEG: {int(features['has_eeg'].sum())}; both: "
            f"{int((features['has_gsr'] & features['has_eeg']).sum())}.\n"
        )

    L.append("\n## 2. Feature-Condition Associations (Within-Subject Z, Cluster Bootstrap, BH-FDR)\n")
    if corr is not None and not corr.empty:
        for tgt in corr["target"].unique():
            L.append(f"\n**{tgt}**\n\n")
            cols = ["feature", "rho", "ci_lo", "ci_hi", "q_fdr", "direction"]
            L.append(md_table(top_features(corr, tgt)[cols]))
        n_sig = int((corr["q_fdr"] < 0.05).sum())
        L.append(f"\n{n_sig}/{len(corr)} tests have q < .05.\n")

    if coupling is not None and not coupling.empty:
        L.append("\n**Top Cross-Modal EEG-GSR Coupling Pairs (Spearman rho)**\n\n")
        top_c = coupling.assign(a=coupling["rho"].abs()).nlargest(10, "a")
        L.append(md_table(top_c[["subset", "gsr_feature", "eeg_feature", "rho", "ci_lo", "ci_hi", "q_fdr"]]))

    if contrast is not None and not contrast.empty:
        L.append("\n**Within-Subject Paired Contrast (guilt_primary), Top 8 by |median diff|**\n\n")
        c = contrast.assign(a=contrast["median_diff_SD"].abs()).nlargest(8, "a")
        L.append(md_table(c[["feature", "median_diff_SD", "frac_subjects_positive", "n_subjects", "q_fdr"]]))

    L.append("\n## 3. Subject-Independent Modality Comparison\n")
    if bench is not None and not bench.empty:
        b = bench[bench["norm"] == "within-subject z"] if (bench["norm"] == "within-subject z").any() else bench
        for (task, model), t in b.groupby(["task", "model"]):
            L.append(
                f"\n**{task}, {model}** (n={t['n_trials'].iloc[0]} trials, "
                f"{t['n_participants'].iloc[0]} participants)\n\n"
            )
            L.append(
                md_table(
                    t[["modality", "auc", "auc_lo", "auc_hi", "macro_f1", "bal_acc", "within_subj_auc", "perm_p"]]
                )
            )
        if fusion is not None and not fusion.empty:
            f = fusion[fusion["norm"].isin(b["norm"].unique())]
            L.append("\n**Fusion Gain (AUC Difference, Participant-Bootstrap 95% CI)**\n\n")
            L.append(md_table(f[["task", "model", "comparison", "delta_auc", "ci_lo", "ci_hi", "reliable_gain"]]))
            n_rel = int(f["reliable_gain"].sum())
            L.append(f"\nFusion gain is reliable (CI excludes 0) in {n_rel}/{len(f)} comparisons.\n")

    if imp_df is not None and not imp_df.empty:
        sub_imp = imp_df[(imp_df["norm"] == "within-subject z") & (imp_df["model"] == "LogReg") & (imp_df["task"].str.startswith("A:"))]
        if not sub_imp.empty:
            L.append("\n**Top Predictive Features (LogReg Standardized Weights, Task A)**\n\n")
            L.append(md_table(sub_imp.nlargest(10, "abs_mean_importance")[["feature", "mean_importance", "std_importance"]]))

    L.append(
        "\n## 4. Methodological Safeguards & Caveats\n"
        "- 50 Hz notch + 1-45 Hz bandpass + MAD bad-channel rejection are applied prior to CAR.\n"
        "- One row per trial prevents window-level pseudo-replication; late-vs-early deltas capture intra-trial dynamics.\n"
        "- Participants are the unit of inference across cluster bootstrap, Wilcoxon tests, and StratifiedGroupKFold.\n"
        "- Class imbalance is accounted for via balanced class weights, Macro-F1, balanced accuracy, and within-subject permutation nulls.\n"
    )
    text = "".join(L)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text, encoding="utf-8")
    return text


# ==============================================================================
# 7. MAIN PIPELINE ENTRYPOINT (CLOUD GPU & LOCAL)
# ==============================================================================

def process(data_dir: Path, out_dir: Path) -> None:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_all = load_labels(data_dir)
    features, _ = run_multimodal_pipeline(data_dir, out_dir, SCOPE)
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

    save_benchmark_plot(bench, out_dir / "benchmark_within_subject_z.png", norm="within-subject z")
    save_benchmark_plot(bench, out_dir / "benchmark_none.png", norm="none")
    save_feature_importance_plot(imp_df, out_dir / "feature_importance.png")

    build_report(
        labels_all,
        features,
        corr,
        coupling,
        contrast,
        bench,
        fusion,
        imp_df,
        out_dir / "guilt_report.md",
    )
    print("Pipeline v4 complete! All CSVs, PNG figures, and guilt_report.md saved to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("GUILT_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GUILT_OUT_DIR", "./out")))
    args = parser.parse_args()
    process(args.data, args.out)

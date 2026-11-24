"""Reusable pipeline: ECG + skin conductance (GSR) per video trial, joined to V/A/D ratings.

Built and checked on one participant at a time (P001 sample + one comparison
participant); every function takes a single recording or participant, so the same
code can later be looped over the whole dataset.

Typical use::

    from physio_vad import load_labels, run_participant
    labels = load_labels(ROOT / "data" / "labels_train.csv")
    result = run_participant("P001", day=1, data_roots=[ROOT / "data", ROOT / "sample"], labels=labels)
    result.trials          # one row per video trial: physio features + ratings
    result.epochs          # (trials, 2, time) baseline-corrected HR and GSR time courses

Only numpy, pandas, scipy, mne and pyedflib are required (the same as bdf_loader.py).
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, find_peaks, sosfiltfilt

from bdf_loader import uV_to_uS

HERE = Path(__file__).resolve().parent
MARKERS = pd.read_csv(next(d / "markers.csv" for d in (HERE, HERE.parent) if (d / "markers.csv").is_file()))
MARKER_NAME = dict(zip(MARKERS["Start Marker"], MARKERS["Emotion or task"]))
END_MARKER = dict(zip(MARKERS["Start Marker"], MARKERS["End Marker"]))
SHORT_NAME = {10000: "eyes open", 10002: "no blink", 10004: "eyes closed", 10006: "blink",
              10008: "eyes L-R", 10010: "eyes up-down", 10012: "head L-R", 10014: "head tilt",
              10016: "jaw clench", 10018: "swallow"}
VIDEO_MIN_CODE = 10100          # marker codes >= this are emotion-video trials

VAD = ["rating_valence", "rating_arousal", "rating_dominance"]
VAD_NAME = {"rating_valence": "Valence", "rating_arousal": "Arousal", "rating_dominance": "Dominance"}

GRID_FS = 10                    # HR and GSR are analysed on a common 10 Hz grid
SCR_MIN_AMP = 0.01              # µS, minimum skin-conductance response amplitude

# Trial windows, in seconds relative to video onset (video lasts 10 s).
EPOCH = (-3.0, 15.0)
BASELINE = (-3.0, 0.0)          # inside the 5 s "prepare yourself" screen
HR_WIN = (0.0, 10.0)
DECEL_WIN = (0.0, 6.0)
GSR_WIN = (1.0, 12.0)           # SCRs lag the stimulus by 1-3 s
LAG = np.arange(round(EPOCH[0] * GRID_FS), round(EPOCH[1] * GRID_FS)) / GRID_FS

HR_FEATURES = ["hr_delta", "hr_min_delta", "hr_bpm", "rmssd_ms"]
GSR_FEATURES = ["gsr_level", "gsr_delta", "gsr_max_delta", "scr_count", "scr_amp_sum"]
FEATURES = HR_FEATURES + GSR_FEATURES


# --------------------------------------------------------------------------- files and labels

def recording_info(bdf: Path) -> dict:
    m = re.match(r"(P\d+)_day-(\d+)_task-(.+)_multimodal", Path(bdf).stem)
    if not m:
        raise ValueError(f"Unexpected recording name: {bdf}")
    return {"participant_id": m[1], "day": int(m[2]), "task": m[3], "source": Path(bdf).parent.parent.name}


def find_recording(participant: str, day: int, task: str, data_roots, source: str = "PREPROCESSED") -> Path | None:
    """First matching BDF under any data root (with its .record_map next to it), or None."""
    name = f"{participant}_day-{day}_task-{task}_multimodal.bdf"
    for root in data_roots:
        path = Path(root) / source / participant / name
        if path.is_file() and path.with_suffix(".record_map").is_file():
            return path
    return None


def load_labels(path) -> pd.DataFrame:
    """labels_train.csv without held-out participants (whose fields read TESTSUBJECT)."""
    ids = pd.read_csv(path, usecols=["participant_id", "final_emotion_label"], dtype=str)
    held_out = set(ids.loc[ids.final_emotion_label.eq("TESTSUBJECT"), "participant_id"])
    labels = pd.read_csv(path, na_values=["TESTSUBJECT"])
    labels = labels[~labels.participant_id.isin(held_out)].copy()
    labels["day"] = labels["day"].astype("Int64")
    return labels


def load_metadata_events(data_roots, source: str = "PREPROCESSED") -> pd.DataFrame:
    """All emotion-video events from every *_metadata.json found, one row per event.

    Adds participant_id, day, protocol, and in_recording (the event lies inside the
    released emotion-video segment) with its onset relative to that recording.
    """
    rows, seen = [], set()
    for root in data_roots:
        for path in sorted(Path(root).glob(f"{source}/P*/*_metadata.json")):
            if path.name in seen:
                continue
            seen.add(path.name)
            meta = json.loads(path.read_text(encoding="utf-8"))
            export = meta["dataset_export"]
            events = pd.DataFrame(meta["events"])
            events = events[events.trial_type == "emotion_video"].copy()
            segment = export["segments"].get("emotion-video")
            events["participant_id"] = export["participant_id"]
            events["day"] = int(re.search(r"\d+", export["day"])[0])
            events["protocol"] = export.get("protocol")
            if segment:
                origin, length = segment["metadata_time_origin_s"], segment["duration_s"]
                events["onset_in_recording_s"] = events.onset_s - origin
                events["in_recording"] = (events.onset_in_recording_s >= 0) & \
                                         (events.onset_in_recording_s + events.duration_s <= length)
            else:
                events["onset_in_recording_s"], events["in_recording"] = np.nan, False
            rows.append(events)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_trial_index(labels: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """labels_train.csv rows with the recording day and recording status taken from the metadata.

    The `day` column of labels_train.csv is not always the recording day (in cohort 4 many
    trials recorded on day 2 are listed as day 1, and some cohort-1 rows have no day).
    Rows are matched to metadata events on participant, start marker and video, then on the
    valence/arousal ratings when a participant saw the same video with the same marker twice.
    Unmatched rows get recording_day = NaN (no released recording).
    """
    lab = labels.reset_index(drop=True).copy()
    lab["row"] = np.arange(len(lab))
    ev = events.rename(columns={"day": "recording_day", "marker_id": "start_marker", "media_file": "video"})
    cand = lab.merge(ev[["participant_id", "start_marker", "video", "recording_day", "protocol", "in_recording",
                         "onset_in_recording_s", "valence_score", "arousal_score"]],
                     on=["participant_id", "start_marker", "video"], how="inner")
    same = lambda a, b: (a.round(3) == b.round(3)) | (a.isna() & b.isna())
    cand = cand[same(cand.rating_valence, cand.valence_score) & same(cand.rating_arousal, cand.arousal_score)]
    cand = cand[~cand.duplicated("row", keep=False)]          # drop the rare ambiguous matches
    cols = ["recording_day", "protocol", "in_recording", "onset_in_recording_s"]
    lab = lab.merge(cand[["row", *cols]], on="row", how="left").drop(columns="row")
    lab["recording_day"] = lab.recording_day.astype("Int64")
    lab["in_recording"] = lab.in_recording.astype("boolean").fillna(False).astype(bool)
    return lab


# --------------------------------------------------------------------------- reading signals

def read_physio(bdf: Path) -> dict:
    """ECG, GSR (µS) and respiration of one BDF, trimmed to the record map's TotalSamples.

    Only these three channels are read, so this is fast even for the 150-450 MB
    emotion-video files. The exporter pads the end of each file with a constant;
    trimming to TotalSamples removes that flat tail.
    """
    bdf = Path(bdf)
    record_map = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))
    total = record_map.get("TotalSamples")
    sig, units, rates = {}, {}, {}
    import pyedflib   # imported here: only reading BDF files needs it

    with pyedflib.EdfReader(str(bdf)) as reader:
        names = reader.getSignalLabels()
        for ch in ("ECG", "GSR", "Resp"):
            i = names.index(ch)
            n = int(reader.getNSamples()[i])
            n = min(n, total) if isinstance(total, int) and total > 0 else n
            sig[ch] = reader.readSignal(i, 0, n)
            units[ch] = reader.getPhysicalDimension(i).strip()
            rates[ch] = reader.getSampleFrequency(i)
    if len(set(rates.values())) != 1:
        raise ValueError(f"ECG/GSR/Resp sampling rates differ in {bdf.name}: {rates}")
    if units["GSR"].replace("µ", "u").replace("μ", "u") != "uV":
        raise ValueError(f"Expected GSR in uV, got {units['GSR']!r} in {bdf.name}")
    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
    events = pd.DataFrame({"time": raw.annotations.onset - raw.first_time,
                           "code": pd.to_numeric(raw.annotations.description, errors="coerce")}).dropna()
    raw.close()
    events["code"] = events.code.astype(int)
    return {"path": bdf, **recording_info(bdf), "fs": rates["ECG"], "n": len(sig["ECG"]),
            "ecg": sig["ECG"], "gsr_uV": sig["GSR"], "gsr": uV_to_uS(sig["GSR"]), "resp": sig["Resp"],
            "units": units, "events": events.reset_index(drop=True)}


def marker_intervals(events: pd.DataFrame, min_code: int = 0) -> pd.DataFrame:
    """Pair each start marker with the next matching end marker (codes from markers.csv)."""
    rows, ev = [], events.reset_index(drop=True)
    for i, start in ev.iterrows():
        code = int(start.code)
        if code < min_code or code not in END_MARKER:
            continue
        later = ev.iloc[i + 1:]
        match = later[later.code == END_MARKER[code]]
        if len(match):
            rows.append({"start": float(start.time), "end": float(match.time.iloc[0]), "code": code,
                         "name": SHORT_NAME.get(code, MARKER_NAME[code])})
    return pd.DataFrame(rows, columns=["start", "end", "code", "name"])


# --------------------------------------------------------------------------- ECG

def ecg_clean(ecg, fs):
    """0.5-40 Hz band-pass: removes the large DC offset, baseline wander and HF noise."""
    sos = butter(2, (0.5, 40), btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, ecg - np.median(ecg))


def detect_r_peaks(ecg, fs):
    """R-peak sample indices.

    Envelope detector from multimodal_ai.ipynb (5-20 Hz, rectify, smooth), then each
    detection is snapped to the largest |ECG| within +-60 ms. Works for either polarity.
    """
    sos = butter(2, (5, 20), btype="bandpass", fs=fs, output="sos")
    width = max(1, round(0.08 * fs))
    envelope = np.convolve(np.abs(sosfiltfilt(sos, ecg)), np.ones(width) / width, mode="same")
    peaks, _ = find_peaks(envelope, distance=round(0.33 * fs), prominence=np.std(envelope))
    clean, w = np.abs(ecg_clean(ecg, fs)), round(0.06 * fs)
    snapped = [p - w + int(np.argmax(clean[max(p - w, 0):p + w])) if p >= w else p for p in peaks]
    return np.unique(snapped)


def heart_rate(peaks, fs, n, grid_fs=GRID_FS, max_gap_s=2.0) -> dict:
    """Beat-to-beat HR with implausible RR intervals removed, plus HR on a regular grid.

    RR intervals outside 40-180 bpm or deviating > 30% from the local median (missed or
    extra beats) are dropped. Grid points > max_gap_s from a valid beat are NaN.
    """
    t = np.asarray(peaks) / fs
    rr = np.diff(t)
    local = pd.Series(rr).rolling(9, center=True, min_periods=3).median().to_numpy()
    ok = (rr >= 0.33) & (rr <= 1.5) & (np.abs(rr - local) <= 0.3 * local)
    beat_t, rr_ok = t[1:][ok], rr[ok]
    grid = np.arange(round(n / fs * grid_fs)) / grid_fs
    if len(beat_t) < 2:
        return {"beat_t": beat_t, "rr": rr_ok, "grid": grid, "hr_grid": np.full(len(grid), np.nan), "ok_frac": 0.0}
    hr_grid = np.interp(grid, beat_t, 60 / rr_ok, left=np.nan, right=np.nan)
    idx = np.clip(np.searchsorted(beat_t, grid), 1, len(beat_t) - 1)
    nearest = np.minimum(np.abs(grid - beat_t[idx - 1]), np.abs(beat_t[idx] - grid))
    hr_grid[nearest > max_gap_s] = np.nan
    return {"beat_t": beat_t, "rr": rr_ok, "grid": grid, "hr_grid": hr_grid, "ok_frac": float(ok.mean())}


def hrv(hr: dict, start: float, end: float, min_beats: int = 4) -> dict:
    """Mean HR, SDNN and RMSSD of the valid beats in [start, end). Ultra-short-term, not clinical HRV."""
    m = (hr["beat_t"] >= start) & (hr["beat_t"] < end)
    rr = hr["rr"][m]
    if len(rr) < min_beats:
        return {"beats": len(rr), "hr_bpm": np.nan, "sdnn_ms": np.nan, "rmssd_ms": np.nan}
    return {"beats": len(rr), "hr_bpm": 60 / rr.mean(), "sdnn_ms": 1000 * rr.std(),
            "rmssd_ms": 1000 * np.sqrt(np.mean(np.diff(rr) ** 2))}


# --------------------------------------------------------------------------- GSR

def gsr_decompose(gsr_uS, fs, grid_fs=GRID_FS) -> dict:
    """10 Hz GSR, slow tonic level (< 0.05 Hz), fast phasic part and SCR peaks.

    A simple filter split; replace with a deconvolution model (cvxEDA, NeuroKit2)
    for publication-grade SCR estimates.
    """
    step = int(round(fs / grid_fs))
    x = gsr_uS[: len(gsr_uS) // step * step].reshape(-1, step).mean(1)
    smooth = sosfiltfilt(butter(2, 1.0, "lowpass", fs=grid_fs, output="sos"), x)
    tonic = sosfiltfilt(butter(2, 0.05, "lowpass", fs=grid_fs, output="sos"), x)
    phasic = smooth - tonic
    # An SCR must rise above the tonic level and by at least SCR_MIN_AMP from its surroundings.
    peaks, props = find_peaks(phasic, height=0, prominence=SCR_MIN_AMP, distance=grid_fs)
    t = np.arange(len(x)) / grid_fs
    return {"t": t, "gsr": x, "tonic": tonic, "phasic": phasic,
            "scr_t": t[peaks], "scr_amp": props["prominences"]}


# --------------------------------------------------------------------------- one recording

@dataclass
class Session:
    """Continuous signals of one recording, processed once and reused by every trial."""
    physio: dict
    hr: dict
    eda: dict
    intervals: pd.DataFrame

    @property
    def name(self):
        return f"{self.physio['participant_id']} day {self.physio['day']} {self.physio['task']}"


def process_recording(bdf: Path, min_code: int = 0) -> Session:
    p = read_physio(bdf)
    hr = heart_rate(detect_r_peaks(p["ecg"], p["fs"]), p["fs"], p["n"])
    eda = gsr_decompose(p["gsr"], p["fs"])
    return Session(p, hr, eda, marker_intervals(p["events"], min_code=min_code))


def _window(a, b):
    return (LAG >= a) & (LAG < b)


def extract_trials(session: Session, min_code: int = VIDEO_MIN_CODE):
    """Per-trial features and baseline-corrected HR/GSR epochs, locked to each start marker.

    Returns (features DataFrame, epochs array of shape (trials, 2, len(LAG))) where
    epochs[:, 0] is HR change (bpm) and epochs[:, 1] is GSR change (µS).
    """
    hr, eda, p = session.hr, session.eda, session.physio
    rows, epochs = [], []
    trials = session.intervals[session.intervals.code >= min_code]
    for order, tr in enumerate(trials.itertuples()):
        idx = np.round((tr.start + LAG) * GRID_FS).astype(int)
        if idx[0] < 0 or idx[-1] >= min(len(eda["gsr"]), len(hr["hr_grid"])):
            continue                                       # epoch does not fit inside the recording
        hr_ep, gsr_ep = hr["hr_grid"][idx], eda["gsr"][idx]
        base_hr = hr_ep[_window(*BASELINE)]
        hr_bc = hr_ep - np.nanmean(base_hr) if np.isfinite(base_hr).any() else hr_ep * np.nan
        gsr_bc = gsr_ep - gsr_ep[_window(*BASELINE)].mean()
        scr = (eda["scr_t"] >= tr.start + GSR_WIN[0]) & (eda["scr_t"] < tr.start + GSR_WIN[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN windows -> NaN
            hr_feats = {"hr_delta": np.nanmean(hr_bc[_window(*HR_WIN)]),
                        "hr_min_delta": np.nanmin(hr_bc[_window(*DECEL_WIN)])}
        hv = hrv(hr, tr.start + HR_WIN[0], tr.start + HR_WIN[1])
        rows.append({"participant_id": p["participant_id"], "day": p["day"], "start_marker": tr.code,
                     "trial_order": order, "onset_s": tr.start, "video_s": tr.end - tr.start,
                     "hr_valid_frac": float(np.isfinite(hr_ep[_window(*HR_WIN)]).mean()),
                     **hr_feats, "hr_bpm": hv["hr_bpm"], "rmssd_ms": hv["rmssd_ms"],
                     "gsr_level": gsr_ep[_window(*BASELINE)].mean(),
                     "gsr_delta": gsr_bc[_window(*GSR_WIN)].mean(),
                     "gsr_max_delta": gsr_bc[_window(*GSR_WIN)].max(),
                     "scr_count": int(scr.sum()), "scr_amp_sum": float(eda["scr_amp"][scr].sum())})
        epochs.append(np.vstack([hr_bc, gsr_bc]))
    features = pd.DataFrame(rows)
    epochs = np.array(epochs).reshape(-1, 2, len(LAG))
    bad_hr = (features.hr_valid_frac < 0.8).to_numpy() if len(features) else np.zeros(0, bool)
    features.loc[bad_hr, HR_FEATURES] = np.nan               # too many missing beats in the window
    epochs[bad_hr, 0] = np.nan
    return features, epochs


def attach_ratings(features: pd.DataFrame, epochs: np.ndarray, labels: pd.DataFrame):
    """Join V/A/D and emotion labels on (participant_id, day, start_marker); keep matched trials only.

    If `labels` comes from build_trial_index, its corrected recording_day is used as the day.
    """
    keys = ["participant_id", "day", "start_marker"]
    if "recording_day" in labels:
        labels = labels.drop(columns="day").rename(columns={"recording_day": "day"})
    lab = labels.dropna(subset=["day"]).astype({"day": int}).drop_duplicates(keys, keep=False)
    cols = keys + VAD + ["cohort", "video", "video_theme", "final_emotion_label", "default_emotion_label",
                         "self_reported_emotion_1", "video_presentation_order"]
    merged = features.merge(lab[cols], on=keys, how="left", validate="one_to_one", indicator=True)
    keep = (merged._merge == "both").to_numpy()
    return merged[keep].drop(columns="_merge").reset_index(drop=True), epochs[keep]


# --------------------------------------------------------------------------- one participant

@dataclass
class ParticipantResult:
    participant_id: str
    day: int
    video: Session
    trials: pd.DataFrame                        # matched trials: features + ratings
    epochs: np.ndarray                          # (trials, 2, len(LAG)): HR, GSR
    all_trials: pd.DataFrame                    # every video trial found in the recording
    rest: Session | None = None                 # resting-state recording, if available
    rest_summary: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def rated(self):
        """Rating columns that this participant actually has."""
        return [c for c in VAD if self.trials[c].notna().sum() >= 5]


def summarize_intervals(session: Session) -> pd.DataFrame:
    rows = []
    for row in session.intervals.itertuples():
        scr = (session.eda["scr_t"] >= row.start) & (session.eda["scr_t"] < row.end)
        tonic = (session.eda["t"] >= row.start) & (session.eda["t"] < row.end)
        rows.append({"condition": row.name, "start_s": row.start, "seconds": row.end - row.start,
                     **hrv(session.hr, row.start, row.end),
                     "tonic_uS": session.eda["tonic"][tonic].mean(),
                     "scr_per_min": 60 * scr.sum() / (row.end - row.start)})
    return pd.DataFrame(rows)


def run_participant(participant: str, day: int, data_roots, labels: pd.DataFrame,
                    source: str = "PREPROCESSED") -> ParticipantResult:
    """The whole pipeline for one participant-day: read, process, extract trials, attach ratings."""
    video_bdf = find_recording(participant, day, "emotion-video", data_roots, source)
    if video_bdf is None:
        raise FileNotFoundError(
            f"No {source} emotion-video BDF for {participant} day {day} under {list(map(str, data_roots))}")
    video = process_recording(video_bdf)
    features, epochs = extract_trials(video)
    trials, matched_epochs = attach_ratings(features, epochs, labels)
    rest_bdf = find_recording(participant, day, "resting-state", data_roots, source)
    rest = process_recording(rest_bdf) if rest_bdf is not None else None
    return ParticipantResult(participant, day, video, trials, matched_epochs, features, rest,
                             summarize_intervals(rest) if rest is not None else pd.DataFrame())


# --------------------------------------------------------------------------- statistics

def within_z(df: pd.DataFrame, cols, by="participant_id") -> pd.DataFrame:
    """z-score columns within each participant (removes person-level offsets)."""
    return df.groupby(by)[cols].transform(lambda x: (x - x.mean()) / x.std())


def _residualize(values: np.ndarray, covariates: np.ndarray | None) -> np.ndarray:
    if covariates is None:
        return values
    design = np.column_stack([np.ones(len(values)), covariates])
    beta, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ beta


def associations(trials: pd.DataFrame, x_cols, y_cols, control=None, n_perm: int = 2000, seed: int = 0,
                 min_n: int = 10) -> pd.DataFrame:
    """Spearman rho for every (x, y) pair with a permutation p-value and the n used.

    control: optional column name(s), e.g. "trial_order". Both ranked variables are then
    linearly residualised on the ranked control(s) first (a partial Spearman correlation),
    which removes associations that only arise because both drift over the session.

    With few trials and many pairs, some p < 0.05 are expected by chance: the table also
    gives a Benjamini-Hochberg q-value across all pairs tested.
    """
    rng = np.random.default_rng(seed)
    control = [control] if isinstance(control, str) else list(control or [])
    rows = []
    for y in y_cols:
        for x in x_cols:
            if x == y:
                continue
            d = trials[[x, y, *control]].dropna()
            if len(d) < min_n or d[x].nunique() < 2 or d[y].nunique() < 2:
                continue
            cov = np.column_stack([stats.rankdata(d[c]) for c in control]) if control else None
            rx = _residualize(stats.rankdata(d[x]), cov)
            ry = _residualize(stats.rankdata(d[y]), cov)
            rho = np.corrcoef(rx, ry)[0, 1]
            null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
            p = (1 + np.sum(np.abs(null) >= abs(rho))) / (n_perm + 1)
            rows.append({"x": x, "y": y, "rho": rho, "p_perm": p, "n": len(d)})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = stats.false_discovery_control(out.p_perm)
    return out


def rank_r2(df: pd.DataFrame, y: str, xs) -> float:
    """Share of the variance of rank(y) explained linearly by rank(xs), e.g. dominance from valence + arousal."""
    d = df[[y, *xs]].dropna()
    if len(d) < len(xs) + 3:
        return np.nan
    ranks = d.rank()
    resid = _residualize(ranks[y].to_numpy(), ranks[list(xs)].to_numpy())
    return float(1 - resid.var() / ranks[y].var(ddof=0))


def unique_associations(trials: pd.DataFrame, x_cols, ratings, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """For each rating: features vs that rating with trial order AND the other ratings partialled out.

    Answers "what does this rating explain that the others do not?". Because V, A and D are
    strongly correlated within a person, plain associations are largely shared.
    """
    out = []
    for y in ratings:
        others = [c for c in ratings if c != y]
        a = associations(trials, x_cols, [y], control=["trial_order", *others], n_perm=n_perm, seed=seed)
        out.append(a.drop(columns="q_bh", errors="ignore"))
    out = pd.concat(out, ignore_index=True)
    if len(out):
        out["q_bh"] = stats.false_discovery_control(out.p_perm)
    return out


def _detrend(x: np.ndarray, window_s: float, fs: float = GRID_FS) -> np.ndarray:
    s = pd.Series(x).interpolate(limit_direction="both")
    return (s - s.rolling(int(window_s * fs), center=True, min_periods=1).mean()).to_numpy()


def hr_gsr_crosscorr(session: Session, max_lag_s: float = 10.0, detrend_s: float = 60.0,
                     n_null: int = 200, seed: int = 0) -> pd.DataFrame:
    """Correlation of continuous HR with the GSR first derivative at lags of -max_lag_s..+max_lag_s.

    Positive lag = GSR follows HR. Both signals are detrended (minus a detrend_s moving
    mean); the GSR derivative reflects sudomotor drive better than the level. The null band
    comes from circularly shifting GSR by random offsets of at least 60 s, which keeps
    each signal's autocorrelation but breaks their alignment.
    """
    n = min(len(session.hr["hr_grid"]), len(session.eda["gsr"]))
    hr = _detrend(session.hr["hr_grid"][:n], detrend_s)
    gsr = _detrend(np.gradient(session.eda["gsr"][:n]) * GRID_FS, detrend_s)
    hr, gsr = (hr - hr.mean()) / hr.std(), (gsr - gsr.mean()) / gsr.std()
    lags = np.arange(-int(max_lag_s * GRID_FS), int(max_lag_s * GRID_FS) + 1)

    def xcorr(a, b):
        return np.array([np.mean(a[max(0, -k):n - max(0, k)] * b[max(0, k):n - max(0, -k)]) for k in lags])

    observed = xcorr(hr, gsr)
    rng = np.random.default_rng(seed)
    shift_min = int(60 * GRID_FS)
    null = np.array([xcorr(hr, np.roll(gsr, rng.integers(shift_min, n - shift_min))) for _ in range(n_null)])
    return pd.DataFrame({"lag_s": lags / GRID_FS, "r": observed,
                         "null_lo": np.percentile(null, 2.5, axis=0), "null_hi": np.percentile(null, 97.5, axis=0)})


def rating_levels(trials: pd.DataFrame, col: str, n_levels: int = 3, min_n: int = 6) -> pd.Series:
    """Within-participant rating tertiles (0 = low ... n_levels-1 = high); NaN if too few ratings."""
    def cut(s):
        if s.notna().sum() < min_n:
            return pd.Series(np.nan, index=s.index)
        return pd.qcut(s.rank(method="first"), n_levels, labels=False)
    return trials.groupby("participant_id")[col].transform(cut)


# --------------------------------------------------------------------------- all sessions

REPORTED = ["self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3"]
GSR_FLOOR_US = 1.0              # lowest value of the GSR calibration table: signal clamped below it


def flag_flat_gsr(features: pd.DataFrame) -> pd.Series:
    """Trials whose GSR sits at the calibration floor for the whole epoch (no usable skin conductance)."""
    return (features.gsr_level <= GSR_FLOOR_US + 1e-9) & (features.gsr_max_delta == 0)


def trial_labels(labels: pd.DataFrame, data_roots, source: str = "PREPROCESSED") -> pd.DataFrame:
    """One row per (participant_id, day, start_marker): ratings, emotions and guilt columns.

    `day` is the recording day from the metadata (see build_trial_index).
    - guilt_video: the video was chosen to trigger guilt (default_emotion_label)
    - guilt_rank: 1, 2 or 3 if guilt was among the reported emotions, else NaN
    - guilt_reported: guilt reported at any rank
    """
    keys = ["participant_id", "day", "start_marker"]
    lab = build_trial_index(labels, load_metadata_events(data_roots, source))
    lab = lab.dropna(subset=["recording_day"]).drop(columns="day").rename(columns={"recording_day": "day"})
    lab["day"] = lab["day"].astype(int)
    lab = lab.drop_duplicates(keys, keep=False)
    is_guilt = lab[REPORTED].eq("guilt")
    lab["guilt_video"] = lab.default_emotion_label.eq("guilt")
    lab["guilt_reported"] = is_guilt.any(axis=1)
    lab["guilt_rank"] = np.where(lab.guilt_reported, is_guilt.to_numpy().argmax(axis=1) + 1, np.nan)
    cols = keys + VAD + ["cohort", "video", "final_emotion_label", "default_emotion_label", *REPORTED,
                         "guilt_video", "guilt_reported", "guilt_rank"]
    return lab[cols].reset_index(drop=True)


def all_session_features(data_dir, verbose: bool = True):
    """Per-trial ECG/GSR features for every emotion-video BDF in data_dir (P*/), in memory.

    Quality columns:
    - ecg_valid: at least 80% of the HR window has valid beats (otherwise HR features are NaN)
    - gsr_valid: the GSR is not stuck at the calibration floor (otherwise GSR features are NaN)
    Returns (features, summary): one row per trial, one row per session with its status.
    """
    import gc

    tables, summary = [], []
    paths = sorted(Path(data_dir).glob("P*/*_task-emotion-video_multimodal.bdf"))
    for i, bdf in enumerate(paths, 1):
        info = recording_info(bdf)
        try:
            feats, _ = extract_trials(process_recording(bdf))
            flat = flag_flat_gsr(feats)
            feats.loc[flat, GSR_FEATURES] = np.nan
            feats.insert(3, "ecg_valid", feats.hr_valid_frac >= 0.8)
            feats.insert(4, "gsr_valid", ~flat)
            tables.append(feats)
            summary.append({"participant_id": info["participant_id"], "day": info["day"], "status": "ok",
                            "trials": len(feats), "hr_missing": int(feats.hr_bpm.isna().sum()),
                            "gsr_flat": int(flat.sum())})
        except Exception as err:
            summary.append({"participant_id": info["participant_id"], "day": info["day"],
                            "status": f"error: {err!r}"})
        gc.collect()
        if verbose:
            print(f"\r{i}/{len(paths)} {info['participant_id']} day {info['day']}: {summary[-1]['status']}", end="")
    if verbose:
        print()
    features = pd.concat(tables, ignore_index=True)
    return features, pd.DataFrame(summary)


def add_labels(features: pd.DataFrame, labels: pd.DataFrame, data_roots) -> pd.DataFrame:
    """Features joined with trial_labels (labelled trials only), plus within-participant z-scores (`_z`)."""
    keys = ["participant_id", "day", "start_marker"]
    trials = features.merge(trial_labels(labels, data_roots), on=keys, how="inner", validate="one_to_one")
    for c in FEATURES:
        trials[f"{c}_z"] = within_z(trials, [c])[c]
    return trials

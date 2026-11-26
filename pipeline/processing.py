"""Processing of the emotion-video recordings: from the raw BDF files to clean, trial-locked signals.

Used by `01_processing.ipynb`. For every session, the recording is read once and each signal is cleaned with the
method of the group member in charge of it:

- trials and annotations, and EEG: Camille's pipeline (marker pairing checked against the metadata, Welch spectra,
  variance-based quality control);
- ECG and skin conductance (GSR): Alina's pipeline (`physio_vad.py`: R-peak detection and heart rate on a 10-Hz grid;
  tonic / phasic decomposition and skin conductance responses);
- respiration: the breathing pipeline (`resp_features_v2.ipynb`: low-pass filter, z-score within the recording,
  breath detection).

No feature is computed here. Each trial is cut on a common window around the video onset (`EPOCH`, -5 to +15 s) so
that every signal relies on the same timings; the EEG is kept as one power spectrum per electrode over the analysis
window (`TRIAL_S`). The features, their baselines and windows are chosen in the next notebook.

Sections:
1. Settings
2. Reading a recording
3. Trials and annotations
4. EEG
5. ECG
6. Skin conductance (GSR)
7. Respiration
8. Whole session: process, save, reload, combine
9. Plotting style (shared by the notebooks)
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

HERE = Path(__file__).resolve().parent

# =====================================================================================================================
# 1. Settings
# =====================================================================================================================

TASK = "emotion-video"
TRIAL_S = 10.0                  # analysis window after video onset (s); shorter videos are flagged `short_video`
EPOCH = (-5.0, 15.0)            # window kept around each video onset (s): 5-s preparation screen, video, response lag
GRID_HZ = 10                    # sampling rate of the ECG, GSR and respiration epochs
LAG = np.arange(round(EPOCH[0] * GRID_HZ), round(EPOCH[1] * GRID_HZ)) / GRID_HZ   # epoch times relative to onset (s)

# Video start markers (codes >= 10100 in markers.csv); each video ends with its start code + 1
MARKERS = pd.read_csv(HERE / "markers.csv")
VIDEO_START = set(MARKERS.loc[MARKERS["Start Marker"] >= 10100, "Start Marker"].astype(int))

# EEG (Camille)
EEG_MAX_Z = 3.0                 # trials whose EEG variance exceeds this robust z-score are artefacts
EEG_MAX_FREQ = 48.0             # spectra are kept up to the 48-Hz low-pass of the organisers' preprocessing

# ECG and GSR (Alina, physio_vad.py)
HR_WIN = (0.0, 10.0)            # window in which at least MIN_HR_VALID of the heart rate must be valid
MIN_HR_VALID = 0.8
SCR_MIN_AMP = 0.01              # µS, minimum skin conductance response amplitude
GSR_FLOOR_US = 1.0              # lowest value of the GSR calibration table: the signal is clamped below it
GSR_BASELINE = (-3.0, 0.0)      # used only to detect a GSR stuck at the floor, as in physio_vad.py
GSR_WIN = (1.0, 12.0)

# Respiration (resp_features_v2.ipynb)
RESP_LOWPASS_HZ = 0.7           # normal breathing is 0.1-0.5 Hz
MIN_BREATH_GAP_S = 2.0
BREATH_PROMINENCE_Z = 0.3
RESP_WINDOW = (-5.0, 12.0)      # the trial is usable if this window lies entirely in the recording

# Fixed sizes of the event arrays (padded with NaN): beats, skin conductance responses and breaths per epoch
MAX_BEATS, MAX_SCR, MAX_BREATHS = 64, 32, 16


def window(start, stop, lags=LAG):
    """Boolean mask of the epoch samples in [start, stop)."""
    return (lags >= start) & (lags < stop)


def grid_epochs(values, onsets, grid_hz=GRID_HZ, lags=LAG):
    """Cut a signal sampled on a regular grid (time = index / grid_hz) around each onset; NaN outside the signal."""
    idx = np.round((np.asarray(onsets, dtype=float)[:, None] + lags[None, :]) * grid_hz).astype(int)
    out = np.full(idx.shape, np.nan)
    inside = (idx >= 0) & (idx < len(values))
    out[inside] = np.asarray(values, dtype=float)[idx[inside]]
    return out


def relative_events(times, values, onsets, max_n, epoch=EPOCH):
    """Events (times in s, and one value each) falling in each epoch, with times relative to the onset.

    Returns two arrays of shape (trials, max_n), padded with NaN.
    """
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    rel_t = np.full((len(onsets), max_n), np.nan)
    rel_v = np.full((len(onsets), max_n), np.nan)
    for i, onset in enumerate(onsets):
        keep = (times >= onset + epoch[0]) & (times < onset + epoch[1])
        n = min(int(keep.sum()), max_n)
        rel_t[i, :n] = times[keep][:n] - onset
        rel_v[i, :n] = values[keep][:n]
    return rel_t, rel_v


# =====================================================================================================================
# 2. Reading a recording
# =====================================================================================================================

def trim_trailing_nan(x):
    """Remove the NaN padding that `load_bdf` adds at the end of a channel shorter than the recording."""
    finite = np.flatnonzero(np.isfinite(x))
    return x[: finite[-1] + 1] if len(finite) else x[:0]


def read_session(bdf_path):
    """Read a recording once: its annotations, the EEG and the three physiological signals.

    `load_bdf` (organisers' loader) returns every channel on the recording's timeline, with the GSR already
    converted from µV to µS. Channels are identified from the record map (`mne_type` / `modality`), with their usual
    names as a fallback.
    """
    from bdf_loader import load_bdf   # imported here: only notebook 01 reads BDF files (needs pyedflib)

    raw, data_df, channels = load_bdf(bdf_path)
    sfreq = float(raw.info["sfreq"])

    def channel(mask, names):
        found = channels.loc[mask, "bdf_label"]
        if len(found):
            return found.iloc[0]
        for name in names:
            if name in set(channels["bdf_label"]):
                return name
        raise KeyError(f"No {names[0]} channel in {Path(bdf_path).name}")

    eeg_channels = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()
    session = {
        "raw": raw, "sfreq": sfreq, "eeg_channels": eeg_channels,
        "eeg": data_df[eeg_channels].to_numpy(dtype=float).T,   # channels x samples, µV
        "ecg": trim_trailing_nan(data_df[channel(channels["mne_type"] == "ecg", ("ECG", "EKG"))].to_numpy(dtype=float)),
        "gsr": trim_trailing_nan(data_df[channel(channels["modality"].astype(str).str.lower() == "gsr",
                                                 ("GSR",))].to_numpy(dtype=float)),           # µS
        "resp": trim_trailing_nan(data_df[channel(channels["mne_type"] == "resp",
                                                  ("Resp", "RESP", "Respiration"))].to_numpy(dtype=float)),
    }
    return session


# =====================================================================================================================
# 3. Trials and annotations (Camille)
# =====================================================================================================================

def get_trial_times(raw):
    """Pair start and end markers from the BDF annotations.

    Each video starts with a code and ends with the same code + 1. Consecutive videos can have consecutive codes
    (e.g. 10510 -> 10511, then 10512 -> 10513), so each annotation is used at most once. Only video markers
    (`VIDEO_START`) are kept.

    Returns one row per trial (onset, offset and duration in seconds from the start of the BDF),
    and the list of markers that could not be paired.
    """
    markers = pd.to_numeric(pd.Series(raw.annotations.description), errors="coerce").to_numpy()
    onsets = raw.annotations.onset - raw.first_time

    pairs, unpaired = [], []
    i = 0
    while i < len(markers):
        if np.isnan(markers[i]):
            i += 1
            continue
        if i + 1 < len(markers) and markers[i + 1] == markers[i] + 1:
            pairs.append((int(markers[i]), onsets[i], onsets[i + 1]))
            i += 2  # both annotations are consumed
        else:
            unpaired.append(int(markers[i]))
            i += 1

    trial_times = pd.DataFrame(pairs, columns=["start_marker", "onset_s", "offset_s"])
    trial_times = trial_times[trial_times["start_marker"].isin(VIDEO_START)].reset_index(drop=True)
    trial_times["duration_s"] = trial_times["offset_s"] - trial_times["onset_s"]
    return trial_times, unpaired


def check_against_metadata(trial_times, metadata, task=TASK, trial_s=TRIAL_S):
    """Check the trial onsets against the session metadata and add the video filenames.

    Metadata onsets are in full-session time; subtracting the segment's `metadata_time_origin_s` converts them to
    BDF time. Also flags videos shorter than the analysis window (`short_video`, with a 0.1-s tolerance): they cannot
    provide a full window and are excluded for every signal.

    Returns the completed table, the number of trials missing from the metadata,
    and the largest onset difference between both sources (ms).
    """
    origin_s = metadata["dataset_export"]["segments"][task]["metadata_time_origin_s"]
    video_events = pd.DataFrame(metadata["events"]).query("trial_type == 'emotion_video'")
    video_events = video_events.assign(onset_bdf_s=video_events["onset_s"] - origin_s)

    trial_times = trial_times.merge(
        video_events[["marker_id", "onset_bdf_s", "media_file"]].rename(columns={"marker_id": "start_marker"}),
        on="start_marker", how="left", validate="one_to_one",
    )
    n_missing = int(trial_times["media_file"].isna().sum())
    max_diff_ms = (trial_times["onset_s"] - trial_times["onset_bdf_s"]).abs().max() * 1000
    trial_times = trial_times.drop(columns="onset_bdf_s")
    trial_times["short_video"] = trial_times["duration_s"] < trial_s - 0.1
    return trial_times, n_missing, max_diff_ms


LABEL_COLUMNS = {
    "start_marker": "start_marker",
    "video": "video",
    "rating_valence": "valence",
    "rating_arousal": "arousal",
    "rating_dominance": "dominance",
    "default_emotion_label": "default_emotion",
    "expected_emotion_label": "expected_emotion",
    "self_reported_emotion_1": "reported_emotion_1",
    "self_reported_emotion_2": "reported_emotion_2",
    "self_reported_emotion_3": "reported_emotion_3",
    "flagged_outliers": "flagged_outliers",
}
REPORTED_COLUMNS = ["reported_emotion_1", "reported_emotion_2", "reported_emotion_3"]


def attach_labels(trial_times, labels, participant, day):
    """Attach the annotations of `labels_train.csv` to each recorded trial (matched on the start marker).

    Trials without annotations are kept, with missing values. Column names are shortened (see `LABEL_COLUMNS`).
    The join is one-to-one: a start marker annotated twice in a session raises an error.
    """
    session_labels = labels[(labels["participant_id"] == participant) & (labels["day"] == day)]
    trial_labels = session_labels[list(LABEL_COLUMNS)].rename(columns=LABEL_COLUMNS)
    trial_labels = trial_labels.dropna(subset=["start_marker"]).astype({"start_marker": int})
    return trial_times.merge(trial_labels, on="start_marker", how="left", validate="one_to_one")


def add_guilt_columns(trials):
    """Add the guilt variables to the trial table.

    - `guilt_video`: the video was designed to elicit guilt;
    - `guilt_reported`: guilt was reported at any rank;
    - `guilt_rank`: rank (1, 2 or 3) at which guilt was reported, missing if not reported.

    Unlabelled trials get missing values (<NA>) rather than False.
    """
    trials = trials.copy()
    labelled = trials["video"].notna()
    is_guilt = trials[REPORTED_COLUMNS].eq("guilt")
    trials["guilt_video"] = trials["default_emotion"].eq("guilt").astype("boolean")
    trials["guilt_reported"] = is_guilt.any(axis=1).astype("boolean")
    trials.loc[~labelled, ["guilt_video", "guilt_reported"]] = pd.NA
    trials["guilt_rank"] = (is_guilt.to_numpy().argmax(axis=1) + 1).astype(float)
    trials.loc[~is_guilt.any(axis=1), "guilt_rank"] = np.nan
    return trials


def session_trials(raw, metadata, labels, participant, day):
    """The trial table of one session: timings checked against the metadata, annotations and guilt variables.

    Returns the table and a dict of checks (unpaired markers, trials missing from the metadata, largest onset
    difference).
    """
    trial_times, unpaired = get_trial_times(raw)
    trial_times, n_missing, max_diff_ms = check_against_metadata(trial_times, metadata)
    trials = add_guilt_columns(attach_labels(trial_times, labels, participant, day))
    trials = trials.drop(columns="video")   # `media_file`, from the metadata, names the same video
    trials.insert(0, "participant_id", participant)
    trials.insert(1, "day", day)
    checks = {"unpaired markers": unpaired, "missing from metadata": n_missing, "max onset difference (ms)": max_diff_ms}
    return trials, checks


# =====================================================================================================================
# 4. EEG (Camille)
# =====================================================================================================================

def eeg_segment(eeg, sfreq, onset_s, offset_s):
    """EEG of one trial, shape (channels, samples)."""
    return eeg[:, round(onset_s * sfreq):round(offset_s * sfreq)]


def eeg_quality(trials, eeg, sfreq, max_z=EEG_MAX_Z, trial_s=TRIAL_S):
    """Per-trial quality of the EEG, over the first `trial_s` seconds of each video.

    For each trial, the mean log variance across channels is compared with the other full-length trials of the session
    with a robust z-score (median and MAD). A trial is usable (`eeg_valid`) if its video is long enough
    (see `short_video`) and its z-score is at most `max_z`. Only unusually high variance is treated as an artefact;
    a low variance simply reflects a quiet signal.
    """
    log_var = pd.Series(
        [np.log10(eeg_segment(eeg, sfreq, t.onset_s, t.onset_s + trial_s).var(axis=1)).mean()
         for t in trials.itertuples()],
        index=trials.index,
    )
    full = ~trials["short_video"]
    median = log_var[full].median()
    mad = (log_var[full] - median).abs().median()
    quality = pd.DataFrame({"eeg_variance_z": (log_var - median) / (1.4826 * mad)})
    quality["eeg_valid"] = full & (quality["eeg_variance_z"] <= max_z)
    return quality


def eeg_spectra(trials, eeg, sfreq, trial_s=TRIAL_S, max_freq=EEG_MAX_FREQ):
    """Power spectrum of every electrode for every trial, over the first `trial_s` seconds of each video.

    Welch's method with 2-s windows and 50% overlap (0.5-Hz resolution), as in Camille's pipeline.
    Returns the frequencies (up to `max_freq`) and an array of shape (trials, channels, frequencies), in µV²/Hz.
    A trial whose segment is shorter than one Welch window (end of the recording) gets NaN.
    """
    nperseg = int(2 * sfreq)
    freqs = np.fft.rfftfreq(nperseg, 1 / sfreq)
    keep = freqs <= max_freq
    psd = np.full((len(trials), eeg.shape[0], int(keep.sum())), np.nan, dtype=np.float32)
    for i, t in enumerate(trials.itertuples()):
        segment = eeg_segment(eeg, sfreq, t.onset_s, t.onset_s + trial_s)
        if segment.shape[1] >= nperseg:
            _, p = welch(segment, fs=sfreq, nperseg=nperseg, noverlap=int(sfreq))
            psd[i] = p[:, keep]
    return freqs[keep], psd


# =====================================================================================================================
# 5. ECG (Alina, physio_vad.py)
# =====================================================================================================================

def ecg_clean(ecg, fs):
    """0.5-40 Hz band-pass: removes the large DC offset, baseline wander and HF noise."""
    sos = butter(2, (0.5, 40), btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, ecg - np.median(ecg))


def detect_r_peaks(ecg, fs):
    """R-peak sample indices.

    Envelope detector from multimodal_ai.ipynb (5-20 Hz, rectify, smooth), then each detection is snapped to the
    largest |ECG| within +-60 ms. Works for either polarity.
    """
    sos = butter(2, (5, 20), btype="bandpass", fs=fs, output="sos")
    width = max(1, round(0.08 * fs))
    envelope = np.convolve(np.abs(sosfiltfilt(sos, ecg)), np.ones(width) / width, mode="same")
    peaks, _ = find_peaks(envelope, distance=round(0.33 * fs), prominence=np.std(envelope))
    clean, w = np.abs(ecg_clean(ecg, fs)), round(0.06 * fs)
    snapped = [p - w + int(np.argmax(clean[max(p - w, 0):p + w])) if p >= w else p for p in peaks]
    return np.unique(snapped)


def heart_rate(peaks, fs, n, grid_hz=GRID_HZ, max_gap_s=2.0):
    """Beat-to-beat heart rate with implausible RR intervals removed, plus the heart rate on a regular grid.

    RR intervals outside 40-180 bpm or deviating > 30% from the local median (missed or extra beats) are dropped.
    Grid points more than max_gap_s from a valid beat are NaN.
    """
    t = np.asarray(peaks) / fs
    rr = np.diff(t)
    local = pd.Series(rr).rolling(9, center=True, min_periods=3).median().to_numpy()
    ok = (rr >= 0.33) & (rr <= 1.5) & (np.abs(rr - local) <= 0.3 * local)
    beat_t, rr_ok = t[1:][ok], rr[ok]
    grid = np.arange(round(n / fs * grid_hz)) / grid_hz
    if len(beat_t) < 2:
        return {"beat_t": beat_t, "rr": rr_ok, "grid": grid, "hr_grid": np.full(len(grid), np.nan), "ok_frac": 0.0}
    hr_grid = np.interp(grid, beat_t, 60 / rr_ok, left=np.nan, right=np.nan)
    idx = np.clip(np.searchsorted(beat_t, grid), 1, len(beat_t) - 1)
    nearest = np.minimum(np.abs(grid - beat_t[idx - 1]), np.abs(beat_t[idx] - grid))
    hr_grid[nearest > max_gap_s] = np.nan
    return {"beat_t": beat_t, "rr": rr_ok, "grid": grid, "hr_grid": hr_grid, "ok_frac": float(ok.mean())}


def ecg_epochs(ecg, fs, onsets):
    """Heart rate epochs (bpm, on the 10-Hz grid) and the valid beats of each epoch.

    Returns the arrays to save (`hr`, `beat_time` relative to onset, `rr` interval ending at that beat, in s), the
    share of valid heart rate in `HR_WIN` per trial, and the heart rate of the whole recording (for the figures).
    """
    hr = heart_rate(detect_r_peaks(ecg, fs), fs, len(ecg))
    hr_ep = grid_epochs(hr["hr_grid"], onsets)
    valid_frac = np.isfinite(hr_ep[:, window(*HR_WIN)]).mean(axis=1)
    beat_time, rr = relative_events(hr["beat_t"], hr["rr"], onsets, MAX_BEATS)
    return {"hr": hr_ep, "beat_time": beat_time, "rr": rr}, valid_frac, hr


# =====================================================================================================================
# 6. Skin conductance (Alina, physio_vad.py)
# =====================================================================================================================

def gsr_decompose(gsr_uS, fs, grid_hz=GRID_HZ):
    """10 Hz GSR, slow tonic level (< 0.05 Hz), fast phasic part and SCR peaks.

    A simple filter split; replace with a deconvolution model (cvxEDA, NeuroKit2) for publication-grade SCR estimates.
    """
    step = int(round(fs / grid_hz))
    x = gsr_uS[: len(gsr_uS) // step * step].reshape(-1, step).mean(1)
    smooth = sosfiltfilt(butter(2, 1.0, "lowpass", fs=grid_hz, output="sos"), x)
    tonic = sosfiltfilt(butter(2, 0.05, "lowpass", fs=grid_hz, output="sos"), x)
    phasic = smooth - tonic
    # An SCR must rise above the tonic level and by at least SCR_MIN_AMP from its surroundings.
    peaks, props = find_peaks(phasic, height=0, prominence=SCR_MIN_AMP, distance=grid_hz)
    t = np.arange(len(x)) / grid_hz
    return {"t": t, "gsr": x, "tonic": tonic, "phasic": phasic, "scr_t": t[peaks], "scr_amp": props["prominences"]}


def gsr_epochs(gsr_uS, fs, onsets):
    """Skin conductance epochs (µS): signal, tonic and phasic parts, and the responses (SCR) of each epoch.

    A trial is flagged `gsr_flat` when the signal sits at the calibration floor for the whole epoch (no usable skin
    conductance), with Alina's rule: baseline level at the floor and no rise after onset.
    """
    eda = gsr_decompose(gsr_uS, fs)
    arrays = {"gsr": grid_epochs(eda["gsr"], onsets), "gsr_tonic": grid_epochs(eda["tonic"], onsets),
              "gsr_phasic": grid_epochs(eda["phasic"], onsets)}
    arrays["scr_time"], arrays["scr_amp"] = relative_events(eda["scr_t"], eda["scr_amp"], onsets, MAX_SCR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN windows (epoch outside the recording) -> NaN
        level = np.nanmean(arrays["gsr"][:, window(*GSR_BASELINE)], axis=1)
        rise = np.nanmax(arrays["gsr"][:, window(*GSR_WIN)] - level[:, None], axis=1)
    flat = (level <= GSR_FLOOR_US + 1e-9) & (rise == 0)
    return arrays, flat, eda


# =====================================================================================================================
# 7. Respiration (resp_features_v2.ipynb)
# =====================================================================================================================

def breathing(resp, fs, grid_hz=GRID_HZ):
    """Low-pass filtered breathing, z-scored within the recording, on a 10-Hz grid, and the breath peak times.

    The belt records arbitrary units that depend on how tight it was, hence the z-score; the belt's sign is not
    assumed (breath depth is measured later from peak-to-trough ranges).
    """
    step = int(fs // grid_hz)
    lp = sosfiltfilt(butter(2, RESP_LOWPASS_HZ, "low", fs=fs, output="sos"), resp - resp.mean())[::step]
    z = (lp - lp.mean()) / lp.std()
    t = np.arange(len(z)) / grid_hz
    peaks, _ = find_peaks(z, distance=int(MIN_BREATH_GAP_S * grid_hz), prominence=BREATH_PROMINENCE_Z)
    return {"t": t, "z": z, "breath_t": t[peaks]}


def resp_epochs(resp, fs, onsets):
    """Breathing epochs (z) and breath times of each epoch; `resp_complete` if `RESP_WINDOW` is in the recording."""
    b = breathing(resp, fs)
    z_ep = np.array([np.interp(onset + LAG, b["t"], b["z"], left=np.nan, right=np.nan) for onset in onsets])
    z_ep = z_ep.reshape(len(onsets), len(LAG))
    complete = ~np.isnan(z_ep[:, (LAG >= RESP_WINDOW[0]) & (LAG <= RESP_WINDOW[1])]).any(axis=1)
    breath_time, _ = relative_events(b["breath_t"], np.zeros(len(b["breath_t"])), onsets, MAX_BREATHS)
    return {"resp": z_ep, "breath_time": breath_time}, complete, b


# =====================================================================================================================
# 8. Whole session
# =====================================================================================================================

def process_session(bdf_path, metadata_path, labels, participant, day):
    """Run every step on one session.

    Returns the trial table (one row per trial: timing, annotations, guilt variables and one validity column per
    signal), the trial-locked arrays to save, and a dict of checks.
    """
    session = read_session(bdf_path)
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)
    trials, checks = session_trials(session["raw"], metadata, labels, participant, day)
    fs, onsets = session["sfreq"], trials["onset_s"].to_numpy()
    short = trials["short_video"].to_numpy()

    # EEG
    quality = eeg_quality(trials, session["eeg"], fs)
    freqs, psd = eeg_spectra(trials, session["eeg"], fs)
    trials[["eeg_variance_z", "eeg_valid"]] = quality[["eeg_variance_z", "eeg_valid"]]

    # ECG, skin conductance and respiration
    ecg_arrays, hr_valid_frac, _ = ecg_epochs(session["ecg"], fs, onsets)
    gsr_arrays, gsr_flat, _ = gsr_epochs(session["gsr"], fs, onsets)
    resp_arrays, resp_complete, _ = resp_epochs(session["resp"], fs, onsets)
    has_gsr = np.isfinite(gsr_arrays["gsr"][:, window(0, TRIAL_S)]).all(axis=1)
    trials["hr_valid_frac"] = hr_valid_frac
    trials["ecg_valid"] = (hr_valid_frac >= MIN_HR_VALID) & ~short
    trials["gsr_flat"] = gsr_flat
    trials["gsr_valid"] = has_gsr & ~gsr_flat & ~short
    trials["resp_valid"] = resp_complete & ~short

    arrays = {"start_marker": trials["start_marker"].to_numpy(), "lag": LAG,
              "eeg_channels": np.array(session["eeg_channels"]), "eeg_freqs": freqs, "eeg_psd": psd,
              **ecg_arrays, **gsr_arrays, **resp_arrays}
    checks.update({"trials": len(trials), "labelled": int(trials["default_emotion"].notna().sum()),
                   **{f"{s} valid": int(trials[f"{s}_valid"].sum()) for s in ("eeg", "ecg", "gsr", "resp")}})
    return trials, arrays, checks


def session_files(data_root, participant, day, task=TASK):
    """Paths of the BDF recording and of the metadata of one session, searched under `data_root`."""
    data_root = Path(data_root)
    bdfs = sorted(data_root.rglob(f"{participant}_day-{day}_*{task}*.bdf"))
    if not bdfs:
        raise FileNotFoundError(f"No {task} recording for {participant} day {day} under {data_root}")
    metadata = (sorted(data_root.rglob(f"{participant}_day-{day}*metadata*.json"))
                or sorted(data_root.rglob(f"*{participant}*day-{day}*.json")))
    if not metadata:
        raise FileNotFoundError(f"No metadata file for {participant} day {day} under {data_root}")
    return bdfs[0], metadata[0]


def processed_paths(processed_dir, participant, day):
    processed_dir = Path(processed_dir)
    return {"trials": processed_dir / f"{participant}_day-{day}_trials.csv",
            "arrays": processed_dir / f"{participant}_day-{day}_signals.npz"}


def save_processed(trials, arrays, processed_dir, participant, day):
    """Save the trial table (CSV) and the trial-locked arrays (compressed NPZ) of one session."""
    paths = processed_paths(processed_dir, participant, day)
    paths["trials"].parent.mkdir(parents=True, exist_ok=True)
    trials.to_csv(paths["trials"], index=False)
    np.savez_compressed(paths["arrays"], **arrays)
    return paths


BOOLEAN_COLUMNS = ["short_video", "guilt_video", "guilt_reported", "eeg_valid", "ecg_valid", "gsr_flat",
                   "gsr_valid", "resp_valid"]


def load_processed(processed_dir, participant, day):
    """Reload the trial table and the arrays of one session, restoring the boolean columns."""
    paths = processed_paths(processed_dir, participant, day)
    trials = pd.read_csv(paths["trials"])
    for col in BOOLEAN_COLUMNS:
        if col in trials:
            trials[col] = trials[col].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    with np.load(paths["arrays"]) as npz:
        arrays = {key: npz[key] for key in npz.files}
    return trials, arrays


def combine_trials(processed_dir, splits):
    """One table of all processed sessions listed in `splits`, with their split, cohort and presentation design."""
    tables = []
    for p, d in splits[["participant_id", "day"]].itertuples(index=False):
        if processed_paths(processed_dir, p, d)["trials"].is_file():
            tables.append(load_processed(processed_dir, p, d)[0])
    combined = pd.concat(tables, ignore_index=True)
    info = splits[["participant_id", "day", "split", "cohort", "design"]]
    combined = combined.merge(info, on=["participant_id", "day"], how="left", validate="many_to_one")
    first = ["participant_id", "day", "start_marker", "split", "cohort", "design"]
    return combined[first + [c for c in combined.columns if c not in first]]



# =====================================================================================================================
# 9. Plotting style (shared by the notebooks)
# =====================================================================================================================

PLOT_STYLE = {
    # Light, recessive axes and grid so that the data stands out
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
}
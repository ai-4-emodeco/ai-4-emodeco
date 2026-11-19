"""Processing pipeline for the guilt analysis of the emotion-video recordings (EEG only).

The functions below are used by the notebooks:

- `01_preprocessing.ipynb` walks through each step on one session and saves a trial-level table;
- `02_descriptive.ipynb` plots that session;
- `03_batch_processing.ipynb` processes all selected sessions and combines them;
- `04_group_descriptive.ipynb` and `05_sanity_check.ipynb` analyse the combined table.

The eye-tracking data are not used: the organisers reported a timing offset with the other signals.

Sections:
1. Trials: pair the video markers, check them against the metadata, attach the annotations
2. EEG quality control and features, per trial
3. Whole session: run every step and save / reload the results
4. Plotting helpers
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

# =============================================================================
# 1. Trials
# =============================================================================

TRIAL_S = 10.0   # analysis window after video onset (s), the same for every trial and every signal

def get_trial_times(raw):
    """Pair start and end markers from the BDF annotations.

    Each video starts with a code and ends with the same code + 1. Consecutive videos can have consecutive codes
    (e.g. 10510 -> 10511, then 10512 -> 10513), so each annotation is used at most once.

    Returns one row per trial (onset, offset and duration in seconds from the start of the BDF),
    and the list of markers that could not be paired.
    """
    markers = raw.annotations.description.astype(int)
    onsets = raw.annotations.onset - raw.first_time

    pairs, unpaired = [], []
    i = 0
    while i < len(markers):
        if i + 1 < len(markers) and markers[i + 1] == markers[i] + 1:
            pairs.append((markers[i], onsets[i], onsets[i + 1]))
            i += 2  # both annotations are consumed
        else:
            unpaired.append(markers[i])
            i += 1

    trial_times = pd.DataFrame(pairs, columns=["start_marker", "onset_s", "offset_s"])
    trial_times["duration_s"] = trial_times["offset_s"] - trial_times["onset_s"]
    return trial_times, unpaired


def check_against_metadata(trial_times, metadata, task, trial_s=TRIAL_S):
    """Check the trial onsets against the session metadata and add the video filenames.

    Metadata onsets are in full-session time; subtracting the segment's `metadata_time_origin_s`
    converts them to BDF time. Also flags videos shorter than the analysis window (`short_video`, with a 0.1-s
    tolerance): they cannot provide a full window and are excluded from the features.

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

    # Videos shorter than the analysis window cannot provide a full window (0.1-s tolerance on the markers)
    trial_times["short_video"] = trial_times["duration_s"] < trial_s - 0.1
    return trial_times, n_missing, max_diff_ms


LABEL_COLUMNS = {
    "start_marker": "start_marker",
    "end_marker": "end_marker",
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
    """
    session_labels = labels[(labels["participant_id"] == participant) & (labels["day"] == day)]
    trial_labels = session_labels[list(LABEL_COLUMNS)].rename(columns=LABEL_COLUMNS)
    # Markers may be read as floats if the column contains missing values elsewhere in the file
    trial_labels[["start_marker", "end_marker"]] = trial_labels[["start_marker", "end_marker"]].astype(int)
    return trial_times.merge(trial_labels, on="start_marker", how="left", validate="one_to_one")


def add_guilt_columns(trials):
    """Add the guilt variables to the trial table.

    - `guilt_video`: the video was designed to elicit guilt;
    - `guilt_reported`: guilt was reported at any rank (main definition);
    - `guilt_rank`: rank (1, 2 or 3) at which guilt was reported, missing if not reported.

    Unlabelled trials get missing values (<NA>) rather than False.
    """
    trials = trials.copy()
    labelled = trials["video"].notna()
    is_guilt = trials[REPORTED_COLUMNS].eq("guilt")

    # Nullable boolean dtype: True, False, or missing (<NA>) for unlabelled trials
    trials["guilt_video"] = trials["default_emotion"].eq("guilt").astype("boolean")
    trials["guilt_reported"] = is_guilt.any(axis=1).astype("boolean")
    trials.loc[~labelled, ["guilt_video", "guilt_reported"]] = pd.NA

    # Rank of the first column equal to "guilt"
    trials["guilt_rank"] = (is_guilt.to_numpy().argmax(axis=1) + 1).astype(float)
    trials.loc[~is_guilt.any(axis=1), "guilt_rank"] = np.nan
    return trials


# =============================================================================
# 2. EEG quality control and features
# =============================================================================

def eeg_segment(eeg_df, eeg_channels, sfreq, onset_s, offset_s):
    """EEG of one trial as an array of shape (channels, samples)."""
    start, stop = round(onset_s * sfreq), round(offset_s * sfreq)
    return eeg_df[eeg_channels].iloc[start:stop].to_numpy().T


def eeg_quality(trials, eeg_df, eeg_channels, sfreq, max_z=3.0, trial_s=TRIAL_S):
    """Per-trial quality of the EEG, over the first `trial_s` seconds of each video.

    For each trial, the mean log variance across channels is compared with the other full-length trials of the session
    with a robust z-score (median and MAD). A trial is usable (`eeg_valid`) if its video is long enough
    (see `short_video`) and its z-score is at most `max_z`. Only unusually high variance is treated as an artefact;
    a low variance simply reflects a quiet signal.
    """
    log_var = pd.Series(
        [np.log10(eeg_segment(eeg_df, eeg_channels, sfreq, t.onset_s, t.onset_s + trial_s).var(axis=1)).mean()
         for t in trials.itertuples()],
        index=trials.index,
    )
    full = ~trials["short_video"]
    median = log_var[full].median()
    mad = (log_var[full] - median).abs().median()
    quality = pd.DataFrame({"eeg_variance_z": (log_var - median) / (1.4826 * mad)})
    quality["eeg_valid"] = full & (quality["eeg_variance_z"] <= max_z)
    return quality


REGION_OF_PREFIX = {
    "Fp": "frontal", "AF": "frontal", "F": "frontal",
    "FC": "central", "C": "central", "CP": "central",
    "FT": "temporal", "T": "temporal", "TP": "temporal",
    "P": "parietal", "PO": "parietal",
    "O": "occipital", "I": "occipital",
}
REGION_ORDER = ["frontal", "central", "temporal", "parietal", "occipital"]

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
SPECTRUM_RANGE = (1, 45)   # Hz, within the 0.5–48 Hz band-pass of the preprocessing


def region_of(channel):
    """Scalp region from the 10-10 channel name: its letters, without the trailing digits or 'z'."""
    prefix = re.sub(r"(\d+|z)$", "", channel)
    return REGION_OF_PREFIX.get(prefix, "other")


def channel_regions(eeg_channels):
    """Region of each EEG channel, as a Series indexed by channel name."""
    return pd.Series({ch: region_of(ch) for ch in eeg_channels}, name="region")


def band_log_power(psd, freqs, band):
    """Log10 of the mean power within a frequency band, for each channel."""
    in_band = (freqs >= band[0]) & (freqs < band[1])
    return np.log10(psd[:, in_band].mean(axis=1))


def hjorth(segment):
    """Hjorth mobility (mean frequency) and complexity (irregularity of the waveform) of each channel."""
    d1 = np.diff(segment, axis=1)
    d2 = np.diff(d1, axis=1)
    mobility = np.sqrt(d1.var(axis=1) / segment.var(axis=1))
    complexity = np.sqrt(d2.var(axis=1) / d1.var(axis=1)) / mobility
    return mobility, complexity


def spectral_entropy(psd, freqs, f_range=SPECTRUM_RANGE):
    """Shannon entropy of the normalised power spectrum, scaled to [0, 1] (1 = flat spectrum)."""
    in_range = (freqs >= f_range[0]) & (freqs <= f_range[1])
    p = psd[:, in_range] / psd[:, in_range].sum(axis=1, keepdims=True)
    return -(p * np.log2(p)).sum(axis=1) / np.log2(in_range.sum())


def eeg_features(trials, eeg_df, eeg_channels, sfreq, quality=None, trial_s=TRIAL_S):
    """EEG features of each trial, averaged within scalp regions over the first trial_s seconds of each video.

    For each channel: log power in each band of `BANDS` (Welch, 2-s windows, 50% overlap), Hjorth mobility and
    complexity, and spectral entropy; each measure is then averaged within regions. Two electrode-specific features
    are added: frontal alpha asymmetry (log alpha F4 − F3) and frontal midline theta (log theta at Fz).
    Trials flagged in `quality["eeg_valid"]` get missing features.

    Returns the feature table and the spectra used for plotting: a dict with `freqs`, `region_names`
    and `psd_regions` (trials x regions x frequencies, log10 power averaged within each region).
    """
    regions = channel_regions(eeg_channels)
    region_names = [r for r in REGION_ORDER if r in set(regions)]
    region_masks = {r: (regions == r).to_numpy() for r in region_names}

    rows, psd_regions = [], []
    for trial in trials.itertuples():
        segment = eeg_segment(eeg_df, eeg_channels, sfreq, trial.onset_s, trial.onset_s + trial_s)
        freqs, psd = welch(segment, fs=sfreq, nperseg=int(2 * sfreq), noverlap=int(sfreq))
        psd_regions.append([np.log10(psd[mask].mean(axis=0)) for mask in region_masks.values()])

        # One value per channel for each measure
        per_channel = {band: band_log_power(psd, freqs, f_band) for band, f_band in BANDS.items()}
        mobility, complexity = hjorth(segment)
        per_channel.update({"mobility": mobility, "complexity": complexity,
                            "spectral_entropy": spectral_entropy(psd, freqs)})

        # Average each measure within scalp regions
        feats = {}
        for name, values in per_channel.items():
            for region, mask in region_masks.items():
                feats[f"eeg_{name}_{region}"] = values[mask].mean()

        # Features defined on specific electrodes
        alpha = pd.Series(per_channel["alpha"], index=eeg_channels)
        feats["eeg_alpha_asymmetry"] = alpha["F4"] - alpha["F3"]
        feats["eeg_theta_fz"] = per_channel["theta"][eeg_channels.index("Fz")]
        rows.append(feats)

    features = pd.DataFrame(rows, index=trials.index)
    if quality is not None:
        features.loc[~quality["eeg_valid"], :] = np.nan
    spectra = {"freqs": freqs, "region_names": np.array(region_names), "psd_regions": np.array(psd_regions)}
    return features, spectra


# =============================================================================
# 3. Whole session
# =============================================================================

def save_session(dataset, signals, out_dir, participant, day):
    """Save the trial table (CSV) and the signals used for plotting (NPZ). Returns both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{participant}_day-{day}_trials.csv"
    npz_path = out_dir / f"{participant}_day-{day}_signals.npz"
    dataset.to_csv(csv_path, index=False)
    np.savez_compressed(npz_path, **signals)
    return csv_path, npz_path


def load_session(out_dir, participant, day):
    """Reload the files written by `save_session`, restoring the nullable boolean columns."""
    out_dir = Path(out_dir)
    dataset = pd.read_csv(out_dir / f"{participant}_day-{day}_trials.csv")
    for col in ["guilt_video", "guilt_reported"]:
        dataset[col] = dataset[col].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    with np.load(out_dir / f"{participant}_day-{day}_signals.npz") as npz:
        signals = {key: npz[key] for key in npz.files}
    return dataset, signals


PRESENTATION_DESIGN = {1: "fully randomised", 2: "fully randomised",
                       3: "emotion blocks", 4: "emotion blocks", 5: "emotion blocks"}


def combine_sessions(out_dir, sessions, labels):
    """Concatenate the saved trial tables of several sessions (list of (participant, day)).

    Adds the cohort of each participant and its video presentation design (`PRESENTATION_DESIGN`):
    cohorts 1–2 present the videos in a fully random order, cohorts 3–5 in emotion blocks.
    """
    tables = [load_session(out_dir, participant, day)[0] for participant, day in sessions]
    combined = pd.concat(tables, ignore_index=True)
    cohort = labels.dropna(subset=["cohort"]).groupby("participant_id")["cohort"].first().astype(int)
    combined.insert(2, "cohort", combined["participant_id"].map(cohort))
    combined.insert(3, "design", combined["cohort"].map(PRESENTATION_DESIGN))
    return combined


def zscore_within(df, columns, by="participant_id"):
    """Standardise columns within each group (e.g. participant).

    Removes differences in level and scale between participants (e.g. EEG amplitude), which otherwise dominate
    any comparison or model pooling several people.
    """
    grouped = df.groupby(by)[columns]
    return (df[columns] - grouped.transform("mean")) / grouped.transform("std")


def process_session(bdf_path, metadata_path, labels, participant, day, task="emotion-video",
                    eeg_max_z=3.0, verbose=True):
    """Run every step of `01_preprocessing.ipynb` on one session (EEG only).

    Returns the trial table (one row per trial: annotations, EEG quality and features)
    and the EEG spectra used for plotting (see `eeg_features`).
    """
    try:
        from starting_notebooks.bdf_loader import load_bdf
    except ImportError:
        from bdf_loader import load_bdf

    raw, data_df, channels = load_bdf(bdf_path)
    sfreq = float(raw.info["sfreq"])
    eeg_channels = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()
    eeg_df = data_df[["time_s", *eeg_channels]].copy()
    del data_df   # free memory: the full DataFrame is large

    trial_times, unpaired = get_trial_times(raw)
    with open(metadata_path) as f:
        metadata = json.load(f)
    trial_times, n_missing, max_diff_ms = check_against_metadata(trial_times, metadata, task)
    trials = add_guilt_columns(attach_labels(trial_times, labels, participant, day))

    quality = eeg_quality(trials, eeg_df, eeg_channels, sfreq, eeg_max_z)
    eeg_feats, spectra = eeg_features(trials, eeg_df, eeg_channels, sfreq, quality)

    # `end_marker` is always start_marker + 1, and `video` duplicates `media_file`
    dataset = pd.concat([trials, quality, eeg_feats], axis=1).drop(columns=["end_marker", "video"])
    dataset.insert(0, "participant_id", participant)
    dataset.insert(1, "day", day)

    if verbose:
        print(f"{participant} day {day}: {len(trials)} trials ({trials['video'].notna().sum()} labelled), "
              f"unpaired markers: {unpaired}, missing from metadata: {n_missing}, "
              f"max onset difference: {max_diff_ms:.1f} ms, usable EEG: {quality['eeg_valid'].sum()}")
    return dataset, spectra


# =============================================================================
# 4. Plotting helpers
# =============================================================================

PLOT_STYLE = {
    # Light, recessive axes and grid so that the data stands out
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
}
GROUP_ORDER = ["No guilt reported", "Guilt reported"]
GROUP_COLORS = {"No guilt reported": "#2a78d6", "Guilt reported": "#eb6834", "Unlabelled": "#b5b3ad"}
VIDEO_MARKERS = {False: "o", True: "^"}   # other video / guilt video


def add_plot_columns(dataset):
    """Add plain (non-nullable) columns used by the plots: `group` and `guilt_video_bool`."""
    dataset = dataset.copy()
    reported = dataset["guilt_reported"].fillna(False).to_numpy(dtype=bool)
    dataset["group"] = np.where(reported, "Guilt reported", "No guilt reported")
    dataset.loc[dataset["guilt_reported"].isna(), "group"] = "Unlabelled"
    dataset["guilt_video_bool"] = dataset["guilt_video"].fillna(False).to_numpy(dtype=bool)
    return dataset


def strip_by_group(ax, df, column, title=None, ylabel=None, seed=0):
    """Jittered points for each group (triangles for guilt videos), with the group mean as a short bar."""
    rng = np.random.default_rng(seed)
    for x, group in enumerate(GROUP_ORDER):
        sub = df[(df["group"] == group) & df[column].notna()]
        jitter = rng.uniform(-0.15, 0.15, len(sub))
        for is_guilt_video, marker in VIDEO_MARKERS.items():
            keep = (sub["guilt_video_bool"] == is_guilt_video).to_numpy()
            ax.scatter(x + jitter[keep], sub.loc[keep, column], s=36, marker=marker,
                       color=GROUP_COLORS[group], edgecolor="white", linewidth=0.8, zorder=3)
        if len(sub):
            ax.hlines(sub[column].mean(), x - 0.3, x + 0.3, color="#0b0b0b", lw=2, zorder=4)
    ax.set_xticks(range(len(GROUP_ORDER)))
    ax.set_xticklabels([f"{g}\n(n = {(df['group'] == g).sum()})" for g in GROUP_ORDER])
    ax.set_xlim(-0.6, len(GROUP_ORDER) - 0.4)
    ax.set(title=title, ylabel=ylabel)


def marker_legend_handles():
    """Legend entries for the marker shapes and the group mean bar."""
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], marker="o", ls="", color="#52514e", label="other video"),
        Line2D([], [], marker="^", ls="", color="#52514e", label="guilt video"),
        Line2D([], [], color="#0b0b0b", lw=2, label="group mean"),
    ]

"""Gift's per-trial features (skin conductance + EEG), computed with her own pipeline.

Runs `run_multimodal_pipeline` from Gift's `process.py` (repository root) without changing her code.
Only the trial selection is set here: every labelled trial of the participants downloaded in `sample/`
(`scope="all"`; her default samples 80 participants out of all labels, most of which are not downloaded),
with `day` set to the recording day from the metadata, so that she opens the right BDF and her keys match
the other team tables.
Her benchmarks and models (`process()`) are not run.

Run from the repository root:

    python starting_notebooks/team/run_gift_pipeline.py

Output in `outputs/gift/`; the table used by the team is `outputs/gift/guilt_trial_level_features.csv`
(keys, `gsr_valid`, `eeg_valid`, her 6 GSR features and her EEG features).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "starting_notebooks"), str(ROOT / "starting_notebooks" / "ECG_GSR")]
import physio_vad as pv  # noqa: E402  (recording day of each trial, from the metadata)
import process as gift  # noqa: E402

DATA = ROOT / "sample"
OUT = ROOT / "outputs" / "gift"


def recording_days(labels):
    """Her labels with `day` = recording day from the metadata (same rule as the other team tables).

    The `day` of labels_train.csv is not always the recording day (cohort 4), and her pipeline opens
    `{participant}_day-{day}` from it. Trials without a released recording are dropped.
    """
    lab = pv.build_trial_index(labels, pv.load_metadata_events([DATA]))
    changed = int((lab.recording_day.notna() & (lab.recording_day != lab.day)).sum())
    lab = lab.dropna(subset=["recording_day"]).assign(day=lambda d: d.recording_day.astype(int))
    lab = lab.drop(columns=["recording_day", "protocol", "in_recording", "onset_in_recording_s"])
    print(f"day corrected from the metadata for {changed} trials")
    return lab.drop_duplicates(gift.KEYS, keep=False).sort_values(gift.KEYS).reset_index(drop=True)


def main():
    labels = gift.load_labels(DATA)
    downloaded = {p.name for p in (DATA / "PREPROCESSED").glob("P*")
                  if any(p.glob("*_task-emotion-video_multimodal.bdf"))}
    labels = recording_days(labels[labels.participant_id.isin(downloaded)])
    print(f"{len(labels)} labelled trials, {labels.participant_id.nunique()} participants")
    features, _ = gift.run_multimodal_pipeline(DATA, OUT, scope="all", labels_all=labels)
    print(f"Saved {(OUT / 'guilt_trial_level_features.csv').relative_to(ROOT)}: {len(features)} trials, "
          f"{features.participant_id.nunique()} participants")


if __name__ == "__main__":
    main()

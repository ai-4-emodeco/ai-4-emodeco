"""Gift's sweat (GSR) features per trial, without her EEG part.

Uses `extract_gsr_features` and the trial rules of Gift's `process.py` (repository root, merged from main),
without changing her code. EEG comes from Camille's `outputs/eeg_features.csv` instead.

Run from the repository root:

    python starting_notebooks/team/gift_gsr_features.py

Output: `outputs/gift_gsr_features.csv` (keys, `gsr_valid`, Gift's 6 GSR features).
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "starting_notebooks"), str(ROOT / "starting_notebooks" / "ECG_GSR")]
import physio_vad as pv             # read_physio: GSR channel in uS + markers, without loading the EEG


def load_gift_module():
    try:
        import seaborn  # noqa: F401
    except ImportError:
        sys.modules["seaborn"] = types.ModuleType("seaborn")   # only used by her plots, not run here
    spec = importlib.util.spec_from_file_location("gift_process", ROOT / "process.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session_features(gift, bdf, day_trials):
    """Same trial rules as gift.process_recording, GSR part only."""
    p = pv.read_physio(bdf)
    gsr, fs, events = p["gsr"], p["fs"], p["events"]
    rows = []
    for _, trial in day_trials.iterrows():
        hit = events.loc[events.code == trial.start_marker, "time"]
        if hit.empty:
            continue
        start_s = float(hit.iloc[0])
        if pd.notna(trial.get("end_marker")):
            end = events.loc[(events.code == trial.end_marker) & (events.time > start_s), "time"]
            if not end.empty and float(end.iloc[0]) - start_s < gift.TRIAL_MIN_S - 0.25:
                continue                                   # video shorter than 10 s
        t0 = int(round(start_s * fs))
        t1 = t0 + int(round(gift.ANALYSIS_S * fs))
        if t0 < 0 or t1 > len(gsr):
            continue
        b0 = max(0, t0 - int(gift.BASELINE_S * fs))
        g = gift.extract_gsr_features(gsr, fs, t0, t1, b0)
        rows.append({"participant_id": trial.participant_id, "day": int(trial.day),
                     "start_marker": int(trial.start_marker),
                     "gsr_valid": bool(np.isfinite(g["gsr_tonic_mean_uS"])), **g})
    return rows


def main():
    gift = load_gift_module()
    labels = gift.load_labels(ROOT / "sample")
    rows = []
    bdfs = sorted((ROOT / "sample" / "PREPROCESSED").glob("P*/*_task-emotion-video_multimodal.bdf"))
    for i, bdf in enumerate(bdfs, 1):
        info = pv.recording_info(bdf)
        day_trials = labels[(labels.participant_id == info["participant_id"]) & (labels.day == info["day"])]
        if day_trials.empty:
            continue
        try:
            rows += session_features(gift, bdf, day_trials)
        except Exception as err:
            print(f"\n{bdf.name}: {err!r}")
        print(f"\r{i}/{len(bdfs)}", end="", flush=True)
    table = pd.DataFrame(rows).sort_values(gift.KEYS).drop_duplicates(gift.KEYS)
    out = ROOT / "outputs" / "gift_gsr_features.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {out.relative_to(ROOT)}: {len(table)} trials, {table.participant_id.nunique()} participants, "
          f"GSR valid {table.gsr_valid.sum()}")


if __name__ == "__main__":
    main()

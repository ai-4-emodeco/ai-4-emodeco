"""
Leak-Free All-vs-All Physiological Emotion Detector (`process.py`)

Exposes `process(data_dir, out_dir)` for HABS / Azure (`from process import process`)
and also runs standalone from the command line (`python process.py --data ./data --out ./out`).
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
import warnings
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

SIGNALS = ("eeg", "ecg", "gsr", "resp")
NON_EMOTION_LABELS = {"", "nan", "none", "unknown", "testsubject", "test_subject", "test"}

BLOCKED_CSV_NAMES = {
    "labels_train.csv",
    "labels_test.csv",
    "markers.csv",
    "sample_submission.csv",
}

BLOCKED_CSV_PREFIXES = (
    "all_vs_all_",
    "final_",
    "context_guided_",
    "pure_phys_",
    "gated_emotion_",
    "all_models_",
    "all_architectures_",
    "two_models_",
    "habs_",
    "participant_id_day_",
)

LEAKY_OR_META_COLS = {
    "participant_id", "day", "start_marker", "end_marker", "marker", "cohort",
    "split", "video", "video_theme", "design", "session", "trial", "trial_id",
    "default_emotion", "default_emotion_label", "final_emotion_label",
    "reported_emotion", "reported_emotion_1", "reported_emotion_2", "reported_emotion_3",
    "guilt_video", "guilt_reported", "guilt_rank",
    "rating_valence", "rating_arousal", "rating_dominance",
    "eeg_valid", "gsr_valid", "ecg_valid", "resp_valid",
    "status", "detail",
}


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def format_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows available._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    divider = "| " + " | ".join("---" for _ in cols) + " |"
    rows: List[str] = []
    for _, row in df.iterrows():
        cells: List[str] = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                if np.isnan(val):
                    cells.append("N/A")
                elif abs(val) < 1.0 and val != 0.0:
                    cells.append(f"{val:.4f}")
                else:
                    cells.append(f"{val:.2f}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider] + rows)


def detect_signal_features(df: pd.DataFrame) -> Tuple[Dict[str, List[str]], List[str]]:
    """
    Strictly extracts physiological sensor features grouped into `eeg`, `ecg`, `gsr`, and `resp`.
    Never falls back to arbitrary numeric columns (so `end_marker` or `cohort` can never leak).
    """
    groups: Dict[str, List[str]] = {s: [] for s in SIGNALS}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in LEAKY_OR_META_COLS or cl.endswith("_valid") or cl.startswith("reported_emotion"):
            continue
        if "marker" in cl or "cohort" in cl or "rating_" in cl or "guilt_" in cl:
            continue

        if cl.startswith("eeg_") or any(cl.startswith(p) for p in ("gift.eeg_", "camille.eeg_", "alina.eeg_", "xm.eeg_")):
            groups["eeg"].append(c)
        elif (
            cl.startswith(("ecg_", "hr_", "rmssd"))
            or any(cl.startswith(p) for p in ("alina.ecg_", "alina.hr_", "xm.ecg_", "gift.ecg_"))
            or "rmssd" in cl
        ):
            groups["ecg"].append(c)
        elif (
            cl.startswith(("gsr_", "scr_"))
            or cl in ("gsr", "scr")
            or any(cl.startswith(p) for p in ("gift.gsr_", "alina.gsr_", "alina.scr_", "xm.gsr_"))
        ):
            groups["gsr"].append(c)
        elif cl.startswith("resp_") or any(cl.startswith(p) for p in ("xm.resp_", "alina.resp_", "gift.resp_")):
            groups["resp"].append(c)

    ordered = [c for s in SIGNALS for c in groups[s]]
    return groups, ordered


def has_label_column(cols: List[str]) -> bool:
    col_set = {c.strip().lower() for c in cols}
    label_candidates = {
        "final_emotion_label", "reported_emotion_1", "reported_emotion",
        "default_emotion", "default_emotion_label", "guilt_reported",
    }
    return bool(col_set & label_candidates)


def is_blocked_csv(path: Path) -> bool:
    nm = path.name.lower()
    if nm in BLOCKED_CSV_NAMES:
        return True
    if any(nm.startswith(pref) for pref in BLOCKED_CSV_PREFIXES):
        return True
    return False


def discover_input_csv(data_dir: Path, out_dir: Path, explicit_csv: Optional[Path] = None) -> Optional[Path]:
    """
    Searches script directory (`/job`), working directory, `data_dir` (`/data`), and `out_dir`
    for a real physiological feature CSV (strictly >= 3 physiological columns + emotion labels).
    """
    preferred = [
        "all_features.csv",
        "all_features_with_relevant_tags.csv",
        "features.csv",
        "all_features_full_tagged.csv",
        "features_of_interest_trials_final.csv",
    ]
    script_dir = Path(__file__).resolve().parent
    search_dirs: List[Path] = []
    for d in (script_dir, Path("."), data_dir, out_dir):
        if d.exists() and d not in search_dirs:
            search_dirs.append(d)

    all_csvs: List[Path] = []
    if explicit_csv is not None and Path(explicit_csv).exists():
        all_csvs.append(Path(explicit_csv))

    for base in search_dirs:
        for nm in preferred:
            for sub in (base, base / "data", base / "outputs"):
                p = sub / nm
                if p.exists() and p.is_file() and not is_blocked_csv(p) and p not in all_csvs:
                    all_csvs.append(p)
        try:
            for p in sorted(base.rglob("*.csv")):
                if p.is_file() and not is_blocked_csv(p) and p not in all_csvs:
                    all_csvs.append(p)
        except Exception:
            continue

    best_cand: Optional[Path] = None
    best_feat_count = 0
    for cand in all_csvs:
        try:
            sample = pd.read_csv(cand, nrows=5)
            _, fcols = detect_signal_features(sample)
            if len(fcols) >= 3 and has_label_column(list(sample.columns)):
                if len(fcols) > best_feat_count:
                    best_feat_count = len(fcols)
                    best_cand = cand
        except Exception:
            continue

    return best_cand


def standardize_within_session(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Standardizes each feature within session (`[participant_id, day]`), setting invalid/NaN to 0."""
    num = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    if "participant_id" in df.columns and "day" in df.columns:
        session_keys = [df["participant_id"], df["day"]]
    elif "participant_id" in df.columns:
        session_keys = [df["participant_id"]]
    else:
        return num.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    by_session = num.groupby(session_keys)
    z = (num - by_session.transform("mean")) / by_session.transform("std")
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def extract_emotion_column(df: pd.DataFrame) -> pd.Series:
    """Extracts emotion label for all-vs-all evaluation."""
    if "final_emotion_label" in df.columns:
        s = df["final_emotion_label"].fillna("").astype(str).str.strip().str.lower()
        if (s != "").any():
            return s
    for cand in ("reported_emotion_1", "reported_emotion", "default_emotion", "default_emotion_label"):
        if cand in df.columns:
            s = df[cand].fillna("").astype(str).str.strip().str.lower()
            if (s != "").any():
                return s
    if "guilt_reported" in df.columns:
        return pd.Series(np.where(as_bool(df["guilt_reported"]), "guilt", "other_emotion"), index=df.index)
    raise ValueError("No emotion or guilt label column found in CSV.")


def align_proba(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    if probs.ndim == 1:
        probs = np.column_stack([1.0 - probs, probs])
    if probs.shape[1] == n_classes:
        return probs
    out = np.zeros((probs.shape[0], n_classes), dtype=float)
    for j, c in enumerate(classes):
        ci = int(c)
        if 0 <= ci < n_classes:
            out[:, ci] = probs[:, j]
    rs = out.sum(axis=1, keepdims=True)
    return np.where(rs > 0, out / np.where(rs > 0, rs, 1.0), 1.0 / max(1, n_classes))


def fit_neural_all_vs_all(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trains a PyTorch all-vs-all multiclass network on session-standardized physiology."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        in_dim = X_tr.shape[1]

        class PhysAllVsAllNet(nn.Module):
            def __init__(self, d_in: int, n_cls: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(d_in, 64),
                    nn.LayerNorm(64),
                    nn.SiLU(),
                    nn.Dropout(0.35),
                    nn.Linear(64, 32),
                    nn.LayerNorm(32),
                    nn.SiLU(),
                    nn.Dropout(0.25),
                    nn.Linear(32, n_cls),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x)

        model = PhysAllVsAllNet(in_dim, n_classes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        counts = np.bincount(y_tr, minlength=n_classes).clip(min=1)
        weights = torch.tensor((len(y_tr) / (n_classes * counts)) ** 0.35, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        loader = DataLoader(
            TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
            batch_size=64,
            shuffle=True,
        )

        best_score, best_state = -1.0, None
        for _ in range(35):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                vp = torch.softmax(model(torch.tensor(X_va, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()
                try:
                    sc = float(roc_auc_score(y_va, vp, multi_class="ovr", average="macro"))
                except Exception:
                    sc = float(balanced_accuracy_score(y_va, vp.argmax(axis=1)))
                if sc > best_score:
                    best_score = sc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            p_va = torch.softmax(model(torch.tensor(X_va, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()
            p_te = torch.softmax(model(torch.tensor(X_te, dtype=torch.float32, device=device)), dim=-1).cpu().numpy()
        return align_proba(p_va, np.arange(p_va.shape[1]), n_classes), align_proba(p_te, np.arange(p_te.shape[1]), n_classes)
    except Exception:
        from sklearn.neural_network import MLPClassifier

        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=300, early_stopping=True, random_state=seed).fit(X_tr, y_tr)
        return (
            align_proba(mlp.predict_proba(X_va), mlp.classes_, n_classes),
            align_proba(mlp.predict_proba(X_te), mlp.classes_, n_classes),
        )


def compute_pairwise_all_vs_all(y_true: np.ndarray, proba: np.ndarray, emotions: List[str]) -> pd.DataFrame:
    """Computes binary ROC-AUC for every emotion pair (i vs j) on held-out test trials."""
    n_c = len(emotions)
    mat = pd.DataFrame(np.nan, index=emotions, columns=emotions, dtype=float)
    for idx in range(n_c):
        mat.iloc[idx, idx] = 1.0
    for i, j in combinations(range(n_c), 2):
        mask = (y_true == i) | (y_true == j)
        if mask.sum() < 4:
            continue
        y_bin = (y_true[mask] == i).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        p_i = proba[mask, i]
        p_j = proba[mask, j]
        denom = p_i + p_j
        cond_prob = np.where(denom > 0, p_i / np.where(denom > 0, denom, 1.0), 0.5)
        try:
            auc_ij = round(float(roc_auc_score(y_bin, cond_prob)), 4)
            mat.iloc[i, j] = auc_ij
            mat.iloc[j, i] = auc_ij
        except Exception:
            continue
    return mat


def compute_signal_auc_loss(
    X_te: np.ndarray,
    y_te: np.ndarray,
    proba_base: np.ndarray,
    feature_cols: List[str],
    signal_groups: Dict[str, List[str]],
    predict_fn,
    seed: int = 0,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Measures Macro ROC-AUC lost on held-out test trials when each signal group is shuffled."""
    rng = np.random.default_rng(seed)
    try:
        base_auc = float(roc_auc_score(y_te, proba_base, multi_class="ovr", average="macro"))
    except Exception:
        base_auc = np.nan

    rows = []
    for sig in SIGNALS:
        idx = [feature_cols.index(c) for c in signal_groups.get(sig, []) if c in feature_cols]
        if not idx or np.isnan(base_auc):
            rows.append({"Signal": sig, "Features": len(idx), "Mean_Macro_AUC_Lost": np.nan, "Std_Macro_AUC_Lost": np.nan})
            continue
        losses = []
        for _ in range(n_repeats):
            X_shuf = X_te.copy()
            perm = rng.permutation(len(X_shuf))
            X_shuf[:, idx] = X_shuf[perm][:, idx]
            p_shuf = predict_fn(X_shuf)
            try:
                auc_shuf = float(roc_auc_score(y_te, p_shuf, multi_class="ovr", average="macro"))
                losses.append(base_auc - auc_shuf)
            except Exception:
                continue
        rows.append({
            "Signal": sig,
            "Features": len(idx),
            "Mean_Macro_AUC_Lost": round(float(np.mean(losses)), 4) if losses else np.nan,
            "Std_Macro_AUC_Lost": round(float(np.std(losses)), 4) if losses else np.nan,
        })
    return pd.DataFrame(rows)


def infer_signal_label(col_name: str, signal_groups: Dict[str, List[str]]) -> str:
    for sig, cols in signal_groups.items():
        if col_name in cols:
            return sig
    return "phys"


def run_all_vs_all_pipeline(
    data_dir: Union[str, Path],
    out_dir: Union[str, Path],
    explicit_csv: Optional[Union[str, Path]] = None,
) -> None:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_lines: List[str] = [
        f"data_dir={data_dir}",
        f"out_dir={out_dir}",
        "mode=ALL_VS_ALL_PHYSIOLOGY_ONLY_LEAK_FREE",
    ]

    try:
        csv_path = discover_input_csv(data_dir, out_dir, Path(explicit_csv) if explicit_csv else None)
        if csv_path is None:
            seen_csvs = [
                str(p)
                for base in (Path(__file__).resolve().parent, data_dir, out_dir)
                if base.exists()
                for p in base.rglob("*.csv")
            ]
            msg = (
                "No real physiological feature CSV (with >= 3 EEG/ECG/GSR/Resp feature columns) was found. "
                "`labels_train.csv` was intentionally blocked to prevent `end_marker` data leakage. "
                "Commit `all_features.csv` (or `features.csv`) into your GitHub repository root or `data/` folder. "
                f"CSVs currently visible: {seen_csvs[:15]}"
            )
            status_lines.append("status=NO_REAL_PHYSIOLOGY_CSV_FOUND")
            status_lines.append(f"detail={msg}")
            (out_dir / "all_vs_all_report.md").write_text(f"# All-vs-All Run Notice\n\n{msg}\n", encoding="utf-8")
            pd.DataFrame([{"status": "no_real_physiology_csv_found", "detail": msg}]).to_csv(
                out_dir / "all_vs_all_model_comparison.csv", index=False
            )
            (out_dir / "habs_run_status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
            print(msg)
            return

        status_lines.append(f"input_csv={csv_path}")
        df = pd.read_csv(csv_path)

        if "participant_id" not in df.columns:
            df["participant_id"] = [f"P{(i // 20) + 1:03d}" for i in range(len(df))]
        df["participant_id"] = df["participant_id"].fillna("P000").astype(str).str.strip().str.upper()

        emo_series = extract_emotion_column(df)
        df["emotion_all_vs_all"] = emo_series
        df = df[~df["emotion_all_vs_all"].isin(NON_EMOTION_LABELS)].reset_index(drop=True)

        signal_groups, feature_cols = detect_signal_features(df)
        if len(feature_cols) < 3:
            raise ValueError(f"Expected >= 3 physiological columns, found only {len(feature_cols)}: {feature_cols}")

        valid_flags = [f"{s}_valid" for s in SIGNALS if f"{s}_valid" in df.columns]
        if valid_flags:
            for vf in valid_flags:
                df[vf] = as_bool(df[vf])
            any_valid = df[valid_flags].any(axis=1)
        else:
            any_valid = df[feature_cols].notna().any(axis=1)
        df = df[any_valid].reset_index(drop=True)

        existing_splits = set(df["split"].dropna().astype(str).str.strip().str.lower()) if "split" in df.columns else set()
        if not {"train", "test"}.issubset(existing_splits):
            if df["participant_id"].nunique() >= 3:
                gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=0)
                tr_va_idx, te_idx = next(gss1.split(df, groups=df["participant_id"]))
                df["split"] = "train"
                df.loc[df.index[te_idx], "split"] = "test"
                tr_va_df = df.iloc[tr_va_idx]
                if tr_va_df["participant_id"].nunique() >= 3:
                    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=0)
                    _, va_rel = next(gss2.split(tr_va_df, groups=tr_va_df["participant_id"]))
                    df.loc[tr_va_df.index[va_rel], "split"] = "validation"
            else:
                n = len(df)
                n_tr = max(1, int(0.7 * n))
                n_va = max(1, int(0.15 * n))
                df["split"] = ["train"] * n_tr + ["validation"] * n_va + ["test"] * max(0, n - n_tr - n_va)
        df["split"] = df["split"].fillna("train").astype(str).str.strip().str.lower()

        Z = standardize_within_session(df, feature_cols)
        imp = SimpleImputer(strategy="constant", fill_value=0.0)
        X_all = imp.fit_transform(Z.to_numpy(dtype=float))

        tr_m = (df["split"] == "train").to_numpy()
        va_m = (df["split"] == "validation").to_numpy()
        te_m = (df["split"] == "test").to_numpy()
        if not va_m.any():
            va_m = te_m if te_m.any() else tr_m
        if not te_m.any():
            te_m = va_m

        emotions = sorted(df["emotion_all_vs_all"].unique())
        emo_to_idx = {e: i for i, e in enumerate(emotions)}
        n_classes = len(emotions)

        y_all = df["emotion_all_vs_all"].map(emo_to_idx).to_numpy()
        X_tr, y_tr = X_all[tr_m], y_all[tr_m]
        X_va, y_va = X_all[va_m], y_all[va_m]
        X_te, y_te = X_all[te_m], y_all[te_m]

        rf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0
        ).fit(X_tr, y_tr)
        p_rf_te = align_proba(rf.predict_proba(X_te), rf.classes_, n_classes)

        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X_tr, y_tr)
        p_lr_te = align_proba(lr.predict_proba(X_te), lr.classes_, n_classes)

        gbdt = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=0).fit(X_tr, y_tr)
        p_gbdt_te = align_proba(gbdt.predict_proba(X_te), gbdt.classes_, n_classes)

        _, p_nn_te = fit_neural_all_vs_all(X_tr, y_tr, X_va, y_va, X_te, n_classes=n_classes, seed=0)

        p_ens_te = 0.30 * p_rf_te + 0.25 * p_lr_te + 0.25 * p_gbdt_te + 0.20 * p_nn_te

        model_outputs = {
            "1. RandomForest (300 trees)": p_rf_te,
            "2. LogisticRegression (C=0.1)": p_lr_te,
            "3. HistGradientBoosting (GBDT)": p_gbdt_te,
            "4. PhysAllVsAllNet (PyTorch)": p_nn_te,
            "5. AllVsAllEnsemble (Blended)": p_ens_te,
        }

        comp_rows = []
        top_k = min(3, n_classes)
        for name, pe in model_outputs.items():
            pred_cls = pe.argmax(axis=1)
            try:
                macro_auc = float(roc_auc_score(y_te, pe, multi_class="ovr", average="macro"))
            except Exception:
                macro_auc = np.nan
            try:
                weighted_auc = float(roc_auc_score(y_te, pe, multi_class="ovr", average="weighted"))
            except Exception:
                weighted_auc = np.nan
            bal_acc = float(balanced_accuracy_score(y_te, pred_cls)) * 100.0
            macro_f1 = float(f1_score(y_te, pred_cls, average="macro", zero_division=0)) * 100.0
            top3_acc = float(np.mean([y_te[i] in np.argsort(pe[i])[::-1][:top_k] for i in range(len(y_te))])) * 100.0
            comp_rows.append({
                "Model": name,
                "Macro_AUC_OvR": round(macro_auc, 4) if not np.isnan(macro_auc) else np.nan,
                "Weighted_AUC_OvR": round(weighted_auc, 4) if not np.isnan(weighted_auc) else np.nan,
                "Balanced_Acc_Pct": round(bal_acc, 2),
                "Macro_F1_Pct": round(macro_f1, 2),
                "Top3_Acc_Pct": round(top3_acc, 2),
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(out_dir / "all_vs_all_model_comparison.csv", index=False)

        pred_ens_te = p_ens_te.argmax(axis=1)
        per_emo_rows = []
        for idx_e, emo in enumerate(emotions):
            m_e = y_te == idx_e
            try:
                ovr_auc = float(roc_auc_score(m_e.astype(int), p_ens_te[:, idx_e])) if len(np.unique(m_e)) > 1 else np.nan
            except Exception:
                ovr_auc = np.nan
            per_emo_rows.append({
                "Emotion": emo,
                "Test_Trials": int(m_e.sum()),
                "Actual_Pct": round(float(m_e.mean() * 100.0), 2),
                "Predicted_Share_Pct": round(float((pred_ens_te == idx_e).mean() * 100.0), 2),
                "Mean_Prob_Pct": round(float(p_ens_te[:, idx_e].mean() * 100.0), 2),
                "OneVsRest_AUC": round(ovr_auc, 4) if not np.isnan(ovr_auc) else np.nan,
            })
        per_emo_df = pd.DataFrame(per_emo_rows).sort_values("OneVsRest_AUC", ascending=False, na_position="last").reset_index(drop=True)
        per_emo_df.to_csv(out_dir / "all_vs_all_per_emotion_auc.csv", index=False)

        pair_df = compute_pairwise_all_vs_all(y_te, p_ens_te, emotions)
        pair_df.to_csv(out_dir / "all_vs_all_pairwise_auc.csv")

        cm = confusion_matrix(y_te, pred_ens_te, labels=np.arange(n_classes))
        cm_df = pd.DataFrame(cm, index=[f"actual_{e}" for e in emotions], columns=[f"pred_{e}" for e in emotions])
        cm_df.to_csv(out_dir / "all_vs_all_confusion_matrix.csv")

        sig_df = compute_signal_auc_loss(
            X_te, y_te, p_rf_te, feature_cols, signal_groups,
            predict_fn=lambda arr: align_proba(rf.predict_proba(arr), rf.classes_, n_classes),
            seed=0, n_repeats=10,
        )
        sig_df.to_csv(out_dir / "all_vs_all_signal_importance.csv", index=False)

        top_feat_df = pd.DataFrame({
            "Feature": feature_cols,
            "Signal": [infer_signal_label(c, signal_groups) for c in feature_cols],
            "RF_Importance": np.round(rf.feature_importances_, 5),
        }).sort_values("RF_Importance", ascending=False).reset_index(drop=True)
        top_feat_df.to_csv(out_dir / "all_vs_all_top_features.csv", index=False)

        report_md = (
            "# All-vs-All Physiological Emotion Detection Report (Leak-Free)\n\n"
            f"- Source CSV: `{csv_path.name}`\n"
            f"- Emotions Evaluated (`{n_classes}` classes, All-vs-All): `{', '.join(emotions)}`\n"
            f"- Physiological Features (`{len(feature_cols)}`): "
            f"EEG={len(signal_groups['eeg'])}, ECG={len(signal_groups['ecg'])}, "
            f"GSR={len(signal_groups['gsr'])}, Resp={len(signal_groups['resp'])}\n"
            f"- Held-Out Test Trials: `{len(y_te)}` across `{df.loc[te_m, 'participant_id'].nunique()}` unseen participants\n"
            "- Normalization: Within-session z-scoring (`[participant_id, day]`), invalid/missing -> `0.0`, physiology only\n\n"
            "## 1. All-vs-All Multiclass Comparison (Unseen Test Participants)\n"
            f"{format_markdown_table(comp_df)}\n\n"
            "## 2. Per-Emotion One-vs-Rest Performance\n"
            f"{format_markdown_table(per_emo_df)}\n\n"
            "## 3. Signal Group Importance (Macro AUC Lost When Shuffled)\n"
            f"{format_markdown_table(sig_df)}\n\n"
            "## 4. Top 12 Individual Physiological Features\n"
            f"{format_markdown_table(top_feat_df.head(12))}\n"
        )
        (out_dir / "all_vs_all_report.md").write_text(report_md, encoding="utf-8")
        print(report_md)
        status_lines.append("status=SUCCESS")

    except Exception as exc:
        tb = traceback.format_exc()
        status_lines.append(f"status=ERROR: {exc}")
        status_lines.append(tb)
        (out_dir / "all_vs_all_report.md").write_text(f"# All-vs-All Run Error\n```text\n{tb}\n```\n", encoding="utf-8")
        pd.DataFrame([{"status": "error", "message": str(exc)}]).to_csv(
            out_dir / "all_vs_all_model_comparison.csv", index=False
        )
        print(tb, file=sys.stderr)

    (out_dir / "habs_run_status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")


def process(data_dir: Union[str, Path], out_dir: Union[str, Path]) -> None:
    """HABS / Azure entrypoint (`from process import process`)."""
    run_all_vs_all_pipeline(data_dir=data_dir, out_dir=out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-Free All-vs-All Physiological Emotion Detector")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("GUILT_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GUILT_OUT_DIR", "./out")))
    parser.add_argument("--csv", type=Path, default=None)
    args, _ = parser.parse_known_args()
    run_all_vs_all_pipeline(data_dir=args.data, out_dir=args.out, explicit_csv=args.csv)


if __name__ == "__main__":
    main()

"""
HABS / Azure-Ready Context-Guided, Physiology-Only Emotion & Guilt Pipeline (`process.py`)

Exposes `process(data_dir, out_dir)` for HABS cloud execution (`from process import process`)
and also runs standalone from the command line (`python process.py --data ./data --out ./out`).
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

NON_EMOTION_LABELS = {"", "nan", "none", "unknown", "testsubject", "test_subject", "test"}


def format_markdown_table(df: pd.DataFrame) -> str:
    """Formats a DataFrame as a Markdown table without requiring `tabulate`."""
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


def detect_physiology_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Captures all team-prefixed physiological sensor columns:
      - EEG: `gift.eeg_`, `camille.eeg_`, `alina.eeg_`, `xm.eeg_`, `eeg_`
      - GSR: `gift.gsr_`, `alina.gsr_`, `alina.scr_`, `xm.gsr_`, `gsr_`, `gsr`
      - ECG/HR: `alina.ecg_`, `alina.hr_`, `alina.rmssd_ms`, `xm.ecg_`, `gift.ecg_`, `ecg_`, `hr_`
      - Respiration: `xm.resp_`, `alina.resp_`, `gift.resp_`, `resp_`
    """
    excluded = {
        "participant_id", "day", "start_marker", "split", "video", "video_theme",
        "default_emotion_label", "final_emotion_label", "guilt_video", "guilt_reported",
        "guilt_rank", "rating_valence", "rating_arousal", "rating_dominance",
        "eeg_valid", "gsr_valid", "ecg_valid", "resp_valid",
    }
    eeg_cols, gsr_cols, ecg_cols, resp_cols = [], [], [], []
    for c in df.columns:
        if c in excluded:
            continue
        cl = c.lower()
        if cl.startswith(("gift.eeg_", "camille.eeg_", "alina.eeg_", "xm.eeg_", "eeg_")):
            eeg_cols.append(c)
        elif cl.startswith(("gift.gsr_", "alina.gsr_", "alina.scr_", "xm.gsr_", "gsr_")) or cl == "gsr":
            gsr_cols.append(c)
        elif cl.startswith(("alina.ecg_", "alina.hr_", "xm.ecg_", "gift.ecg_", "ecg_", "hr_")) or cl == "alina.rmssd_ms":
            ecg_cols.append(c)
        elif cl.startswith(("xm.resp_", "alina.resp_", "gift.resp_", "resp_")):
            resp_cols.append(c)
    return {"eeg": eeg_cols, "gsr": gsr_cols, "ecg": ecg_cols, "resp": resp_cols}


def discover_physiology_csv(data_dir: Path, out_dir: Path, explicit_csv: Optional[Path] = None) -> Optional[Path]:
    """Finds the best CSV containing actual physiological sensor columns."""
    preferred_names = [
        "all_features_with_relevant_tags.csv",
        "all_features.csv",
        "all_features_full_tagged.csv",
        "features_of_interest_trials_final.csv",
        "participant_trials_verified_table.csv",
    ]
    script_dir = Path(__file__).resolve().parent
    roots = [data_dir, script_dir, Path("."), out_dir, Path("./data"), Path("./out"), Path("./outputs")]

    candidates: List[Path] = []
    if explicit_csv is not None and Path(explicit_csv).exists():
        candidates.append(Path(explicit_csv))

    for r in roots:
        if not r.exists():
            continue
        for nm in preferred_names:
            p = r / nm
            if p.exists() and p.is_file() and p not in candidates:
                candidates.append(p)

    for r in (data_dir, script_dir):
        if not r.exists():
            continue
        for pattern in ("*.csv", "*/*.csv"):
            for p in sorted(r.glob(pattern)):
                if p.is_file() and p not in candidates:
                    if any(k in p.name.lower() for k in ("feature", "phys", "trial")):
                        candidates.append(p)

    for cand in candidates:
        try:
            hdr = pd.read_csv(cand, nrows=2)
            mods = detect_physiology_columns(hdr)
            if sum(len(v) for v in mods.values()) > 0:
                return cand
        except Exception:
            continue
    return None


def zscore_within_participant(
    df: pd.DataFrame,
    cols: List[str],
    group_col: str = "participant_id",
    min_trials: int = 2,
) -> pd.DataFrame:
    """Calibrates each feature relative to each participant's own mean and std."""
    valid_cols = [c for c in cols if c in df.columns]
    if not valid_cols:
        return pd.DataFrame(index=df.index)
    num = df[valid_cols].apply(pd.to_numeric, errors="coerce")
    if group_col not in df.columns:
        return num
    g = num.groupby(df[group_col])
    means = g.transform("mean")
    stds = g.transform("std")
    z_arr = np.where(
        stds.to_numpy() > 0.0,
        (num.to_numpy() - means.to_numpy()) / np.where(stds.to_numpy() > 0.0, stds.to_numpy(), np.nan),
        0.0,
    )
    z_df = pd.DataFrame(z_arr, index=df.index, columns=valid_cols)
    counts = num[valid_cols[0]].groupby(df[group_col]).transform("count")
    z_df.loc[counts < min_trials, :] = np.nan
    return z_df


def select_top_k_features(train_df: pd.DataFrame, y_train: np.ndarray, cols: List[str], k: int) -> List[str]:
    """Selects top-k physiological features strictly on the training split via ANOVA F-test."""
    if not cols or k <= 0:
        return []
    X_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(train_df[cols])
    if len(np.unique(y_train)) < 2:
        return cols[: min(k, len(cols))]
    f_vals, _ = f_classif(X_imp, y_train)
    idx = np.argsort(np.nan_to_num(f_vals, nan=0.0))[::-1][: min(k, len(cols))]
    return [cols[int(i)] for i in idx]


def align_probabilities(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """Ensures probability matrices have exact shape (n_samples, n_classes)."""
    if probs.ndim == 1:
        probs = probs[:, None]
    if probs.shape[1] == n_classes:
        return probs
    out = np.zeros((probs.shape[0], n_classes), dtype=float)
    for j, c in enumerate(classes):
        ci = int(c)
        if 0 <= ci < n_classes:
            out[:, ci] = probs[:, j]
    rs = out.sum(axis=1, keepdims=True)
    return np.where(rs > 0, out / np.where(rs > 0, rs, 1.0), 1.0 / max(1, n_classes))


def fit_distilled_student_net(
    Xp_tr: np.ndarray,
    y_emo_tr: np.ndarray,
    y_g_tr: np.ndarray,
    teacher_emo_probs_tr: np.ndarray,
    teacher_g_probs_tr: np.ndarray,
    Xp_va: np.ndarray,
    y_emo_va: np.ndarray,
    y_g_va: np.ndarray,
    Xp_te: np.ndarray,
    Xp_all: np.ndarray,
    mod_dims: Tuple[int, int, int, int],
    n_emotions: int,
    distill_alpha: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Trains `DistilledPhysNet` (PyTorch Student):
      - Input: ONLY physiological features + 4 sensor-missingness masks.
      - Training Loss: Hard ground-truth labels + soft probability targets from the
        context-aware Teacher (Knowledge Distillation).
      - Inference: 100% Physiology-Only.
    """
    d_eeg, d_gsr, d_ecg, d_resp = mod_dims
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        class DistilledPhysNet(nn.Module):
            def __init__(self, de: int, dg: int, dc: int, dr: int, n_cls: int, dropout: float = 0.35):
                super().__init__()
                self.de, self.dg, self.dc, self.dr = de, dg, dc, dr
                self.eeg_enc = nn.Sequential(nn.Linear(max(1, de), 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout))
                self.gsr_enc = nn.Sequential(nn.Linear(max(1, dg), 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(dropout))
                self.ecg_enc = nn.Sequential(nn.Linear(max(1, dc), 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(dropout))
                self.resp_enc = nn.Sequential(nn.Linear(max(1, dr), 8), nn.LayerNorm(8), nn.SiLU(), nn.Dropout(dropout))
                self.mask_enc = nn.Sequential(nn.Linear(4, 8), nn.SiLU())
                hid = 32 + 16 + 16 + 8 + 8
                self.trunk = nn.Sequential(
                    nn.Linear(hid, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(dropout),
                    nn.Linear(48, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout),
                )
                self.emotion_head = nn.Linear(32, n_cls)
                self.guilt_head = nn.Linear(32, 1)

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                i1 = self.de
                i2 = i1 + self.dg
                i3 = i2 + self.dc
                i4 = i3 + self.dr
                xe = x[:, :i1] if self.de > 0 else torch.zeros((x.shape[0], 1), device=x.device)
                xg = x[:, i1:i2] if self.dg > 0 else torch.zeros((x.shape[0], 1), device=x.device)
                xc = x[:, i2:i3] if self.dc > 0 else torch.zeros((x.shape[0], 1), device=x.device)
                xr = x[:, i3:i4] if self.dr > 0 else torch.zeros((x.shape[0], 1), device=x.device)
                xm = x[:, i4 : i4 + 4]
                h = torch.cat(
                    [self.eeg_enc(xe), self.gsr_enc(xg), self.ecg_enc(xc), self.resp_enc(xr), self.mask_enc(xm)],
                    dim=-1,
                )
                z = self.trunk(h)
                return self.emotion_head(z), self.guilt_head(z).squeeze(-1)

        torch.manual_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = DistilledPhysNet(d_eeg, d_gsr, d_ecg, d_resp, n_emotions).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)

        counts = np.bincount(y_emo_tr, minlength=n_emotions).clip(min=1)
        cls_w = torch.tensor((len(y_emo_tr) / (n_emotions * counts)) ** 0.35, dtype=torch.float32, device=device)
        ce_hard = nn.CrossEntropyLoss(weight=cls_w)
        bce_hard = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6.0], dtype=torch.float32, device=device))

        loader = DataLoader(
            TensorDataset(
                torch.tensor(Xp_tr, dtype=torch.float32),
                torch.tensor(y_emo_tr, dtype=torch.long),
                torch.tensor(y_g_tr, dtype=torch.float32),
                torch.tensor(np.clip(teacher_emo_probs_tr, 1e-6, 1.0), dtype=torch.float32),
                torch.tensor(np.clip(teacher_g_probs_tr, 1e-6, 1.0 - 1e-6), dtype=torch.float32),
            ),
            batch_size=64,
            shuffle=True,
        )

        best_sc, best_sd = -1.0, None
        for _ in range(45):
            net.train()
            for bx, bye, byg, bt_emo, bt_g in loader:
                bx, bye, byg = bx.to(device), bye.to(device), byg.to(device)
                bt_emo, bt_g = bt_emo.to(device), bt_g.to(device)
                opt.zero_grad()
                el, gl = net(bx)

                loss_hard = ce_hard(el, bye) + 0.5 * bce_hard(gl, byg)
                log_p = F.log_softmax(el, dim=-1)
                loss_kl = F.kl_div(log_p, bt_emo, reduction="batchmean")
                loss_g_soft = F.binary_cross_entropy_with_logits(gl, bt_g)
                loss = (1.0 - distill_alpha) * loss_hard + distill_alpha * (loss_kl + 0.5 * loss_g_soft)
                loss.backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                vel, vgl = net(torch.tensor(Xp_va, dtype=torch.float32, device=device))
                vp = torch.softmax(vel, dim=-1).cpu().numpy()
                vgp = torch.sigmoid(vgl).cpu().numpy()
                try:
                    sc = 0.5 * (
                        float(roc_auc_score(y_emo_va, vp, multi_class="ovr", average="macro"))
                        + float(roc_auc_score(y_g_va, vgp))
                    )
                except Exception:
                    sc = float((vp.argmax(axis=1) == y_emo_va).mean())
                if sc > best_sc:
                    best_sc = sc
                    best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        if best_sd is not None:
            net.load_state_dict(best_sd)
        net.eval()
        with torch.no_grad():
            vel, vgl = net(torch.tensor(Xp_va, dtype=torch.float32, device=device))
            tel, tgl = net(torch.tensor(Xp_te, dtype=torch.float32, device=device))
            ael, agl = net(torch.tensor(Xp_all, dtype=torch.float32, device=device))
            return (
                torch.softmax(vel, dim=-1).cpu().numpy(),
                torch.sigmoid(vgl).cpu().numpy(),
                torch.softmax(tel, dim=-1).cpu().numpy(),
                torch.sigmoid(tgl).cpu().numpy(),
                torch.softmax(ael, dim=-1).cpu().numpy(),
                torch.sigmoid(agl).cpu().numpy(),
            )
    except Exception:
        from sklearn.neural_network import MLPClassifier

        mlp_e = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.5, max_iter=300, early_stopping=True, random_state=42).fit(Xp_tr, y_emo_tr)
        mlp_g = MLPClassifier(hidden_layer_sizes=(24, 12), alpha=1.5, max_iter=300, early_stopping=True, random_state=42).fit(Xp_tr, y_g_tr)
        return (
            mlp_e.predict_proba(Xp_va), mlp_g.predict_proba(Xp_va)[:, -1],
            mlp_e.predict_proba(Xp_te), mlp_g.predict_proba(Xp_te)[:, -1],
            mlp_e.predict_proba(Xp_all), mlp_g.predict_proba(Xp_all)[:, -1],
        )


def predict_from_physiology_only(patient_phys_df: pd.DataFrame, bundle_path: Union[str, Path]) -> pd.DataFrame:
    """Predicts patient emotions using ONLY physiological columns (zero context tags needed)."""
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    sel_phys: List[str] = bundle["sel_phys"]
    mod_groups: Dict[str, List[str]] = bundle["mod_groups"]
    emotions: List[str] = bundle["emotions"]
    phys_imp: SimpleImputer = bundle["phys_imp"]
    phys_sc: StandardScaler = bundle["phys_sc"]
    best_th: float = bundle["best_guilt_threshold"]

    work = patient_phys_df.copy()
    for col in sel_phys:
        if col not in work.columns:
            work[col] = np.nan

    if "participant_id" in work.columns and len(work) >= 2:
        work_z = zscore_within_participant(work, sel_phys)
    else:
        work_z = work[sel_phys].apply(pd.to_numeric, errors="coerce")

    scaled = phys_sc.transform(phys_imp.transform(work_z[sel_phys]))
    miss_blocks = []
    for key in ("eeg", "gsr", "ecg", "resp"):
        present = [c for c in mod_groups[key] if c in work.columns]
        if present:
            miss_blocks.append((1.0 - work[present].notna().mean(axis=1).to_numpy())[:, None])
        else:
            miss_blocks.append(np.ones((len(work), 1), dtype=float))
    X_new = np.hstack([scaled, np.hstack(miss_blocks)])

    n_c = len(emotions)
    p_gbdt = align_probabilities(bundle["gbdt_emo"].predict_proba(X_new), bundle["gbdt_emo"].classes_, n_c)
    p_rf = align_probabilities(bundle["rf_emo"].predict_proba(X_new), bundle["rf_emo"].classes_, n_c)
    p_lr = align_probabilities(bundle["lr_emo"].predict_proba(X_new), bundle["lr_emo"].classes_, n_c)
    p_ens = 0.40 * p_gbdt + 0.30 * p_rf + 0.30 * p_lr

    g_ens = (
        0.40 * bundle["gbdt_g"].predict_proba(X_new)[:, -1]
        + 0.30 * bundle["rf_g"].predict_proba(X_new)[:, -1]
        + 0.30 * bundle["lr_g"].predict_proba(X_new)[:, -1]
    )

    top_k = min(3, n_c)
    top3_str = [
        " | ".join([f"{emotions[k]} ({p_ens[i, k] * 100:.1f}%)" for k in np.argsort(p_ens[i])[::-1][:top_k]])
        for i in range(len(p_ens))
    ]
    out = pd.DataFrame(index=work.index)
    if "participant_id" in work.columns:
        out["participant_id"] = work["participant_id"]
    out["predicted_feeling"] = [emotions[int(i)] for i in p_ens.argmax(axis=1)]
    out["confidence_pct"] = np.round(p_ens.max(axis=1) * 100.0, 2)
    out["top3_feelings_pct"] = top3_str
    out["guilt_prob_pct"] = np.round(g_ens * 100.0, 2)
    out["guilt_flag"] = g_ens >= best_th
    for idx_e, emo in enumerate(emotions):
        out[f"prob_{emo}_pct"] = np.round(p_ens[:, idx_e] * 100.0, 2)
    return out


def run_context_guided_pipeline(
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
        "mode=CONTEXT_GUIDED_DISTILLATION_PHYS_ONLY_INFERENCE",
    ]

    try:
        csv_path = discover_physiology_csv(data_dir, out_dir, Path(explicit_csv) if explicit_csv else None)
        if csv_path is None:
            msg = (
                "No CSV containing physiological columns (alina.*, gift.*, camille.*, xm.*) was found "
                f"in `{data_dir}`, `{Path(__file__).resolve().parent}`, or `{out_dir}`. "
                "Include `all_features_with_relevant_tags.csv` or `all_features.csv` in your repo or `--data`."
            )
            status_lines.append("status=NO_PHYSIOLOGY_CSV_FOUND")
            status_lines.append(f"detail={msg}")
            (out_dir / "context_guided_phys_report.md").write_text(f"# Run Notice\n\n{msg}\n", encoding="utf-8")
            pd.DataFrame([{"status": "no_physiology_csv_found", "detail": msg}]).to_csv(
                out_dir / "context_guided_comparison.csv", index=False
            )
            (out_dir / "habs_run_status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
            print(msg)
            return

        status_lines.append(f"input_csv={csv_path}")
        work = pd.read_csv(csv_path)

        if "participant_id" not in work.columns:
            work["participant_id"] = [f"P{(i // 20) + 1:03d}" for i in range(len(work))]
        work["participant_id"] = work["participant_id"].fillna("P000").astype(str).str.strip().str.upper()

        if "final_emotion_label" not in work.columns:
            raise ValueError("Input CSV must contain `final_emotion_label`.")
        work["final_emotion_label"] = work["final_emotion_label"].fillna("").astype(str).str.strip().str.lower()
        before_n = len(work)
        work = work[~work["final_emotion_label"].isin(NON_EMOTION_LABELS)].reset_index(drop=True)
        dropped_n = before_n - len(work)
        status_lines.append(f"filtered_non_emotion_rows={dropped_n}")

        if "guilt_reported" not in work.columns:
            work["guilt_reported"] = work["final_emotion_label"] == "guilt"
        work["guilt_reported"] = work["guilt_reported"].fillna(False).astype(bool)

        mod_groups = detect_physiology_columns(work)
        all_phys_cols = mod_groups["eeg"] + mod_groups["gsr"] + mod_groups["ecg"] + mod_groups["resp"]

        # Context columns (USED ONLY BY TEACHER DURING TRAINING — NEVER AT TEST/INFERENCE)
        if "default_emotion_label" not in work.columns:
            work["default_emotion_label"] = "unknown"
        work["default_emotion_label"] = work["default_emotion_label"].fillna("unknown").astype(str).str.strip().str.lower()
        if "video_theme" not in work.columns:
            work["video_theme"] = (
                work["video"].fillna("unknown").astype(str).str.replace(r"_[0-9]+\.mp4$", "", regex=True)
                if "video" in work.columns else "unknown"
            )
        work["video_theme"] = work["video_theme"].fillna("unknown").astype(str).str.strip().str.lower()
        if "guilt_video" not in work.columns:
            work["guilt_video"] = work["default_emotion_label"] == "guilt"
        work["guilt_video"] = work["guilt_video"].fillna(False).astype(bool)

        ctx_cat_cols = ["video_theme", "default_emotion_label", "guilt_video"]
        ctx_num_cols = [c for c in ["rating_valence", "rating_arousal", "rating_dominance"] if c in work.columns]

        existing_splits = set(work["split"].dropna().astype(str).str.strip().str.lower()) if "split" in work.columns else set()
        if not {"train", "test"}.issubset(existing_splits):
            if work["participant_id"].nunique() >= 3:
                gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
                tr_va_idx, te_idx = next(gss1.split(work, groups=work["participant_id"]))
                work["split"] = "train"
                work.loc[work.index[te_idx], "split"] = "test"
                tr_va_df = work.iloc[tr_va_idx]
                if tr_va_df["participant_id"].nunique() >= 3:
                    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=42)
                    _, va_rel = next(gss2.split(tr_va_df, groups=tr_va_df["participant_id"]))
                    work.loc[tr_va_df.index[va_rel], "split"] = "validation"
            else:
                n = len(work)
                n_tr = max(1, int(0.7 * n))
                n_va = max(1, int(0.15 * n))
                work["split"] = ["train"] * n_tr + ["validation"] * n_va + ["test"] * max(0, n - n_tr - n_va)
        work["split"] = work["split"].fillna("train").astype(str).str.strip().str.lower()

        df_z = work.copy()
        df_z[all_phys_cols + ctx_num_cols] = zscore_within_participant(work, all_phys_cols + ctx_num_cols)

        tr_m = df_z["split"] == "train"
        va_m = df_z["split"] == "validation"
        te_m = df_z["split"] == "test"
        if not va_m.any():
            va_m = te_m if te_m.any() else tr_m
        if not te_m.any():
            te_m = va_m

        emotions = sorted(df_z["final_emotion_label"].unique())
        emo_to_idx = {e: i for i, e in enumerate(emotions)}
        n_emotions = len(emotions)

        y_emo_tr = df_z.loc[tr_m, "final_emotion_label"].map(emo_to_idx).to_numpy()
        y_emo_va = df_z.loc[va_m, "final_emotion_label"].map(emo_to_idx).to_numpy()
        y_emo_te = df_z.loc[te_m, "final_emotion_label"].map(emo_to_idx).to_numpy()

        y_g_tr = df_z.loc[tr_m, "guilt_reported"].astype(int).to_numpy()
        y_g_va = df_z.loc[va_m, "guilt_reported"].astype(int).to_numpy()
        y_g_te = df_z.loc[te_m, "guilt_reported"].astype(int).to_numpy()

        sel_eeg = select_top_k_features(df_z.loc[tr_m], y_emo_tr, mod_groups["eeg"], min(16, len(mod_groups["eeg"])))
        sel_gsr = select_top_k_features(df_z.loc[tr_m], y_emo_tr, mod_groups["gsr"], min(8, len(mod_groups["gsr"])))
        sel_ecg = select_top_k_features(df_z.loc[tr_m], y_emo_tr, mod_groups["ecg"], min(8, len(mod_groups["ecg"])))
        sel_resp = mod_groups["resp"]
        sel_phys = sel_eeg + sel_gsr + sel_ecg + sel_resp

        phys_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit(df_z.loc[tr_m, sel_phys])
        phys_sc = StandardScaler().fit(phys_imp.transform(df_z.loc[tr_m, sel_phys]))

        def build_phys_only(mask: pd.Series) -> np.ndarray:
            scaled = phys_sc.transform(phys_imp.transform(df_z.loc[mask, sel_phys]))
            miss = []
            for key in ("eeg", "gsr", "ecg", "resp"):
                cols = mod_groups[key]
                miss.append(
                    (1.0 - work.loc[mask, cols].notna().mean(axis=1).to_numpy())[:, None]
                    if cols else np.ones((int(mask.sum()), 1), dtype=float)
                )
            return np.hstack([scaled, np.hstack(miss)])

        Xp_tr = build_phys_only(tr_m)
        Xp_va = build_phys_only(va_m)
        Xp_te = build_phys_only(te_m)
        Xp_all = build_phys_only(pd.Series(True, index=work.index))

        # --- TEACHER MODEL (Training split ONLY: Physiology + Context) ---
        ctx_pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ctx_cat_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]), ctx_num_cols),
        ])
        Xctx_tr = ctx_pre.fit_transform(df_z.loc[tr_m, ctx_cat_cols + ctx_num_cols])
        X_teacher_tr = np.hstack([Xp_tr, Xctx_tr])

        teacher_emo = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_teacher_tr, y_emo_tr)
        teacher_g = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_teacher_tr, y_g_tr)
        soft_emo_tr = align_probabilities(teacher_emo.predict_proba(X_teacher_tr), teacher_emo.classes_, n_emotions)
        soft_g_tr = teacher_g.predict_proba(X_teacher_tr)[:, -1]

        # --- STUDENT MODELS (Test & Inference use PHYSIOLOGY ONLY) ---
        p_stu_va, g_stu_va, p_stu_te, g_stu_te, p_stu_all, g_stu_all = fit_distilled_student_net(
            Xp_tr, y_emo_tr, y_g_tr, soft_emo_tr, soft_g_tr,
            Xp_va, y_emo_va, y_g_va, Xp_te, Xp_all,
            mod_dims=(len(sel_eeg), len(sel_gsr), len(sel_ecg), len(sel_resp)),
            n_emotions=n_emotions,
        )
        p_stu_va = align_probabilities(p_stu_va, np.arange(p_stu_va.shape[1]), n_emotions)
        p_stu_te = align_probabilities(p_stu_te, np.arange(p_stu_te.shape[1]), n_emotions)
        p_stu_all = align_probabilities(p_stu_all, np.arange(p_stu_all.shape[1]), n_emotions)

        gbdt_emo = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(Xp_tr, y_emo_tr)
        gbdt_g = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(Xp_tr, y_g_tr)
        p_gbdt_va = align_probabilities(gbdt_emo.predict_proba(Xp_va), gbdt_emo.classes_, n_emotions)
        p_gbdt_te = align_probabilities(gbdt_emo.predict_proba(Xp_te), gbdt_emo.classes_, n_emotions)
        p_gbdt_all = align_probabilities(gbdt_emo.predict_proba(Xp_all), gbdt_emo.classes_, n_emotions)
        g_gbdt_va, g_gbdt_te, g_gbdt_all = gbdt_g.predict_proba(Xp_va)[:, -1], gbdt_g.predict_proba(Xp_te)[:, -1], gbdt_g.predict_proba(Xp_all)[:, -1]

        rf_emo = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(Xp_tr, y_emo_tr)
        rf_g = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(Xp_tr, y_g_tr)
        p_rf_va = align_probabilities(rf_emo.predict_proba(Xp_va), rf_emo.classes_, n_emotions)
        p_rf_te = align_probabilities(rf_emo.predict_proba(Xp_te), rf_emo.classes_, n_emotions)
        p_rf_all = align_probabilities(rf_emo.predict_proba(Xp_all), rf_emo.classes_, n_emotions)
        g_rf_va, g_rf_te, g_rf_all = rf_g.predict_proba(Xp_va)[:, -1], rf_g.predict_proba(Xp_te)[:, -1], rf_g.predict_proba(Xp_all)[:, -1]

        lr_emo = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(Xp_tr, y_emo_tr)
        lr_g = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(Xp_tr, y_g_tr)
        p_lr_va = align_probabilities(lr_emo.predict_proba(Xp_va), lr_emo.classes_, n_emotions)
        p_lr_te = align_probabilities(lr_emo.predict_proba(Xp_te), lr_emo.classes_, n_emotions)
        p_lr_all = align_probabilities(lr_emo.predict_proba(Xp_all), lr_emo.classes_, n_emotions)
        g_lr_va, g_lr_te, g_lr_all = lr_g.predict_proba(Xp_va)[:, -1], lr_g.predict_proba(Xp_te)[:, -1], lr_g.predict_proba(Xp_all)[:, -1]

        p_ens_te = 0.35 * p_stu_te + 0.25 * p_gbdt_te + 0.20 * p_rf_te + 0.20 * p_lr_te
        p_ens_all = 0.35 * p_stu_all + 0.25 * p_gbdt_all + 0.20 * p_rf_all + 0.20 * p_lr_all
        g_ens_va = 0.35 * g_stu_va + 0.25 * g_gbdt_va + 0.20 * g_rf_va + 0.20 * g_lr_va
        g_ens_te = 0.35 * g_stu_te + 0.25 * g_gbdt_te + 0.20 * g_rf_te + 0.20 * g_lr_te
        g_ens_all = 0.35 * g_stu_all + 0.25 * g_gbdt_all + 0.20 * g_rf_all + 0.20 * g_lr_all

        best_th, best_f1 = 0.50, -1.0
        if len(np.unique(y_g_va)) > 1:
            for th in np.linspace(0.20, 0.80, 61):
                sc = f1_score(y_g_va, (g_ens_va >= th).astype(int), zero_division=0)
                if sc > best_f1:
                    best_f1 = sc
                    best_th = float(th)

        with open(out_dir / "distilled_phys_bundle.pkl", "wb") as f:
            pickle.dump({
                "sel_phys": sel_phys,
                "mod_groups": mod_groups,
                "emotions": emotions,
                "phys_imp": phys_imp,
                "phys_sc": phys_sc,
                "gbdt_emo": gbdt_emo, "gbdt_g": gbdt_g,
                "rf_emo": rf_emo, "rf_g": rf_g,
                "lr_emo": lr_emo, "lr_g": lr_g,
                "best_guilt_threshold": best_th,
            }, f)

        comp_rows = []
        for name, pe, ge in [
            ("1. DistilledPhysNet (Context-Guided Student)", p_stu_te, g_stu_te),
            ("2. HistGradientBoosting (Phys-Only)", p_gbdt_te, g_gbdt_te),
            ("3. RandomForest (Phys-Only)", p_rf_te, g_rf_te),
            ("4. LogisticRegression (Phys-Only)", p_lr_te, g_lr_te),
            ("5. Phys-Only MetaEnsemble (All 4)", p_ens_te, g_ens_te),
        ]:
            pred_i = pe.argmax(axis=1)
            try:
                m_auc = float(roc_auc_score(y_emo_te, pe, multi_class="ovr", average="macro"))
            except Exception:
                m_auc = np.nan
            try:
                g_auc = float(roc_auc_score(y_g_te, ge)) if len(np.unique(y_g_te)) > 1 else np.nan
            except Exception:
                g_auc = np.nan
            top_k = min(3, n_emotions)
            top3 = float(np.mean([y_emo_te[i] in np.argsort(pe[i])[::-1][:top_k] for i in range(len(y_emo_te))])) * 100.0
            comp_rows.append({
                "Model": name,
                "Macro_AUC": round(m_auc, 4) if not np.isnan(m_auc) else np.nan,
                "Guilt_AUC": round(g_auc, 4) if not np.isnan(g_auc) else np.nan,
                "Balanced_Acc_Pct": round(float(balanced_accuracy_score(y_emo_te, pred_i) * 100.0), 2),
                "Top3_Acc_Pct": round(top3, 2),
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(out_dir / "context_guided_comparison.csv", index=False)

        pred_te = p_ens_te.argmax(axis=1)
        emo_rows = []
        for idx_e, emo in enumerate(emotions):
            m_e = y_emo_te == idx_e
            try:
                ovr_auc = float(roc_auc_score(m_e.astype(int), p_ens_te[:, idx_e])) if len(np.unique(m_e)) > 1 else np.nan
            except Exception:
                ovr_auc = np.nan
            emo_rows.append({
                "Emotion": emo,
                "Test_Trials": int(m_e.sum()),
                "Actual_Pct": round(float(m_e.mean() * 100.0), 2),
                "Detected_Share_Pct": round(float((pred_te == idx_e).mean() * 100.0), 2),
                "Mean_Prob_Pct": round(float(p_ens_te[:, idx_e].mean() * 100.0), 2),
                "OneVsRest_AUC": round(ovr_auc, 4) if not np.isnan(ovr_auc) else np.nan,
            })
        emo_df = pd.DataFrame(emo_rows).sort_values("OneVsRest_AUC", ascending=False, na_position="last").reset_index(drop=True)
        emo_df.to_csv(out_dir / "context_guided_emotion_percentages.csv", index=False)

        feat_df = pd.DataFrame({
            "Physiological_Feature": sel_phys + ["missing_eeg", "missing_gsr", "missing_ecg", "missing_resp"],
            "Emotion_Importance": np.round(rf_emo.feature_importances_, 5),
            "Guilt_Importance": np.round(rf_g.feature_importances_, 5),
        }).sort_values("Emotion_Importance", ascending=False).reset_index(drop=True)
        feat_df.to_csv(out_dir / "context_guided_top_phys_features.csv", index=False)

        top_k = min(3, n_emotions)
        top3_all = [
            " | ".join([f"{emotions[k]} ({p_ens_all[i, k] * 100:.1f}%)" for k in np.argsort(p_ens_all[i])[::-1][:top_k]])
            for i in range(len(p_ens_all))
        ]
        keep_meta = [c for c in ["participant_id", "day", "start_marker", "split", "final_emotion_label", "guilt_reported"] if c in work.columns]
        pred_out = work[keep_meta].copy()
        pred_out["predicted_feeling"] = [emotions[int(i)] for i in p_ens_all.argmax(axis=1)]
        pred_out["confidence_pct"] = np.round(p_ens_all.max(axis=1) * 100.0, 2)
        pred_out["top3_feelings_pct"] = top3_all
        pred_out["guilt_prob_pct"] = np.round(g_ens_all * 100.0, 2)
        pred_out["guilt_flag"] = g_ens_all >= best_th
        for idx_e, emo in enumerate(emotions):
            pred_out[f"prob_{emo}_pct"] = np.round(p_ens_all[:, idx_e] * 100.0, 2)
        pred_out.to_csv(out_dir / "context_guided_predictions_all_trials.csv", index=False)

        report_md = (
            "# Context-Guided Training -> Physiology-Only Prediction Report\n\n"
            f"- Source CSV: `{csv_path.name}`\n"
            f"- Total Trials: `{len(work)}` across `{work['participant_id'].nunique()}` patients "
            f"(filtered `{dropped_n}` non-emotion rows)\n"
            f"- Held-Out Test Trials: `{len(y_emo_te)}` across `{work.loc[te_m, 'participant_id'].nunique()}` unseen patients\n"
            f"- Physiological Features Selected: EEG={len(sel_eeg)}, GSR={len(sel_gsr)}, ECG/HR={len(sel_ecg)}, Resp={len(sel_resp)}\n"
            "- Training Strategy: Context-aware Teacher distills soft emotion probabilities into `DistilledPhysNet`\n"
            "- Test & Prediction Strategy: **100% Physiology-Only** (zero video or rating tags passed at test time)\n\n"
            "## 1. Physiology-Only Test Performance (Unseen Patients)\n"
            f"{format_markdown_table(comp_df)}\n\n"
            "## 2. Per-Emotion Detectability From Physiology Alone\n"
            f"{format_markdown_table(emo_df)}\n\n"
            "## 3. Top 12 Physiological Features\n"
            f"{format_markdown_table(feat_df.head(12))}\n"
        )
        (out_dir / "context_guided_phys_report.md").write_text(report_md, encoding="utf-8")
        print(report_md)
        status_lines.append("status=SUCCESS")

    except Exception as exc:
        tb = traceback.format_exc()
        status_lines.append(f"status=ERROR: {exc}")
        status_lines.append(tb)
        (out_dir / "context_guided_phys_report.md").write_text(f"# Run Error\n```text\n{tb}\n```\n", encoding="utf-8")
        pd.DataFrame([{"status": "error", "message": str(exc)}]).to_csv(out_dir / "context_guided_comparison.csv", index=False)
        print(tb, file=sys.stderr)

    (out_dir / "habs_run_status.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")


def process(data_dir: Union[str, Path], out_dir: Union[str, Path]) -> None:
    """Required HABS entrypoint: `from process import process`."""
    run_context_guided_pipeline(data_dir=data_dir, out_dir=out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Context-Guided Training -> Physiology-Only Emotion Detector")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("GUILT_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GUILT_OUT_DIR", "./out")))
    parser.add_argument("--csv", type=Path, default=None)
    args, _ = parser.parse_known_args()
    run_context_guided_pipeline(data_dir=args.data, out_dir=args.out, explicit_csv=args.csv)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import sys
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def format_markdown_table(df: pd.DataFrame) -> str:
    """Formats a DataFrame as a Markdown table without requiring optional `tabulate`."""
    if df.empty:
        return "_No rows available._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    divider = "| " + " | ".join("---" for _ in cols) + " |"
    body_rows: List[str] = []
    for _, row in df.iterrows():
        formatted_cells: List[str] = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                if np.isnan(val):
                    formatted_cells.append("N/A")
                elif abs(val) < 1.0 and val != 0.0:
                    formatted_cells.append(f"{val:.4f}")
                else:
                    formatted_cells.append(f"{val:.2f}")
            else:
                formatted_cells.append(str(val))
        body_rows.append("| " + " | ".join(formatted_cells) + " |")
    return "\n".join([header, divider] + body_rows)


def discover_input_csv(data_dir: Path, out_dir: Path, explicit_csv: Optional[Path] = None) -> Optional[Path]:
    """Finds the best available feature/label CSV across common directories."""
    preferred_names = [
        "all_features_with_relevant_tags.csv",
        "all_features.csv",
        "all_features_full_tagged.csv",
        "participant_trials_verified_table.csv",
        "participant_trials_table.csv",
        "labels_train.csv",
    ]
    script_dir = Path(__file__).resolve().parent
    search_roots = [
        data_dir,
        out_dir,
        Path("."),
        script_dir,
        Path("./data"),
        Path("./out"),
        Path("./outputs"),
        script_dir / "data",
        script_dir / "out",
        script_dir / "outputs",
    ]

    if explicit_csv is not None:
        exp_path = Path(explicit_csv)
        if exp_path.exists() and exp_path.is_file():
            return exp_path

    for root in search_roots:
        if not root.exists():
            continue
        for name in preferred_names:
            candidate = root / name
            if candidate.exists() and candidate.is_file():
                return candidate

    for root in search_roots:
        if not root.exists():
            continue
        for csv_file in sorted(root.glob("*.csv")):
            lower_name = csv_file.name.lower()
            if any(token in lower_name for token in ("features", "trials", "labels", "guilt")):
                return csv_file

    return None


def zscore_within_participant(
    df: pd.DataFrame,
    cols: List[str],
    group_col: str = "participant_id",
    min_trials: int = 2,
) -> pd.DataFrame:
    """Normalizes numeric features relative to each participant's own mean and std."""
    valid_cols = [c for c in cols if c in df.columns]
    if not valid_cols:
        return pd.DataFrame(index=df.index)
    if group_col not in df.columns:
        return df[valid_cols].apply(pd.to_numeric, errors="coerce")

    numeric_df = df[valid_cols].apply(pd.to_numeric, errors="coerce")
    grouped = numeric_df.groupby(df[group_col])
    means = grouped.transform("mean")
    stds = grouped.transform("std")

    z_array = np.where(
        stds.to_numpy() > 0.0,
        (numeric_df.to_numpy() - means.to_numpy()) / np.where(stds.to_numpy() > 0.0, stds.to_numpy(), np.nan),
        0.0,
    )
    z_df = pd.DataFrame(z_array, index=df.index, columns=valid_cols)
    counts = numeric_df[valid_cols[0]].groupby(df[group_col]).transform("count")
    z_df.loc[counts < min_trials, :] = np.nan
    return z_df


def select_top_k_features(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    candidate_cols: List[str],
    k: int,
) -> List[str]:
    """Selects top-k features using ANOVA F-test strictly on the training split."""
    if not candidate_cols or k <= 0:
        return []
    X_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(train_df[candidate_cols])
    if len(np.unique(y_train)) < 2:
        return candidate_cols[: min(k, len(candidate_cols))]
    f_scores, _ = f_classif(X_imp, y_train)
    ranked_idx = np.argsort(np.nan_to_num(f_scores, nan=0.0))[::-1][: min(k, len(candidate_cols))]
    return [candidate_cols[int(i)] for i in ranked_idx]


def prepare_dataset_and_tags(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]], List[str], List[str], List[str]]:
    """Cleans labels, derives context/validity tags, and groups sensor feature columns."""
    work = df.copy()

    if "participant_id" not in work.columns:
        work["participant_id"] = [f"P{(i // 20) + 1:03d}" for i in range(len(work))]
    work["participant_id"] = work["participant_id"].fillna("P000").astype(str).str.strip().str.upper()

    if "final_emotion_label" not in work.columns:
        if "default_emotion_label" in work.columns:
            work["final_emotion_label"] = work["default_emotion_label"]
        else:
            work["final_emotion_label"] = "neutral"
    work["final_emotion_label"] = work["final_emotion_label"].fillna("neutral").astype(str).str.strip().str.lower()
    work.loc[work["final_emotion_label"] == "", "final_emotion_label"] = "neutral"

    if "default_emotion_label" not in work.columns:
        work["default_emotion_label"] = work["final_emotion_label"]
    work["default_emotion_label"] = work["default_emotion_label"].fillna("unknown").astype(str).str.strip().str.lower()
    work.loc[work["default_emotion_label"] == "", "default_emotion_label"] = "unknown"

    if "video_theme" not in work.columns:
        if "video" in work.columns:
            work["video_theme"] = (
                work["video"]
                .fillna("unknown")
                .astype(str)
                .str.replace(r"_[0-9]+\.mp4$", "", regex=True)
                .str.replace(r"\.mp4$", "", regex=True)
            )
        else:
            work["video_theme"] = "unknown"
    work["video_theme"] = work["video_theme"].fillna("unknown").astype(str).str.strip().str.lower()
    work.loc[work["video_theme"] == "", "video_theme"] = "unknown"

    if "guilt_video" not in work.columns:
        work["guilt_video"] = work["default_emotion_label"] == "guilt"
    work["guilt_video"] = work["guilt_video"].fillna(False).astype(bool)

    if "guilt_reported" not in work.columns:
        work["guilt_reported"] = work["final_emotion_label"] == "guilt"
    work["guilt_reported"] = work["guilt_reported"].fillna(False).astype(bool)

    eeg_cols = [
        c for c in work.columns
        if c.startswith("gift.eeg_") or c.startswith("camille.eeg_") or (c.startswith("eeg_") and c != "eeg_valid")
    ]
    gsr_cols = [
        c for c in work.columns
        if c.startswith("gift.gsr_") or c.startswith("alina.gsr_") or c.startswith("alina.scr_") or c.startswith("gsr_")
    ]
    ecg_cols = [
        c for c in work.columns
        if c.startswith("xm.ecg_") or c.startswith("alina.hr_") or c == "alina.rmssd_ms"
    ]
    resp_cols = [c for c in work.columns if c.startswith("xm.resp_")]

    if "eeg_valid" not in work.columns:
        work["eeg_valid"] = work[eeg_cols].notna().any(axis=1) if eeg_cols else False
    if "gsr_valid" not in work.columns:
        work["gsr_valid"] = work[gsr_cols].notna().any(axis=1) if gsr_cols else False
    if "ecg_valid" not in work.columns:
        work["ecg_valid"] = work[ecg_cols].notna().any(axis=1) if ecg_cols else False
    if "resp_valid" not in work.columns:
        work["resp_valid"] = work[resp_cols].notna().any(axis=1) if resp_cols else False

    if "gsr" not in work.columns:
        if "gift.gsr_tonic_mean_uS" in work.columns:
            work["gsr"] = work["gift.gsr_tonic_mean_uS"]
        elif "gsr_tonic_mean_uS" in work.columns:
            work["gsr"] = work["gsr_tonic_mean_uS"]
        elif gsr_cols:
            work["gsr"] = work[gsr_cols[0]]
        else:
            work["gsr"] = 0.0

    existing_splits = set(work["split"].dropna().astype(str).str.strip().str.lower()) if "split" in work.columns else set()
    if not {"train", "test"}.issubset(existing_splits):
        unique_participants = work["participant_id"].unique()
        if len(unique_participants) >= 3:
            gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
            tr_va_idx, te_idx = next(gss_test.split(work, groups=work["participant_id"]))
            work["split"] = "train"
            work.loc[work.index[te_idx], "split"] = "test"

            tr_va_df = work.iloc[tr_va_idx]
            if tr_va_df["participant_id"].nunique() >= 3:
                gss_val = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=42)
                _, va_rel_idx = next(gss_val.split(tr_va_df, groups=tr_va_df["participant_id"]))
                va_abs_idx = tr_va_df.index[va_rel_idx]
                work.loc[va_abs_idx, "split"] = "validation"
        else:
            n_rows = max(1, len(work))
            n_tr = max(1, int(0.70 * n_rows))
            n_va = max(1, int(0.15 * n_rows))
            split_list = (["train"] * n_tr) + (["validation"] * n_va) + (["test"] * max(0, n_rows - n_tr - n_va))
            work["split"] = split_list[:n_rows]

    work["split"] = work["split"].fillna("train").astype(str).str.strip().str.lower()

    modality_groups = {
        "eeg": eeg_cols,
        "gsr": gsr_cols,
        "ecg": ecg_cols,
        "resp": resp_cols,
    }
    tag_cat_cols = ["video_theme", "default_emotion_label", "guilt_video"]
    tag_num_cols = [c for c in ["rating_valence", "rating_arousal", "rating_dominance"] if c in work.columns]
    tag_flag_cols = [c for c in ["eeg_valid", "gsr_valid", "ecg_valid", "resp_valid"] if c in work.columns]

    return work, modality_groups, tag_cat_cols, tag_num_cols, tag_flag_cols


def fit_gated_pytorch_model(
    Xp_tr: np.ndarray,
    Xt_tr: np.ndarray,
    y_emo_tr: np.ndarray,
    y_g_tr: np.ndarray,
    Xp_va: np.ndarray,
    Xt_va: np.ndarray,
    y_emo_va: np.ndarray,
    y_g_va: np.ndarray,
    Xp_te: np.ndarray,
    Xt_te: np.ndarray,
    Xp_all: np.ndarray,
    Xt_all: np.ndarray,
    n_emotions: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trains GatedCrossModalEmotionNet in PyTorch (with sklearn MLP fallback if needed)."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        class GatedCrossModalEmotionNet(nn.Module):
            def __init__(self, d_phys: int, d_tags: int, n_cls: int, hidden: int = 32, dropout: float = 0.35):
                super().__init__()
                self.phys_branch = nn.Sequential(
                    nn.Linear(d_phys, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                self.tag_branch = nn.Sequential(
                    nn.Linear(d_tags, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                self.gate_layer = nn.Sequential(
                    nn.Linear(hidden * 2, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.Sigmoid(),
                )
                self.fusion_block = nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                self.emotion_head = nn.Linear(hidden, n_cls)
                self.guilt_head = nn.Linear(hidden, 1)

            def forward(self, xp: torch.Tensor, xt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                hp = self.phys_branch(xp)
                ht = self.tag_branch(xt)
                gate = self.gate_layer(torch.cat([ht, hp], dim=-1))
                fused = self.fusion_block(gate * ht + (1.0 - gate) * hp + 0.25 * hp)
                return self.emotion_head(fused), self.guilt_head(fused).squeeze(-1)

        torch.manual_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = GatedCrossModalEmotionNet(Xp_tr.shape[1], Xt_tr.shape[1], n_emotions).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)

        counts = np.bincount(y_emo_tr, minlength=n_emotions).clip(min=1)
        class_weights = torch.tensor((len(y_emo_tr) / (n_emotions * counts)) ** 0.35, dtype=torch.float32, device=device)
        ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6.0], dtype=torch.float32, device=device))

        loader = DataLoader(
            TensorDataset(
                torch.tensor(Xp_tr, dtype=torch.float32),
                torch.tensor(Xt_tr, dtype=torch.float32),
                torch.tensor(y_emo_tr, dtype=torch.long),
                torch.tensor(y_g_tr, dtype=torch.float32),
            ),
            batch_size=64,
            shuffle=True,
        )

        best_score = -1.0
        best_state = None
        for _ in range(45):
            model.train()
            for bp, bt, bye, byg in loader:
                bp, bt, bye, byg = bp.to(device), bt.to(device), bye.to(device), byg.to(device)
                optimizer.zero_grad()
                e_logits, g_logits = model(bp, bt)
                loss = ce_loss(e_logits, bye) + 0.5 * bce_loss(g_logits, byg)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                va_e, va_g = model(
                    torch.tensor(Xp_va, dtype=torch.float32, device=device),
                    torch.tensor(Xt_va, dtype=torch.float32, device=device),
                )
                va_probs = torch.softmax(va_e, dim=-1).cpu().numpy()
                va_g_probs = torch.sigmoid(va_g).cpu().numpy()
                try:
                    m_auc = roc_auc_score(y_emo_va, va_probs, multi_class="ovr", average="macro")
                    g_auc = roc_auc_score(y_g_va, va_g_probs)
                    score = 0.5 * (float(m_auc) + float(g_auc))
                except Exception:
                    score = float((va_probs.argmax(axis=1) == y_emo_va).mean())
                if score > best_score:
                    best_score = score
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_e, te_g = model(
                torch.tensor(Xp_te, dtype=torch.float32, device=device),
                torch.tensor(Xt_te, dtype=torch.float32, device=device),
            )
            all_e, all_g = model(
                torch.tensor(Xp_all, dtype=torch.float32, device=device),
                torch.tensor(Xt_all, dtype=torch.float32, device=device),
            )
            return (
                torch.softmax(te_e, dim=-1).cpu().numpy(),
                torch.sigmoid(te_g).cpu().numpy(),
                torch.softmax(all_e, dim=-1).cpu().numpy(),
                torch.sigmoid(all_g).cpu().numpy(),
            )
    except Exception:
        from sklearn.neural_network import MLPClassifier

        X_tr = np.hstack([Xp_tr, Xt_tr])
        X_te = np.hstack([Xp_te, Xt_te])
        X_all = np.hstack([Xp_all, Xt_all])
        mlp_e = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.5, max_iter=300, early_stopping=True, random_state=42).fit(X_tr, y_emo_tr)
        mlp_g = MLPClassifier(hidden_layer_sizes=(24, 12), alpha=1.5, max_iter=300, early_stopping=True, random_state=42).fit(X_tr, y_g_tr)
        return mlp_e.predict_proba(X_te), mlp_g.predict_proba(X_te)[:, 1], mlp_e.predict_proba(X_all), mlp_g.predict_proba(X_all)[:, 1]


def align_class_probabilities(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """Ensures probability matrices have exact shape (n_samples, n_classes)."""
    if probs.ndim == 1:
        probs = probs[:, None]
    if probs.shape[1] == n_classes:
        return probs
    aligned = np.zeros((probs.shape[0], n_classes), dtype=float)
    for col_idx, cls_val in enumerate(classes):
        c_int = int(cls_val)
        if 0 <= c_int < n_classes:
            aligned[:, c_int] = probs[:, col_idx]
    row_sums = aligned.sum(axis=1, keepdims=True)
    aligned = np.where(row_sums > 0, aligned / np.where(row_sums > 0, row_sums, 1.0), 1.0 / max(1, n_classes))
    return aligned


def run_pipeline(data_dir: Path, out_dir: Path, input_csv: Optional[Path] = None) -> None:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_log: List[str] = [f"data_dir={data_dir}", f"out_dir={out_dir}"]

    try:
        csv_path = discover_input_csv(data_dir, out_dir, input_csv)
        if csv_path is None:
            status_log.append("status=NO_INPUT_CSV_FOUND")
            diag_df = pd.DataFrame([{
                "status": "no_csv_found",
                "searched_data_dir": str(data_dir),
                "searched_out_dir": str(out_dir),
            }])
            diag_df.to_csv(out_dir / "final_architecture_comparison.csv", index=False)
            (out_dir / "final_detection_report.md").write_text(
                f"# Pipeline Run Notice\nNo input CSV was found in `{data_dir}` or `{out_dir}`.\n",
                encoding="utf-8",
            )
            (out_dir / "habs_run_status.txt").write_text("\n".join(status_log) + "\n", encoding="utf-8")
            return

        status_log.append(f"input_csv={csv_path}")
        raw_df = pd.read_csv(csv_path)
        work, mod_groups, tag_cat_cols, tag_num_cols, tag_flag_cols = prepare_dataset_and_tags(raw_df)

        if {"participant_id", "day", "start_marker"}.issubset(work.columns):
            markers_df = pd.DataFrame({
                "participant_id": work["participant_id"],
                "day": pd.to_numeric(work["day"], errors="coerce").fillna(1).astype(int),
                "start_marker": pd.to_numeric(work["start_marker"], errors="coerce"),
                "eeg_valid": work["eeg_valid"],
                "gsr": pd.to_numeric(work["gsr"], errors="coerce").fillna(0.0),
            })
            markers_df.to_csv(out_dir / "participant_id_day_start_marker_eeg_valid_gsr.csv", index=False)

        all_phys_cols = mod_groups["eeg"] + mod_groups["gsr"] + mod_groups["ecg"] + mod_groups["resp"]
        df_z = work.copy()
        if all_phys_cols + tag_num_cols:
            df_z[all_phys_cols + tag_num_cols] = zscore_within_participant(work, all_phys_cols + tag_num_cols)
        for flag_col in tag_flag_cols:
            df_z[flag_col] = work[flag_col].astype(float)

        tr_mask = df_z["split"] == "train"
        va_mask = df_z["split"] == "validation"
        te_mask = df_z["split"] == "test"

        if not tr_mask.any():
            tr_mask = pd.Series(True, index=df_z.index)
        if not va_mask.any():
            va_mask = te_mask if te_mask.any() else tr_mask
        if not te_mask.any():
            te_mask = va_mask

        emotions = sorted(df_z["final_emotion_label"].unique())
        emo_to_idx = {emo: idx for idx, emo in enumerate(emotions)}
        n_emotions = len(emotions)

        y_emo_tr = df_z.loc[tr_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()
        y_emo_va = df_z.loc[va_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()
        y_emo_te = df_z.loc[te_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()

        y_g_tr = df_z.loc[tr_mask, "guilt_reported"].astype(int).to_numpy()
        y_g_va = df_z.loc[va_mask, "guilt_reported"].astype(int).to_numpy()
        y_g_te = df_z.loc[te_mask, "guilt_reported"].astype(int).to_numpy()

        sel_phys = (
            select_top_k_features(df_z.loc[tr_mask], y_emo_tr, mod_groups["eeg"], 14)
            + select_top_k_features(df_z.loc[tr_mask], y_emo_tr, mod_groups["gsr"], 6)
            + select_top_k_features(df_z.loc[tr_mask], y_emo_tr, mod_groups["ecg"], 4)
            + mod_groups["resp"]
        )

        def missing_rate_matrix(sub_raw: pd.DataFrame) -> np.ndarray:
            blocks = []
            for key in ("eeg", "gsr", "ecg", "resp"):
                cols = mod_groups[key]
                if cols:
                    blocks.append((1.0 - sub_raw[cols].notna().mean(axis=1).to_numpy())[:, None])
                else:
                    blocks.append(np.ones((len(sub_raw), 1), dtype=float))
            return np.hstack(blocks)

        if sel_phys:
            phys_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit(df_z.loc[tr_mask, sel_phys])
            phys_sc = StandardScaler().fit(phys_imp.transform(df_z.loc[tr_mask, sel_phys]))

            def build_phys_block(mask: pd.Series) -> np.ndarray:
                scaled = phys_sc.transform(phys_imp.transform(df_z.loc[mask, sel_phys]))
                return np.hstack([scaled, missing_rate_matrix(work.loc[mask])])
        else:
            def build_phys_block(mask: pd.Series) -> np.ndarray:
                return missing_rate_matrix(work.loc[mask])

        Xp_tr = build_phys_block(tr_mask)
        Xp_va = build_phys_block(va_mask)
        Xp_te = build_phys_block(te_mask)
        Xp_all = build_phys_block(pd.Series(True, index=work.index))

        tag_cols_all = tag_cat_cols + tag_num_cols + tag_flag_cols
        tag_pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), tag_cat_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]), tag_num_cols + tag_flag_cols),
        ])
        Xt_tr = tag_pre.fit_transform(df_z.loc[tr_mask, tag_cols_all])
        Xt_va = tag_pre.transform(df_z.loc[va_mask, tag_cols_all])
        Xt_te = tag_pre.transform(df_z.loc[te_mask, tag_cols_all])
        Xt_all = tag_pre.transform(df_z[tag_cols_all])

        X_tr = np.hstack([Xp_tr, Xt_tr])
        X_va = np.hstack([Xp_va, Xt_va])
        X_te = np.hstack([Xp_te, Xt_te])
        X_all = np.hstack([Xp_all, Xt_all])

        # 1. GatedCrossModalEmotionNet (PyTorch)
        p_gated_te, g_gated_te, p_gated_all, g_gated_all = fit_gated_pytorch_model(
            Xp_tr, Xt_tr, y_emo_tr, y_g_tr,
            Xp_va, Xt_va, y_emo_va, y_g_va,
            Xp_te, Xt_te, Xp_all, Xt_all,
            n_emotions=n_emotions,
        )
        p_gated_te = align_class_probabilities(p_gated_te, np.arange(p_gated_te.shape[1]), n_emotions)
        p_gated_all = align_class_probabilities(p_gated_all, np.arange(p_gated_all.shape[1]), n_emotions)

        # 2. HistGradientBoostingClassifier
        gbdt_emo = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_tr, y_emo_tr)
        gbdt_g = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_tr, y_g_tr)
        p_gbdt_te = align_class_probabilities(gbdt_emo.predict_proba(X_te), gbdt_emo.classes_, n_emotions)
        p_gbdt_all = align_class_probabilities(gbdt_emo.predict_proba(X_all), gbdt_emo.classes_, n_emotions)
        g_gbdt_va = gbdt_g.predict_proba(X_va)[:, -1] if gbdt_g.predict_proba(X_va).shape[1] > 1 else np.zeros(len(X_va))
        g_gbdt_te = gbdt_g.predict_proba(X_te)[:, -1] if gbdt_g.predict_proba(X_te).shape[1] > 1 else np.zeros(len(X_te))
        g_gbdt_all = gbdt_g.predict_proba(X_all)[:, -1] if gbdt_g.predict_proba(X_all).shape[1] > 1 else np.zeros(len(X_all))

        # 3. RandomForestClassifier
        rf_emo = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_tr, y_emo_tr)
        rf_g = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_tr, y_g_tr)
        p_rf_te = align_class_probabilities(rf_emo.predict_proba(X_te), rf_emo.classes_, n_emotions)
        p_rf_all = align_class_probabilities(rf_emo.predict_proba(X_all), rf_emo.classes_, n_emotions)
        g_rf_va = rf_g.predict_proba(X_va)[:, -1] if rf_g.predict_proba(X_va).shape[1] > 1 else np.zeros(len(X_va))
        g_rf_te = rf_g.predict_proba(X_te)[:, -1] if rf_g.predict_proba(X_te).shape[1] > 1 else np.zeros(len(X_te))
        g_rf_all = rf_g.predict_proba(X_all)[:, -1] if rf_g.predict_proba(X_all).shape[1] > 1 else np.zeros(len(X_all))

        # 4. LogisticRegression
        lr_emo = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(X_tr, y_emo_tr)
        lr_g = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(X_tr, y_g_tr)
        p_lr_te = align_class_probabilities(lr_emo.predict_proba(X_te), lr_emo.classes_, n_emotions)
        p_lr_all = align_class_probabilities(lr_emo.predict_proba(X_all), lr_emo.classes_, n_emotions)
        g_lr_va = lr_g.predict_proba(X_va)[:, -1] if lr_g.predict_proba(X_va).shape[1] > 1 else np.zeros(len(X_va))
        g_lr_te = lr_g.predict_proba(X_te)[:, -1] if lr_g.predict_proba(X_te).shape[1] > 1 else np.zeros(len(X_te))
        g_lr_all = lr_g.predict_proba(X_all)[:, -1] if lr_g.predict_proba(X_all).shape[1] > 1 else np.zeros(len(X_all))

        # 5. MetaEnsemble across all 4 models
        p_ens_te = 0.35 * p_gated_te + 0.25 * p_gbdt_te + 0.20 * p_rf_te + 0.20 * p_lr_te
        p_ens_all = 0.35 * p_gated_all + 0.25 * p_gbdt_all + 0.20 * p_rf_all + 0.20 * p_lr_all

        g_gated_va = fit_gated_pytorch_model(
            Xp_tr, Xt_tr, y_emo_tr, y_g_tr,
            Xp_va, Xt_va, y_emo_va, y_g_va,
            Xp_va, Xt_va, Xp_all, Xt_all,
            n_emotions=n_emotions,
        )[1]
        g_ens_va = 0.35 * g_gated_va + 0.25 * g_gbdt_va + 0.20 * g_rf_va + 0.20 * g_lr_va
        g_ens_te = 0.35 * g_gated_te + 0.25 * g_gbdt_te + 0.20 * g_rf_te + 0.20 * g_lr_te
        g_ens_all = 0.35 * g_gated_all + 0.25 * g_gbdt_all + 0.20 * g_rf_all + 0.20 * g_lr_all

        best_th, best_f1 = 0.50, -1.0
        if len(np.unique(y_g_va)) > 1:
            for th in np.linspace(0.20, 0.80, 61):
                f1_val = f1_score(y_g_va, (g_ens_va >= th).astype(int), zero_division=0)
                if f1_val > best_f1:
                    best_f1 = f1_val
                    best_th = float(th)

        comp_rows = []
        for model_name, pe, ge in [
            ("1. GatedCrossModalEmotionNet", p_gated_te, g_gated_te),
            ("2. HistGradientBoosting (GBDT)", p_gbdt_te, g_gbdt_te),
            ("3. RandomForest", p_rf_te, g_rf_te),
            ("4. LogisticRegression", p_lr_te, g_lr_te),
            ("5. MetaEnsemble (All 4)", p_ens_te, g_ens_te),
        ]:
            pred_cls = pe.argmax(axis=1)
            try:
                macro_auc = float(roc_auc_score(y_emo_te, pe, multi_class="ovr", average="macro"))
            except Exception:
                macro_auc = np.nan
            try:
                guilt_auc = float(roc_auc_score(y_g_te, ge)) if len(np.unique(y_g_te)) > 1 else np.nan
            except Exception:
                guilt_auc = np.nan
            top_k = min(3, n_emotions)
            top3_acc = float(np.mean([y_emo_te[i] in np.argsort(pe[i])[::-1][:top_k] for i in range(len(y_emo_te))])) * 100.0
            comp_rows.append({
                "Model": model_name,
                "Macro_AUC_12Emo": round(macro_auc, 4) if not np.isnan(macro_auc) else np.nan,
                "Guilt_Reported_AUC": round(guilt_auc, 4) if not np.isnan(guilt_auc) else np.nan,
                "Balanced_Acc_Pct": round(float(balanced_accuracy_score(y_emo_te, pred_cls) * 100.0), 2),
                "Top3_Acc_Pct": round(top3_acc, 2),
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(out_dir / "final_architecture_comparison.csv", index=False)

        pred_ens_te = p_ens_te.argmax(axis=1)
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
                "Detected_Share_Pct": round(float((pred_ens_te == idx_e).mean() * 100.0), 2),
                "Mean_Prob_Pct": round(float(p_ens_te[:, idx_e].mean() * 100.0), 2),
                "OneVsRest_AUC": round(ovr_auc, 4) if not np.isnan(ovr_auc) else np.nan,
            })
        emo_df = pd.DataFrame(emo_rows).sort_values("OneVsRest_AUC", ascending=False, na_position="last").reset_index(drop=True)
        emo_df.to_csv(out_dir / "final_emotion_percentage_report.csv", index=False)

        cat_names = list(tag_pre.named_transformers_["cat"].get_feature_names_out(tag_cat_cols))
        phys_names = sel_phys if sel_phys else ["phys_placeholder"]
        all_feat_names = phys_names + ["missing_eeg", "missing_gsr", "missing_ecg", "missing_resp"] + cat_names + tag_num_cols + tag_flag_cols
        if len(all_feat_names) == len(rf_emo.feature_importances_):
            feat_df = pd.DataFrame({
                "Feature": all_feat_names,
                "Emotion_Importance": np.round(rf_emo.feature_importances_, 5),
                "Guilt_Importance": np.round(rf_g.feature_importances_, 5),
            }).sort_values("Guilt_Importance", ascending=False).reset_index(drop=True)
        else:
            feat_df = pd.DataFrame({
                "Feature": [f"f_{i}" for i in range(len(rf_emo.feature_importances_))],
                "Emotion_Importance": np.round(rf_emo.feature_importances_, 5),
            })
        feat_df.to_csv(out_dir / "final_top_features.csv", index=False)

        meta_cols = [
            c for c in [
                "participant_id", "day", "start_marker", "eeg_valid", "gsr", "split",
                "video", "video_theme", "default_emotion_label", "final_emotion_label",
                "guilt_video", "guilt_reported",
            ] if c in work.columns
        ]
        pred_out = work[meta_cols].copy()
        pred_out["detected_emotion"] = [emotions[int(i)] for i in p_ens_all.argmax(axis=1)]
        pred_out["detected_confidence_pct"] = np.round(p_ens_all.max(axis=1) * 100.0, 2)
        pred_out["guilt_reported_prob_pct"] = np.round(g_ens_all * 100.0, 2)
        pred_out["guilt_detected_flag"] = g_ens_all >= best_th
        for idx_e, emo in enumerate(emotions):
            pred_out[f"prob_{emo}_pct"] = np.round(p_ens_all[:, idx_e] * 100.0, 2)
        pred_out.to_csv(out_dir / "final_predictions_all_trials.csv", index=False)

        report_md = (
            "# Multimodal Emotion & Guilt Detection Report\n\n"
            f"- Source CSV: `{csv_path.name}`\n"
            f"- Total Trials: `{len(work)}` across `{work['participant_id'].nunique()}` participants\n"
            f"- Held-Out Test Trials: `{len(y_emo_te)}`\n"
            f"- Calibrated Guilt Threshold: `{best_th:.2f}` (`{best_th * 100:.0f}%`)\n\n"
            "## 1. Architecture Comparison\n"
            f"{format_markdown_table(comp_df)}\n\n"
            "## 2. Per-Emotion Percentage Report\n"
            f"{format_markdown_table(emo_df)}\n\n"
            "## 3. Top 10 Guilt Features\n"
            f"{format_markdown_table(feat_df.head(10))}\n"
        )
        (out_dir / "final_detection_report.md").write_text(report_md, encoding="utf-8")
        print(report_md)
        status_log.append("status=SUCCESS")

    except Exception as exc:
        err_trace = traceback.format_exc()
        status_log.append(f"status=ERROR: {exc}")
        status_log.append(err_trace)
        (out_dir / "final_detection_report.md").write_text(
            f"# Pipeline Diagnostic Report\n```text\n{err_trace}\n```\n",
            encoding="utf-8",
        )
        pd.DataFrame([{"status": "error", "message": str(exc)}]).to_csv(
            out_dir / "final_architecture_comparison.csv", index=False
        )
        print(err_trace, file=sys.stderr)

    (out_dir / "habs_run_status.txt").write_text("\n".join(status_log) + "\n", encoding="utf-8")


def process(data_dir: Path, out_dir: Path) -> None:
    run_pipeline(data_dir=data_dir, out_dir=out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Emotion & Guilt Detection Pipeline")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("GUILT_DATA_DIR", "./data")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GUILT_OUT_DIR", "./out")))
    parser.add_argument("--csv", type=Path, default=None, help="Optional explicit path to input CSV")
    args = parser.parse_args()
    run_pipeline(data_dir=args.data, out_dir=args.out, input_csv=args.csv)


if __name__ == "__main__":
    main()

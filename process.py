from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def zscore_within_participant(d: pd.DataFrame, cols: list, group: str = "participant_id", min_n: int = 2) -> pd.DataFrame:
    g = d.groupby(group)[cols]
    means = g.transform("mean")
    stds = g.transform("std")
    z = pd.DataFrame(
        np.where(stds > 0, (d[cols] - means) / stds.replace(0, np.nan), 0.0),
        index=d.index,
        columns=cols,
    )
    counts = d.groupby(group)[cols[0]].transform("count")
    z.loc[counts < min_n, :] = np.nan
    return z


def select_top_k(X_tr_df: pd.DataFrame, y_tr: np.ndarray, cols: list, k: int) -> list:
    X_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(X_tr_df[cols])
    f_vals, _ = f_classif(X_imp, y_tr)
    top_idx = np.argsort(np.nan_to_num(f_vals))[::-1][: min(k, len(cols))]
    return [cols[i] for i in top_idx]


class GatedCrossModalEmotionNet(nn.Module):
    def __init__(self, d_eeg: int, d_gsr: int, d_ecg: int, d_resp: int, d_tags: int, n_emotions: int = 12, dropout: float = 0.35):
        super().__init__()
        self.d_eeg, self.d_gsr, self.d_ecg, self.d_resp = d_eeg, d_gsr, d_ecg, d_resp
        self.eeg_enc = nn.Sequential(nn.Linear(d_eeg, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout))
        self.gsr_enc = nn.Sequential(nn.Linear(d_gsr, 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(dropout))
        self.ecg_enc = nn.Sequential(nn.Linear(d_ecg, 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(dropout))
        self.resp_enc = nn.Sequential(nn.Linear(d_resp, 8), nn.LayerNorm(8), nn.SiLU(), nn.Dropout(dropout))
        self.mask_enc = nn.Sequential(nn.Linear(4, 8), nn.SiLU())

        phys_hid = 32 + 16 + 16 + 8 + 8
        self.phys_proj = nn.Sequential(nn.Linear(phys_hid, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout))
        self.tag_proj = nn.Sequential(nn.Linear(d_tags, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout))

        self.gate_net = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 32), nn.Sigmoid())
        self.post_fusion = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(dropout))

        self.emotion_head = nn.Linear(32, n_emotions)
        self.guilt_head = nn.Linear(32, 1)

    def forward(self, x_phys_and_mask: torch.Tensor, x_tags: torch.Tensor):
        i1 = self.d_eeg
        i2 = i1 + self.d_gsr
        i3 = i2 + self.d_ecg
        i4 = i3 + self.d_resp

        xe = x_phys_and_mask[:, :i1]
        xg = x_phys_and_mask[:, i1:i2]
        xc = x_phys_and_mask[:, i2:i3]
        xr = x_phys_and_mask[:, i3:i4]
        xm = x_phys_and_mask[:, i4 : i4 + 4]

        h_phys = self.phys_proj(
            torch.cat([self.eeg_enc(xe), self.gsr_enc(xg), self.ecg_enc(xc), self.resp_enc(xr), self.mask_enc(xm)], dim=-1)
        )
        h_tags = self.tag_proj(x_tags)
        gate = self.gate_net(torch.cat([h_tags, h_phys], dim=-1))
        h_fused = self.post_fusion(gate * h_tags + (1.0 - gate) * h_phys + 0.25 * h_phys)
        return self.emotion_head(h_fused), self.guilt_head(h_fused).squeeze(-1), gate.mean(dim=-1)


def run_all_models(input_csv: str = "all_features_with_relevant_tags.csv", include_guilt_rank: bool = False, out_dir: str = "."):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    src = input_csv if Path(input_csv).exists() else "all_features.csv"
    df = pd.read_csv(src)

    df["final_emotion_label"] = df["final_emotion_label"].fillna("").astype(str).str.strip().str.lower()
    df["default_emotion_label"] = df["default_emotion_label"].fillna("").astype(str).str.strip().str.lower()
    if "video_theme" not in df.columns:
        df["video_theme"] = df["video"].fillna("").astype(str).str.replace(r"_[0-9]+\.mp4$", "", regex=True)
    df["video_theme"] = df["video_theme"].fillna("").astype(str).str.strip().str.lower()

    eeg_cols = [c for c in df.columns if c.startswith("gift.eeg_") or c.startswith("camille.eeg_")]
    gsr_cols = [c for c in df.columns if c.startswith("gift.gsr_") or c.startswith("alina.gsr_") or c.startswith("alina.scr_")]
    ecg_cols = [c for c in df.columns if c.startswith("xm.ecg_") or c.startswith("alina.hr_") or c == "alina.rmssd_ms"]
    resp_cols = [c for c in df.columns if c.startswith("xm.resp_")]
    all_phys_cols = eeg_cols + gsr_cols + ecg_cols + resp_cols

    tag_cat_cols = ["video_theme", "default_emotion_label", "guilt_video"]
    if include_guilt_rank and "guilt_rank" in df.columns:
        df["guilt_rank_tag"] = df["guilt_rank"].fillna(0).astype(int).map({0: "none", 1: "rank_1", 2: "rank_2", 3: "rank_3"}).fillna("other").astype(str)
        tag_cat_cols.append("guilt_rank_tag")

    tag_num_cols = ["rating_valence", "rating_arousal", "rating_dominance"]
    tag_flag_cols = [c for c in ["eeg_valid", "gsr_valid", "ecg_valid", "resp_valid"] if c in df.columns]

    df_z = df.copy()
    df_z[all_phys_cols + tag_num_cols] = zscore_within_participant(df, all_phys_cols + tag_num_cols)
    for fc in tag_flag_cols:
        df_z[fc] = df[fc].astype(float)

    train_mask = df_z["split"] == "train"
    val_mask = df_z["split"] == "validation"
    test_mask = df_z["split"] == "test"

    emotions = sorted(df_z["final_emotion_label"].unique())
    emo_to_idx = {e: i for i, e in enumerate(emotions)}
    y_emo_tr = df_z.loc[train_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()
    y_emo_va = df_z.loc[val_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()
    y_emo_te = df_z.loc[test_mask, "final_emotion_label"].map(emo_to_idx).to_numpy()

    y_guilt_tr = df_z.loc[train_mask, "guilt_reported"].astype(int).to_numpy()
    y_guilt_va = df_z.loc[val_mask, "guilt_reported"].astype(int).to_numpy()
    y_guilt_te = df_z.loc[test_mask, "guilt_reported"].astype(int).to_numpy()

    sel_eeg = select_top_k(df_z.loc[train_mask], y_emo_tr, eeg_cols, min(14, len(eeg_cols)))
    sel_gsr = select_top_k(df_z.loc[train_mask], y_emo_tr, gsr_cols, min(6, len(gsr_cols)))
    sel_ecg = select_top_k(df_z.loc[train_mask], y_emo_tr, ecg_cols, min(4, len(ecg_cols)))
    sel_resp = resp_cols
    sel_phys = sel_eeg + sel_gsr + sel_ecg + sel_resp

    def mod_missing_rates(raw_df, cols):
        return 1.0 - raw_df[cols].notna().mean(axis=1).to_numpy()[:, None]

    phys_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit(df_z.loc[train_mask, sel_phys])
    phys_sc = StandardScaler().fit(phys_imp.transform(df_z.loc[train_mask, sel_phys]))

    def build_phys_matrix(mask):
        raw_vals = phys_sc.transform(phys_imp.transform(df_z.loc[mask, sel_phys]))
        miss_vals = np.hstack([mod_missing_rates(df.loc[mask], c) for c in (eeg_cols, gsr_cols, ecg_cols, resp_cols)])
        return np.hstack([raw_vals, miss_vals])

    Xp_tr = build_phys_matrix(train_mask)
    Xp_va = build_phys_matrix(val_mask)
    Xp_te = build_phys_matrix(test_mask)
    Xp_all = build_phys_matrix(pd.Series(True, index=df.index))

    tag_pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), tag_cat_cols),
        ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]), tag_num_cols + tag_flag_cols),
    ])
    Xt_tr = tag_pre.fit_transform(df_z.loc[train_mask, tag_cat_cols + tag_num_cols + tag_flag_cols])
    Xt_va = tag_pre.transform(df_z.loc[val_mask, tag_cat_cols + tag_num_cols + tag_flag_cols])
    Xt_te = tag_pre.transform(df_z.loc[test_mask, tag_cat_cols + tag_num_cols + tag_flag_cols])
    Xt_all = tag_pre.transform(df_z[tag_cat_cols + tag_num_cols + tag_flag_cols])

    X_comb_tr = np.hstack([Xp_tr, Xt_tr])
    X_comb_te = np.hstack([Xp_te, Xt_te])
    X_comb_all = np.hstack([Xp_all, Xt_all])

    # 1. GatedCrossModalEmotionNet
    torch.manual_seed(42)
    net = GatedCrossModalEmotionNet(
        d_eeg=len(sel_eeg), d_gsr=len(sel_gsr), d_ecg=len(sel_ecg), d_resp=len(sel_resp),
        d_tags=Xt_tr.shape[1], n_emotions=len(emotions), dropout=0.35,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    counts = np.bincount(y_emo_tr)
    cls_w = torch.tensor((len(y_emo_tr) / (len(emotions) * counts)) ** 0.35, dtype=torch.float32)
    ce_crit = nn.CrossEntropyLoss(weight=cls_w)
    bce_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6.0], dtype=torch.float32))

    loader = DataLoader(
        TensorDataset(
            torch.tensor(Xp_tr, dtype=torch.float32),
            torch.tensor(Xt_tr, dtype=torch.float32),
            torch.tensor(y_emo_tr, dtype=torch.long),
            torch.tensor(y_guilt_tr, dtype=torch.float32),
        ),
        batch_size=64,
        shuffle=True,
    )
    best_val, best_sd = -1.0, None
    for _ in range(50):
        net.train()
        for bp, bt, bye, byg in loader:
            opt.zero_grad()
            el, gl, _ = net(bp, bt)
            loss = ce_crit(el, bye) + 0.5 * bce_crit(gl, byg)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vel, vgl, _ = net(torch.tensor(Xp_va, dtype=torch.float32), torch.tensor(Xt_va, dtype=torch.float32))
            vp = torch.softmax(vel, dim=-1).numpy()
            vgp = torch.sigmoid(vgl).numpy()
            sc = 0.5 * (roc_auc_score(y_emo_va, vp, multi_class="ovr", average="macro") + roc_auc_score(y_guilt_va, vgp))
            if sc > best_val:
                best_val = sc
                best_sd = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        tel, tgl, _ = net(torch.tensor(Xp_te, dtype=torch.float32), torch.tensor(Xt_te, dtype=torch.float32))
        p_gated_te, g_gated_te = torch.softmax(tel, dim=-1).numpy(), torch.sigmoid(tgl).numpy()
        ael, agl, _ = net(torch.tensor(Xp_all, dtype=torch.float32), torch.tensor(Xt_all, dtype=torch.float32))
        p_gated_all, g_gated_all = torch.softmax(ael, dim=-1).numpy(), torch.sigmoid(agl).numpy()

    # 2. HistGradientBoostingClassifier
    gbdt_emo = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_comb_tr, y_emo_tr)
    gbdt_g = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_comb_tr, y_guilt_tr)
    p_gbdt_te, g_gbdt_te = gbdt_emo.predict_proba(X_comb_te), gbdt_g.predict_proba(X_comb_te)[:, 1]
    p_gbdt_all, g_gbdt_all = gbdt_emo.predict_proba(X_comb_all), gbdt_g.predict_proba(X_comb_all)[:, 1]

    # 3. RandomForestClassifier
    rf_emo = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_comb_tr, y_emo_tr)
    rf_g = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_comb_tr, y_guilt_tr)
    p_rf_te, g_rf_te = rf_emo.predict_proba(X_comb_te), rf_g.predict_proba(X_comb_te)[:, 1]
    p_rf_all, g_rf_all = rf_emo.predict_proba(X_comb_all), rf_g.predict_proba(X_comb_all)[:, 1]

    # 4. LogisticRegression
    lr_emo = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(X_comb_tr, y_emo_tr)
    lr_g = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000).fit(X_comb_tr, y_guilt_tr)
    p_lr_te, g_lr_te = lr_emo.predict_proba(X_comb_te), lr_g.predict_proba(X_comb_te)[:, 1]
    p_lr_all, g_lr_all = lr_emo.predict_proba(X_comb_all), lr_g.predict_proba(X_comb_all)[:, 1]

    # 5. Meta-Ensemble
    p_ens_te = 0.35 * p_gated_te + 0.25 * p_gbdt_te + 0.20 * p_rf_te + 0.20 * p_lr_te
    g_ens_te = 0.35 * g_gated_te + 0.25 * g_gbdt_te + 0.20 * g_rf_te + 0.20 * g_lr_te
    p_ens_all = 0.35 * p_gated_all + 0.25 * p_gbdt_all + 0.20 * p_rf_all + 0.20 * p_lr_all
    g_ens_all = 0.35 * g_gated_all + 0.25 * g_gbdt_all + 0.20 * g_rf_all + 0.20 * g_lr_all

    comp_rows = []
    for name, pe, ge in [
        ("1. GatedCrossModalEmotionNet (PyTorch)", p_gated_te, g_gated_te),
        ("2. HistGradientBoosting (GBDT)", p_gbdt_te, g_gbdt_te),
        ("3. RandomForest (250 Trees)", p_rf_te, g_rf_te),
        ("4. LogisticRegression (Linear)", p_lr_te, g_lr_te),
        ("5. Meta-Ensemble (All 4 Models)", p_ens_te, g_ens_te),
    ]:
        pred_i = pe.argmax(axis=1)
        comp_rows.append({
            "Model": name,
            "Macro_AUC_12Emo": round(float(roc_auc_score(y_emo_te, pe, multi_class="ovr", average="macro")), 4),
            "Guilt_Reported_AUC": round(float(roc_auc_score(y_guilt_te, ge)), 4),
            "Balanced_Acc_Pct": round(float(balanced_accuracy_score(y_emo_te, pred_i) * 100.0), 2),
            "Top3_Acc_Pct": round(float(np.mean([y_emo_te[i] in np.argsort(pe[i])[::-1][:3] for i in range(len(y_emo_te))]) * 100.0), 2),
            "Guilt_Detected_Share_Pct": round(float((pred_i == emotions.index("guilt")).mean() * 100.0), 2),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_path / "all_models_comparison.csv", index=False)

    cat_feat_names = list(tag_pre.named_transformers_["cat"].get_feature_names_out(tag_cat_cols))
    all_input_names = sel_phys + ["missing_eeg", "missing_gsr", "missing_ecg", "missing_resp"] + cat_feat_names + tag_num_cols + tag_flag_cols
    feat_imp_df = pd.DataFrame({
        "Feature": all_input_names,
        "Emotion_Importance": np.round(rf_emo.feature_importances_, 5),
        "Guilt_Importance": np.round(rf_g.feature_importances_, 5),
    }).sort_values("Guilt_Importance", ascending=False).reset_index(drop=True)
    feat_imp_df.to_csv(out_path / "all_models_feature_importances.csv", index=False)

    pred_ens_te = p_ens_te.argmax(axis=1)
    emo_rows = []
    for i, emo in enumerate(emotions):
        m_te = y_emo_te == i
        emo_rows.append({
            "Emotion": emo,
            "Test_Trials": int(m_te.sum()),
            "Actual_Pct": round(float(m_te.mean() * 100.0), 2),
            "Ensemble_Detected_Pct": round(float((pred_ens_te == i).mean() * 100.0), 2),
            "GatedNet_Detected_Pct": round(float((p_gated_te.argmax(axis=1) == i).mean() * 100.0), 2),
            "GBDT_Detected_Pct": round(float((p_gbdt_te.argmax(axis=1) == i).mean() * 100.0), 2),
            "Mean_Prob_Pct": round(float(p_ens_te[:, i].mean() * 100.0), 2),
            "OneVsRest_AUC": round(float(roc_auc_score(m_te.astype(int), p_ens_te[:, i])), 4),
        })
    emo_df = pd.DataFrame(emo_rows).sort_values("OneVsRest_AUC", ascending=False).reset_index(drop=True)
    emo_df.to_csv(out_path / "all_models_emotion_percentages.csv", index=False)

    top3_pcts = [
        " | ".join([f"{emotions[k]} ({p_ens_all[i, k]*100:.1f}%)" for k in np.argsort(p_ens_all[i])[::-1][:3]])
        for i in range(len(p_ens_all))
    ]
    keep_meta = [c for c in ["participant_id", "day", "start_marker", "eeg_valid", "gsr", "split", "video", "video_theme", "default_emotion_label", "final_emotion_label", "guilt_video", "guilt_reported", "guilt_rank"] if c in df.columns]
    pred_out = df[keep_meta].copy()
    pred_out["ensemble_detected_emotion"] = [emotions[i] for i in p_ens_all.argmax(axis=1)]
    pred_out["gated_net_emotion"] = [emotions[i] for i in p_gated_all.argmax(axis=1)]
    pred_out["gbdt_emotion"] = [emotions[i] for i in p_gbdt_all.argmax(axis=1)]
    pred_out["rf_emotion"] = [emotions[i] for i in p_rf_all.argmax(axis=1)]
    pred_out["logreg_emotion"] = [emotions[i] for i in p_lr_all.argmax(axis=1)]
    pred_out["ensemble_confidence_pct"] = np.round(p_ens_all.max(axis=1) * 100.0, 2)
    pred_out["top3_emotions_pct"] = top3_pcts
    pred_out["guilt_reported_prob_pct"] = np.round(g_ens_all * 100.0, 2)
    for i, emo in enumerate(emotions):
        pred_out[f"prob_{emo}_pct"] = np.round(p_ens_all[:, i] * 100.0, 2)
    pred_out.to_csv(out_path / "all_models_predictions.csv", index=False)

    report_md = f"""# All Models Combined — Emotion & Guilt Detection Report

## 1. Model Comparison (Held-Out Test Split: 16 Unseen Participants, n={len(y_emo_te)} Trials)
{comp_df.to_markdown(index=False)}

## 2. Per-Emotion Percentage Report (Meta-Ensemble vs. GatedNet & GBDT)
{emo_df.to_markdown(index=False)}

## 3. Top 12 Most Important Features
{feat_imp_df.head(12).to_markdown(index=False)}
"""
    (out_path / "all_models_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)
    return comp_df, emo_df, pred_out, feat_imp_df


if __name__ == "__main__":
    run_all_models()

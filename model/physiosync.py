"""PhysioSync adapted to our dataset: raw EEG + peripheral signals (GSR, respiration), guilt labels.

Architecture and losses follow the authors' cross-subject code (github.com/MSA-LMC/PhysioSync, DEAP/Cross):
Cui et al. 2025, "PhysioSync: Temporal and Cross-Modal Contrastive Learning Inspired by Physiological
Synchronization for EEG-Based Emotion Recognition", IEEE TCSS.

Changes for our data are marked "ours:" in the comments. Used by model/physiosync_guilt.ipynb.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

FS = 128                     # paper: all signals at 128 Hz
TRIAL_S = 10                 # ours: videos last 10 s (team rule: shorter videos are excluded)
BASELINE_S = 3               # paper code: mean of the 3 s before the stimulus, subtracted per 1-s chunk

# DEAP 32-channel montage (Geneva order). ours: Oz and Cz are not recorded, POz and FCz replace them.
DEAP_32 = ["Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz",
           "Pz", "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz", "C4", "T8", "CP6", "CP2", "P4", "P8",
           "PO4", "O2"]
SUBSTITUTE = {"Oz": "POz", "Cz": "FCz"}
EEG_CHANNELS = [SUBSTITUTE.get(c, c) for c in DEAP_32]
PPS_CHANNELS = ["GSR", "Resp"]          # ours: skin conductance (uS) and respiration as the PPS modality


# =============================================================================================== data

def _read_channels(bdf: Path, labels: list[str]):
    """Signals of the given channels (trimmed to the record map's TotalSamples), sampling rate, markers."""
    record_map = json.loads(Path(bdf).with_suffix(".record_map").read_text(encoding="utf-8"))
    total = record_map.get("TotalSamples")
    with pyedflib.EdfReader(str(bdf)) as r:
        names = r.getSignalLabels()
        fs = {r.getSampleFrequency(names.index(c)) for c in labels}
        if len(fs) != 1:
            raise ValueError(f"channels sampled at different rates in {Path(bdf).name}: {fs}")
        sig = []
        for c in labels:
            i = names.index(c)
            n = int(r.getNSamples()[i])
            n = min(n, total) if isinstance(total, int) and total > 0 else n
            sig.append(r.readSignal(i, 0, n))
        onset, _, text = r.readAnnotations()
    n = min(len(s) for s in sig)
    events = pd.DataFrame({"time": onset, "code": pd.to_numeric(pd.Series(text), errors="coerce")}).dropna()
    return np.vstack([s[:n] for s in sig]), fs.pop(), events.astype({"code": int})


def session_trials(bdf: Path, start_markers, uV_to_uS):
    """Baseline-corrected 10-s trials at 128 Hz for one recording.

    Returns {start_marker: (eeg (32, 1280), pps (2, 1280))}. Markers not found or too close to the edges are skipped.
    """
    eeg, fs, events = _read_channels(bdf, EEG_CHANNELS)
    pps, fs_pps, _ = _read_channels(bdf, PPS_CHANNELS)
    pps[0] = uV_to_uS(pps[0])                                 # GSR is stored in uV
    n = min(eeg.shape[1], pps.shape[1])
    # paper: downsample to 128 Hz (resample_poly applies an anti-aliasing filter)
    eeg = resample_poly(eeg[:, :n], FS, int(fs), axis=1).astype(np.float32)
    pps = resample_poly(pps[:, :n], FS, int(fs_pps), axis=1).astype(np.float32)

    out = {}
    for m in start_markers:
        hit = events.loc[events.code == m, "time"]
        if hit.empty:
            continue
        t0 = int(round(float(hit.iloc[0]) * FS))
        b0, t1 = t0 - BASELINE_S * FS, t0 + TRIAL_S * FS
        if b0 < 0 or t1 > eeg.shape[1]:
            continue
        trial = []
        for x in (eeg, pps):
            base = x[:, b0:t0].reshape(x.shape[0], BASELINE_S, FS).mean(axis=1)      # (ch, 128)
            seg = x[:, t0:t1].reshape(x.shape[0], TRIAL_S, FS) - base[:, None, :]    # per 1-s chunk
            trial.append(seg.reshape(x.shape[0], -1))
        out[int(m)] = tuple(trial)
    return out


def zscore_per_participant(x: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """ours: z-score each channel within each participant (no labels used, so no leakage)."""
    x = x.copy()
    for p in np.unique(participants):
        idx = participants == p
        mu = x[idx].mean(axis=(0, 2), keepdims=True)
        sd = x[idx].std(axis=(0, 2), keepdims=True) + 1e-6
        x[idx] = (x[idx] - mu) / sd
    return x


def windows(x: np.ndarray, win_s: int) -> np.ndarray:
    """(trials, ch, TRIAL_S*FS) -> (trials, n_windows, 1, ch, win_s*FS), consecutive non-overlapping windows."""
    n_win = TRIAL_S // win_s
    t, c, _ = x.shape
    return x.reshape(t, c, n_win, win_s * FS).transpose(0, 2, 1, 3)[:, :, None]


# ======================================================================================= augmentation
# paper: two scaling ranges [0.7, 0.8] and [1.2, 1.3], Gaussian noise at 5 dB SNR, and their combinations
# (5 augmented copies + the original). ours: one of the 6 versions is drawn on the fly for each sample.

def _scale(x, lo, hi):
    return x * torch.empty(x.shape[0], *[1] * (x.dim() - 1), device=x.device).uniform_(lo, hi)


def _noise(x, snr_db=5.0):
    p = x.flatten(1).var(dim=1).view(-1, *[1] * (x.dim() - 1))
    return x + torch.randn_like(x) * torch.sqrt(p * 10 ** (-snr_db / 10))


def augment(x: torch.Tensor) -> torch.Tensor:
    choice = torch.randint(0, 6, (x.shape[0],), device=x.device)
    variants = [x, _scale(x, 0.7, 0.8), _scale(x, 1.2, 1.3), _noise(x),
                _noise(_scale(x, 0.7, 0.8)), _noise(_scale(x, 1.2, 1.3))]
    out = torch.stack(variants)                       # (6, B, ...)
    return out[choice, torch.arange(x.shape[0])]


# ============================================================================================== model
# Ported from DEAP/Cross/models.py. timm's trunc_normal_ is replaced by torch's; DropPath is not needed
# (drop_path_rate = 0 in the authors' code).

def _trunc(t):
    nn.init.trunc_normal_(t, std=0.02)


class Mlp(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1, self.fc2, self.drop = nn.Linear(dim, hidden), nn.Linear(hidden, dim), nn.Dropout(drop)

    def forward(self, x):
        return self.drop(F.relu(self.fc2(self.drop(F.relu(self.fc1(x))))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.scale = num_heads, (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias, self.v_bias = nn.Parameter(torch.zeros(dim)), nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        q, k, v = F.linear(x, self.qkv.weight, bias).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    """Transformer block with layer scale and optional learnable prompt tokens (paper: "emotional prompt")."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, layer_scale=0.1, prompt=False, prompt_len=2):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.mlp = Attention(dim, num_heads), Mlp(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(layer_scale * torch.ones(dim))
        self.gamma_2 = nn.Parameter(layer_scale * torch.ones(dim))
        self.prompt_len = prompt_len
        self.prompt = nn.Parameter(torch.zeros(1, prompt_len, dim)) if prompt else None
        if self.prompt is not None:
            _trunc(self.prompt)

    def forward(self, x):
        if self.prompt is not None:
            x = torch.cat((x, self.prompt.expand(x.shape[0], -1, -1)), dim=1)
        x = x + self.gamma_1 * self.attn(self.norm1(x))
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x[:, :-self.prompt_len] if self.prompt is not None else x


class MultiViewEmbedding(nn.Module):
    """Flattened input -> `heads` gated views (paper eq. 3-5)."""

    def __init__(self, input_dim, output_dim, heads):
        super().__init__()
        self.output_dim, self.heads = output_dim, heads
        self.transform1 = nn.Linear(input_dim, output_dim)
        self.transform2 = nn.Linear(input_dim, output_dim * heads)
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        x = torch.flatten(x, 1)
        x1 = self.transform1(x).unsqueeze(1).repeat(1, self.heads, 1)
        x2 = torch.sigmoid(self.transform2(x)).reshape(x.shape[0], self.heads, self.output_dim)
        return self.bn((x1 * x2).permute(0, 2, 1)).permute(0, 2, 1)


class Encoder(nn.Module):
    """Encoder_eeg / Encoder_gsr of the authors' code (identical apart from prompts and dropout).

    Input (B, 1, channels, samples). Output: the flattened tokens, (B, (seq_len + 1) * embed_dim),
    plus the projection head output (B, 4096) when mode == "contrast".
    """

    def __init__(self, embed_dim, input_dim, seq_len=3, num_heads=4, depth=3, prompt=True, pos_dropout=0.2):
        super().__init__()
        self.out_dim = (seq_len + 1) * embed_dim
        self.transform = MultiViewEmbedding(input_dim, embed_dim, seq_len)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        for p in (self.pos_embed, self.cls_token, self.type_embed):
            _trunc(p)
        self.pos_drop = nn.Dropout(pos_dropout)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, prompt=prompt) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        # projection head (paper Fig. 3, eq. 9)
        self.fc_p1, self.bn_p1 = nn.Linear(self.out_dim, 1024), nn.BatchNorm1d(1024)
        self.fc_p2, self.bn_p2 = nn.Linear(1024, 2048), nn.BatchNorm1d(2048)
        self.fc_p3 = nn.Linear(2048, 4096)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            _trunc(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x, mode="embedding"):
        x = self.transform(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.type_embed + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        h = torch.flatten(self.norm(x), 1)
        if mode != "contrast":
            return h
        z = F.dropout(self.bn_p1(self.fc_p1(h)), 0.2, self.training)
        z = F.dropout(self.bn_p2(self.fc_p2(z)), 0.2, self.training)
        return self.fc_p3(z), h


def info_nce_loss(features, temperature=0.07):
    """NT-Xent (paper eq. 10-12): rows i and i + B/2 are the positive pair, everything else is negative."""
    bs = features.shape[0] // 2
    labels = torch.cat([torch.arange(bs)] * 2).to(features.device)
    labels = (labels[None] == labels[:, None]).float()
    f = F.normalize(features, dim=1)
    sim = f @ f.T
    mask = torch.eye(labels.shape[0], dtype=torch.bool, device=features.device)
    labels, sim = labels[~mask].view(labels.shape[0], -1), sim[~mask].view(sim.shape[0], -1)
    positives = sim[labels.bool()].view(labels.shape[0], -1)
    negatives = sim[~labels.bool()].view(sim.shape[0], -1)
    logits = torch.cat([negatives, positives], dim=1) / temperature
    target = torch.full((logits.shape[0],), logits.shape[1] - 1, dtype=torch.long, device=features.device)
    return F.cross_entropy(logits, target), logits, target


class CMCon(nn.Module):
    """Cross-modal contrastive alignment (paper III-B-3): shared linear map, then half of the EEG and PPS rows
    are swapped so that positives pair EEG with PPS from the same stimulus."""

    def __init__(self, in_dim, out_dim=1024):
        super().__init__()
        self.layer, self.bn = nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim)

    def forward(self, eeg, pps, temperature=0.07):
        eeg, pps = self.bn(self.layer(eeg)), self.bn(self.layer(pps))
        half = eeg.shape[0] // 2
        eeg_s = torch.cat([pps[:half], eeg[half:]])
        pps_s = torch.cat([eeg[:half], pps[half:]])
        return 0.5 * info_nce_loss(eeg_s, temperature)[0] + 0.5 * info_nce_loss(pps_s, temperature)[0]


class ConfidenceFusionClassifier(nn.Module):
    """classifier_max of the authors' code: each feature is weighted by its maximum class probability (MCP,
    paper eq. 14), long-term and short-term features of both modalities are concatenated, then an MLP."""

    def __init__(self, num_classes, long_dim, short_dim, n_short):
        super().__init__()
        self.clf_long, self.clf_short = nn.Linear(long_dim, num_classes), nn.Linear(short_dim, num_classes)
        total = 2 * (long_dim + n_short * short_dim)
        self.head = nn.Sequential(nn.Linear(total, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, num_classes))

    @staticmethod
    def _weight(feat, clf):
        return feat * F.softmax(clf(feat), dim=1).max(dim=1, keepdim=True)[0]

    def forward(self, eeg_long, pps_long, eeg_short: list, pps_short: list):
        parts = [self._weight(eeg_long, self.clf_long)] + [self._weight(f, self.clf_short) for f in eeg_short]
        parts += [self._weight(pps_long, self.clf_long)] + [self._weight(f, self.clf_short) for f in pps_short]
        return self.head(torch.cat(parts, dim=1))


# ===================================================================================== pre-training

def pair_batches(trials: pd.DataFrame, n_windows: int, batch_size: int, rng: random.Random):
    """Mini-batches of index pairs for one epoch (paper Algorithm 1).

    Each participant is subject A once, with a random partner B who saw some of the same videos. Positive pair:
    the same window of the same video for A and B (paper: "similarities between samples from different subjects
    exposed to the same stimuli"). Yields (rows_A, rows_B, window_idx) arrays of length K = batch_size // 2.
    """
    by_p = {p: g.drop_duplicates("video").set_index("video")["row"] for p, g in trials.groupby("participant_id")}
    people = list(by_p)
    k = batch_size // 2
    for a in rng.sample(people, len(people)):
        partners = [b for b in people if b != a and len(by_p[a].index.intersection(by_p[b].index)) > 0]
        if not partners:
            continue
        b = rng.choice(partners)
        shared = by_p[a].index.intersection(by_p[b].index)
        items = [(v, w) for v in shared for w in range(n_windows)]
        rng.shuffle(items)
        items = items[:k]
        if len(items) < 4:
            continue
        yield (np.array([by_p[a][v] for v, _ in items]), np.array([by_p[b][v] for v, _ in items]),
               np.array([w for _, w in items]))


def pretrain_step(enc_eeg, enc_pps, cmcon, eeg, pps, temperature=0.07):
    """Total loss L = 0.5 L_eeg + 0.5 L_pps + 1 L_cc (paper eq. 13). eeg/pps rows: A items then B items."""
    z_eeg, h_eeg = enc_eeg(eeg, mode="contrast")
    z_pps, h_pps = enc_pps(pps, mode="contrast")
    l_eeg, logits, target = info_nce_loss(z_eeg, temperature)
    l_pps, _, _ = info_nce_loss(z_pps, temperature)
    l_cc = cmcon(h_eeg, h_pps, temperature)
    acc = (logits.argmax(1) == target).float().mean().item()
    return 0.5 * l_eeg + 0.5 * l_pps + l_cc, {"eeg": l_eeg.item(), "pps": l_pps.item(), "cc": l_cc.item(),
                                              "eeg_top1": acc}

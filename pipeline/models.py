"""Models and evaluation shared by `main_results.ipynb`.

Same settings and seeds as notebooks 05 to 08, so the results notebook reproduces their numbers:

- data: the feature table of notebook 02 (`outputs/features.csv`) and the trial onsets of notebook 01
  (`outputs/trials.csv`); features standardised within each session, missing values set to 0 (the session mean);
- labels: clean emotions (video designed for the emotion *and* emotion reported) and guilt reported at any rank;
- models: random forest (main) and regularised logistic regression, fixed in advance;
- evaluation: 10-fold cross-validation grouped by participant, labels shuffled within each participant for the
  chance level, permutation importance by signal, bootstrap over participants, within-person AUC.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
N_FOLDS = 10
SIGNALS = ["eeg", "ecg", "gsr", "resp"]
KEYS = ["participant_id", "day", "start_marker"]
SESSION = ["participant_id", "day"]
REPORTED = ["reported_emotion_1", "reported_emotion_2", "reported_emotion_3"]


# =====================================================================================================================
# 1. Data and labels
# =====================================================================================================================

def as_bool(s):
    """Column read from CSV (True/False, 1/0 or missing) as booleans; missing = False."""
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def load_features(outputs, splits=("train", "validation")):
    """The trials of the given splits, with their features, onset and position in the session (0 = start, 1 = end)."""
    outputs = Path(outputs)
    table = pd.read_csv(outputs / "features.csv")
    table = table[table["split"].isin(splits)].reset_index(drop=True)
    onsets = pd.read_csv(outputs / "trials.csv", usecols=KEYS + ["onset_s"])
    table = table.merge(onsets, on=KEYS, how="left", validate="one_to_one")
    table["position"] = table.groupby(SESSION)["onset_s"].rank(pct=True)
    for col in [f"{s}_valid" for s in SIGNALS] + ["guilt_video"]:
        table[col] = as_bool(table[col])
    return table


def feature_columns(table):
    """The feature columns of each signal (by prefix), and all of them in order."""
    by_signal = {s: [c for c in table.columns if c.startswith(f"{s}_") and c != f"{s}_valid"] for s in SIGNALS}
    return by_signal, [c for cols in by_signal.values() for c in cols]


def standardise(table, columns):
    """Each feature as a z-score within its session (all trials, no label); missing or constant -> 0."""
    by_session = table.groupby(SESSION)[columns]
    z = (table[columns] - by_session.transform("mean")) / by_session.transform("std")
    return z.replace([np.inf, -np.inf], np.nan).fillna(0)


def clean(table, emotion):
    """Trials whose video was designed for `emotion` and on which the participant reported it (at any rank)."""
    return table["default_emotion"].eq(emotion) & table[REPORTED].eq(emotion).any(axis=1)


def pair_labels(table, positive, negative):
    """1 for clean `positive` trials, 0 for clean `negative` trials, missing for every other trial."""
    return pd.Series(np.where(clean(table, positive), 1.0, np.where(clean(table, negative), 0.0, np.nan)))


def guilt_labels(table):
    """1 if guilt was reported at any rank, 0 if not, missing for trials without a self-report."""
    return pd.Series(np.where(table["guilt_reported"].notna(), as_bool(table["guilt_reported"]).astype(float), np.nan))


# =====================================================================================================================
# 2. Models and cross-validation by participant
# =====================================================================================================================

def make_forest():
    """Main model, fixed in advance."""
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED)


def make_logreg():
    """Baseline: regularised logistic regression."""
    return LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)


def make_folds(y, groups):
    """10 folds by participant (fewer if there are fewer participants), with a similar share of each class."""
    n = min(N_FOLDS, len(np.unique(groups)))
    folds = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(y, y, groups))
    assert all(not set(groups[a]) & set(groups[b]) for a, b in folds), "a participant on both sides of a fold"
    return folds


def out_of_fold(X, y, folds, build=make_forest):
    """One model per fold; the fitted models and the out-of-fold probability of class 1 of every trial."""
    models, proba = [], np.empty(len(y))
    for train_idx, test_idx in folds:
        model = build().fit(X[train_idx], y[train_idx])
        proba[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        models.append(model)
    return models, proba


def video_rate(media, y, folds):
    """Video-only prediction: the share of class 1 on each video among the training trials of the fold."""
    proba = np.empty(len(y))
    for train_idx, test_idx in folds:
        rate = pd.Series(y[train_idx]).groupby(media[train_idx]).mean()
        proba[test_idx] = pd.Series(media[test_idx]).map(rate).fillna(y[train_idx].mean()).to_numpy()
    return proba


# =====================================================================================================================
# 3. Scores and chance level
# =====================================================================================================================

def per_person_auc(y, proba, groups, min_each=2):
    """AUC of each participant's own trials (participants with at least `min_each` trials of each class)."""
    out = {}
    for p in np.unique(groups):
        idx = groups == p
        if min(y[idx].sum(), (1 - y[idx]).sum()) >= min_each:
            out[p] = roc_auc_score(y[idx], proba[idx])
    return pd.Series(out, dtype=float)


def shuffle_within(labels, groups, rng):
    """Shuffle the labels within each participant (each keeps their number of trials of each class)."""
    labels = labels.copy()
    for p in np.unique(groups):
        idx = np.flatnonzero(groups == p)
        labels[idx] = rng.permutation(labels[idx])
    return labels


def pooled_score(X, y, groups, folds):
    """AUC of the random forest over all out-of-fold predictions (participants never seen)."""
    return roc_auc_score(y, out_of_fold(X, y, folds)[1])


def within_score(X, y, groups, folds):
    """Mean over participants of the AUC of their own trials, random forest."""
    return per_person_auc(y, out_of_fold(X, y, folds)[1], groups).mean()


def permutation_null(score, X, y, groups, folds, n=100, seed=SEED):
    """`score` recomputed on `n` shuffles of the labels within each participant (same folds), in parallel.

    The shuffles are drawn one after the other from one generator, as in notebooks 05 and 06.
    """
    rng = np.random.default_rng(seed)
    shuffles = [shuffle_within(y, groups, rng) for _ in range(n)]
    return np.array(Parallel(n_jobs=-1)(delayed(score)(X, s, groups, folds) for s in shuffles))


def p_value(observed, null):
    """Share of shuffles doing at least as well as the real labels, counting the real result as one of them."""
    return (1 + (null >= observed).sum()) / (1 + len(null))


def bootstrap_auc(y, proba, groups, n=1000, seed=SEED):
    """95% interval of the AUC, resampling participants (with all their trials) with replacement."""
    rng = np.random.default_rng(seed)
    people = np.unique(groups)
    rows = {p: np.flatnonzero(groups == p) for p in people}
    aucs = []
    for _ in range(n):
        idx = np.concatenate([rows[p] for p in rng.choice(people, len(people))])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], proba[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def auc_lost(models, folds, X, y, columns, rng, n_repeats=10):
    """Permutation importance: AUC lost when `columns` are shuffled across the left-out trials of each fold.

    The fitted fold models are reused (no retraining). `rng` is shared between successive calls, as in notebook 05.
    Returns the mean and sd over `n_repeats` shuffles.
    """
    base_proba = np.empty(len(y))
    for model, (_, test_idx) in zip(models, folds):
        base_proba[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    base = roc_auc_score(y, base_proba)
    losses = []
    for _ in range(n_repeats):
        shuffled = np.empty(len(y))
        for model, (_, test_idx) in zip(models, folds):
            X_test = X[test_idx].copy()
            X_test[:, columns] = X_test[rng.permutation(len(test_idx))][:, columns]
            shuffled[test_idx] = model.predict_proba(X_test)[:, 1]
        losses.append(base - roc_auc_score(y, shuffled))
    return np.mean(losses), np.std(losses)
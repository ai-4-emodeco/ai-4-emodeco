# Can we decode guilt from EEG, ECG, skin conductance and breathing?

HABS Neuro-AI Hackathon, Université Paris-Saclay, November 2026. Team: Camille, Alina, Xiaomeng, Gift.

**Short answer: not with these data.** These signals detect **arousal** (how excited or activated a person is), not
specific emotions:

- **Arousal is detected.** Fear, an arousing emotion, is detected in people the model has never seen and survives
  every control, driven mostly by skin conductance (notebook 05).
- **Calm emotions are not.** Guilt is not detected above chance, neither across people nor within each person, and
  neither is sadness. Guilt cannot be told apart from sadness either (notebooks 05 to 08).
- **The video explains the reports.** Whether someone reports guilt depends mainly on **which video** they watched,
  not on their physiology.

## The pipeline at a glance

All notebooks are in [pipeline/](pipeline/) and run in order. Every notebook uses the same participants (notebook 00)
and the same features (notebook 02). The test participants were never used.

| Notebook | Question | Answer |
|---|---|---|
| [00 Participant selection](pipeline/00_participant_selection_data_uploading.ipynb) | Which participants and sessions can answer a guilt question? | 78 participants of cohorts 2–5 with at least 2 recorded guilt reports: 50 training (84 sessions, 4040 trials, 325 guilt), 12 validation, 16 test (closed). |
| [01 Processing](pipeline/01_processing.ipynb) | Can the four signals be cleaned and aligned on one timeline? | Yes: every trial is cut from −5 to +15 s around the video onset; heart rate, skin conductance and breathing at 10 Hz, and an EEG spectrum per electrode. |
| [02 Features](pipeline/02_features_selection.ipynb) | Which features, measured on the same windows for every signal? | 34 features (EEG 17, ECG 7, skin conductance 6, breathing 4), with the same baseline (−5 to 0 s) and response window (0–10 s). |
| [03 Guilt case study](pipeline/03_guilt_case_study.ipynb) | On the same videos, do people who report guilt respond differently? | No. Guilt is reported on only 31% of guilt-video trials, mostly after sadness. On the same videos, 0 of 34 features separate the people who report guilt. |
| [04 Variable exploration](pipeline/04_multimodal_data_exploration.ipynb) | Which team variables are related to guilt, one at a time? | Small effects (AUC 0.43–0.57), mostly skin conductance, EEG and breathing. These compare guilt trials with all other trials, so they mix guilt with the video (see 07). |
| [05 Checking model](pipeline/05_checking_model.ipynb) | Can these signals detect *any* emotion in new people? | Yes: fear vs neutral AUC 0.66 (p < 0.01), mostly from skin conductance. Sadness vs neutral: 0.48, chance. |
| [06 Guilt detector](pipeline/06_guilt_detector.ipynb) | Can guilt be detected in new people? | No: guilt reported AUC 0.52 (p = 0.27); validation 0.54. Lead: clean guilt vs clean neutral 0.55 (p = 0.07). |
| [07 Controls](pipeline/07_guilt_controls.ipynb) | Is that lead real, or is it the design, the video or chance? | It is the block design: 0.52 in randomised sessions, 0.62 in blocks, where timing alone reaches 0.60. Guilt vs sadness: 0.50. The video alone predicts reported guilt at 0.86. |
| [08 Within person](pipeline/08_guilt_within_person.ipynb) | With each person as their own reference, does guilt appear? | No: within-person AUC about 0.55 for every guilt contrast, none above chance; fear reaches 0.71. Knowing the video predicts guilt reports at 0.85; adding the 34 features does not improve it (0.83). |

## Report

### Question and data

The dataset records EEG (64 channels), ECG, skin conductance and breathing while participants watch short videos
(about 10 s). Each video was **designed** for one emotion, and after each video the participant **reports** up to three
emotions. Our question: does guilt leave a pattern in these signals that a model can recognise?

Two labels are used:

- **Guilt reported:** guilt given at any rank. This is the main target.
- **Clean labels:** the video was designed for emotion X *and* the participant reported X. They are used to compare
  emotions (guilt, fear, sadness, neutral).

We kept 78 participants with enough guilt reports. The sessions came in two designs: **fully randomised** (videos
shuffled) and **emotion blocks** (videos grouped by emotion).

### Method

- **One timeline for every signal.** The baseline is −5 to 0 s, the response 0–10 s (skin conductance 1–12 s, early
  heart deceleration 0–6 s), so no signal gets a more favourable window than another (notebook 02).

![Average response to the videos](figures/01_average_responses.png)

*Average response to all videos (62 participants): the heart slows, skin conductance rises and breathing changes after
onset. The windows of notebook 02 are set on these responses.*

- **Features standardised within each session**, so stable differences between people (a higher heart rate, a
  stronger sensor) do not drive the model.
- **Models:** a random forest (main model) and a logistic regression, both fixed in advance, with no tuning on guilt
  results.
- **Validation by participant:** the model is always scored on people it was not trained on (10-fold cross-validation
  grouped by participant, then the validation participants once). The test participants were not used.
- **Score:** AUC, where 0.5 is chance and 1 is perfect separation.

### Controls

Every result was checked against the following:

| Control | What it rules out |
|---|---|
| **Permutation test:** the whole analysis repeated on 100 shuffles of the labels within each participant | a score obtained by chance |
| **Positive control:** fear vs neutral, with the same features, models and tests | a pipeline that cannot detect anything |
| **Bootstrap over participants** (1000 resamples) | intervals that are too narrow (one person's trials are not independent) |
| **Signal importance:** the AUC lost when one signal is shuffled | misreading what the model uses |
| **Design split:** randomised vs block sessions | the **block effect** (in blocks, emotion and time in the session go together, so drift or fatigue can fake a signal) |
| **Time-only model:** only the trial's position in the session | a score that timing alone can reach |
| **Video-only model:** each video's rate of guilt reports in the other participants | a score explained by the video rather than by the person's response |
| **Guilt vs sadness** | a signal that is "negative video" rather than guilt |
| **Within-person scoring:** AUC computed on each person's own trials | guilt responses that differ between people but are consistent within each person |

### Results

**1. The signals carry emotional information (notebook 05).** Fear vs neutral is detected in new participants (AUC
0.66, above all 100 shuffles), in both designs and for 35 of 43 participants. Skin conductance carries most of it, as
expected for an arousing emotion. Sadness vs neutral, two calm states, is at chance (0.48).

![Fear and sadness vs chance](figures/05_fear_permutation.png)

![What the fear model uses](figures/05_fear_importance.png)

**2. Guilt is not detected (notebook 06).** Guilt reported vs not reaches 0.52 (p = 0.27), and 0.54 on validation.
Clean guilt vs clean neutral reaches 0.55 (p = 0.07). What little the model uses is spread across signals, and
skin conductance, which drives fear, contributes nothing.

![Guilt vs chance](figures/06_guilt_permutation.png)

![What the guilt models use](figures/06_guilt_importance.png)

**3. The guilt vs neutral lead is a block effect (notebook 07).** In the randomised sessions it falls to 0.52. In the
block sessions it reaches 0.62, but a model that sees only the trial's position in the session already reaches 0.60.
Fear passes the same check (0.68 in randomised sessions). The block order varies between sessions (below), so the
model is not learning a fixed order but drift within the session. Guilt vs sadness is at chance (0.50 overall, 0.52 in
randomised sessions).

![Block order](figures/07_block_order.png)

**4. The video explains reported guilt (notebooks 03 and 07).** A model that knows only which video was shown predicts
guilt reports at 0.86, against 0.52 for physiology. Guilt is reported on 31% of guilt-video trials and is the most
frequent first emotion for only 1 of 27 guilt videos; sadness usually comes first. Holding the video constant, none
of the 34 features separates viewers who report guilt from those who do not. Below: on the annotated scene sdf_2,
the two groups overlap in every segment. Two typical viewers differ visibly, but the difference does not hold across
the group.

![Case study sdf_2](figures/03_case_study_sdf2.png)

This also explains the effects of notebook 04: compared with all other trials, guilt trials are mostly guilt-video
trials, and guilt videos are less arousing (faster breathing, smaller skin conductance responses) for everyone,
whether they report guilt or not.

![Variables one at a time](figures/04_top_variables.png)

**5. Not even within each person (notebook 08).** Scored on each person's own trials, fear improves to 0.71 (p =
0.01), so removing differences between people works when there is a signal. Guilt stays at about 0.55 for every
contrast (p ≥ 0.09). Knowing which video was shown predicts a person's guilt reports at 0.85. Adding the 34
physiological features does not improve it (0.83), so they carry no information about guilt beyond the video. Both
are computed from the same training data: the video score is the share of guilt reports on that video among the
other training participants.

![Within-person scores](figures/08_within_person.png)

### Conclusion

- **The physiological signals carry emotional information, but mostly arousal.** Fear is detected in unseen people
  and survives every control. Calm emotions (sadness, guilt) are not.
- **Guilt cannot be decoded from these signals in this dataset.** That holds across people, within people, by
  design, and against sadness. The apparent effects are explained by the block design (timing) or by the video.
- **Reported guilt is mainly a property of the video.** Guilt is rarely the first emotion reported, and it is mixed
  with sadness.

**Limitations.**
- **A small effect could be missed.** With about 50 participants and only 3 or 4 clean guilt trials each, we can rule
  out a large guilt effect, but not a small one (below an AUC of about 0.58, or about a third of the normal
  trial-to-trial variation).
- **Only 34 summary numbers per trial were tested.** Each feature is an average over the 10-s video. A short reaction
  at one moment of the video could be averaged away, and the EEG was used as band power per region, not as patterns
  between electrodes. Methods that use those patterns (for example Riemannian geometry) were not tried.
- **The guilt label is noisy.** Participants named up to three emotions, and guilt counted whether it came first,
  second or third. Guilt named third is probably weak.

**Testing a new idea.** Decide exactly what will be tested *before* looking at the results, then check it once on the
16 test participants, who were never used. Trying many ideas until one works would produce a false positive.

## Running the pipeline

1. Python 3.12 with the packages of [requirements.txt](requirements.txt): `pip install -r requirements.txt`.
2. Run the notebooks of [pipeline/](pipeline/) in order, from the `pipeline/` folder. Notebook 00 downloads the data
   and writes `outputs/splits.csv`; notebook 01 writes `outputs/processed/` and `outputs/trials.csv`; notebook 02
   writes `outputs/features.csv`; notebooks 03 to 08 read these files.
3. Notebooks 07 and 08 run about 10 minutes each (permutation tests, in parallel on all cores).

Participant data (downloaded recordings in `data/`, `outputs/processed/`, `outputs/trials.csv`,
`outputs/features.csv`) is ignored by git. [figures/](figures/) holds the plots of this README, extracted from the
notebooks.

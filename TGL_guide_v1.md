# TGL notebooks: from TG matrices to LEADyna dynamics (Weekend Session 3, 2026-12-08)

Seven notebooks that reproduce the Weekend Session 3 (WS3) analysis on the server's preprocessed, not-baseline-corrected epochs, and save every result in a fixed layout so that Studies 2 and 3 can later be compared with Study 1. TG = temporal generalization; LEADyna = Latent Evidence Accumulation Dynamics.

## 1. What to run, in which order

| Notebook | Does | Output folder | Time (Study 1, 40 recordings) |
|---|---|---|---|
| TGL1_TemporalGeneralization | Two TG matrices per recording | `tg/` | a few seconds per recording |
| TGL2_Partition | Stage windows per group (+ leave-one-out) | `partition/` | ~1 min per group |
| TGL3_FitModels | Latent decoding, cross-validated input endpoint, 3 model fits | `fits/` | **~25–30 min per recording** |
| TGL4_ModelComparison | Sign-flip contrasts and group BMC (Bayesian model comparison) | `modelcomp/` | seconds |
| TGL5_BifurcationMetastability | P(bifurcation) threshold scan, metastability score | `bifurcation/` | ~10 s per recording |
| TGL6_Bayes | Empirical-prior refit, Laplace evidence, P from posterior draws | `bayes/` | ~3–5 min per recording |
| TGL7_Summary | Decodability, tidy summary table, group comparisons, figures | `summary/`, `figures/` | ~1 min |

- **Shared cells.** Every notebook starts with the same two cells:
  - Cell 0 (configuration): the only place to edit `STUDY`, `HP`, `LP` and `STAGES`.
  - Cell 1 (shared helpers).
- **Resuming.** Like SOUNDMODEL's MetaBifurc notebooks, every per-recording loop skips the recordings whose output file already exists. You can stop and resume, and you can delete one file to redo one recording.
- **Splitting TGL3.** To split the longest step over two kernels, run a copy of TGL3 with `CFG["groups"] = ["Passive"]` added after Cell 0, and the original with `["Active"]`.
- **Install** (in `~/soundmodelenv`):
  ```
  pip install "leadyna[eeg,viz] @ git+https://github.com/ThoHardy/LEADyna.git" groupBMC tqdm
  ```

## 2. Where results go

`SOUNDLEAD/Analyses/TGLEADyna/hp<HP>_lp<LP>/Study<N>/`:

```
tg/<sub>_tg.npz                    Ms (2 x T x T AUC), t_ms, group, participant, trials per level
partition/<group>_partition.json   K, band, boundaries, H, B, stages (start, end, peak, square), group mean TG,
                                   per-recording CV errors, leave-one-out stages of every recording
fits/<sub>_stage<k>.json           stage and data windows, t_end grid, CV score of every (model, t_end),
                                   best t_end per model, threshold bounds, fitted parameters (all trials)
fits/<sub>_stage<k>_latent.npz     cross-validated latent of every trial (per level), times, trial indices
modelcomp/<group>_stage<k>_*.csv   scores per recording, model contrasts, BMC
bifurcation/<sub>_stage<k>_<model>.json, <group>_stage<k>_bifurcation.csv
bayes/<sub>_stage<k>.json, <group>_stage<k>_bayes.csv, <group>_stage<k>_bmc.csv
summary/participants_stage<k>.csv  ONE ROW PER RECORDING: the cross-study table
summary/group_comparisons_stage<k>.csv
figures/
```

- **Formats.** Everything is JSON, CSV or npz, never pickles of model objects, so results stay readable when LEADyna changes. `make_model(name, params)` (Cell 1) rebuilds a fitted model from its saved parameters.
- **Cross-study table.** The table to concatenate across studies is `summary/participants_stage<k>.csv`. Its columns:
  - identification: study, hp, lp, group, sub, participant;
  - stage: stage window and group peak, number of trials, τ (Linear, ms);
  - decodability: AUC, mean latent, rho_snr, snr_slope;
  - cross-validated scores: nps (nats/sample) and t_end per model, best model;
  - bifurcation and metastability: P_FG, P_MG, the meta_* scores, cap;
  - Bayesian refit: log evidence, P_bayes and Bayesian t_end per model, Bayesian best model.

## 3. The notebooks, step by step

### Cell 0 and Cell 1 (shared)

- **`STUDIES`:** one dictionary per study.
  - which metadata column defines groups (`task` for Study 1, `group` for 2 and 3);
  - whether groups are paired (Study 1: same participants);
  - the condition column (`snr`, `category` for Study 3);
  - the levels used for the TG (`tg_levels`, `tg_signal`), the decodability level, the levels of the SNR slope;
  - the exclusion flags read from `<sub>_qc.json`.
  - A value given as `{group: value}` is read per group (Study 2's infants have one level fewer than adults).
- **`participants()`:** lists the `-epo.fif` files and drops recordings flagged in their QC file. Study 1 uses `excluded` (fewer than 30 trials in a level) and `excluded_by_claire`, which should leave the 20 analysed participants.
- **`load_epochs`:** keeps EEG channels and drops rows without a condition label (Study 3's II/OO targets).
- **`cut_windows`:** README step 2.
  - Category 0 = no-sound trials cut into pre-stimulus-length segments + the pre-stimulus part of every stimulus trial.
  - Other categories = the samples of the data window.
- **`boxcar`:** input I(t) = 1 from the window start to t_end, 0 afterwards and for the baseline.
- **SOUNDMODEL elements kept:** `repo_root`, `os.chdir`, `colormap` and the per-recording loop with `tqdm` follow your SOUNDMODEL header cells.

### TGL1 — TG matrices (v2, SOUNDMODEL decoder)

For each recording:
1. **Epochs to 50 Hz.** The data are down-sampled to 50 Hz with a polyphase anti-aliasing filter, in µV, with no baseline correction.
2. **Decoder.** At each training time t, the decoder is standardisation followed by L2-regularised logistic regression on all channels. It is trained on the decodability level (`decod_level`, −5 dB in Study 1) vs no sound.
3. **Leave-one-block-out (LOBO) cross-validation.** For each block, the decoder is trained on the other blocks. Each trial of the held-out block gets a decision value at every test time t′, so no trial is scored by a decoder that saw it. With fewer than 4 blocks (`MIN_BLOCKS`), 5 stratified folds replace the blocks.
4. **TG matrices.** M[t, t′] is the AUC (area under the ROC, receiver operating characteristic, curve) of −5 dB vs no sound, computed from ranks on the LOBO decision values. It is computed twice, once on the trials of the odd-ranked blocks and once on those of the even-ranked blocks. This gives the two matrices TGL2 needs to choose K and the band by cross-validation.
   - Their test trials are disjoint, but the decoders share part of their training data, so the two matrices are not fully independent.
5. **Also saved:** `auc_levels`, the AUC of every level vs no sound over all blocks, from the same decision values. It is meant for comparisons across studies.
6. **Range.** 0 to 1 s (or the epoch end if shorter, Study 2).

- **Output:** `tg/<sub>_tg.npz`.
  - It keeps the keys of the previous version (`Ms`, `t_ms`, `group`, `participant`, `n_per_level`), so TGL2–TGL7 run unchanged.
  - New keys: `levels`, `auc_levels`, `present`, `n_cv_groups`, `method`.
- **Old outputs:** TGL2, TGL3, TGL5 and TGL6 skip recordings whose output already exists. So when old-version tg files are found, every output folder is moved to `OUT/archive_<date>/`; nothing is deleted. Turn this off with `ARCHIVE_OLD = False`.
- **Check run:** on 8 Study 1 test recordings, about 9 s per recording. Correlation between the two half-matrices: r = 0.75 (Active) and 0.55 (Passive, lowest 0.22). TGL2 ran unchanged on the output.
- **Why v1 was replaced:**
  - v1 projected the data onto a reliable evoked subspace and whitened them, and both were learned from all trials, test trials included. Its decoder was a linear discriminant analysis (LDA).
  - Learning the subspace and whitening from test trials made the matrices leak: in TGL1bis, pre-stimulus AUC was 0.534 (Active) and 0.521 (Passive). Every leak-free method gave about 0.50 there.
  - Once the leak was removed, v1 decoded no better than a plain logistic regression.
- **SOUNDMODEL counterpart:** `TemporalGeneralizationMatrix.ipynb`, which used the same decoder and LOBO scheme.
- **Departures from SOUNDMODEL:**
  - The training level is fixed to `decod_level` for every recording. SOUNDMODEL trained on each recording's strongest level, which differs for the Passive sessions that have a −3 dB level. Fixing it keeps the matrices comparable across recordings.
  - The AUC is computed separately on odd- and even-ranked blocks to give the two matrices that TGL2 compares.
  - The data are not baseline-corrected (SOUNDLEAD preprocessing) and are down-sampled to 50 Hz before decoding.

### TGL2 — Partition into stages

1. **Model:**

   M(t, t′) ≈ Σ_kl H_kl s_k(t) s_l(t′) + Σ_k B_k s_k(t) s_k(t′) exp(−(t − t′)²/2λ²)

   - s_k: soft stage profiles with 20 ms logistic edges.
   - H_kk: flat square (one stable code).
   - H_kl (k ≠ l): generalization between stages (negative = inversion).
   - B_k: diagonal band (a code that keeps changing).
2. **Fitting.** Boundaries by exhaustive search (20 ms grid, stages ≥ 120 ms), λ ∈ {30, 60} ms, H and B by least squares (`tg_fit`).
3. **Number of stages.** K ∈ {1, 2, 3} and band on/off are chosen by cross-half cross-validation (CV): fit on one half's matrix, test on the other's. The errors are summed over the group (`tg_cv`, `group_partition`). For the 11MO group in Study2 we fiw K=3.
4. **Stage labels.**
   - A stage is a square if H_kk ≥ B_k and H_kk > 0.
   - Its peak is the time of maximal group-mean diagonal AUC inside it.
5. **Leave-one-out.** The partition is recomputed without each recording, and that recording is later fitted with its own leave-one-out windows, so its data never choose its own window.

- **SOUNDMODEL counterpart:** none. SOUNDMODEL used fixed windows chosen by eye (early 100–200 ms, late 300–500 ms).

### TGL3 — Decoding and model fits

For each recording and each stage in `STAGES` (default: stage 2):
1. **Latent.** `decode_latent` (LEADyna), decoder trained inside the stage window, leave-one-block-out, latent at 100 Hz in rest-SD units.
   - `present_label=None` trains on each recording's strongest level (ex of Study1: −3 dB for Passive S11–S20, −5 dB otherwise. Set it to 5 to train everyone on −5 dB).
2. **Windows.**
   - Data window: from 20 ms after the stage start to the stage end, fixed.
   - Baseline: as in `cut_windows`.
3. **Input endpoint grid.**
   - t_end runs from (group peak − 60 ms) in steps of 40 ms, plus the window end. For Active that is 400, 440, …; for Passive, 280, 320, ….
   - The data window stays the same for every t_end, so likelihoods are comparable.
4. **CV score.** Every (model, t_end) is scored by 5-fold CV, folds drawn per level:
   - held-out log-likelihood / number of scored samples = nats per sample;
   - threshold bounds are computed on the training folds only: Fixed Gain ≤ 90th percentile of the highest level's window latent, Modulated Gain ≤ 95th percentile of all stimulus samples.
5. **Refit.** Each model keeps its best t_end and is refitted on all trials there.

- **SOUNDMODEL counterparts:** `Fit_<task>_<stage>_LEADyna.ipynb` (decode_latent, input window, stationary baseline initialization) and `5CV_<task>_<stage>.ipynb` (5-fold held-out log-likelihood of each model).
- **Departures:**
  - Windows from TGL2 rather than fixed.
  - The input endpoint is a cross-validated hyperparameter, so the input can switch off inside the window.
  - Scores are per sample, so recordings with different numbers of trials weigh the same in group statistics.
  - Folds are drawn per level instead of one KFold over a common trial index (which used only as many trials as the smallest level).
  - No null model; easy to add back with `clever_fit_null`.

### TGL4 — Model comparison

- **Contrasts.** Fixed Gain − Linear, Modulated Gain − Linear and Fixed Gain − Modulated Gain, in millinats per sample. Studentized sign-flip test (exact for n ≤ 20), maxT over the three contrasts.
- **BMC.** `GroupBMC` on the summed held-out log-likelihoods (models × recordings): protected exceedance probability, exceedance probability, expected frequency, number of recordings best fitted.
- **SOUNDMODEL counterpart:** `ModelComparison_Bayesian.ipynb`, same `GroupBMC` call. There, 5 × the mean fold log-likelihood was used; here, the per-sample score × number of scored samples, which is the summed held-out log-likelihood.

### TGL5 — Bifurcation probability and metastability

- **SOUNDMODEL functions kept verbatim:** `count_sign_changes`, `is_bifurcation`, `metastability_score(f, df, x_grid, tau)`; also the grids (x ∈ [−1, 3] with 500 points for bifurcations, 100 interpolated models between consecutive levels; x ∈ [−0.5, 2] with 1000 points and 1000 interpolation steps for metastability).
- **Bifurcation probability.** For the Fixed Gain and Modulated Gain fits of TGL3, at their best t_end:
  1. τ and both noises stay at their fitted values (your 2026-12-06 rule: τ comes from the noise data, and a τ grid on non-linear data is biased towards high τ).
  2. The threshold is scanned from 0 to 2 in steps of 0.1, up to a cap = 90th percentile of the highest level's window latent.
  3. At each threshold the other parameters are refitted: w_c and g_c per level for Modulated Gain; the shared gain then the w_c (two passes) for Fixed Gain.
  4. A threshold bifurcates if the number of zero-crossings of f(x) (input on) differs across the levels and the 100 interpolated models between consecutive levels.
  5. P = likelihood-weighted share of bifurcating thresholds.
- **Metastability:** SOUNDMODEL's score, on each model's TGL3 fit: interpolation between consecutive stimulus levels, max over interpolated models of 1 − min_x τ²(f² + f′²).
- **SOUNDMODEL counterparts:** `MetaBifurc_<task>_<stage>.ipynb`, `BifurcationProbability_*`, `MetastabilityScore_*`.
- **Departure:** SOUNDMODEL estimated P on a 21 × 21 grid of (τ, threshold) with particle density estimation; here τ is fixed and only the threshold varies.

### TGL6 — Bayesian refit with empirical priors

**Prior** (one per group and model). For recording i it is built from the TGL3 fits of the other recordings of its group:
1. **Transform** each parameter to an unbounded scale: log for τ and the noises; logit of the position inside its fitting bounds for w_c (0–1), g_c (0–1), the Fixed Gain gain (0–0.5) and the threshold (0–3). Values on a bound are clipped to 0.01 % of the range.
2. **Gaussian:** one independent Gaussian per transformed parameter, with the mean and SD of the others' values (SD floor 0.1).
3. **t_end:** a categorical prior equal to the others' best t_end values plus 1 pseudo-count per grid value.

**Use:**
1. **Baseline step:** τ and the noises get their MAP (maximum a posteriori) on the baseline segments only, then are fixed.
2. **Stimulus step:** for each model and t_end on the grid, the other parameters get their MAP (UKF, unscented Kalman filter, log-likelihood + log prior; three starting points). The t_end with the highest posterior is kept.
3. **Laplace:** the Hessian at the MAP gives a Gaussian posterior and the log evidence, which feeds BMC.
4. **P(bifurcation):** the share of 1000 posterior draws that bifurcate, with τ drawn from step 1's posterior.

- **Departures:** new, no SOUNDMODEL counterpart.
- **Not an exact rerun of WS3:** the WS3 run built the priors from 20 recordings per session.

### TGL7 — Summary and comparisons

- **Decodability** of every recording, on the window-mean cross-validated latent:
  - AUC of the decodability level (−5 dB) vs no sound;
  - mean latent of that level;
  - Spearman ρ between level and latent across trials;
  - slope of the level means against the level index (levels 0–5, so −3 dB doesn't change it).
- **Tidy table:** joins everything per recording (Section 2).
- **Group comparisons**, maxT over the 7 measures:
  - paired studentized sign-flip for Study 1 (Active − Passive, by participant);
  - Welch t with permuted group labels for independent groups (Studies 2 and 3, every pair of groups).
  - A measure without variance (e.g. P_FG = 0 everywhere) gets t = p = NaN and is left out of the maximum.
- **Response-size control:** a sigmoid of P on the mean latent is fitted in the reference group (first group), predicts the other groups' P from their own response sizes, and the residual is tested against 0.
- **Figures:**
  - P against the three decodability measures with a logistic sigmoid per group;
  - example recordings (by default, per group, the highest and lowest P of the best model): drift f(x) per level, data vs simulated mean latents (5 simulations per trial from the fitted model), plateau distributions (last 50 ms before t_end).

## 4. Before Studies 2 and 3

- **Study 2 (adults, 11MO, 4MO):**
  - Levels differ by group: adults 0–5, infants 0–4. The per-group dictionaries in `STUDIES[2]` handle this, but check the choices of `tg_signal` (two highest levels) and `decod_level` (highest level).
  - Epochs end at 0.996 s, so the TG covers 0–980 ms and the last stage ends there.
  - The pre-stimulus window is only 200 ms (20 samples per baseline segment).
  - With only 13 channels, the whitened subspace is small.
- **Study 3 (CS, MCS, VS):**
  - `snr_db`, `tg_levels`, `tg_signal`, `decod_level` and `slope_levels` are still to fill in (marked TO FILL). TGL1 stops until they are.
  - The condition column is `category` (A/E only; II/OO rows are dropped).
  - One partition per patient group may be too few recordings for leave-one-out with K = 3; check the per-recording CV table in the partition JSON.
- **All studies:** τ bounds (1–25 samples = 10–250 ms) and threshold bounds are SOUNDMODEL's; infants may need a wider τ range (`bounds={"tau": (1, 60)}` in `fit_models`).

## 5. How the code was checked

- **Test data:** I converted 8 of the OSF (Open Science Framework) Study 1 recordings (S1–S4, Active and Passive) into the server format: `-epo.fif` with metadata `snr`, `blocknumber`, `participant`, `task`, and `_qc.json` files.
- **Run:** TGL1 → TGL7 ran end to end on them, with reduced settings for speed (2 CV folds, 80 ms t_end step, 11 thresholds, 200 posterior draws).
- **What this checks:** that the code runs and the files chain together. It doesn't check the full-size numbers: with 4 recordings per group, the statistics are meaningless.
- **TG matrices** match WS3 (Section 3, TGL1).
- **The real check** is yours: on the server data with the full settings, TGL4–TGL6 for Study 1 Active should come out close to WS3 (Modulated Gain best in Active, P(bifurcation) ~0.4–0.5), with differences expected from the different preprocessing.

## 6. Load-bearing assumptions to keep in mind

1. **No baseline correction:** slow drifts now reach the decoder. The latent is demeaned by the time-resolved no-sound mean, which removes drifts shared across trials but not trial-specific ones. τ estimates may differ from WS3 for this reason, which is the point of the comparison.
2. **One partition per group:** the stage windows and the grid start depend on the group's TG. Comparing "stage 2" across groups or studies assumes it is the same processing step.
3. **Highest level for the decoder and the cap:** the decoder (`present_label=None`) and the threshold cap use each recording's highest level. Recordings with an extra level (Passive S11–S20) get a different decoder and cap; Section 8 of the WS3 summary showed this raises P.
4. **Empirical, leave-one-out priors:** the priors come from the same group's fits. They are not a hierarchical model, and their width depends on group size.

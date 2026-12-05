# 00 — Design

imonet generates daily GNSS residual series for stations that do not exist
("virtual stations"), from the real stations around them. The goal is to
densify sparse networks: train and validate on California, where the network
is dense enough to hide real stations and check the guesses, and test on
Türkiye, where the network is sparse.

This document is the plan agreed before implementation. Anything that changes
it is recorded here first.

## 1. Why a generative model

A station's residual series is the sum of a part shared with its neighbours
(common-mode error, loading, tectonic transients) and a part that is its own
(monument and site noise, multipath, local effects).

In gnssdl's benchmark the best deterministic neighbour predictor removes only
part of a held-out station's variance: the median normalised error of the fast
part falls from 0.67 (predict zero) to about 0.49. The rest cannot be
predicted from neighbours. A regression model would therefore produce virtual
stations that are too smooth and too quiet.

A conditional diffusion model takes the shared part from the neighbours and
samples the station's own part from a learned distribution. Its samples
should be scored as samples: the mean of many samples against the truth, and
the spread and character of single samples against real stations.

## 2. Problem

**Input**

- A target coordinate (lat, lon).
- The K nearest real stations, each with:
  - its residual series over the window (E, N, U in mm),
  - its availability mask and formal σ,
  - its east and north offset from the target in km.

**Output**

- Samples of the target's residual series over the window, E, N, U in mm.

Only residuals are generated: the trajectory (velocity, seasonal terms, steps)
is out of scope.

No absolute coordinate enters the model, only offsets relative to the target,
so that a model trained in California can be applied in Türkiye.

## 3. Data

### 3.1 California

`imonet build --region california` makes `data/cube/california.npz` from the
series `imonet fetch` downloads (`imonet.build`, ported from gnssdl, whose
cube imonet used until 2026-10-18; rebuilt from the same files, imonet's cube
is identical to gnssdl's in every array). In short:

- Residuals after a constant + rate + annual + semi-annual + steps fit on
  2008–2019.
- Equipment steps are removed; earthquake offsets are kept.
- Outliers, noisy stations and co-located twins are removed.

It holds 1251 stations × 6844 days (2008-01-01 to 2026-09-26) × 3 components.

| Split | Days | Stations |
| --- | --- | --- |
| Train | `split_day == 0` (2008–2019), not `exclude` | `split_sta == 0` (1078) |
| Validation | `split_day == 1` (2020–2021) | held-out (173) and normal |
| Test | `split_day == 2` (2022 onward) | held-out (173) and normal |

**Held-out stations are removed from training completely.** They are neither
targets nor neighbours in any training sample, and they are never in the
input network when another station is the target. They exist only as
evaluation targets.

The `exclude` cells (the Ridgecrest window) are never used for training.

Decisions use the validation split. The test split is used once, for the
final report.

### 3.2 Türkiye

`imonet build --region turkiye` makes `data/cube/turkiye.npz` with the same
steps as the California cube:

1. Download NGL's station table and step catalogue, then the IGS20 daily
   `.tenv3` series of every station in the box 35.8–42.2° N, 25.6–44.9° E
   with at least a year of data (233 stations, including Greek islands,
   Bulgaria, Georgia, Armenia and northern Iraq). All are targets; scores
   are also broken down for the stations in Türkiye.
2. Per station and component, fit constant + rate + annual + semi-annual +
   steps on days up to 2019-12-31. Stations with less than a year of data
   before 2020 use the gnssdl fallback (the first 730 days or 365 epochs) and
   are flagged in every score table, since their fit then overlaps scored days.
3. Remove equipment steps everywhere; keep earthquake offsets.
4. Apply the same outlier screening, station QC and twin removal as the
   California cube.

Türkiye is used for testing only: no training, no tuning, no choice made on
its scores.

**Scored periods (decided 2026-10-18, after the download).** NGL's Turkish
series come from the national CORS network, which it holds densely for
2009–2015 only (about 140 stations a day; about 20 a day from 2016 on). The
original plan, a fit to 2019 and scores from 2020, would have tested only
that sparse remainder. Instead (`imonet build --region turkiye`):

- the trajectory is fitted to the days up to 2012-12-31;
- **main scores: 2013–2015**, outside the fit, at the dense network's own
  density (167 stations with ≥ 90 days, 144 in Türkiye; 14 of them have a
  fallback fit that overlaps these days and are flagged);
- **sparse case: 2016 on**, outside the Kahramanmaraş window (about 17
  stations a day);
- **in-fit experiment** (`--region turkiye-fit2019`, the original fit to
  2019): scores 2009–2015 inside the fit years, separately, to measure what
  scoring inside a fit changes.

Country codes per station come from Natural Earth 1:10m polygons
(`imonet fetch borders`); every station in the box is a target, with
Türkiye-only breakdowns (205–207 stations kept, 174–176 in Türkiye).

**Kahramanmaraş.** The 2023-02-06 Mw 7.8 Pazarcık and Mw 7.6 Elbistan
earthquakes are kept out of the main Türkiye scores. From 30 days before
the first mainshock to 365 days after it, no station is scored in the main
tables. That window is the Kahramanmaraş case study instead (§6.3).

**The case-study cube (2026-12-02, before the freeze).** The case study
uses its own cube, `imonet build --region turkiye-kahramanmaras`, from the
same fetched stations. The main cube is unchanged (rebuilt with the new
code, every array is identical). Three rules differ, each fixed from
dates, coordinates and the step catalogue alone, before any displacement
in the window was looked at:

- **Every fit ends on 2023-01-06**, the day before the window, and there
  is no fallback fit. The window (2023-01-07 to 2024-02-05) is
  `split_day` 1 and nothing is marked in `exclude`.
  - *Why.* Many sites were re-occupied in 2020. With no day before 2013,
    such a station takes the fallback fit of the main cube, on the first
    730 days or 365 epochs of its record, whichever reaches further. Where
    the record has gaps, the 365th epoch falls after 2023-02-06. EKZ1
    (4 km from the rupture) and ADY1 (26 km) then had 18 and 28 epochs
    after the earthquakes inside the fit, fewer than the 30 a step needs to
    be estimated, and failed the quality check with horizontal scales of
    432 and 75 mm. Other fallback stations (HAT2, KAHR) passed it, but
    with the earthquake step fitted inside their trajectory.
  - With the fit ending before the window, no 2023 step is estimated at
    any station: the whole offset stays in the residual.
- **Short records are fitted on their days before the window alone.**
  - 365 fit epochs or more: the usual model.
  - 300–364: the usual model, flagged ("short"; 4 stations: ADY1, EKZ1,
    QIBP, VIR4).
  - 150–299: a constant and a rate only, flagged ("rate only"; 17
    stations, HAT2 and KAHR among them). Less than a year of data cannot
    tell a seasonal cycle from a rate. A few mm of seasonal signal stay in
    these residuals and the extrapolated rate is weakly constrained, which
    matters for the postseismic year, not for the coseismic offset.
  - Fewer than 150: dropped (APK1, BOG1, GARN, beside the three stations
    the main cube cannot fit either).
  - The limits were chosen knowing the epoch counts: 300 keeps EKZ1 (317)
    and ADY1 (310); 150 keeps HAT2 (175), the lowest count of a station
    within 100 km.
  - Both flagged kinds set `fallback_fit` in the cube, so the score tables
    flag them; the summary JSON names them (`short_fit`, `rate_only_fit`).
- **Of stations closer than 1 km, the one with the most days in the window
  is kept**, then the one with the longest record. By length of record
  alone, seven re-occupied stations with data in the window (EKZ1, VIR4,
  HAK1, AKD1, MLZ1, MRD1, SIH1) lost to a station that stopped in
  2014–2015.

The quality limits, the outlier screening and the handling of equipment
steps are those of the main cube. The catalogue lists no equipment change
at any station of the region from December 2022 to April 2023.

*What the cube holds.* 205 stations (175 in Türkiye), 21 of them flagged.
In the 30 days before 2023-02-06 the median day has 109 stations and in
the 30 days after 113; over the whole window it has 31. 114 stations have at least 10
days in the 30 before and 10 in the 30 after, enough to estimate an offset.
By distance to the mapped surface rupture of either earthquake:

| Distance (km) | Offset can be estimated | Flagged | ≥ 180 days after |
| --- | --- | --- | --- |
| 0–25 | 3 | 3 | 3 |
| 25–50 | 4 | 1 | 3 |
| 50–100 | 3 | 0 | 1 |
| 100–200 | 9 | 3 | 4 |
| 200–400 | 29 | 4 | 2 |
| > 400 | 66 | 9 | 17 |

- The three closest stations (EKZ1 4 km, HAT2 15 km, KAHR 19 km) are all
  flagged.
- Within 100 km the nearest other station with an estimable offset is
  56–101 km away: the sparse regime of §6.4.
- The year after the earthquakes is recorded for at least 180 days at 30
  stations only, 11 of them within 200 km.

Distances are to the `simple_fault` traces of the USGS data release
doi:10.5066/P985I7U2 (v1.1; `imonet.rupture`, installed by `imonet fetch
rupture --file …` from a file downloaded by hand and checked against its
hash). The counts were first made with a one-off script; `imonet.
case_study` and `imonet.rupture` reproduce the same ten stations and
distances within 100 km.

## 4. Training

### 4.1 Samples

A training sample is (target station, window, network) (`imonet.data`):

1. Draw a target from the normal stations and a 256-day window lying
   entirely in the training days, in which at least half of the target's
   days are usable. Usable cells are available, not excluded, on normal
   stations (`Cube.trainable`); every such (station, window) pair is equally
   likely.
2. Thin the rest of the training network to a random density (§4.2).
3. Take the K = 16 nearest remaining stations within 300 km of the target,
   counting only stations with at least a quarter of the window usable, so
   no slot goes to a station that is down. Fewer are padded and masked.
4. The target's series over the window is the training target. Its missing
   days are left out of the loss.

Validation samples are drawn the same way from the held-out stations on
validation days, with the normal stations as the network; a fixed set of
them gives the validation loss.

### 4.2 Network thinning

California (median nearest neighbour 9 km) is much denser than Türkiye
(about 60 km). To learn sparse networks from a dense one, 80% of samples:

- thin the network to a median nearest-neighbour distance drawn
  log-uniformly from 10 to 100 km, and
- drop any station closer to the target than a minimum distance drawn
  log-uniformly from 1 to 100 km.

The other 20% use the unthinned network and keep every neighbour, as
full-density evaluation does (§6.1). Without them the model would almost
never see a close neighbour: even the lightest thinning removes close
pairs, yet 13% of held-out California stations have a normal station within
5 km. (The minimum distance was first planned as 10–100 km on every sample;
that left 1% of samples with a neighbour within 5 km. Now it is 3%.)

Thinning is greedy minimum-separation ("disk") thinning: stations are
visited in random order and kept if no kept station lies within a separation
chosen to reach the target spacing (`imonet.network.thin`). Random
subsampling was the first plan, but it keeps California's clustering and
cannot make a network like Türkiye's:

| Network | Stations | Nearest neighbour, km (10th / 50th / 90th percentile) |
| --- | --- | --- |
| Türkiye (box 35.8–42.2 N, 25.6–44.9 E, ≥ 3 years) | 174 | 29 / 60 / 77 |
| California, normal stations | 1078 | 3 / 9 / 23 |
| California, disk-thinned to 60 km (3 seeds) | 110–118 | 53–56 / 60–61 / 72–73 |
| California, randomly thinned to 60 km (3 seeds) | 11–23 | 11–28 / 62–86 / 117–176 |

Disk thinning matches Türkiye's median and upper tail. It has fewer close
pairs than Türkiye (10th percentile 55 km against 29 km); the effect of this
is checked on experiment C rather than tuned for.

The minimum distance stops the model from relying on a nearby station, and
it matches the use case: a virtual station is placed where there is no
station.

Thinnings are precomputed (`ThinningBank`): 64 spacings × 4 seeds, about 9 s
at start-up, since one thinning takes up to 0.1 s.

### 4.3 Planted transients in training

California's training years hold few transients, and the Ridgecrest window
is excluded. A model trained on them alone would learn that neighbours carry
only shared noise and would not pass on signal localised in space.

With probability p a training sample is drawn with one planted transient
(`imonet.transients`, `train --transients P`), written into the target and
every neighbour before the per-window detrending:

- Gaussian spatial footprint, radius (σ) 10–300 km log-uniform, centred
  within 1.5 radii of the target, so the target is inside, at the edge or
  outside;
- half one direction everywhere (random azimuth, vertical share ±0.5), half
  radial (away from or toward the centre, peak A at one radius, vertical
  ±A), so direction varies over the network;
- 70% slow: raised-cosine rise over 5–120 days, 1–30 mm, 30% of them
  reversing over 1–3 times the rise; 30% steps (one-day rise), Pareto
  (α 1.5) from 1 mm, capped at 50 mm. Onset from a quarter-window before
  the window to its end;
- visibility guard: kept only if ≥ 2 neighbours see a range ≥ 1 mm over
  their available days, else the sample stays clean (no unpredictable
  transients at the target). About 39% of attempts fail it on California, so
  p = 0.5 gives 31% planted samples.

This family is deliberately simpler than the fault-slip events of
experiment B (§6.2). B then tests generalisation to realistic events rather
than recall of the training family. The model trained this way is
`diffusion-v3` (v2's configuration plus transients, same steps and seed),
with `regress-v2` its regression counterpart; both also log a validation
loss on held-out windows with planted transients.

### 4.4 Model

A conditional diffusion model with EDM training and sampling (Karras et al.
2022).

- **Scaling.** Each component is divided by a fixed scale: the robust scale
  (1.4826 × MAD) of the trainable cells, 2.12, 2.24 and 5.60 mm for E, N and
  U. The residuals are heavy-tailed because earthquake offsets are kept
  (standard deviations 9.1, 15.3 and 10.3 mm; El Mayor–Cucapah reaches about
  200 mm), so the standard deviation would be set by a few events.
- **Neighbour encoder.** For each neighbour, a convolution over its series,
  availability and σ, then one residual block per U-Net level (with a
  stride-2 convolution between levels), shared by all neighbours. A
  geometry embedding (east and north offset / 100 km, log distance, sines
  and cosines of the offsets at 10, 30, 100 and 300 km) modulates every
  block (scale and shift). The output, normalised once per level, is a
  feature per neighbour, channel and time step at every U-Net resolution.
  It does not depend on the noise level, so sampling computes it once.
- **Denoiser.** A 1D U-Net over time on the noisy target plus the sine and
  cosine of the day of year, with channels 64, 128, 192, 256 at L, L/2, L/4,
  L/8 and two residual blocks per level, modulated by the noise-level
  embedding. After every residual block, and in the bottleneck, each time
  step attends to the K neighbours at the same time step (4 heads). A
  learned null token is always among the keys, so padding and dropped
  conditioning are handled the same way. Temporal self-attention runs in
  the bottleneck and the two coarsest decoder levels. 11.1 M parameters.
- **Conditioning dropout.** All neighbours are dropped from 10% of samples,
  which allows classifier-free guidance at sampling time.
- **Optional station noise level** (`NetConfig.station_noise`, from
  `diffusion-v2`). The target station's day-to-day noise per component,
  log relative to a typical station (`metrics.station_noise_log`, training
  years), and a flag saying whether it is given, pass through a small MLP
  whose output is added to the noise-level embedding (zero-initialised,
  about 70k parameters). It is hidden for 30% of training samples
  (`TrainConfig.noise_drop`), so the model generates with or without it.
  Why: the neighbours do not reveal how noisy a station is, so without it
  the model hedges, too wide for quiet stations and too narrow for noisy
  ones (§9). In use, the user chooses how noisy the virtual station is;
  in evaluation (`eval --target-noise given`) the held-out station's
  training-years level stands in for that choice, which uses information
  about the real station and is reported apart from the blind
  (`unknown`) mode. The fast level predicts per-station calibration far
  better than the slow-part level (Spearman −0.43 against −0.25 with
  log spread/error; adding the slow level raises R² from 0.27 to 0.28),
  so only the fast level is used. For a training target, its own window
  is part of the years its level is computed from (about 6%).
- **EDM.** σ_data = 1 (the detrended, scaled targets have a standard
  deviation of about 0.9, with tails to about 100 from earthquake offsets);
  ln σ ~ N(−1.2, 1.2²) in training; loss weighted by (σ² + σ_data²)/(σ
  σ_data)² and averaged over the target days with data. Sampling: Heun's
  method on the probability-flow ODE, 32 steps from σ = 80 to 0.002 (ρ = 7),
  deterministic given the initial noise.
- **Training.** AdamW, learning rate 2·10⁻⁴ with 2,000 warm-up steps and
  cosine decay, batch 64, gradient clipping at 1, bf16, EMA of the weights
  (decay 0.999), which is the model used for sampling. Every 2,000 steps a
  validation loss on 1,024 fixed samples (held-out stations, validation
  days) at fixed noise levels (σ = 0.02 to 10) with fixed noise, and a
  checkpoint; runs resume from it. Speed on the RTX 3060 Ti: 142 ms per
  step compiled (`torch.compile`), 276 ms without, peak memory 5.7 GiB.
  The cross-attention, one query against 17 keys at every time step and 17
  layers, is memory-bound, which is why compiling halves the time.
- **`regress`** is the same network called with a zero input and noise
  level, trained with squared error on the target days with data.

Sampling draws 32 samples per target and window. All randomness in the
sampler comes from a seeded generator, so a run can be repeated exactly. The
paired runs of experiment B depend on this.

Windows are generated independently. They can be stitched into long series
by continuation (§6.5).

## 5. Baselines

All written in this repository:

| Name | What it is |
| --- | --- |
| `zero` | predict zero |
| `idw` | distance-weighted mean of the neighbours (as gnssdl's M1) |
| `idw+noise` | `idw` plus white + flicker noise, with amplitudes fitted to the neighbours' departures from their own `idw` predictions |
| `regress` | the same network as the diffusion model, trained with mean squared error (one output, no noise) |
| `krige` | the kriging mean of each day, with a covariance fitted to the training years |
| `krige+noise` | `krige` plus white + flicker noise fitted as for `idw+noise` |
| `gp` | a space–time Gaussian process over the whole window, sampled jointly given the neighbours |

`idw+noise` is the simplest generative model to beat; `gp` the strongest
Gaussian one, and the one that can reproduce correlation falling with
distance. `regress` shows what diffusion adds beyond its own conditional
mean. Sources read for `krige` and `gp` (added 2026-10-16): Rasmussen and
Williams (2006) for GP regression, kriging as a GP with an unknown mean
(eq. 2.42), Matérn kernels and fitting; Gneiting (2002) for space–time
covariances; Langbein (2008) for Gauss–Markov noise in GNSS series. Tian
and Shen (2016) weight neighbours by the correlation of their past
residuals with the target's, which a virtual station has none of; Shen et
al. (2015) and Sandwell and Wessel (2016) interpolate velocity fields
without uncertainty; Qiu et al. (2024) fill gaps with a Gaussian process that also uses adjacent stations.
None is reimplemented.

Details (`imonet.baselines`):

- `idw` weights a neighbour by exp(−d²/2ℓ²)/σ̄², σ̄ its median formal σ over
  the window, over the neighbours with data on each day. ℓ is chosen from
  {10, 25, 50, 100, 200, 500 km, ∞} per density, by the fast nRMSE on
  validation days with 200 normal stations as targets (each predicted
  without itself), so the held-out stations play no part in it.
- `idw+noise` fits, per window and component, P(f) = A + B/f to the
  periodogram of each neighbour's departure from its own `idw` prediction
  (least squares over 1/64–0.5 cycles/day, A, B ≥ 0), takes the median A
  and B over the neighbours, and adds noise with that spectrum, made on
  twice the window length and cut so it does not wrap around.
- `krige` (`imonet.kriging`): per component, C(d) = s_cm + s_r·M(d/ℓ) +
  s_n·[same station], M the Matérn 3/2 correlation, fitted once to the
  training years of the normal stations (all densities share it): mean
  pair covariance by distance class and mean station variance over 256-day
  windows detrended as the inputs, station-windows with a listed step over
  one robust scale left out; weighted least squares (pairs / C²),
  ℓ by grid search. Fit (2026-10-16): almost all the shared covariance is
  network-wide (flat from 25 to 300 km; s_cm 0.26/0.14/0.18 of station
  variances 0.65/0.41/0.80 for E/N/U), with a small regional part within
  about 20 km. Each day is predicted from the neighbours with data that
  day (R&W eqs. 2.25–2.26); the common-mode term acts as the unknown mean
  with a fitted prior, so kriging shrinks towards zero by about 8% with
  16 neighbours.
- `krige+noise`: as `idw+noise`, with `krige` as the predictor whose
  neighbour departures set the noise.
- `gp` (`imonet.gp`): per component, three independent parts, each
  separable in space and time: common mode (spatially constant), regional
  (Matérn 3/2, ℓ from `krige`), and the station's own (scaled by λ², λ
  its `station_noise` level; 1 for the target unless `--target-noise
  given`). Each part's temporal covariance is white + flicker + a
  Gauss–Markov term exp(−u/τ); white + flicker alone left the station
  part 0.07 short at lags of 6–16 days. Fitted to lag curves (0–128 days)
  of the training years: pairs 100–300 km apart (common mode), pairs
  within 10 km minus those (regional), each station with itself minus both
  (station part); the model's curves are computed exactly for a detrended
  window; amplitudes by non-negative least squares, τ by grid search;
  worst misfit 0.011–0.028 against variances of 0.41–0.80. Space–time
  interaction (Gneiting's β) would act only on the small regional part
  and is left out. Sampling conditions on every available neighbour value
  over the window with a flat prior on each neighbour's mean and trend
  (R&W eq. 2.42), i.e. on the detrended neighbours as the data present
  them, and draws the samples jointly. Lag curves are medians over stations
  (pairs) within each window, averaged over windows (2026-10-16): fitted to
  means, the GP described a disturbed station (mean window variance 1.5–1.7×
  the median, slow part 5–6×) and its samples were 25% too large and 2.6×
  too strong at 64–128 days (`gp-moments`, CRPS 0.326 at 60 km s0); fitted
  to medians it scores CRPS 0.312 (as idw+noise), spread/error 1.03 at the
  median station, |Δr| 0.009. The switch was prompted by that validation
  result, so both are reported.
- Results (60 km, s0): `krige` ≈ `idw` and `krige+noise` ≈ `idw+noise` at
  every density, but `krige+noise` and `gp` reproduce the decrease of
  neighbour correlation with distance as well as diffusion does; diffusion
  leads the best Gaussian generator by ~3% in fast CRPS and 2.5% in energy
  score.

## 6. Experiments

### 6.1 A — Held-out stations

**Targets.** The 173 held-out stations, predicted from the normal stations.

**Days.** Validation for decisions, test for the final report. The period is
tiled with 256-day windows. The last window is aligned to the period end, and
only days not already scored by an earlier window are scored in it.

**Density.** Every score is reported at four densities:

- the full network;
- thinned to a median nearest-neighbour distance of 25 km;
- thinned to 60 km (Türkiye-matched; **the main California result**);
- thinned to 100 km.

Thinning is disk thinning (§4.2) with fixed seeds; each thinned density is
repeated with five seeds.

**Frequency band.** Every score is reported on the fast part (periods under
about two months, as in gnssdl) and the slow part, and on the total.

**Scores.**

| Kind | Score |
| --- | --- |
| Point | normalised RMSE of the sample mean (gnssdl's measure) |
| Probabilistic | CRPS; energy score over E, N, U; coverage of the 50% and 90% intervals; spread against error |
| Realism | power spectrum of single samples against the real station's, by period band; per-component scale; correlation with neighbours against distance |
| Overall | accuracy of a classifier trained to tell real windows from generated ones (0.5 is indistinguishable) |

How they are computed (`imonet.metrics`, `imonet.evaluate`):

- **Normalisation and summary, as gnssdl** (contract §4). Errors are in
  units of the station's robust training-years scale; every score is
  computed per station (at least 20 scored days; stations with a fallback
  trajectory fit are not scored, since their fit and scale would come from
  the scored years, 2026-10-30: this removed 47 of the 154 California
  stations scored before and lowered every method's median by about 6%,
  rankings unchanged) and summarised by the
  median over stations; a component-free name (`nrmse_fast`) is the mean of
  the E, N, U medians. The same stations and days are left out: days within
  ±30 of an M ≥ 6 earthquake NGL lists for the station (fast and slow parts
  only), and stations failing gnssdl's scoring QC (19 of the 1251 stations of the
  California cube, 1 of them held out). Check: `zero` scores a fast nRMSE of
  0.729 on the held-out stations, gnssdl's M0 0.728.
- **Fast and slow parts.** The slow part is the 61-day running median over
  the scored days. nRMSE splits the error of the sample mean, as gnssdl.
  CRPS and coverage on the fast part split the truth and each sample
  separately (a median of differences is not a difference of medians).
- **CRPS and energy score** use the fair ensemble estimators (unbiased for
  the members' distribution). A one-sample method is a point forecast: its
  CRPS is its absolute error, and coverage, spread and realism scores are
  not defined for it.
- **Coverage** uses Weibull plotting positions (the i-th of m sorted members
  at i/(m+1)), under which a draw from the members' distribution is inside
  a 90% interval 90% of the time. Numpy's default positions give about 85%
  for 32 members.
- **Spread against error**: ensemble spread (with the (m+1)/m finite-
  ensemble factor) divided by the RMSE of the sample mean, total part; 1 is
  calibrated.
- **Calibration a median hides**: spread/error pooled over all scored days
  of all stations, cell-weighted fast 90% coverage, and spread/error, fast
  coverage and fast CRPS by quartile of the station's own noise level
  (`station_noise`: robust scale of its training-years fast part relative
  to a typical station's). A method that cannot know a station's noise is
  too wide for quiet stations and too narrow for noisy ones.
- **Screening**: `eval --screen` also scores the samples screened with the
  cube's outlier rule (`metrics.screen`, 61-day running median, 5 robust
  σ; a flagged value becomes the running median), as `<label>-screened`.
  The observed series were screened when the cube was built. Generative
  methods are scored screened from 2026-10-16.
- **Spectra**: periodograms of 256-day segments of the scored period with at
  least 90% of days (gaps filled linearly, line removed, Hann taper), as
  log10 of sample over truth in bands of 2–4, 4–8, …, 64–128 days; samples
  are cut to the truth's days first. **Scale**: log2 of the robust scale of
  each sample's fast part over the truth's. **Tail**: log2 of the 99th
  percentile of |fast part| over all samples over the truth's.
- **Neighbour correlation**: correlation of the fast parts of target and
  neighbour over each window, truth and samples, averaged by distance bin
  (0–10, 10–25, 25–50, 50–100, 100–200, 200–300 km).
- **The classifier test is built in step 4**, with the diffusion model.

Results are written to `runs/A/<method>/<split>/<density>_s<seed>/`;
`imonet report` prints the table.

### 6.2 B — Planted realistic events (California only, for now)

Events are fault slip on real fault surfaces of the SCEC Community Fault
Model 7.0, ported from gnssdl's event library:

- triangular dislocations in an elastic half-space (`cutde`);
- templates for shallow slow slip and afterslip, with length, depth, slip and
  timing drawn per event.

**Procedure**

1. Place an event on a fault, with a start day in the scored period.
2. Add its displacement to every station's real data, including the
   held-out targets. A target's truth is its real data plus the event.
3. Generate each held-out target twice with the same seeds: once from the
   planted network, once from the original. The difference of the two sample
   means is what the model passed on from the event.

**Scores, per target and event**

| Score | Meaning |
| --- | --- |
| ρ | signal recovered: ⟨d, s⟩ / ⟨s, s⟩, with d the paired difference and s the planted signal at the target (1 = all of it) |
| Shape | correlation of d with s over the event window |
| Timing | error of the onset found in d |
| Spurious | size of d at targets outside the event footprint |

**Main figure.** ρ against event footprint divided by neighbour spacing, at
each density. It shows when densification can recover an event and when it
cannot.

Türkiye events (a Türkiye fault database and simplified planar faults) come
later.

### 6.3 C — Türkiye

The frozen model, with no tuning.

**Main tables.** Every Türkiye station is a target in turn, predicted from
all the others. The scores of §6.1 are computed on 2020 onward without the
Kahramanmaraş window, at Türkiye's own density.

**Kahramanmaraş case study.** In the excluded window, each station is
generated from the others, on the case-study cube of §3.2
(`turkiye-kahramanmaras`). The offsets reach metres near the rupture, far
beyond anything in training, so this tests the input scaling as much as
the model. The amplitude scan of §6.4 asked this on California first. The
protocol is §6.6; it is run once, after the freeze.

### 6.4 P2 — Large coseismic offsets (California validation, before the freeze)

`imonet eval-steps` (`experiment_steps.py`); results in `runs/P2/`.

- **Question.** Does a method's response to a step in its neighbours'
  series depend on the step's size? The largest listed training step is
  0.23 m (four above 0.1 m); planted training steps stop at 50 mm.
- **Events.** 40 events of one-day slip on random CFM faults. The geometry
  is generic (20–103 km long, top 0–2 km, bottom 10–15 km; strike-slip,
  reverse and oblique) and modelled on no particular earthquake, so no new
  citations are needed. The days fall in the validation years.
- **Amplitudes.** Each event is scaled so that its largest horizontal offset
  is 1, 3 or 10 cm, or 0.3, 1 or 3 m. Geometry, targets and seeds are the
  same at every amplitude.
- **Scores.** Paired as in experiment B:
  - ρ, the share of the target's offset passed on;
  - the noise ratio away from the step;
  - leak at stations the event leaves still while it moves their
    neighbours (offset < 1% of the largest, a neighbour ≥ 10%; the
    thresholds were set before any leak was computed).
- **Rule, fixed beforehand.** At every amplitude:
  - median ρ within 20% of its 1–3 cm value;
  - median noise ratio within 10%;
  - median leak no larger than the GP's.

  `--verdict` applies it.
- **Fallback order.** Step removal first; retraining only with an explicit
  go. Step removal (`step_removal.py`, `--remove-steps`), at each catalogued
  step day:
  1. estimate each neighbour's offset by least squares of a line plus a step
     over ±30 days;
  2. subtract it and re-detrend the neighbour;
  3. generate the target;
  4. add the target's offset, kriged from the neighbours' estimates, to
     every sample.

  It is always applied, never only above a threshold.

**Result (2026-11-27).**

- **v3 alone fails.** It passes on 0.93–0.97 of the offset up to 10 cm, 0.70
  at 0.3 m and 0.09 at 3 m on the full network. At 60 km it is not
  proportional even for small offsets: 0.26 at 1 cm, 0.51 at 10 cm, 0.04 at
  3 m.
- **v3 with step removal passes at both densities:**
  - ρ is 0.92 (full) and 0.10 (60 km) at every amplitude;
  - noise changes by at most 2%;
  - leak is just under the GP's.
- **Costs of step removal:**
  - at 60 km it passes on less than v3 alone up to 0.3 m, and less than the
    GP (0.13). That is Ridgecrest's range, where v3 alone recovered 0.61;
  - the kriged offset carries no spread, so the 90% coverage of the offset
    falls to 0.04 at 3 m (GP 0.03).

**Check before the freeze: postseismic motion after the step (planned and
run 2026-12-03).** `imonet eval-postseismic`
(`experiment_postseismic.py`); results in `runs/P2-postseismic/`.

- **Question.** Step removal estimates a neighbour's step by a line and a
  step over ±30 days. Does fast motion after the step bias the estimate,
  and change what is passed on? The scan above plants steps alone.
- **Events.** The scan's 40 events, targets, pairing and seeds. To each
  step a logarithmic decay of the same spatial pattern is added:
  step × [H(t) + ratio × log(1 + t/τ) / log(1 + 90/τ)], so that `ratio` is
  the motion added by day 90 as a share of the coseismic offset.
- **Cases.** No decay; ratio 0.1 and 0.3, each with τ = 20 days (inside the
  afterslip template's 17–34 days) and τ = 5 days (a harder case). The
  ratios and time constants are chosen for the check and modelled on no
  earthquake. Real afterslip has another spatial pattern than the
  coseismic slip; that is ignored, to isolate the fit.
- **Amplitudes.** 0.3 and 3 m; full network and 60 km; v3 with step
  removal, 16 samples.
- **Scores.**
  - ρ and the noise ratio, as in the scan;
  - the step estimate at the network's stations as a share of the planted
    coseismic step (no model needed: the estimator is linear);
  - the share of the planted displacement at 30, 60 and 90 days that is
    passed on, with the measure of §6.6 Part 2.
- **Rule, fixed beforehand.** Step removal goes into the freeze unchanged
  if, at every amplitude and in every case with a decay, the median ρ is
  within 20% of its value without decay and the median noise ratio within
  10% (the scan's tolerances). The step estimates and the postseismic
  shares are reported without a threshold: they say how to read Part 2 of
  the case study.
- **If it fails.** Back to the user, with the options (a longer gap after
  the step, a decay term in the fit, or accept and report). The method is
  not changed without a decision.

**Result (2026-12-03; commit 35e9f69, 123 seen targets per case).**

- **By the rule: passes at 60 km, fails on the full network.**
  - ρ does not move: 0.92 on the full network (0.915–0.930 across the
    cases, 0.923 without decay) and 0.095 at 60 km (0.091–0.095).
  - The noise ratio is within 10% in every case at 60 km (at most +3%).
    On the full network it is over the limit in the two cases of a 3 m
    step with the 30% decay, 0.9 m of motion by day 90: +14% (τ = 20
    days) and +10.3% (τ = 5 days).
- **The fit is not the cause.** The step estimate is 0.7% to 5.3% above
  the planted step (τ = 20 days: 0.7% and 2.1% for ratios 0.1 and 0.3;
  τ = 5 days: 1.8% and 5.3%), the same at both densities.
- **The noise follows the size of the decay.** On the full network: about
  +2% for a decay of 0.03 m, +3% for 0.09 m, +5% for 0.3 m, +10–14% for
  0.9 m.
- **Large postseismic motion is passed on in part only.** Share of the
  planted displacement at 30–90 days that reaches the generated station,
  full network: 0.93–0.96 for a decay of 0.09 m, 0.87–0.92 for 0.3 m,
  0.41–0.49 for 0.9 m (0.61–0.91 for 0.03 m, where little is planted). At
  60 km: 0.07–0.54.
- **Reading.** Step removal takes the step out of the neighbours and leaves
  the decay in. A decay approaching a metre meets the limit v3 showed for
  large steps above. This is inferred from the scores, not shown
  separately.
- **Decision (user, 2026-12-03): accepted and reported, step removal
  unchanged.** The failure is two cases of the largest step with the
  largest decay on the dense network, by a few percent; near the
  Kahramanmaraş rupture the neighbours are 56–101 km away, the regime that
  passed. A fitted decay removed and kriged back would be a new part of
  the method with this one check to validate it. The limit to report: with
  step removal, metre-scale postseismic motion is passed on only in part,
  which Part 2 of the case study (§6.6) measures. Whether a decay of 30% by
  day 90 after a 3 m offset is realistic there was not checked.

### 6.5 P3 — Stitching windows into long series (California validation, before the freeze)

`imonet eval-stitch` (`stitching.py`; the continuation sampler in
`model/edm.py`); results in `runs/P3/`.

- **Question.** Can windows be joined into a continuous series without
  retraining? Tested on 2020–2021 (731 days) with v3, noise level unknown,
  16 samples, full network and 60 km.
- **Tiling.** 256-day windows every 128 days (starts 0, 128, 256, 384, 475;
  the last is aligned to the end, so its overlap is 165 days).
- **Methods.**
  - *blend*: independent windows, each aligned by the line over the overlap,
    then a 16-day raised-cosine fade centred in the overlap;
  - *continue*: each window generated with its overlap known up to a line.
    At every sampler step the denoised estimate's known days are replaced by
    known + the best-fit line (`edm.impose`); only the new days are kept.
    No RePaint resampling (agreed: only if plain continuation failed).
- **Rule, fixed beforehand.** A method passes if
  1. the robust scale of day-to-day differences across joins is within 10%
     of that far from joins (per-station normalised, pooled);
  2. the local short-period scale near joins is within 10% of that far from
     them;
  3. the feature classifier's accuracy on stitched windows is not
     significantly higher than on independent ones (paired, station
     bootstrap);
  4. the CRPS of the stitched series, re-detrended over experiment A's
     windows, is within 1% of independent windows.

  Spectra are context only. If both pass, continuation; if neither, back to
  the user.

**Result (2026-11-28).**

- **Both pass at both densities; continuation is used.** CRPS within 0.5%;
  every classifier interval includes zero.
- **Limitations, accepted and reported, not fixed:**
  - continuation's joins are slightly smooth: step ratio 0.90 (full;
    interval 0.88–0.92) and 0.91 (60 km), mostly at the last join (0.72),
    whose window is conditioned on 165 days;
  - stitched series have about 2× the truth's power at 1–2-year periods
    (independent windows 0.25×), presumably from the free line at each
    join.

### 6.6 P4 — Kahramanmaraş case study (after the freeze, once)

Protocol agreed 2026-12-02, before the freeze and before any displacement
in the window was looked at. The station counts below come from days of
data alone. Code: `imonet eval-case` (`case_study.py`), the four parts and
the comparison, tested on a synthetic cube with a planted step and with
stand-in methods; not yet run with the diffusion model.

**Rehearsal.** `imonet eval-case --rehearsal` runs the same code on the
2019 Ridgecrest earthquakes of the California cube, for the held-out
stations within 300 km (the day, place and stations of §6.2's check), so
that the whole path runs once with the trained model before the freeze, on
days not held back for a single run. Its results go to
`runs/P4-rehearsal/` and may be overwritten. They decide nothing about the
method: the rehearsal only shows that the code runs and that Part 1's real
offsets agree with those of §6.2's check.

**Setup**

- **Data.** The case-study cube of §3.2.
- **Model.** `diffusion-v3`, noise level unknown, 16 samples, seed 0.
- **Network.** Every station is a target in turn, generated from all the
  others, at Türkiye's own density (as the main tables of §6.3).
- **Methods.**
  - v3 with step removal (§6.4): the primary configuration;
  - v3 alone;
  - the space–time GP with step removal;
  - the GP alone.

  The four separate what step removal does from what the generator does.
- **Nothing is refitted.** The input scaling and the kriging covariance of
  step removal are those fitted on California.
- **Step day of step removal.** 2023-02-06 only. NGL also lists an M 6.3
  step on 2023-02-20 at 11 stations. The estimator fits one step over ±30
  days and was not tested with two steps 14 days apart, so the aftershock
  stays in the neighbours' series: a limitation, reported.

**Part 1 — coseismic offsets (scored).** One 256-day window centred on
2023-02-06, as at Ridgecrest (§6.2).

- **Offset.** Mean of the first 10 available days from day +2 on, within
  days +2 to +31, minus the mean of the last 10 available days up to day
  −3, within days −32 to −3; at least 5 days on each side. The generated
  offset is measured on the same days in every sample.
  - With complete data this is the Ridgecrest measure (days +2 to +11
    against −12 to −3).
  - Six of these stations have fewer than 5 days on days +2 to +11, EKZ1,
    HAT2 and ADY1 among them (their first days used are +12, +15 and
    +13). Their offset includes the motion up to their return; for these
    three the 2023-02-20 aftershock (day +14) falls before or inside the
    days used. Real and generated series are measured alike, so the
    comparison holds; the table gives the days used.
- **Stations.** Every station with an offset by this rule: 116, of which
  20 flagged (§3.2). Flagged stations are scored and marked. Neither the
  exclusion of flagged stations nor the scoring QC of §6.1 is applied: the
  scores are in mm and need no normaliser, and a check for site trouble by
  jumps and scatter is not meant for an earthquake window.
- **Scores per station**, as at Ridgecrest: the share of the horizontal
  offset recovered, the horizontal error in mm, and whether the real offset
  lies inside the samples' 90% interval.
- **Summaries.** Medians over the stations with a real horizontal offset of
  at least 5 mm:
  - by distance to the rupture: 0–50, 50–100, 100–200, 200–400, over
    400 km;
  - by distance to the nearest neighbour.

  The stations within 100 km of the rupture are also listed one by one.
- **Against the GP.** Paired over stations on the horizontal error, with
  the paired test of `imonet compare`.

**Part 2 — early postseismic motion (scored).** In the same window:

- **Measure.** Displacement at 30, 60 and 90 days after the earthquakes,
  each the mean of 11 days centred there, minus the mean of days +2 to
  +11, after a least-squares line and step have been removed from the
  window (`case_study.destep`): from the real series and from every sample,
  by the same fit on the same days, the mainshock day and the next left
  out.
  - *Why (changed 2026-12-03, before the freeze).* The window's detrending
    fits a line through the step, which tilts the series by about 1.5 ×
    step / 256 per day: at day 90, half the step. A method that passes on
    part of the step would differ from the truth by that tilt alone, and
    the score would repeat Part 1.
  - The fit also takes part of the real postseismic motion, from the real
    and the generated series alike.
- **Stations.** At least 5 days in each span: 112 at 30 and 60 days, 105 at
  90 days (17 flagged). The six stations without 5 days on days +2 to +11
  are in Part 1 only.
- **Scores and summaries.** As Part 1.

**Part 3 — the year after (descriptive, no score).** The 11 stations within
200 km of the rupture with at least 180 days after the earthquakes,
generated as continuous series by continuation (§6.5) and drawn against
the real series. Each window is detrended and a join leaves a line free, so
the method does not claim the slow part; a number here would measure that
known limit. The series are generated by v3 alone (decided 2026-12-03):
continuation was validated without step removal, and the two were never
tested together. Near the rupture the figures will therefore show v3's
response to a large step (§6.4), not the primary configuration's.

**Part 4 — noise away from the earthquakes.** The fast-part scores of §6.3
(CRPS, coverage) on the window's days more than 30 days from an M ≥ 6 step
of the station, for stations with at least 90 such days. These scores are
normalised, so flagged stations are left out and the scoring QC applies,
as in §6.1 (about 65 stations).

**No pass rule.** The case study is reported as it comes out; no
alternative would be adopted after it. Expected, from §6.4: near-field
offsets are poorly recovered, since within 100 km of the rupture the
nearest neighbour is 56–101 km away.

**Once.** One invocation per method. A crash, or a bug that leaves no
scores, may be fixed and the method rerun, with the fix recorded. A run
that produced scores is not rerun.

**Record of the run (2026-12-03, tag `freeze`, commit 47a9f71).**

- **First start, 11:57.** The primary method's Part 1 finished and wrote
  its scores. Part 2 then stopped with an error, before any score of it
  existed; nothing else had run.
- **Cause.** Part 2's line-and-step fit needs days on both sides of the
  step. Two stations, KNY1 and SINP, have no day before the earthquakes
  in the window (86 and 87 after) and met the rule as written (days in
  the reference span and a later span). They are not in Part 1.
- **Fix (the commit after the tag; approved by the user).** Part 2 leaves
  out a station with fewer than 5 days before the step or after it
  (`case_study.can_destep`): KNY1 and SINP. The other 110 stations of
  Part 2 have 30 days or more before the step, so the threshold does not
  matter. The same 118 stations are generated as before, so the samples
  are those of Part 1. Part 2's counts become 110 at 30 and 60 days and 103
  at 90 days.
- **What was seen before the fix.** The log's line for the primary's Part
  1 (116 stations, 60 with at least 5 mm, median share recovered 1.07,
  median error 15.4 mm); no table was opened. The fix was chosen from
  days of data alone.
- **Second start.** The primary's Parts 2 and 4, which had no scores, and
  the other three methods in full. The primary's Part 1 is not run again;
  the offsets regenerated for Part 2 are compared with the stored ones
  and the difference is recorded in Part 2's summary.

**Not used.** Published offset tables are not part of any score.

### 6.7 P5 — California test period (after the freeze, once)

List agreed 2026-12-02. The test split is 2022-01-01 to 2026-09-26, about
4.7 years against the 2 of validation.

- **Experiment A's score tables** (§6.1), same held-out stations,
  densities and seeds as on validation. Methods: v3 with the noise level
  unknown (the headline) and given, regress-v2 with fitted noise, the GP,
  kriging with noise, IDW with noise.
- **The classifier test**, full network and 60 km, for the methods of the
  validation table.
- **The paired comparison** of v3 against the GP, as on validation.

Not run on the test period: planted events (§6.2), the amplitude scan
(§6.4), stitching (§6.5), the checks on generated windows, the second
seed and the earlier model versions. Those decided the method and stay on
validation.

Test tables are reported beside the validation tables. No choice is made
on them.

`imonet eval` and `imonet c2st` take `--split test` (`tests/
test_test_split.py` runs both on a synthetic cube's test days); the
classifier test's results then go to `runs/C2ST-test/`, apart from the
validation ones.

**Record of the run (2026-12-03 13:20 to 2026-12-04 17:01, on udap2,
commit 7498e44, clean tree).** One start, no error, no piece repeated.
`runs/p5.sh` is the script and `runs/p5.log` the log. The results were
copied to the laptop on 2026-12-05 (702 files, hashes equal) and no score
was opened before the run had finished.

- **Scores** (107 held-out stations; medians over stations, means over
  five thinning seeds; short-period CRPS at full / 25 / 60 / 100 km):
  v3 0.313 / 0.314 / 0.318 / 0.328; v3 with the noise level given 0.311 /
  0.312 / 0.316 / 0.326; regress-v2 + noise 0.323 / 0.323 / 0.326 / 0.338;
  GP 0.326 / 0.324 / 0.330 / 0.341; kriging + noise 0.329 / 0.328 / 0.334 /
  0.346; IDW + noise 0.327 / 0.326 / 0.334 / 0.348. Every method is about
  5% worse than on validation.
- **Paired comparison, v3 against the GP:** −4.0 / −3.4 / −3.7 / −3.7 %,
  every 95% interval below zero, v3 better at 102–103 of 106 stations
  (one station has no short-period CRPS). On validation: −4.9 / −3.6 /
  −3.3 / −3.3 %. The paper's test table also pairs v3 with the other
  three generators, from the same per-station files; nothing was run for
  that.
- **Classifier test** (1,114 test windows against 386 on validation).
  Feature classifier: v3 0.54–0.57 in all eight cells, each significant;
  on validation it was 0.51–0.52 and not significant on the full network.
  The other generators 0.81–0.85. CNN: v3 0.49–0.52, never significant;
  the other generators 0.87–0.91 on the window alone, against 0.54–0.75
  on validation (not looked into).
- **Reading.** The ranking and the margin over the GP hold. "Cannot be
  told from real stations" does not hold on the larger test set and is no
  longer claimed; the samples are far harder to recognize than any other
  generator's.

## 7. Code layout

```
src/imonet/
  ngl.py         NGL download (station table, steps, tenv3), parsers, regions; fault model download
  trajectory.py  trajectory fit and residuals
  build.py       cube assembly: per-station fit, screening, QC, twins, splits, exclusions
  cube.py        load a cube; distance, azimuth and ENU offsets
  network.py     thinning; neighbour selection for any coordinate
  data.py        window sampler, torch Dataset
  transients.py  Gaussian (training) and fault-slip (evaluation) events
  experiment_steps.py  P2 amplitude scan of planted coseismic steps
  step_removal.py      remove catalogued steps, generate, add a kriged offset
  stitching.py         P3 windows into long series: blend and continuation
  experiment_postseismic.py  step removal with a decay after the planted step (`imonet eval-postseismic`)
  case_study.py        P4 Kahramanmaraş: offsets and noise in the window (`imonet eval-case`)
  rupture.py           the Kahramanmaraş fault traces and distances to them
  provenance.py        the record a run writes about itself
  model/         neighbour encoder, U-Net denoiser, EDM loss and sampler
  baselines.py   zero, idw, idw+noise, regress
  metrics.py     CRPS, coverage, spectra, classifier test, ρ, spurious signal
  train.py
  evaluate.py
  export.py      plain data for drawing, into runs/export/ (`imonet export`)
  cli.py
tests/           unit tests on synthetic data
docs/            this document and later design notes
```

Dependencies: numpy, pandas, scipy, torch, cutde.

## 8. Order of work

1. `cube`, `network`: load the cube, thinning, neighbour selection.
2. `data`: the training sampler.
3. `baselines`, `metrics`: experiment A for the baselines. This sets the bar
   before any model is trained.
4. `model`, `train`: the diffusion model and `regress`; first training run;
   experiment A.
5. `transients`: training augmentation and the fault-slip events;
   experiment B.
6. `build`: the Türkiye cube; experiment C.

## 9. Open questions

- The probability p and the amplitude range of planted training transients
  (§4.3), tuned on validation.
- Window length: 256 days to start. Longer windows reach more of the slow
  part.

Settled 2026-12-03: step removal with postseismic motion after the step
(§6.4): the step estimate is biased by at most 5.3%; the check fails its
rule in two cases on the full network and passes at 60 km; accepted and
reported, method unchanged.

Settled 2026-12-02: v3 with step removal is the primary configuration for
Kahramanmaraş, v3 alone is reported beside it (§6.6); the case study's
protocol (§6.6); the analyses of the test period (§6.7). The kriged offset
of step removal has no spread (§6.4): accepted as a reported limit, not
modelled, since nothing would be left to validate a new spread on.
- Excess variability of the first diffusion model (`diffusion-v1`, validation
  2026-10-16): calibrated in the bulk, but 21–26% too wide over the whole
  series at the median station. Resolved as follows:
  - Screening the samples with the cube's rule (`metrics.screen`, `eval
    --screen`) flags 0.07% of values and changes little. Kept: generative
    methods are scored screened from now on.
  - Classifier-free guidance narrows the ensemble only by exaggerating the
    shared signal (w = 1.2: spread/error 1.02 but fast 90% coverage 0.85,
    neighbour correlation +0.07; w = 1.5 worse everywhere). Not used.
  - Earthquake offsets are not the cause: sampled on its own training
    distribution the model is as wide as on validation (per-window
    spread/error 1.14 without a step, 1.12 with, 1.11 validation).
    Removing `qstep_*` from training is set aside (may still suit B).
  - Cause: the model cannot know the target's own noise level and hedges
    over it, like idw+noise. Spread/error falls from 1.43 (quietest
    quartile of held-out stations by `station_noise`) to 0.97 (noisiest);
    pooled over stations the fast 90% coverage is 0.91 and the total
    spread/error 1.11–1.18 (a residual long-period excess).
  `summarise` now reports pooled calibration and calibration by noise
  quartile; `imonet rescore` recomputes summaries from stations.csv.
- Conditioning on the virtual station's noise level (§4.4): `diffusion-v2`
  trained 2026-10-16 (val loss 0.582, as v1). Given the level: spread/error
  1.03–1.16 across noise quartiles (v1 1.47–1.53→1.02–1.05), fast 90% coverage
  0.91–0.92 per quartile, tail log2 0.04 (v1 0.26), PSD 64–128 d excess
  gone, CRPS 0.297/0.299 (full/60 km) against v1 0.298/0.301. Unknown:
  CRPS as v1 (paired −0.3/−0.0%, n.s.), better calibrated (S/E 1.16 vs
  1.30). The GP given the same level gains little. Criteria met except the
  noisiest quartile leaning wide (1.15–1.16).
- Experiment B (2026-10-17, validation, existing models, no transient
  augmentation): 60 events (30 slow slip, footprint ~9 km; 30 afterslip,
  ~53 km), `imonet eval-b`, results in runs/B. Nothing is transferred
  unless footprint > ~2× the gap to the nearest station; slow slip is
  invisible at every density, afterslip at ≥ 60 km. Where footprint > 4×
  that gap: GP median ρ 0.86, regress 0.63, diffusion v2 0.58, idw/krige
  0.55–0.56. Diffusion keeps the lowest CRPS during events. Ridgecrest
  (13 held-out stations ≥ 5 mm): full network averages/GP recover 1.0–1.1
  of the offsets (GP error 2.7 mm), diffusion 0.53–0.64; only diffusion
  ensembles cover them (54–77% in the 90% range vs 8–19%). Open decision
  (user): train with planted synthetic transients (§4.3) before B again.
- Training with planted transients (§4.3; 2026-10-17/18): `diffusion-v3` (v2
  config + `--transients 0.8`, 49% of samples planted) and `regress-v2`.
  Val loss 0.581 (v2 0.582). Experiment A unchanged: paired CRPS vs v2
  −0.4…+0.3% (n.s.), energy score +0.5–0.8% at 60 km (sign test p < 0.01);
  still −2.7…−4.3% CRPS vs GP. B (all 7 networks): footprint > 4× gap,
  median ρ v3 0.56 vs GP 0.57, v2 0.44, regress-v2 0.60; 2–4× gap v3 0.13 vs
  GP 0.05; full network median ρ 0.52 (v2 0.36, GP 0.56); least spurious
  signal. Energy-pooled afterslip barely moves (0.21 vs 0.19): dominated by
  5 near-field pairs (70% of energy) where every method recovers < 0.5.
  Ridgecrest: full 0.85 recovered, 2.7 mm (= GP), 81% inside 90%; 60 km
  0.68–0.73, 3.5 mm vs ≥ 9.1 mm for every model without transients (GP's
  covariance decays within 5–21 km). v3 is the model carried forward.
  GP now run on all 7 B networks (`eval-b --skip-done`).
- Fallback-fit exclusion and regress v2 (2026-11-05). The exclusion of
  2026-10-30 had been applied to A only; B, Ridgecrest and the C2ST were
  rescored from their stored rows (`imonet rescore --experiment B`; the
  C2ST filters its cached windows when rerun): 532 planted pairs per
  method, 12 Ridgecrest stations, 103 C2ST stations. Full network median
  ρ: v3 0.53, GP 0.48, v2 0.35; >4× gap over all networks 0.57 for both;
  Ridgecrest 60 km v3 0.61–0.66, 3.7 mm vs ≥ 11.1 mm. C2ST at 60 km now
  separates v3 weakly (features 0.56–0.57 without the level, p < 0.03).
  `regress-v2` had been evaluated with the target's noise level passed
  through (`RegressMethod` had no switch); now blind by default, with
  `--target-noise given` as a separate run (differences < 0.5%). The B
  numbers of 2026-10-17/18 below predate both changes.
- Second seed, grid fill-ins, event-geometry fix, experiment B with 60
  events per template (2026-11-06). `diffusion-v3-s1` (v3 retrained with
  seed 1): val loss 0.580 (0.581), experiment A within 0.2% of seed 0 in
  CRPS (intervals include zero), same lead over the GP. Diffusion v2 and v3
  now evaluated at 25 and 100 km as well (v3 vs GP −3.6/−3.3%); C2ST at 25
  and 100 km (v3 indistinguishable at 25 km, 0.55–0.57 at 100 km). Bug:
  CFM vertical edges end up ~1 mm off vertical after the coordinate
  conversion, and cutde's half-space solution is ill-conditioned for such
  sides (far field does not decay; one event moved 978 stations > 1 mm
  instead of 35). Fixed by `events.snap_vertical` (vertices within 0.5 m
  horizontally share x, y); 4 of the 120 planned events were affected (1 of
  the old 60). Experiment B replanned (60 per template) and rerun: full
  network median ρ v3 0.41, GP 0.37, v2 0.23; over all networks v3 exceeds
  the GP for footprints > 4× the gap (0.62 vs 0.57) and 2–4× (0.22 vs
  0.10). The B numbers in the entries above predate this.
- C2ST p-values (2026-11-13): one-sided, as in Lopez-Paz & Oquab (only an
  accuracy above 0.5 counts); the stored two-sided values were recomputed
  from the test predictions (`imonet rescore --experiment C2ST`). No
  feature-classifier cell changes significance; the CNN's GP cell at
  100 km (marginal, 0.55) becomes significant.
- Checks on the stored C2ST windows (2026-11-13, written up 2026-11-27,
  `imonet check-windows`, runs/C2ST/checks/; 103 stations, 770 windows,
  station bootstrap). Zeros on missing target days in training: no learned
  gaps (days with all components within 0.1 of zero: real 0.30%, v3
  0.29–0.31%, v2 0.30–0.32%; runs of ≥ 2 days ≤ 0.006%); no retrain.
  E–N–U correlations: v3 and v2 within 0.02 of each other everywhere;
  short-period diffusion within 0.03 of the truth (v2 0.04), Gaussian
  generators miss N–U (−0.01 vs −0.07) and spread ~40% less across
  windows; long-period E–U weaker for diffusion (−0.21 vs −0.29). C2ST of
  diffusion v2 (features only): 0.52–0.60, significant in 6 of 8 cells
  (v3: 4), above v3 in all 8 by 0.00–0.05 (interval excludes zero in 2).
  The binomial, paired and bootstrap tests disagree only at 60 km with the
  level given (paired p ≈ 0.02, accuracy p 0.08–0.10) and in three
  near-threshold v2 cells.
- Regress + noise (2026-11-27, `regress+noise --model runs/models/regress-v2`,
  label `regress-v2+noise`): regress v2's prediction plus white + flicker
  noise fitted to the neighbours' departures from their own regress
  predictions (as idw+noise, krige+noise), noise level withheld. A: fast
  CRPS 0.306–0.316; v3 better by 2.3–3.1% at every density (99–104/107
  stations, intervals exclude zero). C2ST: features 0.75–0.80 in every
  cell, CNN 3 of 4 marginal cells (0.54–0.62). Türkiye: 0.379 main, 0.395
  sparse (IDW + noise 0.385); v3 better by 2.7% (main), 10.3% (sparse),
  2.6% (in-fit). B not run: it scores the sample mean, which is regress's.
- Experiment C (2026-10-18, `imonet eval-c`, nothing tuned on Türkiye):
  main period 2013–2015 (dense network, fit to 2012): diffusion v3 fast CRPS
  0.369 (level given 0.368) vs GP 0.376 (0.375), IDW/kriging + noise 0.380;
  paired −1.8% vs GP, better at 135–138/150 stations, Türkiye only −2.0%.
  Sparse 2016+ (~17 stations/day): diffusion 0.354 vs GP 0.358 (−1.1%,
  interval spans zero, better at 64/86) — on par; both ~7–8% ahead of the
  averages; diffusion tails heavier there (log2 0.39). In-fit (fit to 2019,
  2009–2015): all methods lower, same ranking (−1.5% / −1.9% vs GP).
  GP too narrow in Türkiye (S/E 0.84, cov90 0.88), diffusion slightly wide
  (1.12 / 0.90). Diffusion best in every nearest-station distance class.
  Kahramanmaraş case study still to do (needs a rupture geometry source).

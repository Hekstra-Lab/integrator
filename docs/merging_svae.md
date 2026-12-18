# The SVAE merging model, mono and polychromatic

`SVAEMergingIntegrator` merges inside the model: it holds a per-HKL intensity posterior rather than writing per-observation intensities for `careless` to merge.

## The idea

One encoder reads the shoebox for a profile, another for a signal gate.
The profile logits are **shared**: adding a per-observation gate to them and taking a sigmoid gives a per-pixel signal responsibility,

$$r_p = \sigma(\text{profile\_logit}_p + \text{gate}_i),$$

which splits each pixel's count into signal and background.
The same $r$ drives both conjugate readouts:

$$I_h \sim \Gamma\!\left(\alpha_W + \sum_i \sum_p r c,\; \tau_h + \sum_i s_i \sum_p \mathrm{prf}\right), \qquad b_i \sim \Gamma\!\left(a_{bg} + \sum_p (1-r) c,\; b_{bg} + P_i\right)$$

Signal plus background equals the total count exactly, so photons are conserved and the split is a *partition* rather than two heads competing for the same counts.
That is what makes it robust to the background eating the signal, and it is the difference from `conjugate_merging`, which pairs a conjugate intensity with an amortized background surrogate and ties nothing together.

`finalize_merge` recomputes $\alpha_h, \beta_h$ over the full dataset before export, so the exported MTZ is a whole-dataset posterior rather than per-batch values.
It needs complete HKL groups per batch, which is why the loader must group by the Friedel-**pooled** id while the model merges on the Friedel-**separate** one.

## Monochromatic status: reproduces the reference

Ported to `nanobragg-prior` and scored against the June `amortized-merging` run `23953879` through that run's own chain.

| epoch | reference $R_\mathrm{free}$ / peak | port $R_\mathrm{free}$ / peak |
|---|---|---|
| 9 | 0.1710 / 8.41 | 0.1706 / 8.30 |
| 18 | 0.1689 / 10.62 | 0.1719 / 10.62 |
| 44 | 0.1745 / 14.29 | 0.1725 / 13.48 |
| 74 | 0.1718 / 14.32 | 0.1736 / 14.40 |
| 98/99 | 0.1708 / 14.88 | 0.1717 / 14.57 |

Peaks agree to 0.94--1.01$\times$, $R_\mathrm{free}$ to within 0.003, and the climb with training reproduces.
Intensities correlate with the reference at $\mathrm{CC}(\log I) = 0.998$ with no Friedel flip and matching Bijvoet magnitude.

This took a long detour.
An earlier reading had the port at $R_\mathrm{free}$ 0.1925 with peaks to 3.9 and blamed the model -- in turn the missing `scale_extra_features`, the batch grouping, the dataset choice, and a Wilson $G$ that climbs to 51.
**None of those was the cause.**
The whole deficit was the float32 `SigF` cancellation documented in `exporting.md`, and the port had been faithful from the first run.
The line-by-line source diff and the 0.998 intensity correlation were both saying so before the export was examined.

## Polychromatic: the design

The same model on Laue data, on `hewl_1118`.
Three things differ, and each is forced rather than chosen.

**The Wilson prior rate carries the spectrum.**
`PolychromaticWilsonLoss` computes $\tau = \exp(2 B s^2 - \log G(\lambda))$, so it needs a wavelength.
But $\tau_h$ is one number per reflection while $\lambda$ is a property of each observation, so the integrator passes the **group-mean wavelength** -- the same aggregation $d$ already gets.
`_wilson_tau(d, extra)` takes per-HKL extras for this; the monochromatic path passes nothing and is unchanged.

**The scale must be a Laue scale, for two independent reasons.**
`hewl_1118` is stills: `xyzcal.px.2` is $0$ for all 2,664,858 reflections, so there is no rotation frame to carry the per-image term, and it has to come from an `image_num` embedding instead.
It also has no `lp` column, which rules out `MLPScale`, `ChebyshevScale` and `SpatialChebyshevScale`, all of which divide by it.
`LaueMLPScale` takes wavelength, detector $x$/$y$, $d$ and a per-image embedding, and owns the whole scale including LP.
`lp` is now optional end to end, and the lp-requiring scales raise a message that says what to do instead of a bare `KeyError`.

**Batches must group by a pooled Friedel id, which 1118 did not have.**
`build_1118_nonanom.py` writes `metadata_merge.pt` (leaving `metadata.pt` alone) after verifying that the existing `asu_id` really is Friedel-separate: 22,949 anomalous ids over 11,488 pooled, ratio 1.998, exactly two anomalous ids per pooled group, zero inconsistent observations out of 2.66M.

A watch item: $G(\lambda)$ now appears **twice** -- in the prior rate through `polychromatic_wilson`, and in `LaueMLPScale`, which takes wavelength as an input and can learn a spectral response.
That is a gauge rather than a contradiction, the same redundancy `prior_scale` has with a learned basis.
If the spectrum runs away, pin it first: `scale_laue_spectral` with `freeze_spectrum` is the lever.

Config is `polymerge_1118.yaml`.
It uses `init_G: 5000.0` / `init_B: 30.0`, following the 1118 arms rather than the small monochromatic values, which makes it the first merging run outside `conjugate_merging` with a large Wilson init.

## Polychromatic: first numbers, and they are poor

Fifty epochs, three checkpoints scored on both column pairs.

| checkpoint | $R_\mathrm{free}$ (F) | $R_\mathrm{free}$ (I) | peak mean (F) | peak mean (I) |
|---|---|---|---|---|
| epoch 9 | 0.1897 | 0.1899 | 2.72 | 2.65 |
| epoch 24 | 0.1871 | 0.1856 | 3.21 | 3.00 |
| epoch 48 | 0.1859 | 0.1851 | 3.18 | 3.11 |
| `laue.integrate` + careless | 0.1748 | -- | 8.32 | -- |
| best `svae` ablation arm | 0.1801 | -- | 10.00 | -- |

F and I agree to 0.0015, so this is not an export defect -- the merge itself is weak.
Peak height is about a third of what the same data gives through careless, and $R_\mathrm{free}$ is 0.011 worse.
This matches the standing expectation that polychromatic merging has never worked here.

These three went through the unrestricted shell of `refine_merged.sh`, while every 1118 arm was refined in a fixed $56.3$--$1.5$ Å shell, so the comparison above is not yet shell-matched; a matched rescoring at three `phenix` seeds is running.
The gap is far too large for the shell to explain, but the exact numbers should come from the matched run.

## Polychromatic: why it fails

Four candidates were put to the data. Three are not the cause.

**Harmonics are not the cause.**
`careless poly` deconvolves them -- its `ConvolvedLikelihood` sums the predicted intensities of every harmonic on a ray before evaluating the likelihood, and `expand_harmonics` generates that family out to the resolution cutoff irrespective of the spectrum -- while we assign one Miller index per ray.
But on this beam that machinery has nothing to do: $\lambda$ spans $0.97$--$1.25$ Å, a ratio of 1.29, so a ray's second harmonic at $\lambda/2$ falls outside the band.
Only **0.707%** of observations have a second harmonic the beam can excite, against the 1.79 per observation careless adds, and careless's own output agrees: `PARTIAL` is False for all 2,664,858 rows.

**The background prior is not the cause.**
It is Gamma(1, 1), mean one count per pixel, on boxes whose background is ~10 counts per pixel and **93%** of the box total.
That mismatch cannot do anything, because the background here is a conjugate readout: $\alpha = \alpha_0 + \sum (1-r)c$, $\beta = \beta_0 + \sum m$ over 561 pixels, so the prior is worth one pixel in 561.
At $r = 0$ the posterior mean is 10.6 against the data's 10.0.

**The resolution shell is not the cause.**
Rescored in the arms' fixed $56.3$--$1.5$ Å shell at three `phenix` seeds, epoch 9 gives $R_\mathrm{free}$ 0.1890 / 0.1945 / 0.2072 and peak mean 2.6 -- the same as the unrestricted shell.

**The cause is that the spectrum is modelled twice, in two places that fight.**

`PolychromaticWilsonLoss` puts $G(\lambda)$ in the Wilson prior, and `LaueMLPScale` takes wavelength as an input.
The non-merging integrator has no scale field, so there its $G(\lambda)$ is identified -- and all seven 1118 ablation arms learned the same curve, peaked at 1.050 Å, pairwise CC of $\log G$ from 0.9996 to 1.0000.
Evaluated on equal-count wavelength deciles, that curve runs 14.8$\times$ and correlates with the model-free reference -- mean integrated intensity per decile at fixed resolution, 18.3$\times$ -- at **CC +0.942**.

The merging model's two components, on the same deciles:

| component | range over the populated band | CC($\log$) with the observed curve |
|---|---|---|
| identified $G(\lambda)$, from the integrator | 14.8$\times$ | **+0.942** |
| merging model's prior $G(\lambda)$ | 8.7$\times$ | **$-$0.716** |
| merging model's `LaueMLPScale`$(\lambda)$ | 58.8$\times$ | +0.780 |
| the product, which is what is applied | 84.1$\times$ | +0.461 |
| **careless's own per-observation `Scale`** | 8.9$\times$ | **+0.945** |

The prior went **anti-correlated with the beam** and the scale over-corrected; the net correction is 4.6$\times$ too steep and half-shaped.

careless's row is the reference reading, from its own `Scale` column joined to its input at 99.6% of 2,664,858 observations.
Wavelength explains **50.7%** of the variance of its $\log$ `Scale`, against $d$ 7.7%, $x$ 7.6%, $y$ 2.6% and image 1.6%: half of what careless's scale does is reproduce the spectrum, monotonically from 97.8 at $\lambda = 1.045$ Å to 11.0 at 1.227 Å, correlating +0.945 with the observed curve.
It carries the spectrum in one place, in the per-observation scale, and its priors module contains no wavelength at all.

(An earlier read of this join put $\lambda$ at ~8% of the variance and the shape at 4.35$\times$ monotonic.
It was taken from the 18.8% of rows that a Miller-index join matched, which is exactly the subset already in the ASU -- careless writes ASU-mapped indices while its input is P1 -- so it was a biased subsample and is retired.
The three failed joins before it each had their own cause: careless does not preserve row order, and its `image_id` is its own 0-based index rather than laue-dials' `BATCH`.)
Observations of one reflection at opposite ends of the band are therefore mis-scaled relative to each other before they are merged, which is exactly what the merged intensities show against careless's: CC(rank) 0.905 and CC($\log I$) 0.871, but **CC($I$) 0.246**, and $|\Delta_\mathrm{ano}|/\langle I \rangle$ 0.0245 against careless's 0.0239 -- anomalous differences of the right size carrying no signal.

### Why the prior should not carry the spectrum at all

$I_h$ is a property of the crystal.
Its prior cannot depend on the wavelength at which it happened to be measured, and $\tau_h$ here is built from the **group-mean** wavelength of that reflection's observations, which imprints a $\bar\lambda_h$-dependent bias on the merged intensity.
The wavelength dependence belongs entirely to the per-observation scale, which is where careless puts it: its priors module contains no wavelength at all.
On a per-observation intensity model -- the integrator -- the same $G(\lambda)$ is correct and identified, which is why that curve is trustworthy enough to pin.

### The four arms testing it

| arm | $\lambda$ in the prior | $\lambda$ in the scale | prediction |
|---|---|---|---|
| `polymerge_1118` | learned, free | free | fails, measured |
| `pmspec` | pinned to the identified curve, frozen | free | partial |
| `pmspecl` | warm-started there, free | free | drifts back |
| `pmspecnl` | pinned, frozen | **removed** | should fail badly: nothing corrects the per-observation spectrum |
| `pmmono` | none; scalar $G = 692.2$ from this dataset's Wilson fit | free | should work -- careless's arrangement |

`scale_laue_use_wavelength` is the new key that makes `pmspecnl` expressible; it defaults on, so every existing run is unchanged.
All five are scored through `refine_seed.sh` in the arms' fixed shell.

### What they measured

All five trained 50 epochs and were scored at the checkpoints that survived, one `phenix` seed each, in the arms' $56.3$--$1.5$ Å shell.

| arm | best $R_\mathrm{free}$ | peak mean | top peak | prediction held |
|---|---|---|---|---|
| `pmmono` | **0.1849** (e24) | 3.31 | 6.52 | yes -- best of the five |
| `pmperobs` | 0.1859 (e48) | **3.37** | **7.15** | yes -- second, and the best peaks |
| `pmspecl` | 0.1882 (e24) | 3.25 | 6.79 | yes -- no better than letting it drift |
| `pmspec` | 0.1917 (e48) | 3.16 | 6.28 | partial, as predicted |
| `pmspecnl` | 0.4008 (e24) | 0.58 | 2.21 | yes -- catastrophic |
| `polymerge_1118` (baseline) | 0.1934 (e48) | 2.97 | -- | -- |

Three readings.

**Removing $\lambda$ from the scale destroys the merge**, $R_\mathrm{free}$ 0.4008 against 0.1934 and peaks that go negative.
That is the strongest single confirmation that the spectrum belongs in the per-observation scale: with the prior holding the identified curve and the scale blind to $\lambda$, nothing can place an observation on the common scale, and no amount of correct prior rescues it.

**Taking the spectrum out of the prior is worth about 0.009 in $R_\mathrm{free}$** -- `pmmono` 0.1849 against the baseline's 0.1934 -- and about 0.34 in peak mean.
The diagnosis was right about the mechanism and right about the direction.

**It does not close the gap.**
careless on the same data gives 0.1748 and a peak mean of 8.32, and the best monochromatic SVAE arm gives 0.1801 / 10.00.
A peak mean of 3.3 against 8.3 is not a scaling-model difference; something upstream of the merge is still wrong, which points at the background (next section) rather than at $\lambda$.

**Evaluating the prior per observation is as good as removing it**, 0.1859 against 0.1849 with better peaks, which is the expected result if the group-mean $\bar\lambda_h$ bias was the harm: both arms remove it, one by averaging the rate over each reflection's own observations and one by having no spectrum to average.
These R-free values each carry one flag draw (about 0.008 on this data), so the ordering inside the top three is not resolved; the fixed-R-free rescoring below puts all of them on one test set.

### Why monochromatic works and polychromatic does not

The merge is $I_h = \sum_i (\sum_p r c) / \sum_i (s_i \sum_p p)$.
Monochromatic rotation data gives that estimator two protections that Laue stills remove.

**Replication at fixed $\lambda$.**
In a rotation scan every observation of $h$ is at the same wavelength, so they are near-replicates and the scale is a slowly varying, low-dimensional correction.
An error in it multiplies all observations of a reflection by nearly the same factor, and a common factor is exactly what `phenix` absorbs.
In Laue each observation of $h$ is at whatever $\lambda$ satisfies Bragg for that orientation, so one reflection's observations span the whole band, where the spectrum runs 18.3$\times$.
An error in the $\lambda$-shape no longer shifts $I_h$ by a common factor; it reweights which observations dominate, differently for every reflection.

**Friedel mates ride the same scale -- in rotation data only.**
On a still $h$ is excited at $\lambda = -2\,\mathbf{q}\cdot\mathbf{s}_0/|\mathbf{q}|^2$, so $-h$ requires the opposite sign: a different orientation and a different wavelength.
**A Friedel pair is never measured at the same wavelength.**
In mono both mates ride nearly the same scale and the error cancels in $I(+) - I(-)$; that cancellation is why mono merging reaches a 15$\sigma$ peak with a scale that is only approximately right.
In Laue the entire spectral correction enters the Bijvoet difference with nothing to cancel it.

That gives a criterion.
With $\varepsilon$ the rms fractional scale error and $n_\mathrm{eff} \approx 35$ effective observations per mate, the spurious fractional difference is $\varepsilon\sqrt{2/n_\mathrm{eff}} \approx 0.24\,\varepsilon$.
The real Bijvoet signal here is 2--4%, so **$\varepsilon$ must be $\lesssim 4\%$**.
Mono's requirement is an order of magnitude looser.

**Measured: $\varepsilon$ is 90%.**
Our scale against careless's own `Scale` column, per observation, on 2,631,788 joined rows:

| | |
|---|---|
| CC($\log$ ours, $\log$ careless) | +0.761 |
| fractional disagreement | **89.5%** rms |
| after removing a smooth trend in $\lambda$ | 0.741 |
| after removing a smooth trend in $d$ | **0.398** |
| after removing a smooth trend in $x$ / $y$ / image | 0.683 / 0.695 / 0.766 |

Half the log-variance is a smooth function of resolution -- the gauge $s_i \to s_i c(d_h)$, $I_h \to I_h/c(d_h)$, which the likelihood cannot see because $d$ is constant within a merging group.
That part is common to both mates and absorbed by `phenix`, and it is what the merged intensities show as $\langle I\rangle_\mathrm{ours}/\langle I\rangle_\mathrm{careless}$ running 12.6 at 1.85 Å to 344 at 4--40 Å, an effective $\Delta B \approx 51$ Å$^2$.
What is left after removing it is **40% per-observation scatter**, ten times the tolerance, and it does not cancel between mates.
Predicted spurious difference $0.24 \times 0.40 \approx 10\%$; measured 17% against careless, with CC($\Delta I$) $= +0.29$.

Two structures in the residual are worth recording.
It tilts across the band, $+0.25$ in $\log$ at $\lambda = 1.04$ Å to $-0.33$ at 1.22, so our scale is relatively too high at short wavelengths.
And it runs $+0.41$ to $-1.10$ across $I/\sigma$ deciles: on the brightest observations our scale is 3$\times$ below careless's.
The scale's inputs contain no intensity, so that trend arrives through $d$, which is the same component that carries half the variance.

**It also explains why careless succeeds with a scale that is *less* shaped than the truth.**
careless's `Scale` spans 8.9$\times$ where the observed curve spans 18.3$\times$: it under-corrects and lets the remainder flow into $I_h$, which is common-mode and harmless.
Ours is steeper than the truth and wrong per observation.
An under-expressive scale beats a flexible one here, which is counterintuitive until the inequality above is written down.

### The fix that follows

**1. The scale must be low-dimensional and physically factored.**
The spectrum is one global function shared by 2.66M observations and we already know it: the non-merging integrator identifies $G(\lambda)$ at CC 0.942 against the model-free curve, pairwise CC 0.9996--1.0000 across seven arms.
The stills Lorentz factor is analytic.
Writing $s = G(\lambda)\,L(\lambda,d)\,a(\mathrm{image})\,h(r)$ with $G$ a low-order Chebyshev removes the capacity that currently lets the scale absorb per-observation noise.
**`LaueSpectralScale` in `chebyshev_scale.py` is exactly this, and no poly arm has used it** -- every config sets `scale_laue_mlp: true`.
That is a config change, not new code.

**2. Restore the Friedel protection explicitly, since the geometry removed it.**
Tie $\log s$ across mates (simulation in this repo: Bijvoet attenuation 0.54 $\to$ 1.06), and switch on `centric_anchor_weight`: a centric has $I(+) = I(-)$ by symmetry, so any $\Delta I$ on a centric is pure scale error.
It is wired (`amortized_merging.py:124-125, 1042-1051`, contrary to the older note calling it dead) and set to 0.
Under `no_grad` it is also the measurement we lack -- the scale-noise floor in Bijvoet units.

**3. $\sigma$ has to carry the scale's uncertainty.**
The exported $\sigma$ conditions on $s$, $r$, $b$ and $p$ as known (`merged_mtz_writer.py:411-413`).
In mono that is nearly harmless; in Laue the scale term dominates and is heterogeneous.
Measured on the merged MTZ: our $\sigma(\Delta I)$ is **10$\times$ over-confident** overall (claimed 1.7% against a 17% error) and **33$\times$** in the brightest decile, against careless's median $|\Delta I|/\sigma = 0.675$ versus our 2.216.
A uniformly understated $\sigma$ would be invisible to `phenix`; one that is understated most where the signal is brightest is not.
The right object is the Schur complement after profiling out the nuisances, $\sigma^2_h = [J^{-1}]_{II}$.

### The scale is the defect, and the experiment that shows it

The merge is closed-form given the scale, so a trained checkpoint can be
finalised against an externally supplied scale with no retraining
(`scale_from_metadata`).  careless's own per-observation `Scale` column joins
to our observations at 99.6%, which makes it available as that external scale.

| scale pinned into our merge, everything else ours | params | $R_\mathrm{free}$ | peak mean |
|---|---|---|---|
| ours, learned (`LaueMLPScale` on $\lambda$, $x$, $y$, $d$, image) | $\sim$6k | 0.2017 | 3.35 |
| the identified $G(\lambda)$ alone | 6 | 0.2058 | 1.95 |
| careless's, smoothed to 23 parameters | 23 | 0.1872 | 2.98 |
| careless's, smoothed + per-image gray | 1015 | 0.1853 | 3.14 |
| **careless's, full** | $\sim$10k | **0.1786** | **6.17** |
| careless end to end | -- | 0.1780 | 8.64 |

Swapping only the scale closes **98% of the $R_\mathrm{free}$ gap and 53% of
the peak gap**, and F agrees with I to 0.0002, so it is not an export effect.
That is the whole first-order answer: the integration, the responsibility gate
and the merge are adequate; the scale is not.

Three readings follow, and two of them retire ideas recorded above.

**The spectrum alone is not the scale.** Pinning to the identified
$G(\lambda)$ -- the curve seven ablation arms agree on to CC 0.9996 -- is
*worse* than the learned scale, 1.95 against 3.35.  Wavelength explains only
50.7% of the variance of careless's $\log$ `Scale`, and CC($\log$ careless,
$\log G$) is 0.624.

**$R_\mathrm{free}$ and the peaks are carried by different parts of the
scale.** A smoothed careless scale keeps most of the $R_\mathrm{free}$ gain
and loses essentially all of the peak gain.  The smooth part fixes the
systematic resolution and spectral structure; something finer carries the
Bijvoet signal.

**Neither post-hoc fix helps, and that is diagnostic.**  An error model that
inflated $\sigma$ by a median 3.2$\times$, brightness-dependently, changed
$R_\mathrm{free}$ by 0.0001 and the peak mean by 0.001: $\sigma$ is not a
lever on the map here, whatever its merits for honest reporting.  The
conditional Bijvoet estimator gave 0.1992 / 3.23 at 0.04 Å strata and
0.1992 / 1.56 at 0.02 Å -- no better than the naive merge, because it cancels
only what is *constant within a stratum* and the damaging error is
per-observation.  Its centric control measures that directly: sd($\log \rho$)
= 0.34 where symmetry forces $\rho = 1$, against an acentric spread of
0.961--1.049.

### What basis the scale needs

careless's `Scale` as a regression target, held out by reflection:

| basis | params | held-out fractional error |
|---|---|---|
| constant | 1 | 168.5% |
| $G(\lambda)$ degree 6 | 7 | 103.8% |
| **$G(\lambda)$ 6 + polarisation** | **10** | **58.5%** |
| $G$ 6 + $s^2$ 6 + radius 6 + azimuth | 23 | 56.9% |
| + per-image gray | 1015 | 54.0% |
| everything at degree 12 | 1033 | 45.5% |

**Ten physics-shaped parameters match a thousand generic ones.**  Polarisation
alone takes the residual from 104% to 58%, doing the work of $s^2$ + radius +
azimuth together -- which it should, since $f_P$ varies with both $2\theta$ and
azimuth, so a generic radial basis was partly standing in for it.  That
efficiency is the point: capacity is what does the damage, because a factor the
scale can represent per (reflection, Friedel sign) lies in the gauge of the
likelihood and can manufacture or absorb an anomalous difference.

Three facts about our code follow.

**Polarisation is unmodelled in every arm ever run** (`scale_polarization`
appears in no poly merging config) and it is the largest missing term:
$P = [1 + \cos^2 2\theta - \tau\cos 2\phi \sin^2 2\theta]/2$ swings
**2.1$\times$** with azimuth at 1.5 Å, against the $\sim$4% a Bijvoet signal
tolerates, and Friedel mates sit at different azimuths by construction.
`chebyshev_scale.py:762` adds $\log f_P$ where $f_P = 1/P$ is the *correction*,
so the azimuthal dependence is inverted.

**The Lorentz $d^2$ is a gauge of the likelihood and must still be fixed in the scale.**
$\lambda^4/(2\sin^2\theta) = 2d^2\lambda^2$: a $\lambda^2$ that the spectrum absorbs, times a $d^2$ that is constant within a reflection.
The likelihood cannot separate the $d^2$ from $I_h$; only the Wilson prior can, and its mean $G\exp(-B/2d^2)$ is linear in $1/d^2$ in the log, while $2\ln d$ is not.
So with $d$ a free input to the scale nothing determines the factor, and where training leaves it is where the merged intensity carries it.
Phenix's overall scale and $B$ absorb only the part linear in $1/d^2$; the rest stays in the exported $I$.
The Wilson prior is over $|F_h|^2$, the observation with every measurement factor removed, so the Lorentz factor belongs in the scale and $\epsilon$ in the prior.
An earlier version of this paragraph said the factor "need not be applied at all"; that holds for the likelihood only.

Measured:

- DHFR sim, `scale_known_lorentz_d2` (below, "Lorentz $d^2$ and the spectrum's representation"): fitted $B$ 16.5 to 2.0 Å², CC I against truth 0.488 to 0.898, mean peak 2.32 to 2.92, R-free unchanged.
- hewl_1118 `_enc` (poly_66452301): over 1.8-3.4 Å the merged $I/|F_\mathrm{calc}|^2$, its line in $1/d^2$ removed, goes as $d^{1.99}$ (`fig_resolution_curve.py`).
- The same run's rb export with `--merged-rb-lorentz-d2` ($J/(s\,d^2)$): R-free F/I 0.1801/0.1819 to 0.1642/0.1646, mean anomalous peak 7.02 to 9.37, iodine 10.41 to 15.15. careless's scale on the same $J$ gives 0.1701, 9.12, 15.73.
- $J/(s\,d^2)$ merged from five trained runs (`swap_iobs/lorentz_arms`, F refinement): R-free 0.1647-0.1675 against 0.1718-0.1807, mean peak 8.10-9.83 against 5.05-8.85. Part of the run-to-run spread in peaks was this factor.
- `svae_merging_lorentz_d2` fixes it during training: $\log s = 2\ln d + \mathrm{MLP}(\lambda, x, y) + $ per-image offset, $d$ removed from the MLP.

`chebyshev_scale.py`'s `LaueSpectralScale(lorentz=True)` uses $\sin^2 2\theta$, which is wrong in form and direction; it has never been enabled.

**A free radial term makes the spectrum unidentifiable.** On a still
$\lambda = 2d\sin\theta(r)$, so $\{f(\lambda)\} \oplus \{g(r)\} \oplus \{c(d)\}$
is degenerate: a realistic peaked $G$ is 73% explained by $\{g(r) + c(d)\}$.
`LaueSpectralScale`'s residual MLP on $[x, y, d]$ is therefore the mechanism by
which a learned spectrum stalls near a constant, and `LaueMLPScale` has the
same freedom by construction.

### The scale that follows

$$\log s_i = \log G(\lambda_i) + \log P(2\theta_i, \phi_i; \tau) + K(\mathrm{image}) - 2B(\mathrm{image})s_i^2 + \sum_{lm} c_{lm}\left[Y_{lm}(\hat s_{0,c}) + Y_{lm}(\hat s_{1,c})\right]$$

with $G$ a Chebyshev of degree 6--8 under a $k^4$ roughness penalty, $\tau$ the
one free polarisation parameter, the per-image terms smooth in the goniometer
angle, and absorption in crystal-frame real spherical harmonics to $l = 4$
under the $l(l+1)$ restraint `PhysicalScale.restraint_penalty` already
implements.  About 45 parameters, and nothing free in position or resolution.

The crystal frame comes from the geometry rather than from a file:
`imported_HEWL_anom_0999.expt` gives `oscillation` 0, 1, 2, ... and
`rotation_axis` $[0,1,0]$, so the 1118 series is a **1° per image rotation scan
about lab $+y$** that `laue.sequence_to_stills` split into stills.  The
crystal-frame directions are therefore $R_y(-\phi_j)\hat s$ with
$\phi_j = j°$, and a complete real-SH basis is closed under rotation, so the
unknown constant orientation does not matter.

It is fitted without retraining by the conditional Poisson likelihood
(`scripts/fit_physical_scale.py`): with $\mu_i = e_i e^{\eta_i} I_h$,
conditioning on each reflection's total signal removes $I_h$ exactly, leaving a
concave objective whose Hessian is a sum of per-reflection multinomial
covariances.  It is `stratified_bijvoet.py`'s construction generalised from one
parameter to the whole scale, and it carries no incidental-parameter bias --
per-observation scales are incidental parameters in the Neyman--Scott sense.
The test that matters is the leak test: plant $\log\rho = \pm 0.03$, refit, and
recover it to 0.01, which shows the scale cannot absorb the signal it exists to
preserve.

### Two fixes that need no retraining

The merge is closed-form given the scale, so both of these are finalise-and-export changes.
Both default off.

**An error model for the exported $\sigma$** (`merge_error_model`).
The merge is Poisson--Gamma conjugate, so $\alpha/\beta^2$ is a counting variance.
What the data show is $\mathrm{Var}(S_i) = \mu_i + \varepsilon^2\mu_i^2$, the second term being per-observation multiplicative scatter -- the scale's own error, and anything else that multiplies one observation.
Ignoring it understates $\sigma$ by $\sqrt{1 + \varepsilon^2 N_h/n_{\mathrm{eff}}}$, which *grows with brightness*: measured here as 10$\times$ overall, 33$\times$ in the brightest decile, at a fitted slope of **1.11** against $I/\sigma$ where a uniform mis-scaling would give 0.
`phenix` weights by $1/\sigma^2$, so the least reliable differences carried the most weight.

$\varepsilon^2$ is the method of moments on the Pearson sum, pooled over a resolution shell's symmetry equivalents -- AIMLESS's `SDadd` (Evans 2006), DIALS's error model (Beilsten-Edmands 2020), `cctbx.xfel`'s `ev11` (Brewster 2019, whose title is *SAD phasing of XFEL data depends critically on the error model*).
careless gets the same term for free because its scale is stochastic (`Normal(loc, softplus+eps)`, no KL); ours is deterministic.
Since $\mu_i = E_i I_h$, the Pearson sum follows from three cross-sums the finalise pass can accumulate, so no second pass is needed.
The inflation is applied as $\alpha/(1+\phi)$, $\beta/(1+\phi)$: the posterior mean is held exactly and the variance multiplied by $1+\phi$.
That is the device the parent's `merge_overdispersion` branch uses -- and which this model's merge never reaches, so until now the SVAE export had **no** dispersion term at all.

**A conditional estimator of the Bijvoet ratio** (`scripts/stratified_bijvoet.py`, fed by `merge_dump_terms`).
Tying $\log s$ across Friedel mates is the monochromatic guardrail and it is *false* here: mates are measured at different wavelengths, so their true scales differ by up to the spectrum's $18\times$.
What survives is conditioning.
Within a stratum of (reflection, wavelength bin),

$$S_- \mid S_+ + S_- \;\sim\; \mathrm{Binomial}\!\left(T,\; \frac{\rho E_-}{E_+ + \rho E_-}\right),$$

so every stratum-constant factor -- $I_h$, the spectrum's error, the gauge $c(d)$, the Wilson prior -- cancels exactly, and the conditional likelihood identifies $\rho = I(-)/I(+)$ and nothing else.
This is Mantel--Haenszel and conditional Poisson (Andersen 1970; Hausman, Hall & Griliches 1984), which Lancaster (2000) notes is free of incidental-parameter bias -- and per-observation scales *are* incidental parameters in the Neyman--Scott sense, since their number grows with the data.
A stratum holding one mate has $E = 0$ on the other side and drops out by itself, so the common-support restriction is automatic rather than imposed.

Feasibility was the one thing that could have killed it, and it measures well: at 0.02 Å bins **95.6%** of strata hold both mates, covering **99.3%** of observations, about 1.03M observations of paired information.
Narrower bins cancel more and keep less: 86.0% / 95.6% at 0.01 Å, 98.7% / 99.9% at 0.04 Å.
The tests show $\rho$ recovered to 0.01 through a nuisance of 0.8 in log, exact invariance to rescaling any stratum, and the naive ratio of scale-weighted sums erring three times as much under a realistic imbalance in how the mates populate the band.

The centric reflections are the instrument that comes with it: $I(+) = I(-)$ by symmetry, so any $\rho \neq 1$ on a centric is pure scale error, which is the scale-noise floor in Bijvoet units -- the TOF-neutron practice of calibrating against a known-zero standard.

### The physical scale was fitted, and it failed -- informatively

`scripts/fit_physical_scale.py` fitted the factorisation above to our own data
by conditional Poisson likelihood, and the result was *worse* than the learned
MLP:

| scale | $R_\mathrm{free}$ | peak mean |
|---|---|---|
| learned `LaueMLPScale` | 0.2017 | 3.35 |
| fitted physical scale, 45 parameters | 0.2054 (F) / 0.2062 (I) | 2.25 |
| identified $G(\lambda)$ alone | 0.2058 | 1.95 |
| careless's, full | 0.1786 | 6.17 |

The diagnosis is in the fitted parameters, not the score.
The fit recovered the **right spectrum shape** -- CC($\log$) $= +0.9404$ against
the curve the non-merging integrator identifies -- and the right polarisation
plane ($\tau = 1.00$ at $0.0°$ from detector $+x$, which is what a horizontally
polarising source should give), with absorption the second-largest term
(1.83$\times$).
What it got wrong is the spectrum's *amplitude*: 72$\times$ where the truth is
18.3$\times$, and $18.3^{1.47} = 72$, so the fitted $\log$ spectrum is exactly
1.47 times the true one.

Correct shape with a power-law inflated amplitude is the signature of a
brightness-dependent distortion of the input counts, and that points at the
gate (next section).
Two competing explanations were tested and retired: the profile mass is flat
across the band (0.9988--1.0000, so the base exposure carries no $\lambda$
information), and correcting the polarisation azimuth to the beam centre and
scanning the polarisation plane changed the spectrum not at all (72.27$\times$
$\to$ 72.21$\times$).

### The responsibility gate is the exact E-step only by coincidence

A Poisson count whose rate is a sum splits Binomially, so the signal's share of
a pixel is $r = sIp/(sIp + b)$ -- and `sigmoid(log p + g)`, which is what the
model computes, equals that **exactly** when $g = \log(sI/b)$.
The parameterisation is the E-step.
But $g$ comes from an encoder reading the shoebox alone: it cannot know $s_i$,
$I_h$ (a quantity aggregating ~116 observations across many images) or $b_i$,
and nothing in the objective holds it to that value.

Measured against the non-merging SVAE integrator on the same pixels, in count
units, with no scale anywhere in the comparison:

| laue-dials $I/\sigma$ | CC($\log$) vs integrator | ratio |
|---|---|---|
| 0.00--0.44 | +0.336 | **0.455** |
| 0.44--0.83 | +0.401 | 0.428 |
| 0.83--1.27 | +0.538 | 0.488 |
| 1.27--1.82 | +0.686 | 1.183 |
| 1.82--2.58 | +0.757 | 1.490 |
| 3.69--5.43 | +0.895 | 1.219 |
| 8.55--16.12 | +0.976 | 1.099 |
| 16.12--729 | **+0.999** | **1.026** |

The gate is essentially exact where it can be checked and wrong in **both
directions** as background takes over: it keeps 45% of the signal below
$I/\sigma$ 0.5 and 149% near 2.
By wavelength the ratio is flat (1.094--1.128), so the split is not spectrally
biased in itself.

Two consequences, and they are different in kind.

**For the anomalous signal, nothing.** The error is a function of brightness,
and Friedel mates have nearly identical brightness, so it is common-mode and
cancels in $I(+) - I(-)$.
Peaks are the scale's business.

**For the scale, everything.** Brightness *within* a reflection tracks the
spectrum across 18.3$\times$, so a brightness-dependent gate error is
wavelength-shaped -- which is the shape the scale exists to learn.
Across the SNR range where the gate is wrong, the attributed signal behaves
roughly like $S \propto I^{1.7}$, which raises the apparent spectrum to a
power; the fit returned 1.47.
**So the scale cannot be fitted from counts this gate produced**, and the two
are entangled exactly as the prior and the scale were.

`gate_em_iters` replaces the amortized gate with a solve for the fixed point
the E-step defines, which turns the coincidence into an identity.
It defaults to 0.
The prediction to check: with the gate corrected, the refitted spectrum should
fall from 72$\times$ toward 18.3$\times$, and the counts ratio above should
flatten toward 1.

#### Why this is not the same math as the SVAE integrator

The obvious objection is that the SVAE *integrator* uses the same construction
and works well, so the merger should too.
It is not the same construction, in two ways that both matter here.

The integrator's responsibility is a free per-pixel head: `svae_integrator.py`
builds `nn.Linear(encoder_out, n_pixels)` and takes
$g = \sigma(\text{head}(x))$ directly, so it has $P$ degrees of freedom per
observation and never multiplies the profile logits at all.
The merger adds **one scalar** to shared profile logits.
The merger is the more constrained model, not the looser one.

More importantly, the two models' errors have different fates.
The integrator emits a per-observation intensity, and whatever its split gets
wrong is a multiplicative error on that one number -- which the downstream
scaler (careless, with ~10k parameters of freedom in $\lambda$, position and
image) is free to absorb.
The merger has no downstream scaler: *its* scale is fitted from the gate's own
counts, in the same optimisation.
So in the integrator a gate error is absorbed by someone else's nuisance
parameters, and in the merger it becomes the nuisance parameter -- landing
exactly where it does the most damage, because on stills Friedel mates never
share a wavelength and scale error does not cancel in $I(+) - I(-)$.

That is also the answer to "we can reconstruct the intensities with the merging
model": we can, and they are not flat.
The implied per-observation intensity $S_i / E_i$ carries an **18$\times$
$\lambda$-dependent bias** (0.211 at $\lambda = 1.04$ to 3.823 at 1.23),
matching the 18.3$\times$ spectrum, where the integrator over the same
observations is spectrally flat (1.505 to 1.436, a 1.12$\times$ swing).

#### Solving the fixed point, and three ways to get it wrong

The first attempt at `gate_em_iters` trained an arm to $R_\mathrm{free}$
**0.3926** against the amortized gate's 0.2017 -- a collapse, not a
regression.
Three separate defects, all in nine lines:

1. **The background's units.** $q(b)$'s rate is $b_0 + P_i$, so its mean is
   already counts *per pixel* -- the quantity the ELBO adds to $sIp$.
   Dividing by $P_i$ again made the background ~1300$\times$ too small, drove
   $r \to 1$ and merged the whole shoebox as signal: at 95% background, a
   ~20$\times$ intensity inflation.
2. **The iteration was far too short to matter.** The EM map's derivative in
   $\log I_h$ is $K = V_h/\alpha_h$ with $V_h = \sum_p c\,r(1-r)$, and at
   95% background it sits just under 1 -- a step moves $I_h$ by about 1.5%, so
   `gate_em_iters: 2` was within a percent of a no-op even once the units were
   right.
   The implicit-function correction $(1-K)^{-1}$ fixes that, and it is the same
   $1/(1-K)$ `ConjugateMergingIntegrator._conjugate_em_merged` has always
   applied.
3. **The correction has to be taken in $\log I_h$.** The linear-space
   derivative $V_h/(I_h\beta_h)$ is not bounded by 1 below the root, so
   accelerating by it converges to a *different answer for every start* -- 603
   from a gate biased $+1$ in log-odds, 178 from $-1$, against a truth of 300.
   In $\log I_h$ the derivative is $V_h/\alpha_h$, which is provably inside
   $(0,1)$ because $r(1-r) < r$ makes $V_h < S_h \le \alpha_h$.

And one more that is conceptual rather than numerical: $b_i$ was held at the
amortized gate's estimate while $I_h$ was solved for.
The two are one joint fixed point, so freezing one hands the solve back the
bias it exists to remove -- an over-attributing gate leaves $b$ too small, and
the solve inherits it.
With both re-estimated, five starting gates spanning 400$\times$ in implied
intensity converge to the same answer, and 20 iterations cover the range a
trained gate produces.

The converged solve sits ~5% above the split evaluated at the true $I$ and $b$
on synthetic data.
That residue is the incidental-parameter bias of estimating $b_i$ per
observation from the same pixels, it shrinks with the pixel count (1323 on
hewl_1118 against 100 in the test), and it is 25$\times$ smaller than the
inflation the units bug caused.

One consequence worth stating plainly: the solve is start-independent by
construction, so it **detaches the gate**, and the gate is the only consumer of
the `k_i` encoder -- 15.7% of this model's 0.64 M parameters.
With `gate_em_iters` on, that encoder gets no gradient and its forward is
wasted work.
Either drop it from the config or train it to predict $\log(s I_h / b)$, which
would warm the start and cut the iteration count.

#### What the solve cannot fix: the pedestal in $S_i$

The exact split is not the same thing as a clean signal measurement, and the
difference is large on Laue data.
$S_i = \sum_p r_p c_p$ attributes a fraction of *every* pixel's count, so
background counts enter with weight $r_p$:

$$\mathbb{E}[S_i] = s_i I_h \sum_p r_p p_p + b_i \sum_p r_p,$$

and the second term is a pedestal that is nearly common inside a reflection.
Measured on synthetic shoeboxes at the solve's own fixed point, it is **58% of
$S_i$ at 33% background, 93% at 95%, and 98.5% at 99%** -- so at hewl_1118's
96.6% almost all of $S_i$ is pedestal.

That matters because `fit_physical_scale.py` treats $S_i$ as a Poisson count
with mean $e_i s_i I_h$, and an additive pedestal dilutes exactly the
multiplicative pattern the fit is reading.
With a known per-observation tilt in the true scale and a model scale that is
flat, the tilt recovered from $S_i$ is attenuated roughly by the signal
fraction -- 0.011 against a true 0.5 at 93% background -- and subtracting the
pedestal restores it to 0.521.

Two things follow.
The attenuation runs the *opposite* way from the 1.47-power inflation measured
on real data, so the two defects are distinct and were not cancelling: the
gate's brightness-dependent error inflates, the pedestal flattens.
And the solve makes the pedestal *larger*, not smaller, because a correct $r$
is bigger than the profile-weighted one the untrained gate produces -- which is
why the recovered tilt is worse after solving (0.011) than before (0.035).

The fix is not another iteration count.
Either the dump carries the pedestal $b_i \sum_p r_p$ and the fit takes it as a
known offset, or the dump carries a background-subtracted estimate
$\sum_p r_p (c_p - b_i)$ with exposure $s_i \sum_p r_p p_p$, which is what
careless effectively receives from DIALS and is pedestal-free by construction.
The second is better specified; the first keeps the conditional likelihood's
exact profiling-out of $I_h$, which an additive offset destroys.
The second is implemented: the dump now carries both.

#### And underneath both of those: the background is free per observation

Measuring the pedestal led somewhere more important.
Put a known per-observation tilt $s_i = e^{\,a x_i}$ into the truth, leave the
model's scale flat, and ask what a conditional fit could recover from each
candidate signal estimate -- the within-reflection regression of
$\log(S/E)$ on $x$, which is the only information such a fit uses:

| what the fit reads | recovered, of a true 0.5 |
|---|---|
| $S_i / E_i$, as dumped before | 0.011 |
| pedestal-free $\tilde S_i / \tilde e_i$ | 0.162 |
| pedestal-free, **background held at the truth** | **0.544** |

So removing the pedestal buys a factor of 15, and it still leaves two thirds of
the relative scale information on the floor.
What takes it is $b_i$: one free nuisance parameter per observation, fitted
from the same pixels as the signal, under a prior worth one pixel in 561.
A per-observation multiplicative error has a per-observation parameter waiting
to absorb it, and at 96.6% background that parameter has roughly 28 times the
leverage of the signal it competes with.

The loss is **structural, not a small-sample effect**: holding the background
*share* fixed at 96.6% and growing the shoebox, the recovered fraction is 0.31
at 100 pixels and 0.32 at 1323, and across background shares from 0 to 99% it
only moves between 0.32 and 0.67.
More pixels do not help because what matters is the background's share of the
counts, not how many pixels carry it.

This is the cleanest account yet of why our scale cannot be learned while
careless's can, and it is not about the scale's parameterisation at all.
DIALS fits the background from the shoebox's background region *before* any
scaling, so by the time careless fits a scale there is no background freedom
left to absorb anything -- its 10k parameters are fitted against numbers whose
background is already pinned.
We infer $b_i$ jointly with the signal and then ask a scale to explain what is
left.

It also predicts the arm in flight: solving the split will make the merged
$I_h$ more nearly right, but it will **not** recover the scale, because the
sink is the background's freedom rather than the gate's ignorance.
If the refitted spectrum still comes back inflated, that is the reason, and the
next change is to the background rather than to the scale:

- estimate $b_i$ from the background region only, as DIALS does, instead of
  jointly with the signal;
- or replace the per-observation background with a smooth model over the
  detector and the image, a few parameters where there are now 2.66M;
- or keep it per-observation under a prior strong enough to matter, which the
  per-resolution-bin Gamma currently is not.

The first is the one careless effectively relies on.

**One real-data proxy, and it does not confirm the effect.**
We cannot see a true background, but laue-dials' is fitted from the background
region rather than jointly with the signal, so its disagreement with ours is a
proxy for what ours absorbed.
Regressing $\log(\text{our BG} / \text{laue-dials' BG})$ on wavelength
*within* each reflection, on 2,663,932 observations of 22,196 reflections with
at least 8 each, gives a slope of $+0.109$ per Å -- a **3.1% swing** across the
0.280 Å band, with decile medians spanning only 0.003 in log.
That is at the $\lesssim 4\%$ the Bijvoet signal tolerates, not the 89.5% the
scale disagreement is.

Both backgrounds do trend with $\lambda$ inside a reflection, and in the same
direction: ours $-0.112$ per Å, laue-dials' $-0.221$.
So the physical background really does vary with wavelength within a reflection
-- unsurprising, since $\lambda$ tracks $2\theta$ and so detector position --
and ours captures about half of that trend.
The 3.1% residual is that shortfall, which is worth fixing but is not a
scale-sized effect.

The proxy is weak where it matters, though, and in a way worth stating: that
MTZ is the **non-merging integrator's**, and that model has no scale field and
no shared $I_h$.
Its background has nothing to absorb, because there is no per-observation
multiplicative nuisance competing with it -- which is exactly why the
integrator's output works downstream.
The synthetic result is about the merging model's *joint* fit of
$(\text{scale}, I_h, b_i)$, and testing it on real data needs the merging
model's own per-observation background, which the merged export does not carry.
Until that is measured, the mechanism is established in simulation and
unconfirmed on data.

#### The arm: making the inference exact made the answer worse

| arm | $R_\mathrm{free}$ (F) | (I) | peak mean |
|---|---|---|---|
| **`pmmono`, amortized gate, e24** | **0.2017** | -- | **3.35** |
| solved split, e9 | 0.3085 | 0.3079 | 2.12 |
| solved split, **e24** | **0.3029** | 0.3033 | **2.92** |
| solved split, e49 | 0.3062 | 0.3045 | 2.91 |
| the buggy first attempt, e24 | 0.3926 | 0.3892 | 0.70 |

Every check that would make this an artifact passes: F and I agree to 0.0004
at each epoch, the reflection count is the same 11,488, the held-out set is the
same 2,066, and e24 to e49 is flat, so it is converged rather than
undertrained.
Fixing the bug was worth 0.09 in $R_\mathrm{free}$ and 4$\times$ in peak
height over the buggy run, and the correct E-step still loses 0.10 to the gate
it replaced.

The trained scale also got **worse**: 112.1% rms disagreement with careless's
against the amortized baseline's 89.5%, at CC($\log$) $+0.6665$ against
$+0.761$.
Which direction carries the residual is unchanged -- removing a smooth trend in
$d$ takes the rms from 0.902 to 0.720, the same gauge as before.

**Why exactness cost us.** The amortized gate was a free per-observation
parameter, and its freedom was doing work: it could absorb scale error before
that error reached the merged intensities.
Solving the split removes it, since $r$ becomes a deterministic function of the
scale, $I_h$ and $b$ -- so scale error now propagates straight into $I_h$.
That is the background finding seen from the other side.
This model carries several per-observation absorbers, the gate and $b_i$ among
them, and removing one while the scale is still wrong exposes the intensities
instead of fixing the scale.

So the entanglement prediction is **refuted in the direction it was posed**.
The gate's error is real and the measurements of it stand, but correcting it is
not a route to a better scale: the scale has to be right first, and only then
is an exact split an improvement rather than a liability.
**The control settles it.** Pinning careless's own per-observation `Scale` onto
the solved-split checkpoints -- the configuration that gives 0.1786 / 6.17 on
the amortized-gate checkpoint -- gives 0.3195 / 1.57 at e24 (0.3221 / 1.59 on
I) and 0.3232 / 1.46 at e49.
So the solved-split model sits at 0.30--0.32 whichever scale it is given,
while the amortized model spans 0.2017 on its own scale to 0.1786 on
careless's.
The regression is the split, not the scale, and `gate_em_iters` stays at its
default of 0.

One caveat on that reading, in fairness to the method: with the key on, the
split consumes the scale, so a pinned scale changes the attribution as well as
the merge -- it is not the clean swap it is on the amortized model, whose gate
is a function of the shoebox alone.
The global level is still gauge (the solve is invariant to rescaling $s$,
because $I_h$ compensates), so a normalisation mismatch cannot explain it, but
the shape of careless's scale now reaches the attribution too.
What is not in doubt is the conclusion, since the arm loses the same 0.10
under its own scale as under careless's.

The theory was right as a description and wrong as a prescription.
The gate is not the exact E-step, the measurements of how far off it is stand,
and making it exact is nonetheless a loss -- because in a model whose scale is
wrong, a free per-observation parameter is load-bearing.

#### The background control, on simulated data where the truth is known

`bg_from_metadata` pinned at the simulator's own `true_bg`, against the same
arm with `b_i` free, both at epoch 5 of the same data:

| | `b_i` free | `b` pinned (oracle) |
|---|---|---|
| $\epsilon$ = rms$(\log \hat s - \log s)$, gauge removed | 8.3% | **6.2%** |
| spectrum CC / slope | $+0.983$ / $1.062$ | $+0.982$ / $1.006$ |
| polarisation CC | $-0.130$ | $-0.129$ |
| absorption CC | $+0.157$ | $+0.165$ |
| $I_h$ CC / slope | $+0.9975$ / $1.358$ | $+0.9975$ / $1.086$ |
| Bijvoet slope / CC | $1.370$ / $+0.945$ | $1.106$ / $+0.868$ |

**The background is a sink, but a modest one.**
Pinning it cuts $\epsilon$ by a quarter, not the 3.4$\times$ the isolated
estimator predicted -- so in the full model, where the profile and the merged
intensity are also being fitted, $b_i$ accounts for about a quarter of the
scale error rather than two thirds of it.
The isolated measurement was right about the direction and overstated the
magnitude, because it held everything else fixed.

**And it reproduces the gate's lesson exactly.**
The Bijvoet correlation got *worse*, $+0.945$ to $+0.868$, while the scale got
better.
Removing an absorber improves the scale's fidelity and exposes the merged
intensities to the scale's remaining misspecification -- the same trade the
solved split made on real data, in the same direction, for the same reason.
Two independent nuisances, two experiments, one conclusion: **nuisance freedom
is not the lever; the scale's missing physics is.**

The $I_h$ slope moving $1.358 \to 1.086$ should not be read as an improvement
in the intensities themselves: only the product $s I_h$ is identified, so an
overall level is gauge, and phenix rescales $F$ regardless.
The CC is unchanged at $+0.9975$, which is the honest statement.

What the term table says to do next is unambiguous, and it is all missing
physics rather than missing freedom: polarisation is absent from this arm and
its generic capacity *anti*-correlates with the truth at $-0.130$; absorption
is recovered at $+0.165$ because it lives in the crystal frame; decay and the
per-image gray are not recovered at all ($+0.004$, $+0.060$).
Only the spectrum, where wavelength gives it enough signal to survive, comes
back right.

### The background was the next candidate, and it is not the cause

careless starts from integrated intensities with DIALS's background already subtracted; we start from pixels and have to infer it, and at this background level an error enters $I_h$ amplified by the pixel count.
Both files carry a `BG` column on the same 2,664,858 observations -- ours is the model's posterior mean, laue-dials' is its own estimate -- and our MTZ is written from the same reflection table in the same order, so the join is positional and was verified before anything was read off it: `xcal`, `ycal` and `wavelength` agree row for row to 0.000e+00.

Our background agrees with laue-dials' to **0.5%**: median ratio 1.0053, IQR/median 0.0203, CC($\log$ BG) 0.663 on 2,664,857 usable rows.
What matters for the merge is whether the disagreement has structure:

| deciles of | span of (laue-dials BG)/(ours) |
|---|---|
| wavelength | **0.9993$\times$** |
| resolution | 1.0203$\times$ |
| laue-dials $I/\sigma$ | 1.0412$\times$, all of it in the brightest decile (1.0498) |

The wavelength dependence is **flat to 0.07%**, so the background cannot be what breaks polychromatic merging -- the thing that breaks it is $\lambda$-dependent by construction.
The trends that do exist are small, and the $I/\sigma$ one has the expected sign: a bright peak leaks into a box background estimate differently than into one inferred jointly with the profile, and laue-dials' is the higher of the two exactly where the peak is brightest, which is the same direction as our intensities running 1.28$\times$ theirs (CC 0.9915).

So a per-observation background prior from laue-dials' `BG` is **not** the next arm.
What is left, and what the 1.28$\times$ points at, is the intensity estimator itself -- the full-box total against a profile fit -- and its $\sigma$, which is where the 360-frame work already located the defect.

## Open arms

Each is one change against the reproduced monochromatic baseline, so each is interpretable on its own.

**ResNetScale.**
`MLPScale` reduces detector $x$, $y$ to a radius, and a Friedel pair sits at the same radius -- so nothing in that scale separates $h$ from $-h$ within an image, which is why the reference config bolted on the `s1` columns.
`ResNetScale` (ported from `amortized-integrator-la` `7f448da`) takes $x$, $y$ directly and `lp` as a feature rather than a divisor.
Measured on two observations with identical frame, $d$, `lp` and radius, 90° apart in azimuth: `MLPScale` gives a difference of exactly $0$, `ResNetScale` separates them, and `MLPScale` with differing `s1` columns also separates them.
So the two routes are equivalent in capability; ResNetScale gets it from the geometry with two fewer inputs and no extra metadata.

**smoothness_weight.**
A mean-squared finite-difference penalty on the decoder basis $W$, reshaped onto the shoebox grid.
The reference used 0.02; this branch had dropped the term.
Re-added from the reference's `base.py`: off is exactly zero, on makes a rough basis cost about 1,900$\times$ a smooth one.

**Frozen $G$.**
Our $G$ ran $0.69 \to 51.3$ and was still climbing at epoch 99, while the run's best $R_\mathrm{free}$ was epoch 9.
`learn_G: false` at the reference's init isolates that.
Note that both the degradation and the runaway were measured *before* the export fix, so this now tests a trajectory already known to be correct rather than explaining a deficit.

**Per-pixel signal gate.**
The architecture diagram draws the signal encoder emitting a per-pixel map; every commit on the reference branch emits one scalar per observation (`nn.Linear(d, 1)`), so the responsibility's *shape* comes entirely from the profile and only its level is learned.
Implemented as `responsibility_per_pixel`, default off.
This was never the lost code -- it is a change the diagram proposes and no run has ever made.

## Large Wilson G/B init

No `svae_merging` run has ever used one; all use $G = 0.6931$, $B = 3.0486$.
The two that did are `conjugate_merging`: `conjmerge_g` ($G = 3781.8$, $B = 7.5$, learnable) and `conjmerge_fz` ($G = 6505$, $B = 21.5$, frozen).
Everything recorded for them went through the broken export, so the old numbers are void.
Re-exported with the fixed writer and scored through the reference chain, they are the best $R_\mathrm{free}$ this project has produced on 9b7c:

| run | epoch | $R_\mathrm{free}$ (F) | $R_\mathrm{free}$ (I) | peak mean | top two peaks |
|---|---|---|---|---|---|
| `conjmerge_fz` | 38 | **0.1615** | 0.1618 | 10.08 | 22.61, 20.53 |
| `conjmerge_g` | 29 | 0.1675 | 0.1666 | 10.59 | 22.59, 19.74 |
| `svae_merging` + smoothness | 99 | 0.1718 | 0.1723 | **15.08** | -- |
| reference run 23953879 | 98 | 0.1708 | -- | 14.88 | -- |

F and I agree to 0.0009, so the export is clean.

The trade is sharp and reproducible: the large-init conjugate runs give $R_\mathrm{free}$ 0.010 better than anything else here while giving up a third of the anomalous peak height, and the top two sites are *higher* than the SVAE's even though the mean is lower.
A large $G$ with a small learned scale puts the overall scale in the Wilson prior; a small $G$ with a learned ResNet scale puts it in the scale.
Which is preferable depends on the target: $R_\mathrm{free}$ for structure, peak height for anomalous work.
### The combination was tried, and it does nothing

`svae_merging` with $G = 6505$, $B = 21.5$, learnable and pinned, 100 epochs each:

| arm | epoch | $R_\mathrm{free}$ (F) | $R_\mathrm{free}$ (I) | peak mean | top two peaks |
|---|---|---|---|---|---|
| `gblearn` (learnable) | 44 | 0.1717 | 0.1720 | 14.36 | 30.46, 27.42 |
| `gblearn` | 98 | 0.1728 | 0.1731 | 14.91 | 31.14, 28.80 |
| `gbpin` (frozen) | 44 | 0.1718 | 0.1724 | 14.38 | 30.68, 28.59 |
| `gbpin` | 98 | 0.1735 | 0.1741 | 14.93 | 31.76, 27.66 |

Both land on the unmodified SVAE -- 0.1718 / 15.08 -- at every epoch, and neither picks up the conjugate runs' 0.1615 nor loses their peak height.
Pinned and learnable agree to 0.0009 throughout, and the learnable $G$ moved 6505 $\to$ 6520 in 37 epochs where June's rose 0.69 $\to$ 51.3 and was still climbing at 99.
So $G$/$B$ is a **gauge direction** for this model: the ResNet scale already owns the overall scale, and the prior's scale is unidentified against it.
The $R_\mathrm{free}$-for-peak-height trade therefore belongs to the conjugate merger's architecture, not to the Wilson scale it was initialised with, and it cannot be had by initialisation.
F and I agree to 0.0003 across all eight refinements, so the export is clean.

## Polychromatic on the DHFR simulation (December 2026)

The same model on the datsimx DHFR row mos005 (mosaic spread 0.05°, 7LVC, 225,098 observations, 36,061 Friedel-separate reflections, 6.2 observations per reflection), where the true |F| (`truth/ground_truth.mtz`), the true per-observation intensity (`truth/truth_reflections.csv`) and the spectrum (`e080_2.lam`) are known.
Every arm trains 60 epochs from `configs/sim_truth/mos005_m0_default_svae_merging*.yaml` on the shoeboxes of geom_both, with geom_both's geometric profile, and is scored by `run_pipeline.py --merged-model` (refined to 1.70 Å, the pinned flags' limit, on both F and I with `reference_data/sim_7lvc_refine_pass{1,2}_fixedfree[_I].eff`) and against the truth by `score_merged_vs_truth.py`.
One training per arm: R-free differences below about 0.008 are not resolved.

### What the true scale contains

`scripts/sim_truth/true_scale_decomposition.py` computes each observation's true scale $s_i = I_{\mathrm{true},i}/|F_\mathrm{true}(h_i)|^2$ and regresses $\log s$ on physical terms with free exponents.
With each reflection's mean removed (`--within-reflection`), the part a merging scale must explain (sd 1.076):

| term added | rms of $\log s$ left | exponent |
|---|---|---|
| spectrum $S(\lambda)$ | 0.323 | 1.04 |
| + polarisation (Kahn, fraction 0.999, E along the fast axis) | 0.293 | 1.00 |
| + Lorentz, solid angle, one offset per image, cubic in $(x, y, d)$ | 0.292 | |

The remaining 0.29 varies between observations with no smooth pattern (most likely partiality) and bounds any scale in $(\lambda, x, y, d, \text{image})$.
Without removing the reflection means, the Lorentz factor carries a further share through its $d^2$, which a merge absorbs into $I_h$.

`LaueSpectralScale(polarization=True)` applies the correction $1/P$ where the rate needs $P$ (also noted in `LauePhysicalScale`'s docstring), and its `lorentz` follows the same convention.
`LaueKnownPhysicsScale` (`scale_laue_known_physics`) is $\log s = \log G(\lambda) + \log P$ with $P$ multiplying, pinned to the Kahn factor from unit vectors by `tests/test_laue_known_physics_scale.py`.
With `scale_known_spectrum_file` it fits $G$ on the file's own wavelength range and clamps $\lambda$ to it: fitted on the wider domain, the degree-40 series ran to $\log G = +240$ in the 1.01–1.02 Å gap and R-free to 0.280.

### Scale arms, posterior and merged rb exports

`posterior` is the model's conjugate $q(I_h)$; `rb` is the merged rb export (`integrator.cli.utils.merged_rb`, `pred.py --write-merged-rb-mtz`): a joint $(J, b)$ profile fit per observation at weights from the merged value, a GLS merge, and a per-shell scale error $\eta$ fitted so that the mates' $\chi^2/(n-1) = 1$; tested on simulated shoeboxes in `tests/test_merged_rb.py`.
Scale rms is that of the model's own scale against the true scale within reflections (floor 0.293).

| scale | export | R-free F / I | mean S/Mn peak | CC F / CC I / CC dano vs truth | scale rms |
|---|---|---|---|---|---|
| $G(\lambda)$ Chebyshev | posterior | 0.1158 / 0.1150 | 1.87 | 0.830 / 0.535 / 0.130 | 0.419 |
| $G(\lambda)$ Chebyshev | rb | 0.1001 / 0.1017 | 2.19 | 0.826 / 0.504 / 0.151 | 0.419 |
| $G(\lambda)$ + $P$ | posterior | 0.1120 / 0.1117 | 1.91 | 0.834 / 0.531 / 0.124 | 0.395 |
| $G(\lambda)$ + $P$ | rb | 0.1022 / 0.1001 | 2.32 | 0.825 / 0.488 / 0.144 | 0.395 |
| $G$ from the spectrum file + $P$ | posterior | 0.1126 / 0.1128 | 1.97 | 0.834 / 0.532 / 0.123 | 0.391 |
| `LaueMLPScale` on $(\lambda, x, y, d)$ | posterior | 0.1184 / 0.1186 | 3.05 | 0.939 / 0.876 / 0.204 | 0.352 |
| `LaueMLPScale` on $(\lambda, x, y, d)$ | rb | **0.0960 / 0.0958** | **3.35** | 0.929 / 0.756 / 0.209 | 0.352 |
| B1 rb + careless (best careless arm) | | 0.1119 | 2.15 | | |

After fitting an overall $k$ and $B$ to the true $F^2$ (median $I/kI_\mathrm{true}$ and the spread of $z$ in the brightness bins 0–50%, 50–90%, 90–99%, top 1%):

| run | export | fitted $B$ (Å²) | median $I/kI_\mathrm{true}$ | sd($z$) |
|---|---|---|---|---|
| $G(\lambda)$ | posterior | +26.8 | 3.30 / 1.12 / 0.92 / 1.03 | 3.6 / 8.6 / 32 / 91 |
| $G(\lambda)$ | rb | +18.2 | 1.27 / 0.99 / 1.10 / 1.35 | 1.1 / 2.1 / 3.6 / 3.2 |
| $G$ + $P$ | rb | +16.5 | 1.23 / 0.98 / 1.12 / 1.40 | 1.1 / 2.1 / 3.6 / 3.0 |
| MLP | posterior | +19.8 | 1.17 / 1.07 / 0.95 / 0.95 | 4.3 / 7.7 / 20 / 61 |
| MLP | rb | +13.0 | 1.14 / 0.99 / 1.06 / 1.22 | 1.0 / 1.8 / 2.4 / 2.1 |

Readings:

- The rb export lowers R-free by 0.010–0.022 on every scale; F and I agree to 0.002.
- The posterior export inflates the weakest half 2.9–3.3$\times$ and its $\sigma$ is 30–90$\times$ too small at the bright end; the rb export is linear to within about 25% (40% in the brightest 1%), with $\sigma$ calibrated for the weakest half and 2–3.6$\times$ too small for the brightest.
- An earlier reading of these MTZs reported the merged intensities as nonlinear in $I_\mathrm{true}$ (0.14 of a $k$-only fit for the weakest half); that was the overall $B$ left unfitted, which an intensity binning confounds with resolution.
- $\eta$ from the mates' scatter is 0.15 at low resolution and 0 above 2.2 Å, below the 0.35–0.40 within-reflection scale error; errors shared by all of a reflection's observations are invisible to it, which leaves the bright $\sigma$ too small.
- `LaueMLPScale` fits the true scale more closely (0.352 against 0.395) and keeps its lead under the rb export, so its gain is in the scale and not only in compensating the estimator.
- The fitted $B$ of 13–27 Å² is consistent with the Lorentz $d^2$ absorbed into $I_h$; the MLP, which sees $d$, carries less of it.
- The harmonic deconvolution careless applies (`expand_harmonics`) is a no-op here: the band ratio $\lambda_\max/\lambda_\min$ is 1.17, and two orders of one ray need 2.

### Lorentz $d^2$ and the spectrum's representation

Each arm differs from the $G(\lambda)$ + $P$ arm in the named keys; all are scored with the rb export, phenix to 1.70 Å on the pinned flags, one training run each.

- `_pol_d2`: `scale_known_lorentz_d2`, the per-reflection $d^2$ of the Laue Lorentz factor in the scale.
- `_lammlp_pol`: `scale_known_spectrum_mlp`, $G(\lambda)$ as an MLP in $\lambda$ alone.
- `_lammlp_pol_d2`: both.

| scale | R-free F / I | mean S/Mn peak | CC F / CC I / CC dano vs truth | fitted $B$ (Å²) | median $I/kI_\mathrm{true}$ | sd($z$) | scale rms |
|---|---|---|---|---|---|---|---|
| $G(\lambda)$ + $P$ | 0.1022 / 0.1001 | 2.32 | 0.825 / 0.488 / 0.144 | +16.5 | 1.23 / 0.98 / 1.12 / 1.40 | 1.1 / 2.1 / 3.6 / 3.0 | 0.395 |
| $G(\lambda)$ + $P$ + $d^2$ | 0.1026 / 0.1033 | 2.92 | **0.986 / 0.898** / 0.176 | +2.0 | 0.97 / 1.01 / 0.98 / 0.94 | 0.9 / 1.5 / 1.7 / 2.0 | 0.405 |
| MLP $G(\lambda)$ + $P$ | 0.1006 / 0.1007 | 2.18 | 0.822 / 0.489 / 0.146 | +16.2 | 1.23 / 0.98 / 1.14 / 1.45 | 1.1 / 2.0 / 3.3 / 2.7 | 0.388 |
| MLP $G(\lambda)$ + $P$ + $d^2$ | 0.1018 / 0.1009 | 2.88 | 0.984 / 0.863 / 0.174 | +2.2 | 1.01 / 1.01 / 0.99 / 0.99 | 0.9 / 1.3 / 1.4 / 1.6 | 0.387 |
| `LaueMLPScale` on $(\lambda, x, y, d)$ | **0.0960 / 0.0958** | **3.35** | 0.929 / 0.756 / **0.209** | +13.0 | 1.14 / 0.99 / 1.06 / 1.22 | 1.0 / 1.8 / 2.4 / 2.1 | **0.352** |

Readings:

- The known $d^2$ removes the overall $B$ between merged $I$ and true $F^2$ (16.5 to 2.0 Å²), makes the merged intensities linear in $I_\mathrm{true}$ to within 6% in every brightness bin, and gives the highest CC against the truth of any arm (CC I 0.898 against 0.488). R-free is unchanged, as an overall $B$ is refined by phenix; peak height rises from 2.3 to 2.9.
- Representing $G(\lambda)$ by an MLP instead of the Chebyshev series lowers the scale rms from 0.395 to 0.388; the full `LaueMLPScale` reaches 0.352. The remaining advantage therefore needs $(x, y, d)$ jointly with $\lambda$, which the additive decomposition in "What the true scale contains" does not represent; a term smooth in $(\lambda, d)$ jointly, such as Laue partiality at the band edges, is the candidate.
- With atoms in the model the scale must not carry a free function of $d$, which is degenerate with the atoms' B and $D(s)$ (Fable audit of `svae_refinement`); the $d^2$ arm is the base for that use.

### The true scale on the observations the model trained on

`true_scale_decomposition.py` without `--restrict-to-rb-obs` decomposes every observation of the truth table (1,142,448 rows, 669,026 after the $I_\mathrm{true} \ge 1$ and two-observation cuts), and its `--run-dir` model scale was evaluated there too.
The shoeboxes hold 225,098 of them, 216,873 after the same cuts; the other observations are extrapolation for a trained scale.
The "scale rms" column of the tables above (0.352–0.419) and a first version of this section, which put a floor of 0.26 under any scale, were computed on the full table and do not describe the scale the model applies.
Rescored on the shoebox observations by `pred.py --write-merged-rb-obs` and `true_scale_decomposition.py --within-reflection --restrict-to-rb-obs --rb-obs`:

| fit of the true $\log s$, within reflections | rms (held out) |
|---|---|
| none | 0.890 |
| $S(\lambda)^{a}\lambda^{b}\sin\theta^{c} P^{e}$ | 0.188 |
| free $G(\lambda)$ + $P$, 100 / 400 quantile bins | 0.175 / 0.163 |
| free $G(\lambda, d)$ + $P$, 40 × 20 | 0.174 |
| free $G(\lambda, x, y, d)$ + $P$, 40 × 8 × 8 × 20 | 0.184 |

| trained scale | rms of $e_s = \log s_\mathrm{model} - \log s_\mathrm{true}$, within reflections, $I_\mathrm{true} \ge$ 1 / 100 / 300 |
|---|---|
| `LaueMLPScale` (`_mlp`) | 0.128 / 0.098 / 0.093 |
| $G(\lambda)$ + $P$ (`_pol`) | 0.195 / 0.115 / 0.108 |
| $G(\lambda)$ + $P$ + $d^2$ (`_pol_d2`) | 0.209 / 0.123 / 0.112 |

- The MLP's 0.128 is below every step-function fit, including 400 bins in $\lambda$ alone; step functions at these bin counts are upper bounds on the attainable rms, not floors, and the question of a joint $(\lambda, d)$ term is not settled by them.
- The $G(\lambda)$ + $P$ arms reach the parametric fit (0.195–0.209 against 0.188); the MLP is 0.06 below it.

### Fit and scale errors within and between reflections

From the same join, per observation with $J > 0$: $e_J = \log J - \log I_\mathrm{true}$ (the rb observation fit) and $e_s$ (the scale).
Within reflections (means removed) at $I_\mathrm{true} \ge 300$:

| arm | rms $e_J$ | rms $e_s$ | CC($e_J$, $e_s$) | mates' $\chi^2/(n-1)$, statistical / with $\eta$ |
|---|---|---|---|---|
| `_mlp` | 0.066 | 0.093 | 0.12 | 23.1 / 1.13 |
| `_pol_d2` | 0.070 | 0.112 | 0.18 | 50.1 / 1.43 |
| `_pol` | 0.067 | 0.108 | 0.11 | 57.7 / 1.21 |

The fit error does not track the scale error (CC 0.11–0.18), so the scale is not absorbing a per-observation integration error.
With $\eta$ the mates' $\chi^2/(n-1)$ is 0.88–0.89 over all observations with $I_\mathrm{true} \ge 1$ and 1.13–1.43 for the brightest: $\eta$, fitted per shell over all brightnesses, is set by the weak observations and under-covers the bright mates' scatter by a factor of 1.06–1.20 in $\sigma$.

Between reflections: the per-reflection means of $e_J$ and $e_s$, each with a linear trend in $1/d^2$ removed (the overall $k$ and $B$), for reflections with mean $I_\mathrm{true} \ge 300$:

| arm | rms shared $e_J$ | rms shared $e_s$ | rms of their difference | rms $\sigma_h/x_h$ | ratio |
|---|---|---|---|---|---|
| `_mlp` | 0.116 | 0.255 | 0.275 | 0.065 | 4.8 |
| `_pol_d2` | 0.120 | 0.111 | 0.127 | 0.060 | 2.9 |
| `_pol` | 0.113 | 0.450 | 0.451 | 0.067 | 6.8 |

- The bright $\sigma_h$ is too small mainly through errors every mate of a reflection shares, which the mates' scatter cannot show and $\eta$ cannot estimate: a shared fit error of 0.11–0.12 in all three arms (against 0.066–0.070 within reflections) and a shared scale error.
- The shared scale error is a function of $h$ that a merge absorbs into $I_h$: 0.45 without the Lorentz $d^2$ (`_pol`), 0.11 with it (`_pol_d2`), 0.26 for the MLP, whose $d$ input does not reproduce $d^2$. It is the same effect as the CC I of 0.49 against 0.90 in the Lorentz table.
- For `_pol_d2` the remaining ratio of 2.9 matches the 2–3.6$\times$ bright-end $\sigma$ deficit; its shared fit error (0.12) and shared scale error (0.11) contribute about equally, correlated 0.40.

### What the shared fit error follows

`window_capture.py measure --shoebox-metadata` measures, inside each shoebox's own 25 × 25 bbox, the reflection's true photons over $I_\mathrm{true}$ (`capture_box`) and other reflections' true photons over $I_\mathrm{true}$ (`foreign_box`); `true_scale_decomposition.py --capture` sets both, and the truth table's `mixed_0p25`, beside $e_J$.

- Capture is complete: median 1.000 in every brightness bin, 5th percentile 0.9993–0.9997 above 300 photons. Its correlation with $e_J$ is 0.03–0.07 within reflections and it does not explain the shared error.
- Overlap explains part of the shared error and nothing within reflections. Between reflections (mean $I_\mathrm{true} \ge 300$), the shared $e_J$ correlates 0.44–0.47 with the reflection's mean `mixed_0p25` and 0.41–0.45 with its mean `foreign_box`, positively (fit coefficient 2.2 on `mixed_0p25`: $J$ high where neighbours' photons share the box). Regressing out the three covariates lowers the shared $e_J$ rms from 0.113–0.120 to 0.094–0.103, the same in all three arms. Within reflections every correlation is below 0.07 in magnitude.
- A reflection's overlap recurs across its observations because its neighbours in reciprocal space project near it on every shot, which is why the error is shared and invisible to the mates' scatter.
- About 0.10 of shared fit error remains unexplained by capture or overlap, against 0.07 within reflections.

### Overlap after the shoebox mask

`make_sim_shoeboxes.py finalize` masks overlap by nearest predicted centroid (`_apply_overlap_mask`), and the reflections it knows are those of laue.integrate's `integrated.refl` (`--from-refl`): 225,098 of the truth's 1,142,448 observations.
`window_capture.py --masks` measures the photons on the pixels the model sees, and splits other reflections' photons by whether their owner is itself a shoebox on that image.
Means over shoeboxes with $I_\mathrm{true} \ge 30$, as fractions of the reflection's own photons:

| quantity | value |
|---|---|
| own photons inside the bbox (`capture_box`) | 0.9995 |
| own photons on valid pixels (`capture_valid`) | 0.9979 |
| other reflections' photons inside the bbox (`foreign_box`) | 0.1190 |
| other reflections' photons on valid pixels (`foreign_valid`) | 0.0105 |
| of which owner is a shoebox (`foreign_valid_listed`) | 0.0027 |
| of which owner is not a shoebox (`foreign_valid_unlisted`) | 0.0078 |

Correlation of the shared $e_J$ (between reflections, mean $I_\mathrm{true} \ge 300$, $1/d^2$ trend removed) with the reflection's mean of each, `true_scale_decomposition.py --capture` on the `--masks` file:

| arm | `foreign_valid_listed` | `foreign_valid_unlisted` | `mixed_0p25` | shared $e_J$ rms before / after all covariates |
|---|---|---|---|---|
| $G(\lambda)$ $P$ $d^2$ | −0.026 | 0.504 | 0.442 | 0.120 / 0.100 |
| `LaueMLPScale` | −0.005 | 0.532 | 0.470 | 0.116 / 0.094 |
| MLP$(\lambda, \phi)$ $P$ $d^2$ | 0.017 | 0.528 | 0.467 | 0.116 / 0.094 |

- The mask removes 91% of other reflections' photons from the box, and its residual from neighbours it knows about does not follow the shared error.
- The shared error follows photons from reflections that are not in the shoebox list and so receive no mask. They are on the valid pixels of the reflection they contaminate.
- An example, $(0, 7, \bar{14})$ in `_pol_d2`: the observation on image 133 has $I_\mathrm{true} = 12$ and `foreign_valid_unlisted` = 475, and its $J$ is 5,749; the observations on images 134 and 150 have $I_\mathrm{true} = 16{,}544$ and $J$ = 16,485 and 17,020.
- A remedy available on real data is to predict a wider reflection set for the mask only (the full band with a margin, a lower $d$, no intensity filter), mask those pixels, and integrate the original set. It needs a re-cut of the shoeboxes and one retraining to measure.

### The spectrum MLP given the detector position

`scale_known_mlp_inputs` (default `[lambda]`) widens the input of the MLP that represents $G$ in `LaueKnownPhysicsScale`, on top of the known $P$ and $d^2$.
`_mlpxy_pol_d2` gives it $(\lambda, x, y)$, which with Bragg's law determines $d$, so it is again a free function of $d$ that is degenerate with $I_h$; `_mlpphi_pol_d2` gives it $(\lambda, \phi)$, the azimuth alone, which does not determine $d$ and remains usable with atoms in the model.
One training run each; rb export, phenix to 1.70 Å on the pinned flags, truth scores at 1.78 Å.

| scale | R-free F / I | mean S/Mn peak | CC F after $k,B$ / CC I / CC dano vs truth | $e_s$ rms, $I_\mathrm{true} \ge 1$ / $\ge 300$ | shared $e_s$, mean $I_\mathrm{true} \ge 300$ |
|---|---|---|---|---|---|
| $G(\lambda)$ $P$ $d^2$ | 0.1026 / 0.1033 | 2.92 | 0.987 / 0.896 / 0.185 | 0.209 / 0.112 | 0.111 |
| MLP$(\lambda)$ $P$ $d^2$ | 0.1018 / 0.1009 | 2.88 | 0.985 / 0.860 / 0.182 | 0.192 / 0.108 | 0.106 |
| MLP$(\lambda, \phi)$ $P$ $d^2$ | 0.1019 / 0.1019 | 2.91 | 0.985 / 0.863 / 0.179 | 0.238 / 0.132 | 0.114 |
| MLP$(\lambda, x, y)$ $P$ $d^2$ | 0.1062 / 0.1063 | 2.52 | 0.986 / 0.884 / 0.162 | 0.190 / 0.119 | 0.101 |
| `LaueMLPScale` on $(\lambda, x, y, d)$ | 0.0960 / 0.0958 | 3.35 | 0.968 / 0.754 / 0.217 | 0.128 / 0.093 | 0.254 |

- Neither detector input reaches the within-reflection scale error of `LaueMLPScale` (0.128); the azimuth alone raises it (0.238 against 0.192 for $\lambda$ alone).
- $(\lambda, x, y)$ keeps the shared scale error of the $d^2$ arms (0.101) and loses 0.004 in R-free and 0.4 in peak height against them, within the 0.005 run-to-run R-free noise of one unseeded training for R-free.
- The within-reflection advantage of `LaueMLPScale` is therefore not reproduced by detector position on top of $P$ and $d^2$; with $d$ an explicit input and no known terms, it is the only arm whose scale error is below the free step-function fits (0.163–0.184).

### Against careless's merges of the same shoeboxes

careless (seed 1, `--studentt-likelihood-dof=64`) merging the per-observation exports of the same `pc_m0_default_25` shoeboxes, scored by the same `score_merged_vs_truth.py` at 1.78 Å:

| merge | CC F after $k,B$ | CC I | CC dano | $R_F$ after $k,B$ |
|---|---|---|---|---|
| careless, laue.integrate | 0.939 | 0.859 | 0.109 | 0.136 |
| careless, `geom_both` $i_\mathrm{rb}$ | 0.942 | 0.810 | 0.122 | 0.120 |
| careless, B1 $i_\mathrm{rb}$ | 0.944 | 0.810 | 0.128 | 0.103 |
| joint, $G(\lambda)$ $P$ $d^2$ | 0.987 | 0.896 | 0.185 | 0.065 |
| joint, `LaueMLPScale` | 0.968 | 0.754 | 0.217 | 0.093 |

careless's deficit is concentrated in the lowest-resolution shell (CC F after $k,B$ 0.86–0.88 against 0.96 for the $d^2$ arms); in shells 1–9 the two are within 0.01.

### CC½ and CCanom by image halves

`rb_half_dataset_stats.py` merges each random half of the images from `merged_rb.obs.csv` by the export's GLS and correlates the halves in 10 equal-count $d$ bins, as `careless.stats` does on careless's `_xval_0.mtz`; 3 splits.
In both cases the halves share the trained model (here profile, background and scale; there the scale).

| merge | CC½ Pearson, bin 1 (lowest $d^{-1}$) / 2 / 10 | CC½ Spearman, bin 1 |
|---|---|---|
| careless, B1 $i_\mathrm{rb}$ | 0.966 / 0.990 / 0.855 | 0.991 |
| careless, laue.integrate | 0.965 / 0.985 / 0.797 | 0.985 |
| joint, $G(\lambda)$ $P$ $d^2$ | 0.607 / 0.962 / 0.857 | 0.983 |
| joint, `LaueMLPScale` | 0.552 / 0.968 / 0.832 | 0.986 |
| joint, MLP$(\lambda, x, y)$ $P$ $d^2$ | 0.572 / 0.955 / 0.753 | 0.979 |

- In the outer bin the joint $d^2$ arms equal B1 (0.857 against 0.855).
- The first-bin Pearson value is set by a few reflections: Spearman is 0.98 there for every arm. They were attributed to observations contaminated by reflections outside the shoebox list, such as image 133 of $(0, 7, \bar{14})$ above, which the export's Gaussian GLS averages in at full weight. The Student-$t$ merge below down-weights such observations and leaves this value where it was, so that attribution does not account for it.
- The first bin also extends to 49.5 Å here against 28.2 Å in careless's, from 4 observations beyond 28.2 Å.
- CCanom is 0.0 ± 0.05 beyond the first two bins for every merge, careless included; it does not separate the arms on this data.

### The rb merge with a Student-$t$ likelihood

`merged_rb.merge(student_t_dof=ν)` (`pred.py --merged-rb-student-t-dof`, `run_pipeline.py --merged-rb-student-t-dof`, exported as `merged_rb_t<ν>.mtz`) replaces the GLS by iteratively reweighted least squares under a Student-$t$ likelihood with the export's variance $v_i$ as scale.
Each observation's weight is $u_i = (\nu + 1)/(\nu + r_i^2)$, with $r_i^2 = (y_i - x_{h,-i})^2/(v_i + 1/W_{h,-i})$ the residual against the merge of its mates; a reflection measured once keeps $u = 1$.
$\sigma_h^2 = 1/\sum_i u_i/v_i$, and $\eta$ is fitted with $v_i/u_i$ in place of $v_i$.
Tested in `tests/test_merged_rb.py` (contaminated observations down-weighted; calibrated on clean data; a single observation at full weight).
careless uses $\nu = 64$.
The trained models are those of the GLS rows; only the merge differs.
One training per arm, refined on F and I with the pinned flags:

| scale | merge | obs. with $u < 0.5$ | R-free F / I | mean S/Mn peak | CC F after $k,B$, all / lowest shell | CC I | CC dano | CC½ Pearson, bin 1 / 10 |
|---|---|---|---|---|---|---|---|---|
| $G(\lambda)$ $P$ $d^2$ | GLS | | 0.1026 / 0.1033 | 2.92 | 0.987 / 0.962 | 0.896 | 0.185 | 0.607 / 0.857 |
| $G(\lambda)$ $P$ $d^2$ | $t$, $\nu = 64$ | 44 | 0.1017 / 0.1019 | 2.95 | 0.989 / 0.971 | 0.907 | 0.187 | 0.596 / 0.857 |
| $G(\lambda)$ $P$ $d^2$ | $t$, $\nu = 4$ | 5,811 | 0.1025 / 0.1020 | 3.03 | 0.990 / 0.976 | 0.914 | 0.189 | 0.604 / 0.855 |
| `LaueMLPScale` | GLS | | 0.0960 / 0.0958 | 3.35 | 0.968 / 0.926 | 0.754 | 0.217 | 0.552 / 0.832 |
| `LaueMLPScale` | $t$, $\nu = 64$ | 36 | 0.0950 / 0.0950 | 3.40 | 0.972 / 0.936 | 0.763 | 0.225 | 0.560 / 0.833 |
| `LaueMLPScale` | $t$, $\nu = 4$ | 4,993 | 0.0950 / 0.0949 | 3.78 | 0.976 / 0.949 | 0.820 | 0.250 | 0.562 / 0.832 |
| careless, B1 $i_\mathrm{rb}$ | $t$, $\nu = 64$ | | 0.1119 | 2.15 | 0.944 / 0.862 | 0.810 | 0.128 | 0.966 / 0.855 |

225,098 observations; CC½ is the mean of 3 image-half splits, with the weights refitted within each half.
Figures: `docs/figures/sim/svaemerge/sim_svaemerge_studentt_stats_mos005_pc_m0_default`, `docs/figures/sim/sim_merged_vs_truth_mos005_pc_m0_default_svaemerge_studentt`.

- Against the truth, $\nu = 4$ raises CC F after $k,B$ in the lowest shell by 0.014 ($d^2$) and 0.023 (MLP), CC I by 0.018 and 0.066, and CC dano by 0.004 and 0.033. In shells 1–9 the $d^2$ arm's raw CC F changes by at most 0.0013.
- R-free moves by at most 0.0014, below the 0.005 spread between trainings of one configuration. F and I agree to 0.0007 in every row.
- The mean peak rises by 0.11 ($d^2$) and 0.43 (MLP) at $\nu = 4$; with one training neither is resolved.
- The first-bin CC½ changes by at most 0.011 at either $\nu$, while the CC with the truth in that shell rises. The half-dataset Pearson value in that bin is therefore not set by the observations the Student-$t$ weights detect.

### What sets the first-bin CC½

In one image split of the $G(\lambda)$ $P$ $d^2$ arm, bin 1 has Pearson CC½ 0.565 over 2,543 reflections, 0.901 without the one reflection whose halves differ most, 0.962 without three, and 0.979 without ten; careless's B1 bin 1 is 0.944, 0.962 and 0.983 by the same removals.
The three are $(0, 0, 22)$, $(0, 9, 9)$ and $(0, 7, 14)$, each with one observation whose shoebox holds a reflection missing from the shoebox list and a multiple of the same primitive vector, i.e. a harmonic: laue-dials' predicted centroid lies 0.2–1.9 px from that harmonic's true centroid, and 7–14 px from the listed reflection's own true photons (the table below, and "Unlisted reflections under a full-list mask"):

| image | listed | its $I_\mathrm{true}$ | joint $J$ / B1 $i_\mathrm{rb}$ / laue.integrate sum | unlisted neighbour | its $I_\mathrm{true}$ |
|---|---|---|---|---|---|
| 13 | $(0, 0, 22)$, 1.111 Å | 0.012 | 43,568 / 44,226 / 44,095 | $(0, 0, 24)$, 1.042 Å | 43,909 |
| 113 | $(0, 9, \bar 9)$, 1.095 Å | 0.18 | 15,309 / 15,309 / 15,430 | $(0, 10, \overline{10})$, 1.043 Å | 15,007 |
| 133 | $(0, 7, \overline{14})$, 1.162 Å | 12.2 | 5,749 / 5,643 / 5,780 | $(0, 8, \overline{16})$, 1.040 Å | 5,500 |
| 57 | $(0, 8, 16)$, 1.129 Å | 19.5 | 3,960 / 3,913 / 3,951 | $(0, 9, 18)$, 1.048 Å | 3,574 |

The three integrators measure the same contaminated value, so the observations careless merged carry the same error.
careless nevertheless returns $(0, 0, 22)$ at 1.0 and 0.5 in its two halves (its units; about 640 and 320 of ours against $k I_\mathrm{true} = 617$) from one observation each, where the contaminated observation implies about 157: with a Student-$t$ likelihood the penalty on the residual grows as $\log r^2$, the Wilson prior's linearly in $I$, and the posterior goes to the prior.
The rb merge has no prior, and with one or two observations per half the Student-$t$ weights have no mates to compare against, so the contaminated value is merged at full weight; in intensity, bin 1's CC with the truth is 0.816 for the merged value.

### Unlisted reflections under a full-list mask

`window_capture.py measure --shoebox-metadata --masks --full-list-mask` (cf7e3f0a) recomputes each shoebox's nearest-centroid mask over every true reflection of the shot, the shoeboxes at their predicted centroids and every other reflection at its true centroid, which is the mask a full prediction would give; it reports the photons left on the valid pixels.
mos005, `pc_m0_default_25_merge`, all 225,085 shoeboxes with true photons, 180 shots:

| shoeboxes whose valid pixels hold unlisted reflections' photons | current mask | full-list mask |
|---|---|---|
| more than $0.1 I_\mathrm{true}$ | 8,041 | 1,279 |
| more than $I_\mathrm{true}$ | 2,508 | 384 |
| more than 1,000 photons | 20 | 11 |
| total unlisted photons on valid pixels | 259,978 | 62,864 |

- The current mask's 8,041 rise toward high resolution: 42 in the lowest-resolution tenth ($d > 3.62$ Å), 2,176 in the highest ($d < 1.79$ Å), about 21,000 photons per tenth except the first (108,528).
- 116 shoeboxes hold an unlisted harmonic of the listed reflection (the same primitive vector, another multiple) whose true centroid is within 3 px of the predicted centroid; in 88 its photons exceed $I_\mathrm{true}$. laue-dials gives all of them `n_harmonics` 1. They hold 54,757 of the 62,864 photons the full-list mask leaves, which it cannot remove because the two reflections share the pixels: under it $(0, 0, 22)$ keeps 22,223 of $(0, 0, 24)$'s 43,909 photons and loses all of its own.
- Cost in own photons on valid pixels, `capture_valid` → `capture_full`: 0.9934 → 0.9862 for $I_\mathrm{true} < 10$ (1,289 of 38,640 lose more than 5%), 0.9986 → 0.9976 above 1,000; masked pixels 2.8% → 8.3% and 2.1% → 3.5%.
- Unlisted reflections that are not harmonics are a high-resolution, low-photon problem the full-list mask removes; the first-bin outliers are harmonic overlaps, which need the observation modelled as a sum over its harmonics or removed.

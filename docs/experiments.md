# Experiment plan

The paper's questions (from `docs/diagnostics_spec.md`):

- **Q1, premise:** is early training spectrally under-fit, i.e. is there error in fine bands the model can't yet support?
- **Q2, mechanism:** does supervising every band at once misdirect densification?
- **Q3, geometry:** what does the learned geometry look like (floaters, wrongly sized Gaussians)?
- **Q4, results:** does the method improve held-out quality, per band and overall?

All runs use the standard protocol unless stated: Mip-NeRF 360, factor 4 (outdoor), every 8th image held out, 30k steps, gsplat pinned in `pyproject.toml`, L4 GPU, checkpoints every 1k steps through 15k plus 20k/25k/30k. Results live on the `cs166-results` volume at `<sweep>/<scene>/<run>/`.

Only E0–E2 are specified below. Later experiments (threshold-matched vanilla, Opti3DGS-style blurred targets, ablations, more scenes and seeds) get written up once E1 has shown how the method behaves.

---

## E0: Reference baseline

**Sweep:** `sweeps/baseline.toml` → `baseline/bicycle/vanilla_s0`. Vanilla 3DGS (`--no-use-hierarchical`), seed 0. ~1 h, ~$1.

**Role:** the fixed reference included in every later comparison. Never re-run under this name.

**Also answers Q1 on its own:** vanilla runs log per-band error, so E0 shows whether early training is spectrally under-fit.

- **What to look at:** `bands_train/ratio_ema_{l}` and `bands_val/ratio_{l}` over the first ~5k steps (error as a fraction of each band's natural energy).
- **Premise supported if:** coarse-band ratios fall well below 1 early, while the finest bands stay near or above 1 for thousands of steps, *during* the densification window (steps 500–15k).
- **Premise weakened if:** all bands fall together. Then vanilla already orders itself coarse to fine, and the question shifts entirely to Q2: does making the order explicit change *where Gaussians are created*?

---

## E1: Pilot of our method

**Sweep:** `sweeps/pilot.toml` → `pilot/bicycle/ours_s0`. Identical to E0 except the band loss is on, with the defaults: resolved schedule (`rho = 0.5`, 500-step minimum and 2,000-step ceiling per band) and calibrated densification. ~1–1.2 h, ~$1.

**Purpose:** a mechanics check first, comparison second. Does each piece of the method behave as designed on one scene, and what changes relative to E0? Final PSNR/SSIM/LPIPS are looked at last and don't decide anything at this stage.

### Checks, in order

**1. Run health**
- The run completes with no NaNs.
- `train/iter_time_s` is no more than ~1.3× E0's. Extra cost comes from the pyramid with gradients and from calibration's two extra gradient computations every 50 steps.

**2. Band schedule** (`resolved_sched/*`, `stats/band_schedule.json`)
- *Healthy:* bands open spread over roughly 1k–10k steps, mostly marked `resolved`; the finest band or two may open by `ceiling`.
- *`rho` too loose:* every band opens at the 500-step minimum, so the curriculum is effectively 5 × 500 steps.
- *`rho` too strict:* most bands open by `ceiling`, so the schedule is effectively fixed at 2k steps per band.
- Either failure triggers E2a.

**3. Calibration** (`calib/scale`, `calib/measured_ratio`)
- *Expected:* scale above 1 while only coarse bands are open (smaller densification gradients than vanilla), drifting toward ~1 as bands open. It should be smooth, without wild jumps when a band opens.
- *Check against E0:* `densify/frac_over_tau` and the `densify/stat_*` percentiles should be in the same range as E0's over steps 500–15k. If they still differ a lot, calibration isn't doing its job.

**4. Densification behaviour vs. E0** (Q2)
- `train/num_GS` over time, plus `densify/n_clone`, `densify/n_split` and the prune counts.
- Cohort survival: `cohort/survival_frac_{c}` and `birth_band/*`. *Expected if the premise holds:* E0's early cohorts (born before ~3k steps) are pruned or drift more than E1's.

**5. Geometry** (Q3)
- Snapshot depth and normal maps for the 4 fixed views at 1k–15k steps, side by side with E0. Look especially for floaters near the bicycle's wheels (where the original run showed one) and for oversized Gaussians in the grass.

**6. Results vs. E0** (Q4)
- Per-band test error `val/band_ratio_{l}` at 7k and 30k, flicker (`val/flicker_*`), then PSNR/SSIM/LPIPS and the Gaussian count.

### What happens next

| E1 outcome | Next |
|---|---|
| Schedule unhealthy (check 2) | E2a: tune `rho` |
| Calibration off (check 3) | Debug calibration before anything else |
| All mechanics healthy | E2b: threshold-matched vanilla, then broader comparisons |
| Run fails or is >1.3× slower | Fix before spending more |

---

## E2 (conditional; specified once E1 is in)

**E2a, tune `rho`:** short runs (12k steps, enough to see every band open) at `rho` ∈ {0.3, 0.5, 0.7}, or wider in the direction E1 points. Pick the value where bands open mostly by `resolved`, spread across the densification window. ~3 × 0.5 h.

**E2b, threshold-matched vanilla:** vanilla with its densification threshold (`--strategy.grow-grad2d`) raised until its final Gaussian count matches E1's. This separates "fewer Gaussians" from "better-placed Gaussians"; it needs E1's final count first.

## Launch order

1. `sweeps/sanity.toml`: 2k-step pipeline check of both code paths.
2. E0 and E1 can launch together; they are independent.

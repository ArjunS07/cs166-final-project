# Diagnostics spec: logging for the spectral-curriculum experiments

Status: implemented on `feat/diagnostics`; not yet run on a GPU.

## Goals

Each item exists to answer one of the paper's questions. If an item doesn't serve one of these, it doesn't belong here.

| # | Question | Main evidence |
|---|---|---|
| Q1 | Is early training spectrally under-fit? (the premise) | Per-band error / natural energy over time, **for vanilla runs too**, on training and held-out views |
| Q2 | Does supervising everything at once misdirect densification? (the mechanism) | Clone/split/prune counts; densification statistic vs. threshold; fate of Gaussians by birth step and birth band |
| Q3 | What does the learned geometry look like? | Depth, normals and per-band error maps of fixed views over training; size/opacity distributions |
| Q4 | Final results | Per-band test error, flicker, plus the usual PSNR/SSIM/LPIPS; band-open log; code version |

## Design principles

- **Every run logs the same things.** Band errors, densification stats and snapshots are computed whether or not the band loss is on, so vanilla and ours are directly comparable. Only the scheduler/calibration logs are method-specific.
- **One render, many uses.** The fixed held-out views are rendered once per diagnostic step in `RGB+ED` mode; held-out PSNR/SSIM, per-band errors, depth, normals and error maps all come from that render.
- **Natural band energy is computed for every run** (one pass over the training set, on the GPU) so error/energy ratios exist for vanilla too.
- **Per-Gaussian tracking lives in gsplat's strategy `state` dict.** gsplat's `duplicate`/`split`/`remove` carry every tensor in `state` along with the Gaussians, so tracking survives densification with no changes to gsplat. New Gaussians always land at the end of the arrays: after one grow step with `n_dupli` clones and `n_split` splits, the last `n_dupli + 2·n_split` rows are new (clones first, then split children).
- **No changes to `cfg.strategy`.** The trainer builds an instrumented copy (`self.strategy`) with the same field values and uses it for the pre/post-backward calls, so `cfg.yml` stays clean.
- **Cheap by default.** Expensive items run on a coarse schedule; everything has a config switch.

## Config (new fields)

| Field | Default | Meaning |
|---|---|---|
| `diag_every` | 500 | Steps between held-out diagnostics (fixed views) |
| `diag_num_views` | 4 | Number of fixed held-out views, evenly spaced through the test set |
| `snapshot_every` | 1000 | Steps between image snapshots and Gaussian histograms, while densification runs |
| `snapshot_late_steps` | `[20000, 25000]` | Extra snapshot steps after densification stops (final step always included) |
| `snapshot_downscale` | 2 | Snapshot images are saved at 1/2 resolution |
| `track_gaussians` | `True` | Per-Gaussian birth step / band / kind / position tracking (Tier 3) |
| `cohort_size` | 1000 | Width of a birth cohort, in steps |
| `flicker_frames_per_segment` | 30 | Final flicker metric: frames between consecutive keyframe cameras |
| `flicker_num_keyframes` | 4 | Final flicker metric: number of consecutive training cameras to interpolate |
| `fix_opacity_reset` | `True` | Work around the gsplat 1.5.3 bug where opacity resets never fire (see "Behaviour change") |

The old one-image-every-50-steps quick validation is replaced by the fixed-view diagnostics, logged as `val_fixed/psnr` and `val_fixed/ssim` (averaged over the fixed views every `diag_every` steps; less noisy and cheaper). `val/*` is reserved for the full evaluation over all test views.

## Tier 1

### 1a. Natural band energy for every run
- The existing pass over the training images (mean |band| of zero-mean images) runs for every run, not only with the band loss, and moves to the GPU.
- Stored as `natural_band_energy` (per band, [0, 1] pixel units) plus `natural_residual_energy`. Written to `stats/natural_band_energy.json`.

### 1b. Per-band error on training views (every `tb_every` = 100 steps)
- Band loss on: reuse the per-band errors already computed for the loss.
- Band loss off: compute the pyramid of the training error under `no_grad` at logging steps only.
- Band errors are measured every step (one GPU sync) and smoothed with a 100-step half-life EMA, since a single training view is noisy.
- TensorBoard: `bands_train/err_{l}`, `bands_train/ratio_{l}` (error / natural energy), `bands_train/ratio_ema_{l}` (smoothed), `bands_train/err_residual`, `bands_train/ratio_ema_residual`.

### 1c. Per-band error on held-out views (every `diag_every` steps)
- Render the fixed views (`RGB+ED`), compute per-band mean |error| and ratio, averaged over the views.
- TensorBoard: `bands_val/err_{l}`, `bands_val/ratio_{l}`, `bands_val/err_residual`, plus `val_fixed/psnr`, `val_fixed/ssim` (named apart from the full evaluation's `val/psnr`, `val/ssim`, which cover every test view).
- The gap between held-out and (smoothed) training ratios is the per-band generalisation gap, logged as `bands_gap/ratio_{l}`.

### 1d. Densification events (every refine step)
From the instrumented strategy:
- `densify/n_clone`, `densify/n_split`, `densify/n_prune_opacity`, `densify/n_prune_big`, `densify/n_total`
- `densify/opacity_reset` (1 when a reset actually happens)
- The densification statistic (accumulated gradient / visible count, over Gaussians seen since the last refine):
  `densify/frac_over_tau`, `densify/stat_median`, `densify/stat_p90`, `densify/stat_p99` (all relative to τ, so 1.0 = threshold)

### 1e. Image snapshots (every `snapshot_every` steps during densification, plus `snapshot_late_steps` and the final step)
For each fixed view, saved under `snapshots/view{i}/step{step:05d}_*.png` at `1/snapshot_downscale` resolution:
- `rgb.png`: ground truth | render
- `depth.png`: expected depth, turbo colormap, range fixed per view from the first snapshot's 2nd–98th percentile (so colours are comparable over time)
- `normals.png`: normals from depth (finite differences of back-projected points)
- `banderr.png`: grid of per-band |error| maps, each divided by that band's natural energy and shown on a fixed [0, 2] scale (1 = error as large as the band's natural content)
- `depth.npy`: float16 depth, for offline analysis

### 1f. Run metadata
- `cfg.yml` gains `git_commit` (from `git rev-parse HEAD`, else the `GIT_COMMIT` environment variable, else `"unknown"`).
- `stats/band_schedule.json` at the end: for each band, the step it opened and why (`start`, `resolved`, `ceiling`, or the fixed schedule's step). Empty for vanilla.

## Tier 2

### 2a. Gaussian distributions (every `snapshot_every` steps)
TensorBoard histograms and summary scalars:
- `gauss/log10_scale_max` (largest axis, divided by scene scale), `gauss/opacity`, `gauss/radius_px` (projected radius of Gaussians visible in the current training view)
- `gauss/frac_large` (largest axis above `grow_scale3d`), `gauss/frac_low_opacity` (opacity below 2× `prune_opa`)

### 2b. Final evaluation additions
- Per-band error and ratio over **all** test views, added to `stats/val_step*.json` and TensorBoard (`val/band_err_{l}`, `val/band_ratio_{l}`).
- Flicker: render a short smooth path that interpolates `flicker_num_keyframes` consecutive training cameras with `flicker_frames_per_segment` frames per segment. For each band and for RGB, compute the mean absolute second temporal difference, |f(t+1) − 2f(t) + f(t−1)|. Smooth camera motion contributes little to the second difference, while popping and shimmer show up strongly. Saved as `val/flicker_rgb` and `val/flicker_band_{l}`.

## Tier 3: per-Gaussian tracking

### 3a. Tracked state (in the strategy `state` dict)
| Key | Type | Meaning |
|---|---|---|
| `birth_step` | int32 [N] | Step the Gaussian was created (0 for the initial point cloud) |
| `birth_band` | int8 [N] | Finest open band at birth (−1 for the initial cloud and for vanilla runs) |
| `birth_kind` | int8 [N] | 0 = initial, 1 = clone, 2 = split child |
| `birth_pos` | float32 [N, 3] | Position at birth |

After each grow step, the new rows (see "Design principles") get the current step, band and kind; `birth_pos` gets their current positions.

### 3b. Cohort accounting
A cohort is `birth_step // cohort_size`. The recorder keeps, per cohort and per birth band: born, pruned (opacity / too big), alive.
- TensorBoard every `snapshot_every` steps: `cohort/alive_frac_{c}`, `cohort/drift_median_{c}` (median distance from birth position, divided by scene scale), and the same by birth band (`birth_band/alive_frac_{b}`, `birth_band/drift_median_{b}`).
- `stats/cohorts.json` at the end with the full table.

### 3c. Offline forensics
Checkpoints include the tracked tensors (`data["tracking"]`), so a floater can be traced offline: render the checkpoint, find the Gaussians that cover its pixels, and read their birth step, band and kind. Denser checkpoints for forensic runs are just `--save-steps`.

## Behaviour change: opacity reset (separate commit)

gsplat 1.5.3's `DefaultStrategy.step_post_backward` checks `step % self.reset_every == 0 & step > 0`. Because `&` binds tighter than the comparisons, this is always false, so **opacity is never reset**. Original 3DGS resets opacity every 3,000 steps, and newer gsplat versions use `and`. Since the reset is a key floater-removal mechanism, this affects both vanilla and our runs, and possibly the original floater result.

With `fix_opacity_reset=True` (default), the instrumented strategy performs the reset at every multiple of `reset_every` before `refine_stop_iter`, matching newer gsplat. It is logged as `densify/opacity_reset`. Set it to `False` to reproduce gsplat 1.5.3 behaviour.

## Cost estimate (factor 4, ~1.2k × 0.8k images)

- Natural energy pass: one pass over the training set on the GPU, a few seconds.
- Training-view band errors for vanilla: one pyramid per 100 steps, negligible.
- Held-out diagnostics: 4 renders + pyramids per 500 steps, cheaper than the old quick validation (10 renders per 500 steps).
- Snapshots: ~18 snapshot steps × 4 views × 4 PNGs at half resolution, roughly 100–200 MB per run.
- Tracking: 4 small tensors per Gaussian (~20 bytes each), bookkeeping only at refine steps.
- Flicker: ~90 renders once, at the end.

## Build order

1. `diagnostics.py`: band-error helpers, normals-from-depth, colormaps, `DensifyRecorder`, `InstrumentedDefaultStrategy` (tracking + stats), flicker metric.
2. Trainer wiring: energy for all runs, training/held-out band logging, snapshots, histograms, cohorts, final-eval additions, metadata.
3. Opacity-reset fix (separate commit).

Each piece is unit-tested on CPU where possible (gsplat's clone/split/prune ops run on CPU). Nothing here has been run on a GPU until the first Modal smoke run.

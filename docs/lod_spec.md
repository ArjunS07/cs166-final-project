# Frozen frequency levels for render-time LOD: spec

## Motivation (from the LOD test, `results/baseline/bicycle/vanilla_s0/lod/`)

- Vanilla fits coarse to fine over *training time*, but the final model contains no LOD. A birth-order prefix of 2% of the Gaussians renders at 13.5 dB PSNR with 67% coverage. Its coarsest octave is 16.2 dB.
- The step-1k checkpoint has about the same number of Gaussians (105k), but renders 20.9 dB, 95% coverage and **33.9 dB** on the coarsest octave. Later training reshapes the early Gaussians into fine detail, and the coarse look ends up held by all of them together.
- So a cheap coarse level exists during training and is then lost. Freezing it keeps it. Each later level adds Gaussians that fit only what the frozen levels can't express. Nothing is duplicated, unlike Lavi et al., and rendering level *j* means rasterizing the first *j* levels' Gaussians.

**Goal.** One 30k-step training run produces K nested levels. Rendering levels 0..j gives a clean low-pass of the scene at a fraction of the Gaussians. Rendering all levels gives full quality. Targets:
- Full-model PSNR, SSIM and LPIPS within about 0.2 dB of E0 at a similar Gaussian count.
- Each prefix ≥ the vanilla checkpoint with the same Gaussian count, on that level's octave.
- Training time ≈ vanilla.

## Method

### Levels and targets

- K levels (default 4), each with a cutoff octave c_j, decreasing to 0 for the last level.
- Level j's target is the ground truth low-passed to octave c_j: `T_j = G_{c_j}(GT) = residual + Σ_{l ≥ c_j} band_l`, computed with the existing à trous pyramid. `G_0` is the full image.
- Default cutoffs for `bicycle` (l_max 7): **c = [4, 2, 1, 0]**. They are taken from E0's band-fit times: band 4 fits at about 1.9k steps, band 2 at about 5.9k, band 1 at about 13.3k.
- Cutoffs are given as octaves, so they carry over to scenes with a different `l_max`.

### Stages

- Training runs K stages. Stage j trains only level j's Gaussians (the active set). Levels below j are frozen: no gradient step on any of their parameters (means, scales, quats, opacity, SH).
- Loss in stage j: the usual `(1-λ) L1 + λ (1-SSIM)` between `render(levels ≤ j)` and `T_j`.
  - The raw render is compared with the blurred target, so a coarse level learns to *be* blurry.
  - Do not blur the render instead. That lets small, sharp Gaussians stand in for a blurry patch, and it is the target mismatch the gradient maps showed for the band loss.
- Stage boundaries are fixed and set by config. Default **[0, 2k), [2k, 6k), [6k, 14k), [14k, 30k)**, which tracks when vanilla fits each octave.
  - A resolved, error-driven boundary (like `ResolvedBandScheduler`) is a later option. Fixed boundaries are easier to compare first.

### Composition

- **Alpha compositing of the union** (default): levels ≤ j are depth-sorted and blended together in one `rasterization` call.
  - Level j's render can never change after its stage ends. The LOD guarantee holds by construction.
  - New Gaussians add detail by occluding, or blending in front of, coarse ones.
- **Fade variant** (`--lod-fade`):
  - Each frozen Gaussian gets one learnable opacity-logit offset per *later* level.
  - When rendering levels ≤ j, a level-i Gaussian (i < j) uses opacity `σ(o + Δ_{i→j})`; for j = i the offset is 0.
  - This lets fine levels fade out coarse blobs without breaking any coarser level's render. The cost is one float per Gaussian per later level, versus a full copy in Lavi et al.
  - This addresses the main risk below. Prior art: this is essentially LapisGS's dynamic opacity (see risks).
- Not planned: signed additive residual colours as in Lavi et al. They need a separate render per level and give up ordinary alpha compositing.

### Spawning each level (stage boundary j → j+1)

- DefaultStrategy can only grow from existing Gaussians, so the new active set needs seeds. At the boundary:
  1. Accumulate the screen-space gradient of the level j+1 loss **with respect to the frozen means** for `spawn_window` steps (default 200, no optimizer step).
  2. Seed level j+1 with copies of the frozen Gaussians whose gradient is above τ, sized like a vanilla split: scale ÷ 1.6, two samples per parent. Their opacity starts at `init_opa` and their SH is copied from the parent.
- Level 0 starts from SfM points, as in vanilla.
- The full-resolution error stays the densification signal, per the mechanism result. Bands only decide *what each level is asked to fit*.
- Alternative to ablate only if spawning is a problem: seed from a random subset of SfM points.

### Densification inside a stage

- Unchanged DefaultStrategy (clone, split, prune, opacity reset), operating on the active set only. Frozen Gaussians are never pruned, split or reset.
- Per-stage schedule, relative to the stage start:
  - `refine_start` = +100.
  - `refine_stop` = stage end − 500. In the last stage, stop at 15k, as in vanilla.
  - Opacity reset every 3k inside the stage, never within 1k of its end.
- τ stays at the vanilla 0.0002. Blurred targets should already densify less on coarse levels; if counts come out low, tune τ per level.
- SH degree: the vanilla ramp (+1 per 1k steps) is unchanged. Level 0 freezes at degree 2, which is fine for a low-pass.

## Implementation

**`hierarchical_gs/lod.py` (new)**
- `FrozenLevels`: holds the frozen tensors (no grad), a per-Gaussian `level` (int8), the fade offsets (`nn.Parameter [N_frozen, K]`, with entries for coarser or equal levels masked to 0), and the tracking arrays carried over from the strategy.
  - `freeze(active_params, tracking, level)`: appends the active Gaussians.
  - `gather(max_level, fade=True)`: returns the frozen parameters for levels ≤ max_level, with faded opacities.
- `lowpass_target(img, c, l_max)`: G_c via successive dilated blurs, stopping at octave c (cheaper than the full pyramid).
- `spawn_from_grad(frozen, grad_accum, count, tau)`: returns new active parameters.

**Trainer (`gsplat_simple_trainer.py`, MARK: LOD blocks)**
- Config: `lod_cutoffs: Optional[List[int]] = None` (None means off), `lod_stage_ends: List[int]`, `lod_fade: bool = False`, `lod_spawn_window: int = 200`.
- `rasterize_splats`: concatenates `frozen.gather(current_level)` with `self.splats`. The active set is always the last rows. `info["means2d"]` and its gradient are sliced to the active rows before the strategy sees them.
  - Implementation detail: pass `means2d` through and slice `info["gaussian_ids"]`/radii, or clamp the frozen rows' radii to 0 in the strategy's view. The second is simpler with `packed=False`.
- Stage boundary:
  1. `frozen.freeze(...)`.
  2. Spawn window (renders and backward with frozen means requiring grad, no step).
  3. `create_splats_with_optimizers` for the new active set.
  4. `strategy.initialize_state()` and reset tracking.
  5. Fade offsets go into their own Adam (lr 0.05, like opacities).
- Band diagnostics, the cohort recorder and eval run as today against the full render. A new `_eval_levels(step)` renders each finished level and logs `lod/psnr_level{j}` (against T_j), `lod/lowpass_psnr_level{j}` and `lod/n_level{j}`.
- Checkpoints save `frozen` (tensors, levels, fade offsets) next to `splats`, so `lod_test.py` can load both.

**`lod_test.py`**
- Add a `levels` ordering for runs with `frozen` in the checkpoint: the prefixes are levels ≤ j instead of fractions, with the same metrics.
- The vanilla birth, opacity and random curves and E0's time curve are the comparisons.

## Experiments (E3)

| Run | What | Purpose |
|---|---|---|
| `lod/bicycle/sanity` | 4 levels, stage ends [500, 1k, 1.5k, 2k] | Plumbing; renders of each level look sensible |
| `lod/bicycle/freeze` | Default | Main result |
| `lod/bicycle/freeze_fade` | `--lod-fade` | Does fading fix occlusion by coarse blobs? |
| `lod/bicycle/joint` | Same stages, nothing frozen (all levels keep training) | What freezing costs at full res, and how much the coarse levels degrade without it (Lavi-like, without duplication) |
| `lod/room/freeze[_fade]` | Indoor, c from room's band times | Scene where band energy rises with octave |

About $1 each on an L4. Sanity first, then the three `bicycle` runs in one sweep (~$3), then `room`.

**Plots**
1. **Rate–distortion per octave:** Gaussian count vs coarsest-octave PSNR (and full PSNR). Lines: freeze levels, freeze_fade levels, joint levels, vanilla birth prefix, vanilla opacity prefix, and E0's time curve.
2. Strip of level renders for one view vs T_j.
3. **Per-level render weight in the final image** (fraction of accumulated alpha from each level). This shows whether coarse blobs dominate (the occlusion risk).
4. Full-model metrics and training time vs E0 and E2b's τ-matched vanilla.
5. **Render FPS per level.**

**Success:** plot 1's freeze or freeze_fade curve lies above E0's time curve at matched count, and full quality is within about 0.2 dB of E0.
**Failure modes to look for:**
- Final quality drops because frozen coarse blobs sit in front of fine geometry (plot 3 high for level 0; fade should fix this).
- Spawning seeds too few Gaussians, so later levels under-densify.

## Main risks

1. **Occlusion by frozen semi-transparent blobs.** Alpha compositing can't remove light that a front Gaussian already contributes. Fade is the fix; plot 3 is the test.
2. **Blurry coarse levels need big Gaussians**, which then also cover regions that fine levels must take over. Same mitigation as 1.
3. **Floaters frozen into level 0** stay in every level. Watch the existing floater and depth diagnostics on the level-0 render.
4. **Prior-work overlap (checked 2026-11-27; this is the real risk):**
   - **LapisGS** (2408.14823): layers trained on an image pyramid (8x→1x). Earlier layers are frozen *except opacity*, which is re-optimized per level (per-level occupancy maps; opacity is interpolated between adjacent levels). Its "Freeze" ablation (opacity fixed too) is bigger and worse. So our `freeze_fade` is essentially LapisGS's dynamic opacity, and our `freeze` is their losing ablation.
   - **LiftGS / "EvoGS" in the PDF** (2606.07179): a coarse set plus a tree of refinements. Each refinement *replaces* a parent with two children learned relative to it (wavelet lifting). It reports LapisGS's cumulative layers as about 2x redundant.
   - **Lavi et al.** (2503.21226): frequency levels via duplication and joint training.
   - What is left that is ours: (a) blurred full-resolution octave targets instead of downsampled images (probably a small difference, since downsampling is also a low-pass); (b) one ~30k-step run with level timing taken from vanilla's own fit order; (c) the analysis that vanilla's coarse level is cheap and then lost. Not new: freezing, per-level opacity fade.
   - A direct LapisGS baseline is cheap (`pip install lapisgs`).

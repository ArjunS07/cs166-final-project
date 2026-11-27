# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

CS 166 (Caltech) final project, being extended into a workshop paper: **a spectral curriculum for 3D Gaussian Splatting**.

Natural images have a 1/f² power spectrum, so their energy is spread roughly equally across octaves. Standard 3DGS supervises every frequency from step 0, so early densification reacts to fine detail the model can't yet place. The method supervises octave bands coarse to fine instead:

1. **Decompose** the error image into octave bands with an undecimated (à trous) Laplacian pyramid. Undecimated so the gradients that drive densification don't depend on sub-pixel shifts.
2. **Open bands coarse to fine** (`band_schedule="resolved"`): the next finer band opens once the finest open band's error is small relative to that band's natural energy in the training images, with a per-band step ceiling.
3. **Calibrate densification**: scale the band loss so its screen-space gradients match the base L1+SSIM loss, so the densification threshold means the same thing throughout.

Once every band is open, the loss blends back to standard L1+SSIM.

Old results in `results/bicycle/` and the report in `writing/` come from an earlier version (fixed schedule, no calibration, full resolution, non-standard test split). Don't compare new runs against them.

## Commands

```bash
uv sync                    # Linux with CUDA: includes gsplat + fused-ssim (compiled)
uv sync --group analysis   # adds pandas/seaborn
uv run ruff check hierarchical_gs/ && uv run ruff format hierarchical_gs/
```

On macOS, gsplat and fused-ssim are skipped (CUDA-only), so training can't run locally. Training runs on Modal (`modal_app.py`, details in `docs/modal_spec.md`):

```bash
modal run modal_app.py::prepare_data                          # once: dataset -> volume
modal run modal_app.py::sweep --file sweeps/sanity.toml       # dry run: plan + cost
modal run modal_app.py::sweep --file sweeps/sanity.toml --yes # launch
modal run modal_app.py::run --scene bicycle --name test --args "--max-steps 2000"
modal run modal_app.py::pull --path baseline                  # results -> ./results/
modal serve modal_app.py                                      # live TensorBoard
```

The reference baseline (vanilla 3DGS, `bicycle`, standard protocol) lives at `baseline/bicycle/vanilla_s0` on the `cs166-results` volume and is never overwritten; include it in every comparison. Launching refuses uncommitted changes to `hierarchical_gs/` or the dependencies (override with `--allow-dirty`), and every run records its commit.

Training directly on a Linux GPU machine instead. The repo root must be on `PYTHONPATH`, because the trainer imports both `hierarchical_gs.*` and its sibling `utils`:

```bash
# Our method (defaults: resolved schedule, calibrated densification)
PYTHONPATH=. uv run python hierarchical_gs/gsplat_simple_trainer.py default \
  --data-dir data/360_v2/bicycle --data-factor 4 \
  --result-dir results/bicycle_ours --disable-viewer

# Vanilla 3DGS baseline (same diagnostics, no band loss)
... --no-use-hierarchical

# Ablations
... --band-schedule fixed                # hand-tuned geometric schedule
... --no-calibrate-densification

# Evaluate a checkpoint only
... --ckpt results/bicycle_ours/ckpts/ckpt_29999_rank0.pt
```

Standard protocol: factor 4 for outdoor Mip-NeRF 360 scenes and factor 2 for indoor (`--data-factor 2`), holding out every 8th image. The defaults (`data_factor=4`, `test_every=8`) already match the outdoor protocol.

## Code map

Everything lives in `hierarchical_gs/`.

- **`pyramid.py`**
  - `build_pyramid_fullres(img, l_max)`: à trous pyramid with dilation 2^l. Returns `bands (L, N, C, H, W)` and `residual`. Bands plus residual reconstruct the input exactly.
  - `ResolvedBandScheduler`: the resolved schedule (`resolved_rho`, `resolved_min_band_iters`, `resolved_max_band_iters`).
  - `band_activity_coefficient`: the old fixed geometric schedule, kept as an ablation.
  - `DensificationCalibrator`: tracks the base/band gradient ratio and returns the band-loss scale.
- **`diagnostics.py`**: everything in `docs/diagnostics_spec.md`.
  - natural band energy of the training images; per-band error helpers
  - snapshot images (depth, normals, per-band error maps); flicker metric
  - `InstrumentedDefaultStrategy`: a copy of gsplat's `DefaultStrategy` with the same settings, plus densification stats, per-Gaussian birth tracking (kept in the strategy `state` dict so it survives clone/split/prune), and the opacity-reset workaround
- **`gsplat_simple_trainer.py`**: fork of gsplat's `simple_trainer`; custom sections are marked `# MARK:`. The `Config` dataclass holds all flags: band loss (`use_hierarchical`, `band_schedule`, `resolved_*`), calibration (`calibrate_densification`, `calib_*`), blend (`blend_delay_after_all_active`, `blend_duration`) and diagnostics (`diag_every`, `snapshot_*`, `track_gaussians`, `fix_opacity_reset`, …).

## Conventions

- **Band index**: 0 = finest, L−1 = coarsest; the residual is separate. Default `L` comes from the image size.
- **Units**: errors and natural energies are mean |·| in [0, 1] pixel units; dataset images are 0–255 and must be divided by 255.
- **All runs log the same diagnostics**, vanilla included, so comparisons are like for like. Keep it that way when adding logging.
- **gsplat is pinned** in `pyproject.toml` to a `main` commit from 2026-06-04 (it still reports `__version__` 1.5.3). Don't switch to the PyPI 1.5.3 release: it lacks APIs the trainer uses and never resets opacity. `fix_opacity_reset` is a harmless safety net on the pinned commit.
- Tests are ad hoc. The schedulers, calibrator, pyramid and tracking can be checked on CPU (gsplat's clone/split/prune ops run on CPU); the full trainer needs a GPU.

## Docs

- `docs/diagnostics_spec.md`: what is logged and why.
- `docs/modal_spec.md`: Modal integration plan (data volume, training function, sweeps).

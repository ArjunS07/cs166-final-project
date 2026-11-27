# Modal integration spec

Status: implemented in `modal_app.py`; not yet run. Replaces the Colab workflow.

## Goals

1. **One command per run or sweep** from the laptop: `modal run modal_app.py::run …` or `::sweep …`.
2. **Reproducible environment**: gsplat, fused-ssim and torch pinned and compiled once into a cached image.
3. **Data downloaded once** into a Modal Volume, never through Google Drive.
4. **Results survive preemption and are easy to pull back** for TensorBoard and analysis.
5. **Hard to overspend**: cheap GPU by default, cost estimate before every sweep, timeouts, skip completed runs.
6. **Delete the Colab-specific infrastructure.**

Budget context: ~$100 of Modal credit. On an L4 ($0.80/hr) a 30k-step factor-4 run is expected to take roughly an hour (to be measured in the smoke run), so ~$1 per run.

## Layout

```
modal_app.py            # image, volumes, prepare_data, train/run, sweep, pull, tensorboard
sweeps/
  sanity.toml           # 2k-step check of both code paths
  baseline.toml         # the fixed reference baseline (vanilla, bicycle)
```

## Image

- Base: `nvidia/cuda:13.0.2-devel-ubuntu22.04` with Python 3.12 (`modal.Image.from_registry(..., add_python="3.12")`). CUDA 13.0 matches the PyPI torch 2.12 wheels; the *devel* image provides `nvcc` for compiling.
- Dependencies installed from `uv.lock` with `uv sync --frozen` (torch 2.12, gsplat and fused-ssim pinned by commit).
- **The dependency step runs with a GPU attached** (L4): fused-ssim only compiles its CUDA kernel when a GPU is visible. The step then checks that both CUDA extensions import, and fails the build otherwise.
- **gsplat pinned to git commit `4e52698`** (in `pyproject.toml`) (gsplat `main` on 2026-06-04, the day of the Colab run). Not the 1.5.3 release: the trainer was forked from a recent gsplat `simple_trainer` and uses APIs that 1.5.3 lacks (e.g. `RasterizeMode`, exposure handling, PPISP). Built with `--no-build-isolation` and `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"` (A100, A10, L4, H100) so the image runs on any of them.
- `fused-ssim` from git, pinned to a commit, built for the same GPUs via `CUDA_ARCHITECTURES`.
- Compilation happens once at image build and is cached by Modal; only a dependency change triggers a rebuild.
- Project code is added with `image.add_local_dir(..., copy=False)`, so code changes don't rebuild the image. `PYTHONPATH` includes the repo root and `hierarchical_gs/` (the trainer imports both `hierarchical_gs.*` and top-level `utils`).
- The image installs from the same `uv.lock` as local development, so the environments agree.

## Volumes

| Volume | Mount | Contents |
|---|---|---|
| `mipnerf360` | `/data` | `360_v2/<scene>/` for all 9 scenes (images at full res and ÷2, ÷4, ÷8, plus COLMAP `sparse/`) |
| `cs166-results` | `/results` | `<sweep>/<scene>/<run>/` with the trainer's normal output tree |

Storage is about $0.09/GiB/month, so the dataset costs roughly $1–2/month. The full-resolution `images/` folders have to stay because the COLMAP parser reads file names from them.

## Functions

### `prepare_data` (CPU, run once)
- Downloads `360_v2.zip` and `360_extra_scenes.zip` (URLs already in `hierarchical_gs/datasets/download_dataset.py`) into `/data`, unzips, deletes the zips, and checks that each scene has `sparse/0` and `images_4`/`images_2`.
- Idempotent: skips scenes that are already present.
- Runs on CPU, so it costs cents, not GPU time.

### `train` (GPU function) and `run` (local entrypoint)
`modal run modal_app.py::run --scene bicycle --name sanity --args "--max-steps 2000"` launches one `train` call with the local git commit.
- Defaults: GPU `L4`, timeout 3 h, `retries=0`.
- Factor: 4 for outdoor scenes and 2 for indoor (standard 3DGS protocol) unless overridden.
- Calls the trainer as a subprocess:
  `python hierarchical_gs/gsplat_simple_trainer.py default --data-dir /data/360_v2/<scene> --data-factor <f> --result-dir <local> --disable-viewer <args…>`
  with logs streamed to the Modal console.
- **Writes to local disk, syncs to the Volume.** The trainer writes to `/tmp/run`; a background thread copies it to `/results/<sweep>/<scene>/<run>/` every 5 minutes and once at the end, then commits the Volume. This keeps TensorBoard and snapshot writes fast and means a preempted run still leaves its logs behind.
- **Skips completed runs**: `modal_run.json` records `running` / `complete` / `failed`; a `complete` run returns immediately and is never overwritten. Partial output from an interrupted attempt is moved aside to `<run>_partial_<time>`. Re-running a sweep only launches what's missing.
- **Provenance**: `GIT_COMMIT` is set from the local repo at launch (the trainer's `git_commit()` falls back to it, since `.git` isn't shipped). Launching refuses if `hierarchical_gs/` has uncommitted changes, unless `--allow-dirty` is passed, in which case the commit is recorded as `<hash>-dirty`.
- Writes `modal_run.json` next to the results: GPU type, wall time, estimated cost, command line, commit.

### `sweep` (local entrypoint)
`modal run modal_app.py::sweep --file sweeps/sanity.toml [--yes]`
- Reads a TOML file of runs (below; TOML because Python reads it without extra packages), expands scene × variant × seed, and drops runs that are already complete. Run names are `<variant>_s<seed>`.
- Prints the plan and an **estimated cost** (runs × expected hours × GPU rate) and stops unless `--yes` is given.
- Launches the remaining runs in parallel with `train.spawn`, and waits.

```toml
# sweeps/sanity.toml
name = "sanity"
gpu = "L4"
expected_hours_per_run = 0.2
scenes = ["bicycle"]
seeds = [0]
args = ["--max-steps", "2000", "--eval-steps", "2000", "--save-steps", "2000", "--disable-video"]

[variants]
vanilla = ["--no-use-hierarchical"]
ours = []  # defaults: resolved schedule + calibrated densification
```

### `pull` (local entrypoint)
`modal run modal_app.py::pull --path baseline` downloads results into `./results/`, skipping checkpoints unless `--include-ckpts`.

### `tensorboard` (optional, CPU)
`modal serve modal_app.py` serves TensorBoard over `/results` at a temporary URL, so runs can be watched live without downloading anything. CPU only; stops when you stop `modal serve`.

## Trainer changes

- Added `seed: int = 42` to `Config`, used in `set_random_seed(cfg.seed + local_rank)` (previously hard-coded). Sweeps pass `--seed`.
- No other changes: the trainer already writes everything under `result_dir`.

## Cost controls

- Default GPU is L4 (the cheapest one with enough memory at factor 4); `--gpu A100` per run or per sweep when needed.
- Every sweep prints its estimated cost and requires `--yes`.
- 3-hour timeout per run; completed runs are never re-run.
- **Set a budget limit on the Modal workspace** in its billing settings as a backstop.
- **Preemption**: Modal GPU containers can be preempted. The trainer has no resume support, so a preempted run restarts from scratch; the periodic sync keeps its partial logs. If preemption turns out to be frequent, adding checkpoint-resume is the follow-up (it needs optimizer, strategy, scheduler and tracking state).

## Launch plan

1. `modal run modal_app.py::prepare_data` (CPU; downloads ~all 9 scenes once).
2. `modal run modal_app.py::sweep --file sweeps/sanity.toml --yes`: vanilla and ours for 2k steps each, checking the image, data, band loss, calibration, diagnostics and eval.
3. `modal run modal_app.py::sweep --file sweeps/baseline.toml --yes`: **the reference baseline**, vanilla 3DGS on `bicycle` for 30k steps under the standard protocol, saved at `baseline/bicycle/vanilla_s0`. This run is the fixed reference for every later plot.
4. Use the baseline's wall time to set `expected_hours_per_run` for later sweeps.

Expected cost: the first image build (a GPU-attached compile, cached afterwards), two ~10-minute sanity runs, and one ~1-hour baseline: a few dollars in total.

## Cleanup (Colab-specific and stale infrastructure)

| Item | Status | Proposed action |
|---|---|---|
| `hierarchical_gs/hierarchical_3dgs.ipynb` (tracked) | Colab runner: clones the repo with a hardcoded GitHub token, mounts Drive, installs deps at runtime, zips results for download | **Delete.** Revoke the token first (it's in public git history). |
| `hierarchical_3dgs.ipynb` (top level, untracked, 32 MB) | Colab analysis notebook with outputs | Delete from the repo folder; the useful pieces (per-band error plots) are superseded by `diagnostics.py`. Keep a copy outside the repo if wanted. **Needs your OK** (untracked, so deletion is permanent). |
| `explore_data.ipynb` (untracked) | Local dataset exploration via nerfbaselines with hard-coded Mac paths | Delete; replaced by `prepare_data`. **Needs your OK.** |
| `pyproject.toml` / `uv.lock` | `gsplat>=1.5.3` (wrong: lacks APIs the trainer uses, and has the opacity-reset bug); missing deps the Colab notebook added at runtime (`tyro`, `torchmetrics`, `fused-ssim`, `opencv`, …) | Pin gsplat to `4e52698` and fused-ssim to a commit, add the missing deps, regenerate the lock. |
| `grad_use_second_forward` config | Colab T4 memory workaround for the gradient-plateau scheduler | Remove along with that scheduler (next row), or keep as-is if the scheduler stays. |
| `loss_plateau` and `gradient_plateau` schedulers | Superseded by `resolved`; not Colab-specific | **Optional**: remove to cut ~250 lines. Keep `fixed` as the hand-tuned baseline for the ablation. |
| `blend_losses_start/end` config | Dead (dynamic blend overrides them) | Remove. |
| `CLAUDE.md`, `README.md` | Describe Colab and a stale 14k–17k blend schedule | Rewrite around Modal, the resolved schedule and diagnostics. |
| `3dgs-python/` | Shows as deleted in your working tree; this is the from-scratch renderer described in the report's appendix | Not Colab-related. **Your call**: commit the deletion or restore it. |
| `logs/err-old-renderer/`, `results/bicycle/` | Untracked outputs from old runs (`results/` is gitignored) | Leave in place; not part of the repo. |
| `.claude/worktrees/agent-…` | Stale agent worktree and branch | `git worktree prune` and delete the branch. |

## Open questions

1. GPU default: L4 is cheapest per hour, but an A10 or A100 may be cheaper per run if it's more than ~1.3× or ~2.6× faster. The smoke run's timings answer this.
2. Pin gsplat at `4e52698` (continuity with the Colab run) or move to current `main`? Newer `main` adds sparse "top contributing Gaussian IDs" rasterization, which would make floater forensics much easier, at the cost of possible API drift. Proposal: start at `4e52698`, revisit when building the forensics tool.

"""Modal integration: data volume, training runs, sweeps, results (docs/modal_spec.md).

Usage (from the repo root, on your laptop):
    modal run modal_app.py::prepare_data                       # once: Mip-NeRF 360 -> volume
    modal run modal_app.py::run --scene bicycle --name sanity \
        --args "--max-steps 2000 --eval-steps 2000 --save-steps 2000"
    modal run modal_app.py::sweep --file sweeps/baseline.toml  # prints plan + cost
    modal run modal_app.py::sweep --file sweeps/baseline.toml --yes
    modal run modal_app.py::pull --path baseline               # results -> ./results/
    modal serve modal_app.py                                   # live TensorBoard

Runs are written to the `cs166-results` volume at <sweep>/<scene>/<run>/. A run with a
`modal_run.json` whose status is "complete" is never re-run or overwritten.
"""

import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import threading
import time

try:
    import tomllib  # Python 3.11+
except ImportError:  # only needed by `sweep`
    tomllib = None

import modal

APP_NAME = "cs166-spectral"
REPO = pathlib.Path(__file__).parent
PROJECT = "/root/project"  # code location inside the container

# Scene lists and the standard 3DGS resolution protocol
OUTDOOR = ["bicycle", "garden", "stump", "flowers", "treehill"]
INDOOR = ["room", "counter", "kitchen", "bonsai"]
FACTOR = {**{s: 4 for s in OUTDOOR}, **{s: 2 for s in INDOOR}}

# $/hour, for cost estimates only (Modal pricing, Nov 2026)
GPU_RATE = {
    "T4": 0.59,
    "L4": 0.80,
    "A10": 1.10,
    "L40S": 1.95,
    "A100": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}

DATA_URLS = [
    "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip",
]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("mipnerf360", create_if_missing=True)
results_vol = modal.Volume.from_name("cs166-results", create_if_missing=True)

# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------

# Training image. gsplat and fused-ssim compile CUDA code at install; fused-ssim only
# builds its CUDA kernel when a GPU is visible, so the dependency step runs with one.
# Both are built for A100 (8.0), A10 (8.6), L4/L40S (8.9) and H100 (9.0). The result
# is cached: only a change to pyproject.toml / uv.lock rebuilds it.
train_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build", "libglib2.0-0")
    .pip_install("uv")
    .env(
        {
            "UV_PROJECT_ENVIRONMENT": "/usr/local",  # install into the system Python
            "UV_PYTHON_DOWNLOADS": "never",
            "UV_COMPILE_BYTECODE": "1",
            "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",  # gsplat
            "CUDA_ARCHITECTURES": "80;86;89;90",  # fused-ssim
            "MAX_JOBS": "16",
            # Modal's add_python Python was built with clang, so its build settings
            # default to clang++, which this image doesn't have. Use gcc/g++ (what
            # PyTorch itself is built with) for the CUDA extensions.
            "CC": "gcc",
            "CXX": "g++",
            "LDSHARED": "gcc -pthread -shared",
        }
    )
    .add_local_file(REPO / "pyproject.toml", "/build/pyproject.toml", copy=True)
    .add_local_file(REPO / "uv.lock", "/build/uv.lock", copy=True)
    .run_commands(
        "cd /build && uv sync --frozen --no-dev --no-install-project",
        # Fail the build if either CUDA extension is missing
        'python -c "from gsplat.cuda._backend import _C; assert _C is not None; '
        "import fused_ssim_cuda; print('gsplat + fused-ssim CUDA OK')\"",
        gpu="L4",
    )
    .env(
        {"PYTHONPATH": f"{PROJECT}:{PROJECT}/hierarchical_gs", "PYTHONUNBUFFERED": "1"}
    )
    # Project code: added at container start, so code changes don't rebuild the image
    .add_local_dir(
        REPO / "hierarchical_gs",
        f"{PROJECT}/hierarchical_gs",
        ignore=["**/__pycache__", "**/*.ipynb", "**/.DS_Store"],
    )
)

light_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "unzip")
    .pip_install("tensorboard")
)

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


@app.function(
    image=light_image,
    volumes={"/data": data_vol},
    timeout=3 * 3600,
    cpu=4,
)
def prepare_data():
    """Download all 9 Mip-NeRF 360 scenes into the `mipnerf360` volume (idempotent)."""
    root = pathlib.Path("/data/360_v2")
    root.mkdir(parents=True, exist_ok=True)
    scenes = OUTDOOR + INDOOR

    def ok(scene):
        d = root / scene
        return (
            (d / "sparse" / "0").is_dir()
            and (d / "images").is_dir()
            and (d / f"images_{FACTOR[scene]}").is_dir()
        )

    missing = [s for s in scenes if not ok(s)]
    if not missing:
        print("All scenes present:", scenes)
        return
    print("Missing:", missing)
    # Download and unzip on the volume itself (no large local disk needed); the
    # scratch folder is removed at the end.
    tmp = pathlib.Path("/data/_download")
    tmp.mkdir(exist_ok=True)
    for url in DATA_URLS:
        zip_path = tmp / url.rsplit("/", 1)[1]
        print("Downloading", url)
        subprocess.run(["wget", "-q", "-O", str(zip_path), url], check=True)
        out = tmp / zip_path.stem
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(out)], check=True)
        zip_path.unlink()
        # Scenes may sit at the top level or one directory down
        for sparse in list(out.rglob("sparse")):  # list first: we move dirs
            scene_dir = sparse.parent
            name = scene_dir.name
            if name in scenes and not ok(name):
                dest = root / name
                if dest.exists():
                    shutil.rmtree(dest)
                print(f"  {name} -> {dest}")
                shutil.move(str(scene_dir), str(dest))  # same volume: a cheap rename
        shutil.rmtree(out)
    shutil.rmtree(tmp, ignore_errors=True)
    data_vol.commit()
    still = [s for s in scenes if not ok(s)]
    if still:
        raise RuntimeError(f"Scenes still missing after download: {still}")
    print("All scenes present:", scenes)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _sync(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy new or changed files from src to dst (by size and mtime)."""
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        target = dst / path.relative_to(src)
        st = path.stat()
        try:
            tst = target.stat()
            if tst.st_size == st.st_size and int(tst.st_mtime) >= int(st.st_mtime):
                continue
        except FileNotFoundError:
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _status(dest: pathlib.Path):
    try:
        return json.loads((dest / "modal_run.json").read_text()).get("status")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@app.function(
    image=train_image,
    gpu="L4",
    timeout=3 * 3600,
    retries=0,
    volumes={"/data": data_vol, "/results": results_vol},
)
def train(
    scene: str,
    run_name: str,
    sweep: str = "adhoc",
    args: list = (),
    factor: int = 0,
    git_commit: str = "unknown",
    gpu_label: str = "L4",
    sync_every_s: int = 300,
) -> dict:
    """One training run. Results go to /results/<sweep>/<scene>/<run_name>/."""
    dest = pathlib.Path("/results") / sweep / scene / run_name
    if _status(dest) == "complete":
        print(f"{dest} is already complete; skipping.")
        return {"run": str(dest), "status": "skipped"}
    if dest.exists():  # partial output from an interrupted attempt: keep it aside
        aside = dest.with_name(f"{run_name}_partial_{int(time.time())}")
        dest.rename(aside)
        print(f"Moved partial results to {aside}")
    dest.mkdir(parents=True)

    local = pathlib.Path("/tmp/run")
    shutil.rmtree(local, ignore_errors=True)
    local.mkdir(parents=True)
    factor = factor or FACTOR.get(scene, 4)
    cmd = [
        sys.executable,
        "hierarchical_gs/gsplat_simple_trainer.py",
        "default",
        "--data-dir",
        f"/data/360_v2/{scene}",
        "--data-factor",
        str(factor),
        "--result-dir",
        str(local),
        "--disable-viewer",
        *args,
    ]
    meta = {
        "status": "running",
        "scene": scene,
        "run": run_name,
        "sweep": sweep,
        "factor": factor,
        "git_commit": git_commit,
        "gpu": gpu_label,
        "command": shlex.join(cmd),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dest / "modal_run.json").write_text(json.dumps(meta, indent=2))
    results_vol.commit()
    print("Running:", meta["command"])

    stop = threading.Event()

    def periodic_sync():
        while not stop.wait(sync_every_s):
            try:
                _sync(local, dest)
                results_vol.commit()
            except Exception as e:  # never let syncing kill the run
                print("sync failed:", e)

    syncer = threading.Thread(target=periodic_sync, daemon=True)
    syncer.start()
    t0 = time.time()
    env = {**os.environ, "GIT_COMMIT": git_commit}
    proc = subprocess.run(cmd, cwd=PROJECT, env=env)
    hours = (time.time() - t0) / 3600
    stop.set()
    syncer.join(timeout=60)

    _sync(local, dest)
    meta.update(
        {
            "status": "complete" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "hours": round(hours, 3),
            "est_cost_usd": round(hours * GPU_RATE.get(gpu_label, 0.0), 2),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    (dest / "modal_run.json").write_text(json.dumps(meta, indent=2))
    results_vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed ({proc.returncode}); logs in {dest}")
    return {
        "run": str(dest),
        "status": "complete",
        "hours": meta["hours"],
        "est_cost_usd": meta["est_cost_usd"],
    }


@app.function(image=light_image, volumes={"/results": results_vol})
def run_statuses(paths: list) -> dict:
    """Status of each results path ("complete", "running", "failed" or None)."""
    return {p: _status(pathlib.Path("/results") / p) for p in paths}


@app.function(image=light_image, timeout=24 * 3600)
def run_sweep(name: str, gpu: str, todo: list, commit: str) -> list:
    """Launch a sweep's runs from Modal and wait for them.

    Running the orchestration here (not on the laptop) means a detached sweep keeps
    every run alive after the local terminal closes; Modal only keeps the last
    function a detached local entrypoint started, which is this one.
    """
    fn = train.with_options(gpu=gpu)
    calls = [(r, fn.spawn(r[0], r[1], name, r[2], 0, commit, gpu)) for r in todo]
    results = []
    for (scene, run_name, _), call in calls:
        try:
            results.append(call.get())
        except Exception as e:
            results.append({"run": f"{name}/{scene}/{run_name}", "status": "failed",
                            "error": str(e)[:500]})
        print(results[-1])
    return results


# --------------------------------------------------------------------------------------
# Local entrypoints
# --------------------------------------------------------------------------------------


def _local_commit(allow_dirty: bool) -> str:
    def git(*a):
        return subprocess.run(
            ["git", *a], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()

    commit = git("rev-parse", "HEAD") or "unknown"
    dirty = git(
        "status", "--porcelain", "--", "hierarchical_gs", "pyproject.toml", "uv.lock"
    )
    if dirty:
        if not allow_dirty:
            raise SystemExit(
                "Uncommitted changes in hierarchical_gs/ or dependencies:\n"
                f"{dirty}\nCommit them, or pass --allow-dirty to record the run as "
                f"{commit[:8]}-dirty."
            )
        commit += "-dirty"
    return commit


@app.local_entrypoint()
def run(
    scene: str,
    name: str,
    args: str = "",
    sweep: str = "adhoc",
    gpu: str = "L4",
    factor: int = 0,
    allow_dirty: bool = False,
):
    """Launch a single training run and wait for it."""
    commit = _local_commit(allow_dirty)
    rate = GPU_RATE.get(gpu, 0.0)
    print(f"{sweep}/{scene}/{name} on {gpu} (${rate:.2f}/h), commit {commit[:12]}")
    result = train.with_options(gpu=gpu).remote(
        scene, name, sweep, shlex.split(args), factor, commit, gpu
    )
    print(result)


def expand_sweep(spec: dict) -> list:
    """(scene, run_name, args) for every scene × variant × seed in a sweep spec."""
    common = list(spec.get("args", []))
    runs = []
    for scene in spec["scenes"]:
        if scene not in FACTOR:
            raise SystemExit(f"Unknown scene {scene!r}; expected one of {list(FACTOR)}")
        for variant, vargs in spec["variants"].items():
            for seed in spec.get("seeds", [0]):
                run_args = common + list(vargs) + ["--seed", str(seed)]
                runs.append((scene, f"{variant}_s{seed}", run_args))
    return runs


@app.local_entrypoint()
def sweep(
    file: str, yes: bool = False, allow_dirty: bool = False, retry_running: bool = False
):
    """Launch every not-yet-complete run in a sweep file (TOML). Dry run unless --yes."""
    if tomllib is None:
        raise SystemExit("sweep needs Python 3.11+ (tomllib) for the local Modal CLI")
    with open(file, "rb") as f:
        spec = tomllib.load(f)
    name = spec["name"]
    gpu = spec.get("gpu", "L4")
    hours = float(spec.get("expected_hours_per_run", 1.0))
    runs = expand_sweep(spec)

    statuses = run_statuses.remote([f"{name}/{s}/{r}" for s, r, _ in runs])
    # Skip complete runs, and (unless --retry-running) runs still marked running:
    # relaunching a live run would move its output aside. A run that died mid-way
    # stays "running" forever; --retry-running relaunches those.
    skip = {"complete"} if retry_running else {"complete", "running"}
    todo = [r for r in runs if statuses[f"{name}/{r[0]}/{r[1]}"] not in skip]
    rate = GPU_RATE.get(gpu, 0.0)
    print(
        f"Sweep '{name}': {len(runs)} runs, {len(runs) - len(todo)} complete or running."
    )
    for scene, run_name, args in runs:
        st = statuses[f"{name}/{scene}/{run_name}"] or "new"
        print(f"  {scene:10s} {run_name:24s} [{st}] {shlex.join(args)}")
    print(
        f"To launch: {len(todo)} runs on {gpu} × ~{hours:g} h × ${rate:.2f}/h "
        f"≈ ${len(todo) * hours * rate:.2f}"
    )
    if not todo:
        return
    if not yes:
        print("Dry run. Re-run with --yes to launch.")
        return
    commit = _local_commit(allow_dirty)
    print(
        f"Launching {len(todo)} runs from Modal (commit {commit[:12]}). With "
        "--detach you can close this terminal; check progress by re-running the dry run."
    )
    results = run_sweep.remote(name, gpu, todo, commit)
    failed = [r for r in results if r.get("status") == "failed"]
    for r in results:
        print("  ", r)
    print(f"Finished: {len(results) - len(failed)} ok, {len(failed)} failed.")


@app.local_entrypoint()
def pull(path: str = "", dest: str = "results", include_ckpts: bool = False):
    """Download results (default: everything except checkpoints) to ./results/."""
    entries = results_vol.listdir(path or "/", recursive=True)
    n = skipped = 0
    for e in entries:
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        if not include_ckpts and "/ckpts/" in f"/{e.path}":
            skipped += 1
            continue
        local = pathlib.Path(dest) / e.path
        if local.exists() and local.stat().st_size == e.size:
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
            for chunk in results_vol.read_file(e.path):
                f.write(chunk)
        n += 1
    print(f"Downloaded {n} files to {dest}/ ({skipped} checkpoint files skipped).")


# --------------------------------------------------------------------------------------
# Analysis on saved checkpoints
# --------------------------------------------------------------------------------------


@app.function(
    image=train_image,
    gpu="L4",
    timeout=2 * 3600,
    volumes={"/data": data_vol, "/results": results_vol},
)
def analyze(run: str, script: str = "lod_test", args: str = "") -> None:
    """Run an analysis script (hierarchical_gs/<script>.py) on a finished run's checkpoints.

    modal run modal_app.py::analyze --run baseline/bicycle/vanilla_s0 --script lod_test
    modal run modal_app.py::analyze --run baseline/bicycle/vanilla_s0 --script birth_timing
    Output goes under <run>/ on the results volume; fetch with `pull --path <run>`.
    """
    dest = pathlib.Path("/results") / run
    meta = json.loads((dest / "modal_run.json").read_text())
    scene = meta["scene"]
    cmd = [
        sys.executable,
        f"hierarchical_gs/{script}.py",
        "--run-dir",
        str(dest),
        "--data-dir",
        f"/data/360_v2/{scene}",
        "--factor",
        str(meta.get("factor", FACTOR.get(scene, 4))),
        *shlex.split(args),
    ]
    print("Running:", shlex.join(cmd))
    proc = subprocess.run(cmd, cwd=PROJECT)
    results_vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed ({proc.returncode})")


# --------------------------------------------------------------------------------------
# TensorBoard (modal serve modal_app.py)
# --------------------------------------------------------------------------------------


@app.function(image=light_image, volumes={"/results": results_vol}, timeout=12 * 3600)
@modal.concurrent(max_inputs=100)
@modal.web_server(port=6006, startup_timeout=120)
def tensorboard():
    """Live TensorBoard over the results volume. Reloads the volume every minute."""

    def reload_loop():
        while True:
            time.sleep(60)
            try:
                results_vol.reload()
            except Exception as e:
                print("volume reload skipped:", e)

    threading.Thread(target=reload_loop, daemon=True).start()
    subprocess.Popen(
        [
            "tensorboard",
            "--logdir",
            "/results",
            "--host",
            "0.0.0.0",
            "--port",
            "6006",
            "--reload_interval",
            "60",
        ]
    )

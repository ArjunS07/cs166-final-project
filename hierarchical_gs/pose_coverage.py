"""Coverage predicted from camera poses + SfM points alone (no trained model).

Coverage = (Gaussians in the scene) / (Gaussians a single view uses) = 1 / mean(f),
where f is the fraction of training views a scene point appears in. Here the scene
points are the COLMAP SfM points, and f is estimated two ways:
  f_frustum  fraction of training views where the point projects in front of the
             camera and inside the image (ignores occlusion: an upper bound on f)
  f_track    COLMAP track length / number of images (views where the point was
             matched: a lower bound, since matching misses views)
Compare with the occlusion-aware coverage measured on the trained model by
spectral_stats.py (bicycle 11.7-32, room 8.1-14.1).

Usage:
    python hierarchical_gs/pose_coverage.py --run-dir <run> --data-dir <scene> --factor 4
Writes <run>/pose_coverage/pose_coverage.json.
"""

import argparse
import json
import pathlib

import numpy as np

from hierarchical_gs.datasets.colmap import Parser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = pathlib.Path(args.run_dir)
    out = pathlib.Path(args.out) if args.out else run / "pose_coverage"
    out.mkdir(parents=True, exist_ok=True)

    parser = Parser(
        data_dir=args.data_dir,
        factor=args.factor,
        normalize=True,
        test_every=args.test_every,
    )
    n_img = len(parser.image_names)
    train = np.array([i for i in range(n_img) if i % args.test_every != 0])
    pts = parser.points  # (P, 3), same (normalized) frame as camtoworlds
    P = len(pts)

    in_view = np.zeros(P)
    per_view = []
    for i in train:
        c2w = parser.camtoworlds[i]
        w2c = np.linalg.inv(c2w)
        cam = parser.camera_ids[i]
        K = parser.Ks_dict[cam]
        W, H = parser.imsize_dict[cam]
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        uv = pc[:, :2] / np.maximum(z, 1e-6)[:, None] * [K[0, 0], K[1, 1]] + [
            K[0, 2],
            K[1, 2],
        ]
        vis = (
            (z > 0.01)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < W)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < H)
        )
        in_view += vis
        per_view.append(int(vis.sum()))
    f_frustum = in_view / len(train)

    # Track lengths: number of images each SfM point was matched in
    track = None
    if getattr(parser, "point_indices", None):
        counts = np.zeros(P)
        for idx in parser.point_indices.values():
            np.add.at(counts, idx, 1)
        track = counts
    res = {
        "n_points": P,
        "n_images": n_img,
        "n_train": len(train),
        "frustum": {
            "f_mean": float(f_frustum.mean()),
            "f_median": float(np.median(f_frustum)),
            "coverage": float(1 / max(f_frustum.mean(), 1e-9)),
            "mean_points_per_view": float(np.mean(per_view)),
        },
    }
    if track is not None:
        f_track = track / n_img
        res["track"] = {
            "f_mean": float(f_track.mean()),
            "f_median": float(np.median(f_track)),
            "coverage": float(1 / max(f_track.mean(), 1e-9)),
            "track_median": float(np.median(track)),
        }
    print(json.dumps(res, indent=1))
    (out / "pose_coverage.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "pose_coverage.json")


if __name__ == "__main__":
    main()

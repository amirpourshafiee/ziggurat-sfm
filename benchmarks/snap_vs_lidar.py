"""Does --snap-ground move the dense points toward the true ground, or only make them look flat?

    python benchmarks/snap_vs_lidar.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse --out runs/snap

The model must be metric (a GPS run). Fuses dense depth maps from a contiguous block of views, snaps the
points to the dominant plane the way the command line does, and compares the heights before and
after with the drone's lidar. The lidar scans are put in the model's frame through the
reconstructed camera poses and gridded at 1 m. A cell is flat ground when its lidar heights
(5th to 95th percentile) span under 0.3 m, and structure (roofs, trees, walls) when over 2 m.
For each kind the median and RMS height error of the points is reported with and without
snapping. Snapping is only worth keeping if the flat ground gets closer and the structure does not
get worse."""
import argparse
import json
import pathlib
import sys

import numpy as np
import pycolmap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from align_laser import read_shift, to_camera  # noqa: E402
from lidar_pose_check import calibration_for  # noqa: E402

from ziggurat_sfm import ground  # noqa: E402
from ziggurat_sfm.dense import mvs  # noqa: E402

CELL = 1.0          # metres
FLAT, TALL = 0.3, 2.0


def lidar_world(data, rec):
    """All lidar points of the scene in the model's frame."""
    R, t = calibration_for(data.name)
    shift = read_shift(data)
    out = []
    for image in rec.images.values():
        if not image.has_pose:
            continue
        scan = data / "lidar" / (pathlib.Path(image.name).stem + ".txt")
        if not scan.exists():
            continue
        X = to_camera(np.loadtxt(scan)[:, :3], R, t, shift)
        pose = image.cam_from_world()
        Rw = np.asarray(pose.rotation.matrix())
        out.append((X - np.asarray(pose.translation)) @ Rw)
    return np.concatenate(out)


def grid_truth(points, cell=CELL, min_points=8):
    """{(i, j): (median z, 5 to 95 percentile span)} for the cells with enough lidar points."""
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.argsort(key)
    key, z, ij = key[order], points[order, 2], ij[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    table = {}
    for a, b in zip(starts, ends):
        if b - a >= min_points:
            lo, mid, hi = np.percentile(z[a:b], [5, 50, 95])
            table[(int(ij[a, 0]), int(ij[a, 1]))] = (mid, hi - lo)
    return table


def heights_vs_lidar(points, table, cell=CELL):
    """(error, span) for each point that falls in a lidar cell: its z minus the cell's median."""
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    err, span, keep = [], [], []
    for n, (i, j) in enumerate(ij):
        hit = table.get((int(i), int(j)))
        if hit is not None:
            err.append(points[n, 2] - hit[0])
            span.append(hit[1])
            keep.append(n)
    return np.array(err), np.array(span), np.array(keep, int)


def summarise(err, span, above):
    """above: the height of each point's lidar cell over the lidar's own dominant plane (the true
    ground). Classes: ground (flat, within 0.5 m of that plane), flat roof (flat, over 2 m above
    it) and structure (span over 2 m). scatter_m is 1.4826 times the median absolute deviation
    from the class median, so a depth bias common to everything (this dataset's flat flights
    come out about 1.7 percent too deep) does not count against the snapping."""
    out = {}
    classes = (("ground", (span < FLAT) & (np.abs(above) < 0.5)),
               ("flat_roof", (span < FLAT) & (above > 2.0)),
               ("structure", span > TALL))
    for label, mask in classes:
        e = err[mask]
        out[label] = ({"points": int(mask.sum()), "median_signed_m": float(np.median(e)),
                       "scatter_m": float(1.4826 * np.median(np.abs(e - np.median(e)))),
                       "median_abs_m": float(np.median(np.abs(e)))}
                      if mask.any() else {"points": 0})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--start", type=int, default=28, help="first view of the block")
    ap.add_argument("--count", type=int, default=24, help="views in the block")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(args.model))
    # A contiguous block: the cross view check needs the neighbours of each view in the set.
    ordered = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    ids = ordered[args.start:args.start + args.count]
    views, maps = mvs.depth_maps(rec, args.data / "images", args.size, image_ids=ids, log=print)
    origins = []
    points, _, _ = mvs.fuse(views, maps, origins=origins)
    centres = np.concatenate(origins)
    tol = ground.default_tolerance(points)
    n, a0, frac = ground.fit_plane(points, tolerance=tol)
    ok, why = ground.snap_verdict(frac) if n is not None else (False, "no plane found")
    report = {"views": len(ids), "points": int(len(points)), "plane_fraction": float(frac),
              "verdict": why or "snap allowed", "tilt_from_z_deg": float(np.degrees(np.arccos(abs(n[2])))) if n is not None else None}
    lidar = lidar_world(args.data, rec)
    table = grid_truth(lidar)
    cells = np.array([(k[0] + 0.5, k[1] + 0.5, v[0]) for k, v in table.items() if v[1] < FLAT]) * [CELL, CELL, 1.0]
    ln, la, _ = ground.fit_plane(cells, tolerance=0.5)
    lidar_height = {k: float((np.array([(k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL, v[0]]) - la) @ ln)
                    for k, v in table.items()}
    report["lidar_plane_tilt_from_z_deg"] = float(np.degrees(np.arccos(abs(ln[2]))))
    report["lidar_points"] = int(len(lidar))
    report["lidar_cells"] = len(table)
    err, span, keep = heights_vs_lidar(points, table)
    ij = np.floor(points[keep, :2] / CELL).astype(np.int64)
    above = np.array([lidar_height[(int(i), int(j))] for i, j in ij])
    report["compared"] = int(len(keep))
    report["unsnapped"] = summarise(err, span, above)
    if n is not None:
        snapped, moved = ground.snap_along_rays(points, centres, n, a0, tol)
        report["snapped_points"] = int(moved)
        # the same points, so each class is compared like for like; a snapped point keeps its cell
        # only approximately, so use the heights of the points where they now are
        err2, span2, keep2 = heights_vs_lidar(snapped, table)
        ij2 = np.floor(snapped[keep2, :2] / CELL).astype(np.int64)
        above2 = np.array([lidar_height[(int(i), int(j))] for i, j in ij2])
        report["snapped"] = summarise(err2, span2, above2)
        was = np.linalg.norm(snapped - points, axis=1)[keep] > 1e-9
        for label, m in (("ground", (span < FLAT) & (np.abs(above) < 0.5)),
                         ("flat_roof", (span < FLAT) & (above > 2.0)), ("structure", span > TALL)):
            report[f"moved_{label}"] = float(was[m].mean()) if m.any() else None
    (args.out / "snap_vs_lidar.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

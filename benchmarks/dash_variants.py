"""DASH settings that were tried inside Ziggurat SFM and not adopted (docs/results.md, "DASH instead of SIFT").

    python benchmarks/dash_variants.py data/AMtown02 --out runs/variants --variants shipped consistent_0.9 model_3d
"""
import argparse
import dataclasses
import functools
import json
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_benchmark import load_scene, score  # noqa: E402

from ziggurat_sfm import features, pipeline  # noqa: E402


@dataclasses.dataclass(frozen=True)
class DashOptions:
    """How DASH is used. The defaults are what ziggurat_sfm ships."""
    keypoints: int = 8192            # per image
    model: str = "rotation"          # "rotation": any heading. "3d": trained on upright photos, needs pair_rotation
    match: str = "ratio"             # "ratio" test, or "consistent": matches that agree with their neighbours (AdaLAM)
    ratio: float = 0.7               # largest distance ratio of a match (nearest over second nearest)
    saddles: bool = False            # fill the budget with saddle points where there are too few blobs
    pair_rotation: bool = False      # one rotation per photo pair instead of one per keypoint
    rescue_below: int = 0            # pairs with fewer matches than this are matched again: consistent, one rotation
    rescue_ratio: float = 0.95       # ratio limit of that second try
    max_sigma: float = 0.0           # drop keypoints larger than this (pixels of the resized photo; 0: keep all)
    upsample: bool = False           # start from the image at twice its size, as SIFT does


class DashVariant:
    """DASH keypoints and matches from the dashcv package, for structure from motion.

    A track needs the same keypoint in many photos, so every photo is described once and matches
    are index pairs. That rules out dashcv's `grow` and `views` options: both return places that
    exist for one photo pair only. Files go to `cache`. Coordinates are full image pixels with
    COLMAP's half pixel convention."""

    def __init__(self, image_dir, cache, options=DashOptions(), max_image_size=1600):
        try:
            import dashcv
            from dashcv import adalam
        except ImportError as exc:
            raise RuntimeError("DASH needs the dashcv package: pip install "
                               "git+https://github.com/amirpourshafiee/dashcv (or use --features sift)") from exc
        if options.model not in ("rotation", "3d") or options.match not in ("ratio", "consistent"):
            raise ValueError(f"unknown DASH options: {options}")
        self.cv, self.adalam, self.opt = dashcv, adalam, options
        self.dir, self.cache, self.size = pathlib.Path(image_dir), pathlib.Path(cache), max_image_size
        extra = dict(saddles=True, saddle_weight=dashcv.LAST) if options.saddles else {}
        # Large keypoints are dropped after detection, so ask for more and keep the strongest rest.
        ask = int(options.keypoints * (1.5 if options.max_sigma else 1))
        self.dash = dashcv.DASH(ask, threshold=0.004, threads=dashcv._threads(),
                                model=dashcv.MODEL_3D if options.model == "3d" else dashcv.DEFAULT_MODEL,
                                upsample=options.upsample, **extra)
        self.tag = (f"dash2_{max_image_size}_f{options.keypoints}_{options.model}"
                    + "_s" * options.saddles + "_u" * options.upsample
                    + (f"_m{options.max_sigma:g}" if options.max_sigma else ""))
        self.match_tag = (f"{self.tag}_{options.match}{options.ratio}" + "_p" * options.pair_rotation
                          + (f"_h{options.rescue_below}_{options.rescue_ratio}" if options.rescue_below else ""))
        self.load = functools.lru_cache(maxsize=256)(self._load)
        self.gray = functools.lru_cache(maxsize=16)(self._gray)

    def _gray(self, name):
        gray = cv2.imread(str(self.dir / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"cannot read {self.dir / name}")
        scale = min(1.0, self.size / max(gray.shape))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray, scale

    def _load(self, name):
        f = self.cache / f"{self.tag}_{name.replace('/', '__')}.npz"
        if not f.exists():
            gray, scale = self._gray(name)
            k, kind, desc = self.dash.detect_and_compute(gray)
            if self.opt.max_sigma:
                fine = np.nonzero(k[:, 2] <= self.opt.max_sigma)[0]
                fine = np.sort(fine[np.argsort(-k[fine, 4], kind="stable")[:self.opt.keypoints]])
                k, kind, desc = k[fine], kind[fine], desc[fine]
            np.savez(f, k=k, kind=kind, desc=desc, scale=scale, size=gray.shape[::-1])
        with np.load(f) as z:
            return {n: z[n] for n in z.files}

    def keypoints(self, name):
        f = self.load(name)
        return ((f["k"][:, :2] + features._PIXEL_OFFSET) / f["scale"]).astype(np.float32)

    def _turned(self, name, angle):
        """Every place once, described at the same angle: (rows of the photo's keypoints, descriptors)."""
        f = self.load(name)
        rows = np.sort(np.unique(f["k"][:, :3], axis=0, return_index=True)[1])   # two orientations, one place
        k = f["k"][rows]
        k[:, 3] = angle
        self.dash.e.set_image(np.ascontiguousarray(self.gray(name)[0]))
        return rows, np.clip(np.rint(self.dash.describe(k, f["kind"][rows]) * 512), -127, 127).astype(np.int8)

    def _match(self, a, b):
        o = self.opt
        m = self._match_once(a, b, o)
        if len(m) >= o.rescue_below:
            return m
        again = self._match_once(a, b, dataclasses.replace(o, match="consistent", ratio=o.rescue_ratio,
                                                           pair_rotation=True))
        return again if len(again) > len(m) else m

    def _match_once(self, a, b, o):
        fa, fb, norm2, threads = self.load(a), self.load(b), 512.0 ** 2, self.cv._threads()
        ka, kb, ta, tb, da, db = fa["k"], fb["k"], fa["kind"], fb["kind"], fa["desc"], fb["desc"]
        rows, angles = None, (ka[:, 3], kb[:, 3])
        if o.pair_rotation:
            sa, sb = (np.argsort(-k[:, 4], kind="stable")[:2048] for k in (ka, kb))
            m, _ = self.cv.match(da[sa], db[sb], ta[sa], tb[sb], 0.9, norm2, threads)
            turn, _ = self.cv.pure.vote_rotation(kb[sb[m[:, 1]], 3] - ka[sa[m[:, 0]], 3])
            (ra, da), (rb, db) = self._turned(a, 0.0), self._turned(b, turn)
            rows, angles, ka, kb, ta, tb = (ra, rb), None, ka[ra], kb[rb], ta[ra], tb[rb]
        if o.match == "ratio":
            out = self.cv.match(da, db, ta, tb, o.ratio, norm2, threads)[0]
        else:
            nn, ratio, mutual = self.adalam.nearest(da, db, ta, tb, norm2)
            conf = self.adalam.confidence(ka[:, :2], kb[:, :2], nn, ratio, mutual, fa["size"], fb["size"],
                                          (ka[:, 2], kb[:, 2]), angles)
            i = np.nonzero((conf > 0) & mutual & (ratio < o.ratio))[0]
            out = np.stack([i, nn[i]], 1)
        return out if rows is None else np.stack([rows[0][out[:, 0]], rows[1][out[:, 1]]], 1)

    def match(self, a, b):
        f = self.cache / (f"{self.match_tag}_{a}__{b}".replace("/", "__") + ".npy")
        if not f.exists():
            np.save(f, self._match(a, b).astype(np.uint32))
        return np.load(f)


O = DashOptions
VARIANTS = {
    "shipped": O(),
    "consistent_0.7": O(match="consistent"), "consistent_0.8": O(match="consistent", ratio=0.8),
    "consistent_0.9": O(match="consistent", ratio=0.9),
    "keypoints_16384": O(keypoints=16384), "doubled_image": O(upsample=True), "full_resolution": O(),
    "sigma_3": O(max_sigma=3), "sigma_4": O(max_sigma=4), "sigma_6": O(max_sigma=6),
    "sigma_4_ratio_0.8": O(max_sigma=4, ratio=0.8),
    "sigma_4_consistent_0.8": O(max_sigma=4, ratio=0.8, match="consistent"),
    "pair_rotation": O(pair_rotation=True), "model_3d": O(model="3d", pair_rotation=True),
    "rescue_100": O(rescue_below=100),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = ap.parse_args()
    image_dir, names, gt, gps, truth = load_scene(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.variants:
        features.DashFeatures = lambda images, cache, count, size, o=VARIANTS[name]: DashVariant(images, cache, o, size)
        cfg = pipeline.Config(detectors=("dash",), max_image_size=3200 if name == "full_resolution" else 1600)
        start = time.time()
        rec, _ = pipeline.reconstruct(image_dir, names, args.out / "work", priors=gps, cfg=cfg, cache=args.out / "cache")
        results[name] = score(rec, gt, truth, time.time() - start)
        (args.out / "variants.json").write_text(json.dumps(results, indent=2))
        print(name, {k: round(v, 3) for k, v in results[name].items()}, flush=True)


if __name__ == "__main__":
    main()

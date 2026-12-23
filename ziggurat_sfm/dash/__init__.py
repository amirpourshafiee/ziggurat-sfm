"""DASH (Determinant-of-Hessian, Aliasing-Safe pyramid, multi-support Histograms): a CPU local feature.

Copied from https://github.com/amirpourshafiee/ssbench (native/dash). Differences: a plain C interface loaded with
ctypes, compiled on first use with any C++17 compiler, and a portable code path, so it also runs without AVX2
(Apple silicon and other ARM machines).

    d = Dash(max_keypoints=8192)               # rotation invariant; upright=True is stronger if photos never turn
    k, kind, desc = d.detect_and_compute(gray) # k: x, y, sigma, angle (radians), response; desc: int8 x 128
    pairs, ratio = match(desc1, desc2, kind1, kind2, ratio=0.8)

Pixel centres are at integer coordinates, as in OpenCV.
model.npz was fitted on 2,578 COCO val2017 photos; no image is included.
"""
import ctypes
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE / "model.npz"        # projection fitted on COCO photos with all rotations; use this when photos can turn
MODEL_3D = HERE / "model_3d.npz"  # not shipped here: projection and keypoint scorer fitted on upright MegaDepth photos
_lib = None


def _build_commands(out, portable=False):
    names = ([os.environ["CXX"]] if os.environ.get("CXX") else []) + [f"g++-{v}" for v in range(15, 10, -1)] + ["g++", "clang++", "c++"]
    found = list(dict.fromkeys(p for p in map(shutil.which, names) if p))
    x86 = platform.machine().lower() in ("x86_64", "amd64")
    tail = ["-std=c++17", "-shared", "-fPIC", str(HERE / "dash.cpp"), str(HERE / "capi.cpp"), "-o", str(out)]
    arch = [["-DDASH_PORTABLE"]] if portable else [["-march=native"], []] if x86 else [[]]
    return [[c, "-O3", *a, "-ffast-math", *omp, "-Wno-unknown-pragmas", *inc, *tail]
            for inc in _header_choices() for omp in (["-fopenmp"], []) for a in arch for c in found]


def _header_choices():
    """Compiler options for the C++ headers. A Mac's command line tools can lose theirs in a macOS upgrade
    ("'cstdint' file not found") while the SDK still has a copy, so that copy is the second choice."""
    choices = [[]]
    if platform.system() == "Darwin" and shutil.which("xcrun"):
        sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True).stdout.strip()
        headers = pathlib.Path(sdk) / "usr" / "include" / "c++" / "v1"
        if sdk and (headers / "cstdint").exists():
            choices.append(["-nostdinc++", "-isystem", str(headers)])
    return choices


def build(out, portable=False):
    """Compile the library to `out`; returns the command that worked."""
    errors = []
    for cmd in _build_commands(out, portable):
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode == 0 and pathlib.Path(out).exists():
            try:
                ctypes.CDLL(str(out))  # an OpenMP build can compile and still not load
                return cmd
            except OSError as e:
                errors.append(str(e))
        lines = run.stderr.strip().splitlines() or ["failed"]
        errors.append(" ".join(cmd[:4]) + ": " + next((x for x in lines if "error:" in x), lines[-1]))
    raise RuntimeError("could not compile DASH; it needs a C++17 compiler (Mac: `xcode-select --install`; "
                       "if that is installed but headers are missing, reinstall it; "
                       "Linux: `sudo apt install g++`). " + " | ".join(dict.fromkeys(errors[-4:])))


def library(path=None):
    """The loaded library, compiled once per source version and machine type into ~/.cache/dash."""
    global _lib
    if _lib is not None and path is None:
        return _lib
    if path is None:
        h = hashlib.sha1(platform.machine().encode() + platform.processor().encode())
        for f in ("dash.cpp", "dash.hpp", "simd.hpp", "capi.cpp"):
            h.update((HERE / f).read_bytes())
        cache = pathlib.Path(os.environ.get("DASH_CACHE", pathlib.Path.home() / ".cache" / "dash"))
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"dash_{h.hexdigest()[:12]}.so"
        if not path.exists():
            part = path.with_name(f"{path.stem}_{os.getpid()}.so")
            build(part)
            os.replace(part, path)  # another process may be building the same file
    lib = ctypes.CDLL(str(path))
    lib.dash_new.restype = ctypes.c_void_p
    lib.dash_new.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    for n in ("dash_free", "dash_model", "dash_scorer", "dash_run", "dash_describe"):
        getattr(lib, n).argtypes = None
    _lib = lib
    return lib


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p) if a is not None else None


def available():
    try:
        library()
        return True
    except (RuntimeError, OSError):
        return False


class Dash:
    def __init__(self, max_keypoints=8192, model=MODEL, upright=False, threshold=0.004, pool=0, threads=None, upsample=False):
        """upsample: start from the image at twice its size, as SIFT does: finer keypoints, slower.
        pool > 0 (MODEL_3D only): detect pool * max_keypoints and keep those the learned scorer ranks highest."""
        if max_keypoints < 1:
            raise ValueError("max_keypoints must be positive")
        self.lib, self.max, self.pool = library(), max_keypoints, pool
        self.h = ctypes.c_void_p(self.lib.dash_new(max_keypoints, threshold, upright, threads or os.cpu_count() or 1, 0.25, upsample))
        m = {k: np.ascontiguousarray(v, np.float32) for k, v in np.load(model).items()}
        self.lib.dash_model(self.h, _p(m["support"]), len(m["support"]), _p(m["pool"]), len(m["pool"]), int(m["cart"].item()),
                            ctypes.c_float(m["mag_power"].item()), _p(m["mean"]), _p(m["proj"]), len(m["proj"]))
        if pool:
            if "s_w1" not in m:
                raise ValueError("this model has no keypoint scorer")
            self.lib.dash_scorer(self.h, _p(m["s_w1"]), _p(m["s_b1"]), _p(m["s_w2"]), len(m["s_b1"]))

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.dash_free(self.h)

    @staticmethod
    def _gray(img):
        img = np.ascontiguousarray(img)
        if img.dtype != np.uint8 or img.ndim != 2 or min(img.shape) < 32:
            raise ValueError("expected a 2-D uint8 image of at least 32x32")
        return img

    def detect_and_compute(self, img):
        img = self._gray(img)
        k, t = np.empty((self.max, 5), np.float32), np.empty(self.max, np.int32)
        d = np.empty((self.max, 128), np.int8)
        n = self.lib.dash_run(self.h, _p(img), img.shape[1], img.shape[0], self.pool, self.max, _p(k), _p(t), _p(d))
        if n < 0:
            raise RuntimeError("keypoint budget exceeded")
        return k[:n].copy(), t[:n].copy(), d[:n].copy()

    def compute(self, img, xysa):
        """Descriptors at given points: rows of x, y, sigma, angle in radians."""
        img = self._gray(img)
        k = np.ascontiguousarray(xysa, np.float32).reshape(-1, 4)
        d = np.empty((len(k), 128), np.int8)
        if len(k):
            self.lib.dash_describe(self.h, _p(img), img.shape[1], img.shape[0], _p(k), len(k), _p(d))
        return d


def match(d1, d2, kind1=None, kind2=None, ratio=0.8, threads=None):
    """Mutual nearest neighbours that pass Lowe's ratio test, dark blobs only against dark and bright against bright
    when kinds are given. Returns (m x 2 indices, m ratios)."""
    if len(d1) < 1 or len(d2) < 2:
        return np.zeros((0, 2), np.int32), np.zeros(0, np.float32)
    a, b = np.ascontiguousarray(d1, np.int16), np.ascontiguousarray(d2, np.int16)
    ka, kb = (None if k is None else np.ascontiguousarray(k, np.int32) for k in (kind1, kind2))
    i, j, r = np.empty(len(a), np.int32), np.empty(len(a), np.int32), np.empty(len(a), np.float32)
    n = library().dash_match(_p(a), _p(ka), len(a), _p(b), _p(kb), len(b), a.shape[1], threads or os.cpu_count() or 1,
                             _p(i), _p(j), _p(r))
    keep = r[:n] < ratio
    return np.stack([i[:n][keep], j[:n][keep]], 1), r[:n][keep]

import sys
import types

import cv2
import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import features, pipeline, synthetic

W, H = 640, 480


@pytest.fixture(scope="module")
def photo():
    return cv2.resize(synthetic._texture(np.random.default_rng(3)), (W, H), interpolation=cv2.INTER_AREA)


def turned(img, deg, scale=1.0):
    M = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), deg, scale)
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT), M


def correct(ka, kb, m, M, px=2.0):
    if not len(m):
        return 0, 0.0
    e = np.linalg.norm(ka[m[:, 0], :2] @ M[:, :2].T + M[:, 2] - kb[m[:, 1], :2], axis=1)
    return int((e < px).sum()), float((e < px).mean())


def write_pair(folder, photo, deg, scale=1.0):
    img, M = turned(photo, deg, scale)
    cv2.imwrite(str(folder / "a.png"), photo)
    cv2.imwrite(str(folder / "b.png"), img)
    return M


@pytest.mark.parametrize("deg", [0, 40, 90, 180])
def test_dash_survives_rotation(photo, tmp_path, deg):
    # 180: a survey strip flown back, where upright features find nothing
    M = write_pair(tmp_path, photo, deg, 0.9)
    f = features.DashFeatures(tmp_path, tmp_path, 1500)
    ka, kb = (f.keypoints(n) - 0.5 for n in ("a.png", "b.png"))
    n, share = correct(ka, kb, f.match("a.png", "b.png"), M)
    assert n > 200 and share > 0.9


def test_keypoints_are_full_image_pixels(photo, tmp_path):
    big = cv2.resize(photo, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(tmp_path / "a.png"), big)
    cv2.imwrite(str(tmp_path / "b.png"), big[::-1, ::-1])  # exactly half a turn
    f = features.DashFeatures(tmp_path, tmp_path, 1500, max_image_size=W)
    m = f.match("a.png", "b.png")
    off = f.keypoints("a.png")[m[:, 0]] + f.keypoints("b.png")[m[:, 1]] - (2 * W, 2 * H)
    # with pixel centres at half integers, a + b is exactly the image size
    assert m.dtype == np.uint32 and len(m) > 300
    assert np.abs(np.median(off, axis=0)).max() < 0.1 and (np.linalg.norm(off, axis=1) < 2).mean() > 0.95


def test_cached_results_are_reused_and_depend_on_the_ratio(photo, tmp_path):
    for n, deg in (("a.png", 0), ("b.png", 90)):
        cv2.imwrite(str(tmp_path / n), turned(photo, deg)[0])
    first = features.DashFeatures(tmp_path, tmp_path, 800).match("a.png", "b.png")
    again = features.DashFeatures(tmp_path, tmp_path, 800)
    again.dash = None  # any detection would now fail
    assert np.array_equal(first, again.match("a.png", "b.png"))
    assert len(features.DashFeatures(tmp_path, tmp_path, 800, ratio=0.9).match("a.png", "b.png")) > len(first)


def test_every_match_passes_the_ratio_test(photo, tmp_path):
    """dashcv 1.0 ignores the ratio unless told otherwise, and loose matches bend flat ground."""
    write_pair(tmp_path, photo, 40, 0.9)
    f = features.DashFeatures(tmp_path, tmp_path, 1500)
    _, info = f.dash.match_features(f.load("a.png"), f.load("b.png"))
    assert len(info["ratios"]) > 200 and info["ratios"].max() < features.DASH_RATIO


def test_a_photo_is_described_again_when_only_its_matches_are_missing(photo, tmp_path):
    write_pair(tmp_path, photo, 90)
    first = features.DashFeatures(tmp_path, tmp_path, 800)
    m = first.match("a.png", "b.png")
    for f in tmp_path.glob("*_r0.7_*.npy"):
        f.unlink()
    again = features.DashFeatures(tmp_path, tmp_path, 800)
    assert np.array_equal(first.keypoints("a.png"), again.keypoints("a.png"))
    assert np.array_equal(m, again.match("a.png", "b.png"))


def test_dashcv_before_version_1_says_what_to_install(monkeypatch, tmp_path):
    features._dash.cache_clear()
    monkeypatch.setitem(sys.modules, "dashcv", types.ModuleType("dashcv"))
    with pytest.raises(RuntimeError, match="version 1"):
        features.DashFeatures(tmp_path, tmp_path)


def test_a_blank_photo_gives_no_matches(photo, tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), photo)
    cv2.imwrite(str(tmp_path / "b.png"), np.full((H, W), 128, np.uint8))
    f = features.DashFeatures(tmp_path, tmp_path, 500)
    for a, b in (("a.png", "b.png"), ("b.png", "a.png"), ("b.png", "b.png")):
        assert f.match(a, b).shape == (0, 2)


def test_an_unreadable_photo_is_named(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a photo")
    with pytest.raises(RuntimeError, match="bad.png"):
        features.DashFeatures(tmp_path, tmp_path, 500).keypoints("bad.png")


def test_a_missing_dashcv_says_what_to_do(monkeypatch, tmp_path):
    features._dash.cache_clear()
    monkeypatch.setitem(sys.modules, "dashcv", None)
    with pytest.raises(RuntimeError, match="--features sift"):
        features.DashFeatures(tmp_path, tmp_path)


def test_a_dash_database_never_runs_sift(photo, tmp_path, monkeypatch):
    names = ["a.png", "b.png", "c.png"]
    for n, deg in zip(names, (0, 30, 180)):
        cv2.imwrite(str(tmp_path / n), turned(photo, deg)[0])
    monkeypatch.setattr(features, "extract_sift", lambda *a, **k: pytest.fail("SIFT was used"))
    pairs = {(0, 1), (0, 2)}
    out = features.build_database(tmp_path / "w", tmp_path, names, pairs, ("dash",), max_features=1000)
    with pycolmap.Database.open(out) as db:
        ids = {im.name: im.image_id for im in db.read_all_images()}
        assert set(ids) == set(names) and len(db.read_all_cameras()) == 1
        for i, j in pairs:
            assert len(db.read_matches(ids[names[i]], ids[names[j]])) > 100


def test_retrieval_uses_the_same_feature_as_matching(monkeypatch):
    seen = []
    monkeypatch.setattr(features, "thumbnail_descriptors", lambda path, kind: seen.append(kind) or np.eye(8, 128, dtype=np.float32))
    names = [f"{i}.jpg" for i in range(6)]
    for det in ("dash", "sift"):
        pipeline.choose_pairs(names, {}, pipeline.Config(detectors=(det,), exhaustive_below=0), "d")
    assert seen == ["dash"] * 6 + ["sift"] * 6


@pytest.mark.parametrize("flags, expected", [([], ("dash",)), (["--features", "sift"], ("sift",)),
                                             (["--fast-sift"], ("sift",)), (["--learned"], ("sift", "aliked"))])
def test_command_line_chooses_the_feature(flags, expected, monkeypatch, tmp_path):
    from ziggurat_sfm import cli

    class Stop(Exception):
        pass

    def capture(image_dir, names, out, priors, cfg, **kw):
        assert cfg.detectors == expected
        raise Stop
    monkeypatch.setattr(cli, "load_input", lambda *a: (tmp_path, ["a", "b", "c"], {}))
    monkeypatch.setattr(cli.pipeline, "reconstruct", capture)
    with pytest.raises(Stop):
        cli.main([str(tmp_path), "--out", str(tmp_path / "o"), *flags])


@pytest.mark.parametrize("other", ["--fast-sift", "--learned"])
def test_asking_for_dash_and_a_sift_mode_is_an_error(other, capsys):
    from ziggurat_sfm import cli
    with pytest.raises(SystemExit):
        cli.main(["in", "--out", "o", "--features", "dash", other])
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--features", "sift"], ["--features", "dash"]])
def test_the_one_step_command_passes_the_choice_on(flags, photo, tmp_path, monkeypatch):
    from ziggurat_sfm import cli, run
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.png"), photo)
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.extend(argv) or 1)
    run.main([str(tmp_path), "--no-open", *flags])
    assert seen[4:] == flags and seen[3] == "--dense"


def test_an_interrupted_run_does_not_break_the_next(photo, tmp_path, monkeypatch):
    """SQLite applies a leftover log to the new database, which then reads as malformed."""
    work = tmp_path / "w"
    work.mkdir()
    for suffix in ("", "-wal", "-shm", "-journal"):
        (work / f"database.db{suffix}").write_bytes(b"left over")

    class Stop(Exception):
        pass

    def build(*a, **k):
        assert not list(work.glob("database.db*"))
        raise Stop
    monkeypatch.setattr(features, "build_database", build)
    with pytest.raises(Stop):
        pipeline.reconstruct(tmp_path, ["a", "b", "c"], work, {}, pipeline.Config(mapper="incremental"), log=lambda *a: None)

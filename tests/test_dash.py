import cv2
import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import dash, features, pipeline, synthetic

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


@pytest.mark.parametrize("deg", [0, 40, 90, 180])
def test_dash_survives_rotation(photo, deg):
    img, M = turned(photo, deg, 0.9)
    d = dash.Dash(1500)
    (ka, ta, da), (kb, tb, db) = d.detect_and_compute(photo), d.detect_and_compute(img)
    n, share = correct(ka, kb, dash.match(da, db, ta, tb, 0.8)[0], M)
    assert n > 200 and share > 0.9


def test_upright_dash_fails_when_a_strip_is_flown_back(photo):
    # The reason the best upright variant is not used as it is.
    img, M = turned(photo, 180)
    d = dash.Dash(1500, upright=True)
    (ka, ta, da), (kb, tb, db) = d.detect_and_compute(photo), d.detect_and_compute(img)
    assert correct(ka, kb, dash.match(da, db, ta, tb, 0.8)[0], M)[0] < 20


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


def test_the_portable_build_agrees_with_the_native_one(photo, tmp_path):
    img, M = turned(photo, 25)
    results = []
    try:
        for portable in (False, True):
            lib = tmp_path / f"p{portable}.so"
            dash.build(lib, portable)
            dash.library(lib)
            d = dash.Dash(1000)
            (ka, ta, da), (kb, tb, db) = d.detect_and_compute(photo), d.detect_and_compute(img)
            results.append(correct(ka, kb, dash.match(da, db, ta, tb, 0.8)[0], M))
            d.lib.dash_free(d.h)
            d.h = None
    finally:
        dash._lib = None
    (n0, s0), (n1, s1) = results
    assert abs(n0 - n1) <= 0.03 * n0 and abs(s0 - s1) < 0.02


def test_bad_input_is_refused(photo):
    with pytest.raises(ValueError):
        dash.Dash(100).detect_and_compute(photo.astype(np.float32))
    with pytest.raises(ValueError):
        dash.Dash(0)
    k, _, d = dash.Dash(100).detect_and_compute(np.full((64, 64), 128, np.uint8))
    assert len(k) == len(d) == 0
    assert dash.match(d, d)[0].shape == (0, 2)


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

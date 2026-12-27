"""The switch from the RADIAL to the OPENCV lens at the end of a run."""
import dataclasses

import numpy as np
import pycolmap
import pytest

from ziggurat_sfm import cli, mapping, pipeline, synthetic

PARAMS = [1000.0, 505.0, 396.0, -0.04, 0.01]
TANGENTIAL = (0.0015, -0.0013)


def _facing_four_ways(n=6, height=60.0):
    """Cameras tilted 45 degrees towards the middle, from four sides."""
    poses = []
    for a in np.radians([0, 90, 180, 270]):
        ahead, side = np.array([np.cos(a), np.sin(a), 0.0]), np.array([np.sin(a), -np.cos(a), 0.0])
        for k in range(n):
            z = (ahead - [0, 0, 1]) / np.sqrt(2)
            C = -height * ahead + side * (k - (n - 1) / 2) * 12 + [0, 0, height + 2 * (k % 3)]
            poses.append((np.stack([side, np.cross(z, side), z]), C))
    return poses


@pytest.fixture
def off_centre():
    """Photos taken with an off centre lens, in a model that says RADIAL."""
    rec = synthetic.model_from_poses(_facing_four_ways(), params=PARAMS, size=(1000, 800))
    truth = {i: rec.image(i).projection_center().copy() for i in rec.reg_image_ids()}
    cam = next(iter(rec.cameras.values()))
    real = pycolmap.Camera(model="OPENCV", width=1000, height=800,
                           params=[1000.0, *PARAMS, *TANGENTIAL])
    rng = np.random.default_rng(0)
    for p in rec.points3D.values():
        for el in p.track.elements:
            im = rec.image(el.image_id)
            x = im.cam_from_world() * p.xyz
            im.points2D[el.point2D_idx].xy = (np.asarray(real.img_from_cam(x[None]))[0]
                                              + rng.normal(0, 0.1, 2))
    assert cam.model.name == "RADIAL"
    mapping.bundle_adjust(rec, refine_principal_point=True)
    return rec, truth


def _error(rec, truth):
    from ziggurat_sfm.georef import robust_sim3
    X = np.array([rec.image(i).projection_center() for i in truth])
    Y = np.array(list(truth.values()))
    s, R, t = robust_sim3(X, Y)
    return np.sqrt((np.linalg.norm(s * X @ R.T + t - Y, axis=1) ** 2).mean())


def _finish(rec, tmp_path, sigma=0.001, free_centre=True, **config):
    report, said = {"focal_uncertainty_pct": sigma}, []
    out = pipeline._finish_lens(rec, report, None, tmp_path, tmp_path, None, free_centre,
                                pipeline.Config(**config), said.append)
    return out, report, said


def test_the_same_lens_in_both_notations():
    cam = pycolmap.Camera(model="RADIAL", width=1000, height=800, params=PARAMS)
    x = np.array([[0.3, -0.2, 1.0], [-0.4, 0.1, 1.0]])
    before = np.asarray(cam.img_from_cam(x))
    rec = pycolmap.Reconstruction()
    rec.add_camera(cam)
    mapping.to_detailed_lens(rec)
    after = next(iter(rec.cameras.values()))
    assert after.model.name == "OPENCV"
    np.testing.assert_allclose(after.img_from_cam(x), before, atol=1e-9)


def test_an_off_centre_lens_is_found_and_the_model_straightens(off_centre, tmp_path):
    rec, truth = off_centre
    bent = _error(rec, truth)
    out, report, said = _finish(rec, tmp_path)
    assert report["lens_model"] == "OPENCV" and "detailed lens" in said[-1]
    np.testing.assert_allclose(next(iter(out.cameras.values())).params[-2:], TANGENTIAL, atol=3e-4)
    assert _error(out, truth) < 0.6 * bent


@pytest.mark.parametrize("why", [dict(sigma=0.05), dict(sigma=None), dict(free_centre=False),
                                 dict(detailed_lens=False), dict(refine_rounds=0)])
def test_it_stays_simple_unless_the_photos_fix_the_lens(off_centre, tmp_path, why):
    rec, _ = off_centre
    out, report, said = _finish(rec, tmp_path, **why)
    assert out is rec and report["lens_model"] == "RADIAL" and not said
    assert next(iter(out.cameras.values())).model.name == "RADIAL"


def test_a_lens_that_runs_away_is_undone(off_centre, tmp_path, monkeypatch):
    rec, _ = off_centre
    params = np.array(next(iter(rec.cameras.values())).params)
    monkeypatch.setattr(mapping, "plausible_intrinsics", lambda _: False)
    out, report, said = _finish(rec, tmp_path)
    cam = next(iter(out.cameras.values()))
    assert cam.model.name == report["lens_model"] == "RADIAL" and "ran away" in said[-1]
    np.testing.assert_allclose(cam.params, params)


def test_the_option_turns_it_off():
    assert dataclasses.asdict(pipeline.Config())["detailed_lens"]
    assert cli.build_parser().parse_args(["x", "--out", "y", "--keep-lens-model"]).keep_lens_model

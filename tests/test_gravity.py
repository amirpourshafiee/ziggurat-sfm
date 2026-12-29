"""Gravity from iPhone photos: read, turned with the picture, checked against the matches, and used."""
import io
import struct

import numpy as np
import pytest
from PIL import Image

from ziggurat_sfm import gravity, mapping, pipeline
from ziggurat_sfm.phone import prepare


def maker_note(v, tag=8):
    """What an iPhone writes, with one entry before the one that matters."""
    head = b"Apple iOS\0\0\1MM" + struct.pack(">H", 2) + struct.pack(">HHII", 1, 9, 1, 12)
    values = b"".join(struct.pack(">ii", round(x * 10000), 10000) for x in v)
    return head + struct.pack(">HHII", tag, 10, 3, len(head) + 12 + 4) + struct.pack(">I", 0) + values


def photo(v, orientation=1, size=(80, 60)):
    out, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = orientation
    exif.get_ifd(0x8769)[0x927C] = maker_note(v)
    exif.get_ifd(0x8769)[0xA405] = 26
    Image.new("RGB", size, (90, 120, 60)).save(out, "jpeg", exif=exif)
    return out.getvalue()


# how the phone is held -> its reading, the EXIF orientation it writes
HELD = {"upright": ((0, -1, 0), 6), "upside down": ((0, 1, 0), 8), "on its left side": ((-1, 0, 0), 1), "on its right side": ((1, 0, 0), 3)}


@pytest.mark.parametrize("held", HELD)
def test_down_is_down_in_the_picture(tmp_path, held):
    v, orientation = HELD[held]
    path = tmp_path / "a.jpg"
    path.write_bytes(photo(v, orientation))
    found = gravity.in_picture(gravity.read_acceleration(path), orientation, (80, 60))
    assert np.allclose(found, [0, 1, 0])


def test_looking_down_is_forward():
    assert np.allclose(gravity.in_picture((0, 0, -1), 6, (80, 60)), [0, 0, 1])


def test_a_picture_turned_by_a_converter():
    tilted = np.array([0.1, -0.8, -0.6])                    # upright, looking a little down
    seen = gravity.in_picture(tilted, 6, (80, 60))
    assert np.allclose(gravity.in_picture(tilted, 1, (60, 80)), seen)
    assert gravity.in_picture((0, 0, -1), 1, (60, 80)) is None


@pytest.mark.parametrize("data", [b"", b"no phone", b"Apple iOS\0", maker_note((0, -1, 0), tag=9), maker_note((0, -3, 0)),
                                  maker_note((0, -1, 0))[:40]])
def test_what_is_not_gravity_is_left_out(tmp_path, data):
    (tmp_path / "a").write_bytes(data)
    assert gravity.read_acceleration(tmp_path / "a") is None


def test_the_phone_page_keeps_gravity(tmp_path):
    """Also for a photo held the other way, which is turned to the shape of the rest."""
    files = []
    for k, held in enumerate(["upright", "upright", "on its left side"]):
        files.append(tmp_path / f"{k}.jpg")
        files[-1].write_bytes(photo(*HELD[held]))
    assert prepare.prepare_photos(files, tmp_path / "out", keep_gps=False)[0] == 3
    found = gravity.read(tmp_path / "out", [f"photo_{k:04d}.jpg" for k in range(4)])
    assert len(found) == 3 and np.allclose(found["photo_0000.jpg"], [0, 1, 0])
    assert np.allclose(found["photo_0002.jpg"], [1, 0, 0])  # turned left, so its bottom is on the right


def test_a_broken_file_is_ignored(tmp_path):
    assert gravity.read(tmp_path, ["a"]) == {}
    (tmp_path / gravity.FILE).write_text('{"a": [0, 0, 0], "b": [0, 1, 0], "c": [1]}')
    assert list(gravity.read(tmp_path, ["a", "b", "c"])) == ["b"]
    (tmp_path / gravity.FILE).write_text("{")
    assert gravity.read(tmp_path, ["a"]) == {}


def _orbit(n=12, seed=0, noise=2.0):
    """name -> rotation from the world (z up), and noisy gravity in each camera."""
    from scipy.spatial.transform import Rotation

    rng, turns, down = np.random.default_rng(seed), {}, {}
    for k in range(n):
        a = 2 * np.pi * k / n
        z = np.array([-np.cos(a), -np.sin(a), -0.3 * rng.uniform()])
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = Rotation.from_rotvec([0, 0, rng.normal(0, 0.1)]).as_matrix() @ np.array([x, np.cross(z, x), z])
        turns[f"{k}"] = R
        down[f"{k}"] = Rotation.from_rotvec(np.radians(rng.normal(0, noise, 3))).as_matrix() @ R @ [0, 0, -1.0]
    return turns, down


def _pairs(turns, step=4):
    names = list(turns)
    return {(a, names[(k + s) % len(names)]): turns[names[(k + s) % len(names)]] @ turns[a].T
            for k, a in enumerate(names) for s in range(1, step)}


def test_a_match_with_an_impossible_tilt_is_found():
    from scipy.spatial.transform import Rotation

    turns, down = _orbit()
    pairs = _pairs(turns)
    pairs["0", "6"] = Rotation.from_euler("x", 60, degrees=True).as_matrix() @ turns["6"] @ turns["0"].T
    trusted, wrong = gravity.check_pairs(pairs, down)
    assert len(trusted) == 12 and wrong == {("0", "6")}


def test_one_wrong_reading_costs_no_matches():
    turns, down = _orbit()
    down["3"] = np.array([1.0, 0, 0])
    trusted, wrong = gravity.check_pairs(_pairs(turns), down)
    assert set(down) - set(trusted) == {"3"} and not wrong


def test_readings_that_fit_nothing_are_not_used():
    turns, down = _orbit()
    rng = np.random.default_rng(1)
    junk = {n: (lambda v: v / np.linalg.norm(v))(rng.normal(size=3)) for n in down}
    assert gravity.check_pairs(_pairs(turns), junk) == ({}, set())
    assert gravity.up_of(turns, junk)[0] is None


def test_up_is_the_middle_of_the_readings_that_agree():
    turns, down = _orbit(30, noise=3.0)
    down["3"], down["4"] = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    up, agree, off = gravity.up_of(turns, down)
    assert np.degrees(np.arccos(up[2])) < 1.5 and agree >= 26 and off < 6
    assert gravity.up_of({n: turns[n] for n in "01"}, down)[0] is None


@pytest.mark.slow
def test_a_tilted_camera_no_longer_tilts_the_model(scene, tmp_path):
    """A camera held askew: 'upright' believes the picture, gravity knows better."""
    from scipy.spatial.transform import Rotation

    rng, folder = np.random.default_rng(0), tmp_path / "photos"
    folder.mkdir()
    down, names, exif = {}, [n.replace(".png", ".jpg") for n in scene["names"]], Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 32                       # so that matches come with a rotation, as with a phone
    poses = {n.replace(".png", ".jpg"): p for n, p in scene["poses"].items()}
    for n in names:
        Image.open(scene["dir"] / n.replace(".jpg", ".png")).convert("RGB").save(folder / n, quality=95, exif=exif)
        R = poses[n][0]
        down[n] = Rotation.from_rotvec(np.radians(rng.normal(0, 2, 3))).as_matrix() @ R @ [0, 0, -1.0]
    down[names[2]] = np.array([1.0, 0, 0])
    tilt = {}
    for use in (True, False):
        gravity.write(folder, down)
        rec, report = pipeline.reconstruct(folder, names, tmp_path / f"w{use}", cache=tmp_path / "cache", log=lambda *a: None,
                                           cfg=pipeline.Config(gravity=use, view="upright", detectors=("sift",)))
        est = mapping.camera_poses(rec)
        ups = np.mean([est[n][0].T @ poses[n][0] @ [0, 0, 1.0] for n in est], axis=0)
        tilt[use] = np.degrees(np.arccos(ups[2] / np.linalg.norm(ups)))
        assert len(est) == len(names)
        if use:
            assert report["gravity"]["used"] and report["gravity"]["pairs_dropped"] == 0
            assert report["gravity"]["agree"] == 17         # all but the wrong one; the flat ground itself checks no pairs
    assert tilt[True] < 2 and tilt[False] > 30

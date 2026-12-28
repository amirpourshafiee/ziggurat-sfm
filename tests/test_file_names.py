"""Photos may have any name: COLMAP's list of pairs splits at spaces and skips lines with a #."""
import shutil

import pycolmap
import pytest

from ziggurat_sfm import features, pipeline

AWKWARD = ["Photo 1 (copy).png", "#2.png", "flight one\tb.png", "100%.png", "Straße 5.png"]


def _names(db_path):
    with pycolmap.Database.open(db_path) as db:
        return {im.name for im in db.read_all_images()}


@pytest.fixture
def photos(scene, tmp_path):
    """Overlapping photos with awkward names, and their pairs."""
    folder = tmp_path / "my photos"
    folder.mkdir()
    for old, new in zip(scene["names"], AWKWARD):
        shutil.copy(scene["dir"] / old, folder / new)
    return folder, {(i, i + 1) for i in range(len(AWKWARD) - 1)}


@pytest.mark.parametrize("detector", ["dash", "sift"])
def test_photos_with_awkward_names_are_matched(photos, tmp_path, detector):
    if detector == "dash":
        pytest.importorskip("dashcv")
    folder, pairs = photos
    db_path = features.build_database(tmp_path / "work", folder, AWKWARD, pairs, (detector,))
    assert _names(db_path) == set(AWKWARD)
    with pycolmap.Database.open(db_path) as db:
        ids = {im.name: im.image_id for im in db.read_all_images()}
        for i, j in pairs:
            g = db.read_two_view_geometry(ids[AWKWARD[i]], ids[AWKWARD[j]])
            assert len(g.inlier_matches) > 30, (AWKWARD[i], AWKWARD[j])


def test_names_come_back_after_an_error_or_a_killed_run(photos, tmp_path):
    folder, pairs = photos
    cache = tmp_path / "cache"
    features.build_database(tmp_path / "work", folder, AWKWARD, pairs, ("sift",), cache=cache)
    base = next(cache.glob("sift_*.db"))
    with pytest.raises(ZeroDivisionError):
        with features._pairs_file(base, tmp_path / "p.txt", AWKWARD, pairs):
            assert _names(base) != set(AWKWARD)
            raise ZeroDivisionError
    assert _names(base) == set(AWKWARD)
    features._rename(base, features._plain)                 # as a killed run leaves it
    out = features.build_database(tmp_path / "work", folder, AWKWARD, pairs, ("sift",), cache=cache)
    assert _names(out) == _names(base) == set(AWKWARD)


def test_ordinary_names_are_left_alone(tmp_path):
    names = ["DJI_0001.JPG", "a/DJI-2.jpg", "100%.png"]
    assert [features._plain(n) for n in names] == names
    with features._pairs_file("no such database", tmp_path / "p.txt", names, {(0, 1), (1, 2)}) as p:
        assert p.read_text().splitlines() == ["DJI_0001.JPG a/DJI-2.jpg", "a/DJI-2.jpg 100%.png"]


@pytest.mark.slow
def test_a_whole_run_with_spaces_in_every_name(scene, tmp_path):
    names = [f"Photo {k} (copy).png" for k in range(len(scene["names"]))]
    for old, new in zip(scene["names"], names):
        shutil.copy(scene["dir"] / old, tmp_path / new)
    rec, _ = pipeline.reconstruct(tmp_path, names, tmp_path / "work", {},
                                  pipeline.Config(mapper="auto", detectors=("sift",)),
                                  log=lambda *_: None)
    assert {rec.image(i).name for i in rec.reg_image_ids()} == set(names)

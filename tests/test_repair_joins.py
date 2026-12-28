"""The repair of models with parts in the wrong place: what it keeps, places again and gives up on."""
import numpy as np
import pytest

from ziggurat_sfm import joins, mapping, pipeline, synthetic

DOWN = np.diag([1.0, -1.0, -1.0])


def _table(groups, broken):
    """(agree, matches) for len(groups) photos: matches between groups count only if not broken."""
    label = np.asarray(groups)
    matches = 200.0 * (1 - np.eye(len(label)))
    return np.where(label[:, None] == label[None], matches, 2.0 if broken else matches), matches


def _run(monkeypatch, tmp_path, answers, placed, strangers=()):
    """Run the repair on a 20 photo model. answers: the group of every photo in the model, at each
    look at it; placed: how many photos the model has after each round of placing."""
    poses = [(DOWN, np.array([4.0 * k, 0, 60.0])) for k in range(20)]
    full = synthetic.model_from_poses(poses, n_points=600)
    looks, rounds, dropped = iter(answers), iter(placed), []

    def agreement(rec, inliers):
        groups = next(looks)
        ids = sorted(rec.reg_image_ids())
        assert len(groups) == len(ids)
        return ids, *_table(groups, len(set(groups)) > 1)

    def drop(db, links, rec):
        dropped.append(links)
        return {}

    monkeypatch.setattr(joins, "agreement", agreement)
    monkeypatch.setattr(joins, "strangers", lambda rec: list(strangers))
    monkeypatch.setattr(mapping, "drop_links", drop)
    monkeypatch.setattr(mapping, "place_images", lambda rec, *a: mapping.only_images(full, set(range(1, next(rounds) + 1))))
    monkeypatch.setattr(pipeline, "_finish", lambda rec, *a: (rec, True))
    (tmp_path / "db").write_bytes(b"")
    report = {"warnings": []}
    out = pipeline._repair_joins(full, report, tmp_path / "db", None, tmp_path / "work", True, True,
                                 pipeline.Config(), lambda *a: None)
    assert full.num_reg_images() == 20                      # the first model is never touched
    return out, report, dropped


def test_misplaced_photos_are_placed_again(monkeypatch, tmp_path):
    out, report, dropped = _run(monkeypatch, tmp_path, [[0] * 14 + [1] * 6] + [[0] * 20] * 3, [20])
    assert out[0].num_reg_images() == 20 and "taken apart" in out[2] and "left out" not in out[2]
    assert report["repair"]["placed"] == 20 and report["repair"]["left_out"] == 0
    assert len(dropped[1]) == 14 * 6 and all((a <= 14) != (b <= 14) for a, b in dropped[1])


def test_photos_that_keep_landing_wrong_are_left_out_and_said_so(monkeypatch, tmp_path):
    split = [0] * 14 + [1] * 6
    out, report, _ = _run(monkeypatch, tmp_path, [split] * 4 + [[0] * 14] * 3, [20] * 3)
    assert out[0].num_reg_images() == 14 and report["repair"]["rounds"] == pipeline.REPAIR_ROUNDS
    assert "left out" in out[2] and out[2].rstrip().count(": 6") == 1


def test_a_photo_that_found_another_wrong_place_is_taken_out(monkeypatch, tmp_path):
    """Nothing in the matches that are left speaks against it, but the dropped ones do."""
    looks = [[0] * 14 + [1] * 6, [0] * 20, [0] * 19 + [1], [0] * 19, [0] * 19]
    out, report, _ = _run(monkeypatch, tmp_path, looks, [20])
    assert out[0].num_reg_images() == 19 and report["repair"]["left_out"] == 1


def test_no_majority_means_no_repair(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, [[0] * 9 + [1] * 6 + [2] * 5, [0] * 9], [])[0] is None


def test_nothing_to_split_means_no_repair(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, [[0] * 20], [])[0] is None


def test_a_repaired_model_that_still_looks_wrong_is_refused(monkeypatch, tmp_path):
    out, _, _ = _run(monkeypatch, tmp_path, [[0] * 14 + [1] * 6] + [[0] * 20] * 3, [20],
                     strangers=[("a", "b"), ("a", "c")])
    assert out is None


@pytest.mark.slow
def test_photos_go_back_where_they_were(scene, tmp_path):
    """On a real model and its real matches: take five photos out and place them again."""
    rec, _ = pipeline.reconstruct(scene["dir"], scene["names"], tmp_path / "run", {},
                                  pipeline.Config(mapper="auto", exhaustive_below=30), log=lambda *a: None)
    ids = sorted(rec.reg_image_ids())
    before = mapping.camera_poses(rec)
    db = tmp_path / "run" / "database.db"
    inliers = mapping.drop_links(db, [(ids[0], ids[1])], rec)
    assert inliers and (ids[0], ids[1]) not in inliers
    part = mapping.only_images(rec, set(ids[5:]))
    assert part.num_reg_images() == len(ids) - 5 and rec.num_reg_images() == len(ids)
    whole = mapping.place_images(part, db, scene["dir"], tmp_path / "placed")
    after = mapping.camera_poses(whole)
    size = np.ptp([c for _, c in before.values()], axis=0).max()
    assert len(after) == len(ids)
    assert max(np.linalg.norm(after[n][1] - before[n][1]) for n in before) < 0.01 * size

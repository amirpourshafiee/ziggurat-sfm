"""Parts joined in the wrong place show as photos that stand side by side but share nothing."""
import numpy as np

from ziggurat_sfm import joins, synthetic

DOWN = np.diag([1.0, -1.0, -1.0])


def _model(offset=0.0, turn=None, n=8):
    """Two strips of straight down photos, 400 m apart, over their own ground; the second strip and
    its points are then slid back over the first, offset metres beside it."""
    import pycolmap
    R2 = DOWN if turn is None else turn @ DOWN
    first = [(DOWN, np.array([-200.0 + 8 * k, 0, 60.0])) for k in range(n)]
    second = [(R2, np.array([200.0 + 8 * k, 0, 60.0])) for k in range(n)]
    rec = synthetic.model_from_poses(first + second, n_points=9000, half=300.0)
    if offset is not None:
        slide = np.array([-400.0 + offset, 0, 0])
        for i in range(n + 1, 2 * n + 1):
            pose = rec.image(i).cam_from_world()
            R = pose.rotation.matrix()
            C = rec.image(i).projection_center() + slide
            rec.frame(rec.image(i).frame_id).set_cam_from_world(
                rec.image(i).camera_id, pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C))
        for p in rec.points3D.values():
            if p.xyz[0] > 0:
                p.xyz = p.xyz + slide
    return rec


def test_a_sound_model_has_no_strangers():
    pairs = joins.strangers(_model(offset=None))
    assert pairs == [] and joins.join_note(pairs) is None


def test_a_part_laid_over_another_is_caught_and_named():
    pairs = joins.strangers(_model())
    first = {f"{k}.png" for k in range(8)}
    assert len(pairs) >= 8 and all((a in first) != (b in first) for a, b in pairs)
    note = joins.join_note(pairs)
    assert "joined in the wrong place" in note and pairs[0][0] in note


def test_photos_that_look_another_way_are_not_compared():
    a = np.radians(40)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    assert joins.strangers(_model(turn=turn)) == []


def test_photos_with_few_points_are_not_compared(monkeypatch):
    monkeypatch.setattr(joins, "MIN_POINTS", 10 ** 6)
    assert joins.strangers(_model()) == []


def test_one_odd_pair_is_not_enough():
    assert joins.join_note([("a", "b")]) is None
    assert joins.join_note([("a", "b"), ("a", "c")])


def test_an_empty_model_is_not_a_problem():
    import pycolmap
    assert joins.strangers(pycolmap.Reconstruction()) == []


def _web(groups, inside=200, across=0, false=0, seed=0):
    """(agree, matches) for groups of photos that match well inside, with matches between them:
    across that the model bears out, false that it does not."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(len(groups)), groups)
    same = label[:, None] == label[None]
    found = np.triu(rng.uniform(0.8, 1.2, same.shape), 1)
    found = found + found.T
    agree = np.where(same, inside, across) * found
    return agree, agree + np.where(same, 0.2 * inside, false) * found


def test_a_part_whose_matches_disagree_is_split_off():
    parts = joins.sound_parts(*_web([12, 7], across=1, false=30))
    assert [len(p) for p in parts] == [12, 7] and set(parts[0]) == set(range(12))


def test_three_wrong_parts_are_all_found():
    assert [len(p) for p in joins.sound_parts(*_web([14, 9, 6], across=1, false=30))] == [14, 9, 6]


def test_weakly_linked_parts_that_agree_stay_together():
    """Two halves of a flat town: few matches between them, but the model bears them out."""
    assert len(joins.sound_parts(*_web([12, 12], across=3, false=3))) == 1


def test_a_single_misplaced_photo_is_found():
    agree, matches = _web([15])
    agree[4], agree[:, 4] = 0.05 * agree[4], 0.05 * agree[:, 4]
    parts = joins.sound_parts(agree, matches)
    assert [len(p) for p in parts] == [14, 1] and parts[1].tolist() == [4]


def test_a_handful_of_stray_matches_proves_nothing():
    assert len(joins.sound_parts(*_web([10, 10], across=0.01, false=0.5))) == 1


def test_running_sums_across_a_split_match_the_plain_ones():
    table = _web([5, 4], across=7)[1]
    assert np.allclose(joins._across(table), [table[:k, k:].sum() for k in range(1, 9)])


def _shared(rec, a, b):
    seen = [{p.point3D_id for p in rec.image(i).points2D if p.has_point3D()} for i in (a, b)]
    return len(seen[0] & seen[1])


def test_agreement_counts_the_points_two_photos_share():
    rec = _model(offset=None)
    ids, agree, matches = joins.agreement(rec, {(1, 2): 40, (1, 9): 60, (1, 99): 5})
    assert ids == list(range(1, 17))
    assert matches[0, 1] == matches[1, 0] == 40 and matches[0, 8] == 60 and matches.sum() == 200
    assert agree[0, 1] == 40                                # shared points are capped by the matches
    assert agree[0, 8] == np.minimum(60, _shared(rec, 1, 9))


def test_a_part_that_goes_against_nearly_all_its_matches_is_reported():
    note = joins.broken_note(*_web([12, 7], across=0.5, false=30))
    assert "joined in the wrong place" in note and "7 of its 19 photos" in note


def test_some_false_matches_are_normal():
    """Right models of a building with lookalike parts bear out as little as a tenth of some matches."""
    assert joins.broken_note(*_web([12, 7], across=3, false=27)) is None
    assert joins.broken_note(*_web([12, 7], across=3, false=0)) is None


def test_the_broken_part_is_the_smaller_side():
    assert sorted(joins.broken_part(*_web([7, 12], across=0.5, false=30))) == list(range(7))
    assert joins.broken_part(*_web([12, 12], across=3, false=3)) is None

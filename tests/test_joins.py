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

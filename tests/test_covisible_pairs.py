from types import SimpleNamespace as NS

import numpy as np

from ziggurat_sfm import pairs as pairing


def fake_model(xs, h=10.0, f=100.0, size=(200, 200)):
    """Cameras looking straight down from height h at x positions xs, over a ground plane of points."""
    R = np.diag([1.0, -1.0, -1.0])
    cam = NS(params=np.array([f, size[0] / 2, size[1] / 2]), width=size[0], height=size[1],
             focal_length_idxs=lambda: [0], principal_point_idxs=lambda: [1, 2])
    images = {}
    for i, x in enumerate(xs):
        t = -R @ np.array([x, 0.0, h])
        pose = NS(rotation=NS(matrix=lambda R=R: R), translation=t)
        images[i + 1] = NS(name=f"{i}.jpg", has_pose=True, camera_id=1, cam_from_world=lambda pose=pose: pose)
    gx, gy = np.meshgrid(np.linspace(-5, 85, 60), np.linspace(-6, 6, 8))
    ground = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    return NS(images=images, cameras={1: cam}, points3D={k: NS(xyz=p) for k, p in enumerate(ground)})


def test_overlapping_unmatched_images_are_paired_and_distant_ones_are_not():
    # footprint is 2 * h * 100 / f... 20 m wide at h=10, f=100 and a 200 px frame
    rec = fake_model([0, 8, 16, 70])
    names = [f"{i}.jpg" for i in range(4)]
    out = pairing.covisible_pairs(rec, names, existing={(0, 1), (1, 2)}, per_image=5, min_overlap=0.2)
    assert (0, 2) in out                                   # 16 m apart: half the frame in common
    assert (0, 1) not in out and (1, 2) not in out         # already matched
    assert not any(3 in pair for pair in out)              # 70 m away: no overlap


def test_per_image_cap_and_threshold_are_respected():
    rec = fake_model([0, 3, 6, 9, 12])
    names = [f"{i}.jpg" for i in range(5)]
    out = pairing.covisible_pairs(rec, names, existing=set(), per_image=1, min_overlap=0.2)
    counts = {i: sum(1 for p in out if i in p) for i in range(5)}
    assert max(counts.values()) <= 1
    none = pairing.covisible_pairs(rec, names, existing=set(), per_image=5, min_overlap=1.01)
    assert none == set()


def test_an_empty_model_gives_no_pairs():
    rec = fake_model([0, 8])
    rec.points3D = {}
    assert pairing.covisible_pairs(rec, ["0.jpg", "1.jpg"], set()) == set()


def test_second_pass_is_off_by_default_and_reachable_from_the_command_line():
    from ziggurat_sfm import cli, pipeline
    assert pipeline.Config().second_pass == 0
    assert cli.build_parser().parse_args(["x", "--out", "o", "--second-pass", "20"]).second_pass == 20
    assert cli.build_parser().parse_args(["x", "--out", "o"]).second_pass == 0

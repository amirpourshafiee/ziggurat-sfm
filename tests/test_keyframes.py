"""Reading a video by groups: the same choices as frame by frame, with most frames never decoded."""
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from ziggurat_sfm import keyframes
from ziggurat_sfm.synthetic import _texture

av = pytest.importorskip("av")
TEX = _texture(np.random.default_rng(0), 2048)


def _positions(hover=150, moving=90, step=5):
    """Hover, pan, hover: the left edge of the view in every frame."""
    return np.concatenate([np.zeros(hover, int), np.arange(moving) * step,
                           np.full(hover, (moving - 1) * step)])


def _view(x):
    return TEX[500:980, 100 + x:740 + x]


def _write(path, positions, b_frames=2, codec="libx264"):
    with av.open(str(path), "w") as out:
        s = out.add_stream(codec, rate=30)
        c = s.codec_context
        c.width, c.height, c.pix_fmt = 640, 480, "yuv420p"
        c.gop_size, c.max_b_frames = 30, b_frames
        for x in positions:
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(_view(x)), format="gray")
            out.mux(s.encode(frame.reformat(format="yuv420p")))
        out.mux(s.encode(None))
    return path


def _count_decoded(monkeypatch):
    seen, real = [], keyframes._gray_of
    monkeypatch.setattr(keyframes, "_gray_of", lambda *a: seen.append(1) or real(*a))
    return seen


def _frame_by_frame(path, out, min_shift=0.15):
    out.mkdir()
    return keyframes._pick_frame_by_frame(path, out, (min_shift, 5, 95))


def test_a_hovering_drone_is_not_decoded(tmp_path, monkeypatch):
    x = _positions()
    video, seen = _write(tmp_path / "v.mp4", x), _count_decoded(monkeypatch)
    kf = keyframes.select_keyframes(video, tmp_path / "out", min_shift=0.15)
    assert len(seen) < 0.6 * len(x)
    travel = np.diff([x[i] for _, _, i in kf]) / 640
    assert len(kf) >= 4 and travel.min() > 0.10 and travel.max() < 0.25


def test_the_choices_are_those_of_reading_every_frame(tmp_path):
    x = _positions()
    video = _write(tmp_path / "v.mp4", x)
    fast = keyframes.select_keyframes(video, tmp_path / "fast", min_shift=0.15)
    slow = _frame_by_frame(video, tmp_path / "slow")
    assert len(fast) == len(slow)
    assert max(abs(int(x[a[2]]) - int(x[b[2]])) for a, b in zip(fast, slow)) <= 0.04 * 640


@pytest.mark.parametrize("b_frames", [0, 2])
def test_a_file_name_gives_the_right_frame(tmp_path, b_frames):
    x = _positions(hover=20, moving=100)
    video = _write(tmp_path / "v.mp4", x, b_frames)
    for name, seconds, i in keyframes.select_keyframes(video, tmp_path / "out", min_shift=0.1):
        got = cv2.imread(str(tmp_path / "out" / name), cv2.IMREAD_GRAYSCALE).astype(int)
        error = {k: abs(got - _view(x[k])).mean() for k in range(max(0, i - 3), min(len(x), i + 4))}
        assert error[i] == min(error.values()) and seconds == pytest.approx(i / 30)


def test_a_far_jump_that_cannot_be_tracked_is_not_skipped():
    a = keyframes._Tracker(_view(0))
    assert a.jump(_view(20))[1] == pytest.approx(20 / 640, abs=0.005)
    assert a.jump(TEX[1400:1880, 1200:1840])[1] == np.inf
    np.testing.assert_array_equal(a.prev, _view(0))         # looking ahead changes nothing


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg program")
def test_the_rotation_of_a_phone_video_is_applied(tmp_path):
    video = _write(tmp_path / "v.mp4", _positions(hover=5, moving=30))
    turned = tmp_path / "turned.mp4"
    command = ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", video, "-c", "copy", turned]
    if subprocess.run(command).returncode:
        pytest.skip("this ffmpeg cannot write a rotation")
    name = keyframes.select_keyframes(turned, tmp_path / "out")[0][0]
    slow = _frame_by_frame(turned, tmp_path / "slow")[0][0]
    a, b = cv2.imread(str(tmp_path / "out" / name)), cv2.imread(str(tmp_path / "slow" / slow))
    assert a.shape == b.shape == (640, 480, 3)
    assert abs(a.astype(int) - b).mean() < 3


def test_avi_with_reordered_frames_is_read_frame_by_frame(tmp_path, capsys):
    video = _write(tmp_path / "v.avi", _positions(hover=5, moving=60))
    assert keyframes.select_keyframes(video, tmp_path / "out")
    assert "reading every frame" in capsys.readouterr().out


def test_a_failure_half_way_leaves_no_stray_frames(tmp_path, monkeypatch):
    video = _write(tmp_path / "v.mp4", _positions(hover=5, moving=60))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "mine.txt").write_text("keep")

    def fails(av, path, out_dir, options):
        (out_dir / "frame_999999.jpg").write_bytes(b"")
        raise keyframes._Unreadable("test")

    monkeypatch.setattr(keyframes, "_pick_by_group", fails)
    kf = keyframes.select_keyframes(video, tmp_path / "out")
    assert {p.name for p in (tmp_path / "out").iterdir()} == {k[0] for k in kf} | {"mine.txt"}


def test_it_works_without_pyav(tmp_path, monkeypatch):
    video = _write(tmp_path / "v.mp4", _positions(hover=5, moving=60))
    monkeypatch.setitem(sys.modules, "av", None)
    assert len(keyframes.select_keyframes(video, tmp_path / "out")) >= 3


def test_a_file_that_is_no_video_is_an_error(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"not a video" * 100)
    with pytest.raises(IOError, match="cannot open video"):
        keyframes.select_keyframes(tmp_path / "v.mp4", tmp_path / "out")

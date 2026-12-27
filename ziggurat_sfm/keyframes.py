"""Pick reconstruction frames from drone video.

A new keyframe is wanted once the image has moved far enough (parallax) since
the previous one. Instead of taking the first frame past that point, the
sharpest frame in a short window after it is chosen, which avoids motion blur.

Almost all the time goes into decoding, so most frames are never decoded. A video is a
row of groups, each opening with a complete frame that can be decoded alone. When
the image has not moved far enough by the start of the next group, nothing in this
one is wanted, and it is skipped. PyAV reads videos this way; a file it cannot read
goes through OpenCV, frame by frame.
"""
import collections
import concurrent.futures
import copy
import pathlib
import threading

import cv2
import numpy as np

_SMALL = 640
_SHORTEST = 8        # frames in a group


def _small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    s = _SMALL / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def sharpness(gray):
    """Variance of the Laplacian: higher means sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class _Tracker:
    """Median optical flow from a reference frame, as a fraction of width."""

    def __init__(self, gray):
        self.prev = gray
        pts = cv2.goodFeaturesToTrack(gray, 400, 0.01, 8)
        self.start = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
        self.cur = self.start.copy()
        self.total = len(self.start)

    def step(self, gray):
        if len(self.cur) == 0:
            return np.inf
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
            self.prev, gray, self.cur.reshape(-1, 1, 2).astype(np.float32), None,
            winSize=(21, 21), maxLevel=3)
        keep = ok.ravel() == 1
        self.start, self.cur, self.prev = self.start[keep], nxt.reshape(-1, 2)[keep], gray
        if len(self.cur) < max(20, 0.25 * self.total):
            return np.inf                       # tracking lost: force a keyframe
        return float(np.median(np.linalg.norm(self.cur - self.start, axis=1)) / gray.shape[1])

    def jump(self, gray):
        """The tracker after a jump straight to a frame far ahead, and the shift there. The
        shift is infinite unless most points, tracked back again, return to where they were."""
        if len(self.cur) == 0:
            return self, np.inf
        there = copy.copy(self)
        a = self.cur.reshape(-1, 1, 2).astype(np.float32)
        how = dict(winSize=(21, 21), maxLevel=3)
        b, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, a, None, **how)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, b, None, **how)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - a, axis=2).ravel() < 1)
        shift = there.step(gray)
        return there, shift if good.mean() > 0.5 else np.inf


class _Picker:
    """Takes small grey frames in order and writes the chosen ones."""

    def __init__(self, out_dir, fps, min_shift, window, jpeg_quality):
        self.out_dir, self.fps, self.min_shift = out_dir, fps, min_shift
        self.window, self.jpeg_quality = window, jpeg_quality
        self.chosen, self.tracker, self.pending = [], None, []

    def push(self, index, gray, picture):
        """picture() returns the full BGR frame. True when this frame completed a choice."""
        if self.tracker is None or self.tracker.step(gray) >= self.min_shift or self.pending:
            self.pending.append((sharpness(gray), index, picture, gray))
        if len(self.pending) < self.window:
            return False
        best = self._emit()
        self.tracker = _Tracker(best[3])
        for _, i, _, g in self.pending:
            if i > best[1]:
                self.tracker.step(g)        # chain flow up to the newest frame
        self.pending = []
        return True

    def skip_to(self, gray):
        """Jump to a later frame if nothing before it can be wanted. True if it jumped."""
        if self.tracker is None or self.pending or gray is None:
            return False
        there, shift = self.tracker.jump(gray)
        if shift >= self.min_shift:
            return False
        self.tracker = there
        return True

    def finish(self):
        if self.pending:
            self._emit()
        return self.chosen

    def _emit(self):
        best = max(self.pending, key=lambda p: p[0])
        name = f"frame_{best[1]:06d}.jpg"
        quality = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        cv2.imwrite(str(self.out_dir / name), best[2](), quality)
        self.chosen.append((name, best[1] / self.fps, best[1]))
        return best


class _Unreadable(Exception):
    """PyAV cannot read this file in groups."""


def _quarter_turns(av, video_path):
    """Quarter turns to apply for the rotation stored in the file, as OpenCV does. It is kept
    outside the packets, so only a frame decoded through the container carries it."""
    with av.open(str(video_path)) as container:
        frame = next(container.decode(video=0), None)
        return round(getattr(frame, "rotation", 0) / 90) % 4


def _turn(image, quarters):
    return np.ascontiguousarray(np.rot90(image, quarters)) if quarters else image


def _gray_of(frame, quarters):
    if frame.format.name in ("yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "nv12"):
        y = frame.planes[0]                 # already grey: no colour conversion
        g = np.frombuffer(y, np.uint8).reshape(-1, y.line_size)[:frame.height, :frame.width]
    else:
        g = frame.to_ndarray(format="gray")
    return _turn(_small_gray(g), quarters)


def _groups(container, stream):
    """Yield (index of the first frame, packets) for every group. Short ones are joined:
    in a video of complete frames only, looking at every opening would save nothing."""
    first, group = 0, []
    for packet in container.demux(stream):
        if packet.size == 0:
            continue
        if packet.pts is None:
            raise _Unreadable("a frame without a time")
        if packet.is_keyframe and len(group) >= _SHORTEST:
            yield first, group
            first, group = first + len(group), []
        if not group and not packet.is_keyframe:
            raise _Unreadable("the video does not open with a complete frame")
        group.append(packet)
    if group:
        yield first, group


def _pick_by_group(av, video_path, out_dir, options):
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise _Unreadable("no video")
        stream = container.streams.video[0]
        if container.format.name == "avi" and stream.codec_context.has_b_frames:
            raise _Unreadable("an AVI file does not say in which order its frames are shown")
        turns = _quarter_turns(av, video_path)
        picker = _Picker(out_dir, float(stream.average_rate or 30.0), *options)

        def decoder():
            d = av.CodecContext.create(stream.codec_context.name, "r")
            d.extradata = stream.codec_context.extradata
            d.thread_count, d.thread_type = 0, "AUTO"
            return d

        def frames(d, packets):
            """Frames of one group in order, without any that lean on the group before."""
            d.flush_buffers()
            for packet in [*packets, None]:
                for f in d.decode(packet):
                    if f.pts is not None and f.pts >= packets[0].pts:
                        yield f

        local = threading.local()

        def opening(packets):
            if not hasattr(local, "decoder"):
                local.decoder = decoder()
            f = next(frames(local.decoder, packets[:1]), None)
            return None if f is None else _gray_of(f, turns)

        main, ahead = decoder(), collections.deque()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            def look_ahead(source):
                while len(ahead) < 4 and (item := next(source, None)) is not None:
                    ahead.append((*item, pool.submit(opening, item[1])))

            source = _groups(container, stream)
            look_ahead(source)
            while ahead:
                first, packets, _ = ahead.popleft()
                look_ahead(source)
                following = ahead[0][2].result() if ahead else None
                if picker.skip_to(following):
                    continue
                place = {pts: first + k for k, pts in enumerate(sorted(p.pts for p in packets))}
                seen = 0
                for f in frames(main, packets):
                    if f.pts not in place:
                        raise _Unreadable("frame times do not match")
                    seen += 1
                    done = picker.push(place[f.pts], _gray_of(f, turns),
                                       lambda f=f: _turn(f.to_ndarray(format="bgr24"), turns))
                    if done and picker.skip_to(following):
                        break
                if not seen:
                    raise _Unreadable("a group without frames")
        return picker.finish()


def _pick_frame_by_frame(video_path, out_dir, options):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    picker, index = _Picker(out_dir, cap.get(cv2.CAP_PROP_FPS) or 30.0, *options), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        picker.push(index, _small_gray(frame), lambda frame=frame: frame)
        index += 1
    cap.release()
    return picker.finish()


def select_keyframes(video_path, out_dir, min_shift=0.08, window=5, jpeg_quality=95):
    """Write keyframes to out_dir. Returns [(file name, seconds, frame index)]."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    options = (min_shift, window, jpeg_quality)
    if not pathlib.Path(video_path).exists():
        raise IOError(f"cannot open video: {video_path}")
    before = set(out_dir.iterdir())
    try:
        import av
        return _pick_by_group(av, video_path, out_dir, options)
    except ImportError:
        pass
    except (_Unreadable, av.FFmpegError, ValueError) as why:
        print(f"[input] reading every frame, which is slower ({why})")
        for path in set(out_dir.iterdir()) - before:
            path.unlink()
    return _pick_frame_by_frame(video_path, out_dir, options)

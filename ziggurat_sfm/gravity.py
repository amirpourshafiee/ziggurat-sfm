"""Which way is down, from the accelerometer reading an iPhone keeps in each photo.

Apple stores the reading in its maker note (tag 8, in units of g). Held still, that is the direction of
gravity in the phone. It is off by a few degrees when the hand moves, so it is used only

- to stand the model upright, as the middle of all photos that agree, and
- to drop matches between two photos whose tilt cannot be right, such as lookalike parts.

A reading counts only when it fits the way the photos match each other, and none is used when most do not."""
import json
import pathlib
import struct

import numpy as np

FILE = "gravity.json"           # name -> direction of gravity in the camera (x right, y down, z forward)
AGREE = 10.0                    # degrees between a photo's gravity and that of the whole model
WRONG = 25.0                    # degrees of tilt that no hand movement explains
SHARE = 0.7                     # of the readings that must agree
_TAG = 8

# From the phone (x right, y up, z towards the one who looks at the screen) to the pixels of the back
# camera as the sensor delivers them, which is a landscape picture whatever way the phone is held.
_SENSOR = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
# From those pixels to the picture as it is meant to be seen, for each EXIF orientation without mirroring.
_SEEN = {1: np.eye(3), 3: np.diag([-1.0, -1.0, 1.0]),
         6: np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]),
         8: np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])}
QUARTER_LEFT = _SEEN[8]         # what turning a picture a quarter to the left does to a direction in it


def _maker_note(data, at):
    """The acceleration in the Apple maker note that starts at a position, or None."""
    order = {b"MM": ">", b"II": "<"}.get(data[at + 12:at + 14])
    if not order:
        return None
    count = struct.unpack_from(order + "H", data, at + 14)[0]
    for k in range(min(count, 200)):
        tag, kind, number, where = struct.unpack_from(order + "HHII", data, at + 16 + 12 * k)
        if tag == _TAG and kind == 10 and number == 3:
            v = struct.unpack_from(order + "6i", data, at + where)
            return np.array([v[i] / v[i + 1] for i in (0, 2, 4)])
    return None


def read_acceleration(path):
    """The accelerometer reading in a JPEG or HEIC file from an iPhone, in units of g, or None.

    The maker note is looked for in the bytes, because HEIC files keep it too but need no decoding here."""
    data = pathlib.Path(path).read_bytes()
    at = data.find(b"Apple iOS\0")
    if at < 0:
        return None
    try:
        v = _maker_note(data, at)
    except (struct.error, ZeroDivisionError):
        return None
    # Far from 1 g the phone was being moved, and the reading is not gravity.
    return v if v is not None and np.isfinite(v).all() and 0.8 < np.linalg.norm(v) < 1.2 else None


def in_picture(acceleration, orientation, size):
    """Direction of gravity in a photo as it is meant to be seen, or None.

    size is the width and height stored in the file. A file that says it needs no turning but stands
    upright has been turned by a converter: the way that puts gravity lower is then the right one."""
    g = _SENSOR @ (np.asarray(acceleration, float) / np.linalg.norm(acceleration))
    if orientation in (None, 0, 1) and size[1] > size[0]:
        if abs(g[0]) < 0.2:
            return None                                     # looking straight down or up: cannot be told
        return max((_SEEN[o] @ g for o in (6, 8)), key=lambda v: v[1])
    return _SEEN[orientation or 1] @ g if (orientation or 1) in _SEEN else None


def write(folder, directions):
    (pathlib.Path(folder) / FILE).write_text(json.dumps({n: [round(float(x), 5) for x in g]
                                                         for n, g in directions.items()}))


def read(folder, names):
    """name -> unit direction of gravity in the camera, for the photos that have one."""
    path = pathlib.Path(folder) / FILE
    if not path.exists():
        return {}
    try:
        told = json.loads(path.read_text())
        found = {n: np.asarray(told[n], float) for n in names if n in told}
    except (OSError, ValueError, TypeError):
        return {}
    return {n: g / np.linalg.norm(g) for n, g in found.items() if g.shape == (3,) and 0.5 < np.linalg.norm(g) < 2}


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


def check_pairs(turns, gravity):
    """(readings to trust, pairs that cannot be right).

    turns: (name 1, name 2) -> rotation from the first camera to the second. A reading that is wrong in
    more than half of its pairs is dropped before the pairs are judged."""
    off = {(a, b): _angle(R @ gravity[a], gravity[b]) for (a, b), R in turns.items()
           if a in gravity and b in gravity}
    trusted = dict(gravity)
    while off:
        share = {}
        for (a, b), angle in off.items():
            for n in (a, b):
                share.setdefault(n, []).append(angle > WRONG)
        worst = max(share, key=lambda n: (np.mean(share[n]), len(share[n])))
        if np.mean(share[worst]) <= 0.5:
            break
        trusted.pop(worst)
        off = {p: angle for p, angle in off.items() if worst not in p}
    if len(trusted) < SHARE * len(gravity):
        return {}, set()
    return trusted, {p for p, angle in off.items() if angle > WRONG}


def clean_database(db_path, gravity, log=print):
    """Drop the matches that gravity rules out. Returns the readings to trust and the number of pairs dropped."""
    import pycolmap

    with pycolmap.Database.open(db_path) as db:
        images = {im.image_id: im for im in db.read_all_images()}
        cameras = {c.camera_id: c for c in db.read_all_cameras()}
        points = {i: np.asarray(db.read_keypoints(i))[:, :2].astype(float) for i, im in images.items() if im.name in gravity}
        turns, ids = {}, {}
        for pair, two in zip(*db.read_two_view_geometries()):
            a, b = pycolmap.pair_id_to_image_pair(pair)
            # A flat scene or a turn on the spot leaves the rotation open to doubt, and so does an unknown lens.
            if a not in points or b not in points or two.config != pycolmap.TwoViewGeometryConfiguration.CALIBRATED:
                continue
            if two.cam2_from_cam1 is None and not pycolmap.estimate_two_view_geometry_pose(
                    cameras[images[a].camera_id], points[a], cameras[images[b].camera_id], points[b], two):
                continue
            turns[images[a].name, images[b].name] = np.asarray(two.cam2_from_cam1.rotation.matrix())
            ids[images[a].name, images[b].name] = (a, b)
        trusted, wrong = check_pairs(turns, gravity)
        for pair in wrong:
            db.delete_two_view_geometry(*ids[pair])
    if not trusted:
        log("[gravity] the readings do not fit the way the photos match: not used")
    else:
        log(f"[gravity] {len(trusted)} of {len(gravity)} readings fit; {len(wrong)} of {len(turns)} "
            "pairs dropped because their tilt cannot be right")
    return trusted, len(wrong)


def up_of(rotations, gravity):
    """(direction that is up in the model or None, readings that agree, middle disagreement in degrees).

    rotations: name -> rotation from the model to the camera."""
    names = [n for n in rotations if n in gravity]
    if len(names) < 3:
        return None, 0, None
    down = np.array([rotations[n].T @ gravity[n] for n in names])
    middle = max(down, key=lambda d: np.sum(down @ d > np.cos(np.radians(AGREE))))
    for _ in range(10):
        near = down @ middle > np.cos(np.radians(AGREE))
        middle = down[near].mean(axis=0)
        middle /= np.linalg.norm(middle)
    near = down @ middle > np.cos(np.radians(AGREE))
    if near.sum() < max(3, SHARE * len(names)):
        return None, int(near.sum()), None
    return -middle, int(near.sum()), float(np.median([_angle(d, middle) for d in down[near]]))

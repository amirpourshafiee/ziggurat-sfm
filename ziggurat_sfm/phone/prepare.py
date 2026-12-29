"""Turn what a phone sends into a folder Ziggurat SFM can use.

A phone marks the way it was held in the EXIF data instead of turning the pixels, switches lens when
zoomed, and may send HEIC files. The solver assumes one lens and one image size, so photos are
turned, brought to one shape and limited to one lens here."""
import collections
import pathlib
import shutil
import subprocess

from PIL import Image, ImageOps

from .. import gravity, lens

PHOTOS = {".jpg", ".jpeg", ".png"}
HEIC = {".heic", ".heif"}
VIDEOS = {".mp4", ".mov", ".m4v"}
LONG_SIDE = 3000
SMALL = 1000                                # a longer side below this makes a coarse model
_GPS, _EXIF, _ORIENTATION = 0x8825, 0x8769, 0x0112


def convert_heic(source, target):
    """HEIC to JPEG with the converter that comes with macOS. False where there is none."""
    if not shutil.which("sips"):
        return False
    done = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", str(source),
                           "--out", str(target)], capture_output=True)
    return done.returncode == 0 and target.exists()


def _facts(path):
    """(time taken, 35 mm equivalent focal length, (width, height) as it is meant to be seen)."""
    with Image.open(path) as im:
        exif = im.getexif()
        more = exif.get_ifd(_EXIF)
        size = im.size[::-1] if exif.get(_ORIENTATION) in (5, 6, 7, 8) else im.size
        focal = more.get(0xA405)
        when = f"{more.get(0x9003, '')}.{more.get(0x9291, '')}" if more.get(0x9003) else ""
        return when, int(focal) if focal else None, size


def video_size(path):
    """(width, height) of a video, or None."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        size = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return size if min(size) > 0 else None
    finally:
        video.release()


def small_note(size, what):
    """A note for the user when pictures are too small for a good model, else None."""
    if not size or max(size) >= SMALL:
        return None
    return (f"The {what} only {size[0]} x {size[1]} pixels, so the model is coarse. Film or photograph with the "
            "Camera app and send the original.")


def _most_common(values):
    return collections.Counter(values).most_common(1)[0][0]


def prepare_photos(files, folder, keep_gps):
    """Write files (paths in the order they were sent) to folder as photos of one shape and lens.

    Returns (number written, horizontal field of view in degrees or None, notes for the user)."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    notes, usable, unread = [], [], 0
    for k, path in enumerate(files):
        source = path = pathlib.Path(path)
        if path.suffix.lower() in HEIC:
            jpeg = path.with_suffix(".heic.jpg")
            if not jpeg.exists() and not convert_heic(path, jpeg):
                unread += 1
                continue
            path = jpeg
        try:
            usable.append((path, k, *_facts(path), source))
        except (OSError, ValueError, SyntaxError):
            unread += 1
    if unread:
        notes.append(f"{unread} of the files could not be read as photos and were left out.")
    if not usable:
        return 0, None, notes
    # Zooming switches between lenses, and one model has one lens.
    focal = _most_common(f for _, _, _, f, _, _ in usable)
    same = [u for u in usable if u[3] == focal]
    # Portrait and landscape count as one shape; a crop or another camera does not.
    shape = _most_common(tuple(sorted(u[4])) for u in same)
    kept = [u for u in same if tuple(sorted(u[4])) == shape]
    if len(same) < len(usable):
        notes.append(f"{len(usable) - len(same)} photos were left out because they were taken with "
                     "another zoom. Keep one zoom for the whole model.")
    if len(kept) < len(same):
        notes.append(f"{len(same) - len(kept)} photos were left out because they have another shape or size.")
    size = _most_common(u[4] for u in kept)
    if all(u[2] for u in kept):
        kept.sort(key=lambda u: (u[2], u[1]))
    if note := small_note(size, "photos are"):
        notes.append(note)
    down = {}
    for n, (path, _, _, _, _, source) in enumerate(kept):
        g = gravity.read_acceleration(source)
        with Image.open(path) as im:
            exif = im.getexif()
            g = gravity.in_picture(g, exif.get(_ORIENTATION), im.size) if g is not None else None
            im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != size:                                 # held the other way: same lens, turned
            im = im.transpose(Image.Transpose.ROTATE_90)
            g = gravity.QUARTER_LEFT @ g if g is not None else None
        if g is not None:
            down[f"photo_{n:04d}.jpg"] = g
        im.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
        out = Image.Exif()
        for tag in (0x010F, 0x0110):                        # camera make and model
            if tag in exif:
                out[tag] = exif[tag]
        if focal:
            out.get_ifd(_EXIF)[0xA405] = focal
        if keep_gps and exif.get_ifd(_GPS):
            out.get_ifd(_GPS).update(exif.get_ifd(_GPS))
        im.save(folder / f"photo_{n:04d}.jpg", quality=94, exif=out)
    if down:
        gravity.write(folder, down)
    return len(kept), lens.hfov_from_equivalent(focal, *size) if focal else None, notes

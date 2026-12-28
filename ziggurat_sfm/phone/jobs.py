"""The models made from a phone: one folder each, built one after the other."""
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from . import prepare

MODES = ("object", "drone")
SPARE_BYTES = 2_000_000_000                 # free disk space to leave alone
_ID = re.compile(r"^[0-9a-f]{12}$")
_STEP = re.compile(r"^\[dense\] (cross view check )?(\d+)/(\d+)")


class Problem(Exception):
    """Something to tell the user, with an HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def progress(lines, quick):
    """(step number from 0, number of steps, what is happening, share of that step or None)."""
    steps = ["Getting ready", "Finding matching points", "Placing the cameras"]
    steps += [] if quick else ["Measuring depth", "Checking depth"]
    steps += ["Making the 3D view"]
    at, share = 0, None
    for line in lines:
        found = _STEP.match(line)
        if line.startswith("[input]"):
            at, share = 1, None
        elif line.startswith(("[warning]", "[mapping]", "[camera]", "[joins]")):
            at = max(at, 2)
        elif line.startswith("[done]"):
            at, share = (len(steps) - 1 if quick else 3), None
        elif found and not quick:
            at, share = (4 if found[1] else 3), int(found[2]) / int(found[3])
        elif line.startswith("[products]"):
            at, share = len(steps) - 1, None
    return at, len(steps), steps[at], share


def explain(lines):
    """Why a build failed, in words that help."""
    text = "\n".join(lines[-40:])
    if "no model could be built" in text or "need at least 3" in text:
        return ("The photos could not be joined into a model. Move slowly, keep at least two thirds of each "
                "view in the next one, and avoid shiny, plain or moving things.")
    if "no consistent points" in text:
        return "The cameras were placed but no depth came out. Try the quick build or more photos."
    if "No space left" in text:
        return "The computer ran out of disk space."
    last = next((l for l in reversed(lines) if l.strip() and not re.match(r"^[IWEF]\d{8} ", l)), "")
    return "The build stopped with an error: " + (last.strip()[:200] or "no message")


class Models:
    def __init__(self, folder, command=None):
        self.folder = pathlib.Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.command = command or [sys.executable, "-u", "-m", "ziggurat_sfm.cli"]
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.queue, self.running, self.stopped = [], None, set()
        for model in self.all():                            # the computer or the program was stopped
            if model["state"] in ("waiting", "building"):
                self._save(model["id"], state="failed", problem="The build was interrupted. Start it again.")
        threading.Thread(target=self._work, daemon=True).start()

    # folders and their small state file
    def path(self, key):
        if not _ID.match(key or "") or not (self.folder / key / "model.json").exists():
            raise Problem("There is no such model.", 404)
        return self.folder / key

    def get(self, key):
        with self.lock:
            return json.loads((self.path(key) / "model.json").read_text())

    def _save(self, key, **changes):
        with self.lock:
            path = self.folder / key / "model.json"
            if not path.exists():
                return None                                 # deleted meanwhile
            model = {**json.loads(path.read_text()), **changes}
            part = path.with_suffix(".part")
            part.write_text(json.dumps(model, indent=1))
            part.replace(path)
            return model

    def all(self):
        found = []
        for path in self.folder.glob("*/model.json"):
            if _ID.match(path.parent.name):
                try:
                    found.append(json.loads(path.read_text()))
                except (OSError, ValueError):
                    continue
        return sorted(found, key=lambda m: m["made"], reverse=True)

    def create(self, name, mode, quick):
        if mode not in MODES:
            raise Problem("Unknown kind of model.")
        name = " ".join(str(name).split())[:60] or time.strftime("Model %d %b %H:%M")
        key = uuid.uuid4().hex[:12]
        (self.folder / key / "sent").mkdir(parents=True)
        model = dict(id=key, name=name, mode=mode, quick=bool(quick), state="new", made=time.time(), notes=[])
        (self.folder / key / "model.json").write_text(json.dumps(model, indent=1))
        return model

    def receive(self, key, number, name, stream, length):
        """Store one file. The same number sent again replaces it, so a broken transfer can be repeated."""
        folder = self.path(key) / "sent"
        if self.get(key)["state"] != "new":
            raise Problem("This model is already being built.", 409)
        kind = pathlib.PurePath(name).suffix.lower()
        if kind not in prepare.PHOTOS | prepare.HEIC | prepare.VIDEOS:
            raise Problem(f"Files of type {kind or 'unknown'} are not supported.", 415)
        if shutil.disk_usage(folder).free < length + SPARE_BYTES:
            raise Problem("The computer does not have enough free disk space for this.", 507)
        part = folder / f"{number:05d}.{uuid.uuid4().hex[:6]}.part"
        try:
            left = length
            with open(part, "wb") as f:
                while left:
                    block = stream.read(min(left, 1 << 20))
                    if not block:
                        raise Problem("The transfer was cut off.")
                    f.write(block)
                    left -= len(block)
            for old in folder.glob(f"{number:05d}.*"):
                if old != part and old.suffix != ".part":
                    old.unlink()
            part.replace(folder / f"{number:05d}{kind}")
        finally:
            part.unlink(missing_ok=True)

    def build(self, key):
        with self.lock:
            model, folder = self.get(key), self.path(key)
            if model["state"] in ("waiting", "building"):
                return model
            sent = [p for p in (folder / "sent").iterdir() if p.suffix != ".part"]
            videos = [p for p in sent if p.suffix.lower() in prepare.VIDEOS]
            if len(videos) > 1 or (videos and len(sent) > 1):
                raise Problem("Use either one video or a set of photos for a model.")
            if not videos and len(sent) < 8:
                raise Problem(f"{len(sent)} photos are too few. Take at least 8, better 20 to 60.")
            self.stopped.discard(key)
            self.queue.append(key)
            self.wake.notify_all()
            return self._save(key, state="waiting", problem=None, asked=time.time())

    def stop(self, key):
        with self.lock:
            self.path(key)
            if key in self.queue:
                self.queue.remove(key)
                self._save(key, state="failed", problem="Stopped.")
            elif self.running and self.running[0] == key:
                self.stopped.add(key)
                self._kill()

    def _kill(self):
        process = self.running[1]
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)          # with it whatever it started

    def delete(self, key):
        folder = self.path(key)
        self.stop(key)
        for _ in range(100):                                # let a stopped build let go of its files
            with self.lock:
                if not (self.running and self.running[0] == key):
                    break
            time.sleep(0.1)
        shutil.rmtree(folder, ignore_errors=True)

    def view(self, key):
        """What the page shows for one model."""
        model = self.get(key)
        with self.lock:
            if model["state"] == "waiting" and key in self.queue:
                model["ahead"] = self.queue.index(key) + (1 if self.running else 0)
        if model["state"] == "building":
            step, steps, doing, share = progress(self._log(key), model["quick"])
            model.update(step=step, steps=steps, doing=doing, share=share, seconds=time.time() - model["started"])
        return model

    def _log(self, key):
        try:
            return (self.folder / key / "log.txt").read_text(errors="replace").splitlines()
        except OSError:
            return []

    # building
    def _work(self):
        while True:
            with self.lock:
                while not self.queue:
                    self.wake.wait()
                key = self.queue.pop(0)
                self.running = (key, None)
                self._save(key, state="building", started=time.time(), notes=[])
            try:
                changes = self._build(key)
            except Exception as exc:                        # noqa: BLE001  one bad model must not end the queue
                changes = dict(state="failed", problem=f"The build stopped with an error: {exc}")
            with self.lock:
                if key in self.stopped:
                    changes = dict(state="failed", problem="Stopped.")
                self.running = None
                self._save(key, ended=time.time(), **changes)

    def _build(self, key):
        folder, model = self.folder / key, self.get(key)
        for old in ("photos", "result"):
            shutil.rmtree(folder / old, ignore_errors=True)
        (folder / "log.txt").write_text("")
        sent = sorted(p for p in (folder / "sent").iterdir() if p.suffix != ".part" and not p.name.endswith(".heic.jpg"))
        notes, options = [], []
        if sent[0].suffix.lower() in prepare.VIDEOS:
            source = sent[0]
        else:
            source = folder / "photos"
            count, hfov, notes = prepare.prepare_photos(sent, source, keep_gps=model["mode"] == "drone")
            if count < 8:
                return dict(state="failed", notes=notes,
                            problem=f"Only {count} photos could be used. At least 8 are needed.")
            if hfov and model["mode"] == "object":
                options += ["--hfov", f"{hfov:.2f}"]
        if model["mode"] == "object":
            # The surface is a height map: right for ground seen from above, wrong for walls and statues.
            options += ["--view", "upright", "--no-surface"]
        if not model["quick"]:
            options += ["--dense"]
        command = [*self.command, str(source), "--out", str(folder / "result"), *options]
        if shutil.which("caffeinate"):                      # a Mac would go to sleep during a long build
            command = ["caffeinate", "-i", *command]
        with open(folder / "log.txt", "ab") as log:
            with self.lock:
                if key in self.stopped:
                    return {}
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
                self.running = (key, process)
            code = process.wait()
        lines = self._log(key)
        if code or not (folder / "result" / "viewer.html").exists():
            return dict(state="failed", problem=explain(lines), notes=notes)
        facts = {}
        report = folder / "result" / "sfm" / "report.json"
        if report.exists():
            told = json.loads(report.read_text())
            facts = dict(placed=told.get("registered"), given=told.get("images"))
            notes = notes + _plain_warnings(told, model["mode"])
        shutil.rmtree(folder / "result" / "cache", ignore_errors=True)      # large, and only for building again
        return dict(state="ready", notes=notes, **facts)


def _plain_warnings(report, mode):
    """The warnings of a run that matter on a phone, in plain words."""
    out = []
    warnings = " ".join(report.get("warnings", []))
    placed, given = report.get("registered") or 0, report.get("images") or 0
    if given and placed < 0.8 * given:
        out.append(f"Only {placed} of {given} pictures fit together, so parts may be missing.")
    if given < 8:
        out.append(f"The video gave only {given} different views. Move further around it while filming.")
    if "joined in the wrong place" in warnings:
        out.append("Parts that look alike may have ended up in the wrong place. Check the model before you rely on it.")
    if report.get("view_mode") != "georeferenced":
        out.append("Sizes are not real measurements, because there was no GPS." if mode == "drone" else
                   "Sizes are not real measurements. Compare with something of known length.")
    elif "focal length" in warnings:
        out.append("Heights may be off by a few percent.")
    return out

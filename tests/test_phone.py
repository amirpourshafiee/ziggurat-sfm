"""The page for a phone: who may use it, what it accepts, and how a model gets built."""
import http.client
import io
import json
import sys
import threading
import time

import numpy as np
import pytest
from PIL import Image

from ziggurat_sfm.phone import jobs, prepare, server

FAKE = """
import json, pathlib, sys, time
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]); source = pathlib.Path(sys.argv[1])
(out / "sfm").mkdir(parents=True)
(out / "args.json").write_text(json.dumps(sys.argv[1:]))
print("[input] 9 frames, 0 with GPS")
if "wait" in (source.parent / "model.json").read_text(): time.sleep(60)
if "fail" in (source.parent / "model.json").read_text(): sys.exit("RuntimeError: reconstruction failed: no model could be built")
(out / "sfm" / "report.json").write_text(json.dumps({"registered": 5, "images": 9, "view_mode": "upright",
    "warnings": ["parts of this model may be joined in the wrong place: ..."]}))
(out / "viewer.html").write_text("<title>a model</title>")
(out / "map").mkdir()
(out / "map" / "dense.ply").write_text("points")
if "--mesh" in sys.argv and "flat" not in (source.parent / "model.json").read_text(): (out / "map" / "mesh.ply").write_text("mesh")
"""
FAKE_VIEW = """
import pathlib, sys, time
state = (pathlib.Path(sys.argv[1]).parent / "model.json").read_text()
print("[mesh] 2/4 joining 9 points")
if "slow" in state: time.sleep(60)
if "bad" in state: sys.exit(1)
pathlib.Path(sys.argv[sys.argv.index("--out") + 1]).write_text("<title>with a surface</title>")
"""


def _photo(size=(80, 60), orientation=None, focal=26, gps=False, taken=None, colour=(200, 30, 30)):
    im, exif = Image.new("RGB", size, colour), Image.Exif()
    im.putpixel((0, 0), (255, 255, 255))
    if orientation:
        exif[0x0112] = orientation
    if focal:
        exif.get_ifd(0x8769)[0xA405] = focal
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken
    if gps:
        exif.get_ifd(0x8825).update({1: "N", 2: (45.0, 30.0, 0.0), 3: "E", 4: (12.0, 15.0, 0.0)})
    data = io.BytesIO()
    im.save(data, "JPEG", exif=exif, quality=95)
    return data.getvalue()


def _write(folder, photos):
    folder.mkdir(exist_ok=True)
    paths = []
    for k, data in enumerate(photos):
        paths.append(folder / f"{k:05d}.jpg")
        paths[-1].write_bytes(data)
    return paths


class Phone:
    def __init__(self, port, key):
        self.port, self.cookie = port, f"ziggurat={key}"

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        base = {"Cookie": self.cookie, "X-Ziggurat": "1"}
        c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body),
                  {k: v for k, v in {**base, **headers}.items() if v is not None})
        answer = c.getresponse()
        data = answer.read()
        c.close()
        return answer.status, json.loads(data) if answer.getheader("Content-Type") == "application/json" else data, answer

    def make(self, name="statue", mode="object", quick=True, photos=9, mesh=False):
        key = self.ask("POST", "/api/models", dict(name=name, mode=mode, quick=quick, mesh=mesh))[1]["id"]
        for k in range(photos):
            assert self.ask("PUT", f"/api/models/{key}/files/{k}?name=IMG.JPG", _photo())[0] == 200
        return key

    def wait(self, key, *states):
        for _ in range(200):
            model = self.ask("GET", f"/api/models/{key}")[1]
            if model["state"] in states:
                return model
            time.sleep(0.05)
        raise AssertionError(model)


@pytest.fixture
def phone(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "SPARE_BYTES", 0)             # whatever the disk of the test machine
    (tmp_path / "fake.py").write_text(FAKE)
    (tmp_path / "view.py").write_text(FAKE_VIEW)
    web, key, models = server.make_server(tmp_path / "models", 0, "127.0.0.1",
                                          *([sys.executable, "-u", str(tmp_path / f)] for f in ("fake.py", "view.py")))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    out = Phone(web.server_address[1], key)
    out.key, out.folder = key, tmp_path / "models"
    yield out
    if models.running:
        models._kill()
    web.shutdown()
    web.server_close()


# who may use it

def test_nothing_is_shown_without_the_key(phone):
    key = phone.make()
    for path in ("/", "/api/models", f"/api/models/{key}", f"/model/{key}"):
        for cookie in (None, "ziggurat=", "ziggurat=wrong", "other=1"):
            status, body, _ = phone.ask("GET", path, Cookie=cookie)
            assert status == 403 and phone.key.encode() not in body
    assert phone.ask("DELETE", f"/api/models/{key}", Cookie=None)[0] == 403
    assert phone.ask("GET", f"/api/models/{key}")[0] == 200


def test_the_link_opens_the_page_and_later_visits_need_only_the_cookie(phone):
    status, body, answer = phone.ask("GET", f"/?k={phone.key}", Cookie=None)
    cookie = answer.getheader("Set-Cookie")
    assert status == 200 and b"New model" in body
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert phone.ask("GET", "/", Cookie=cookie.split(";")[0])[0] == 200


def test_only_the_icon_is_public(phone):
    status, body, answer = phone.ask("GET", "/icon.png", Cookie=None)
    assert status == 200 and Image.open(io.BytesIO(body)).size == (180, 180)


def test_another_website_cannot_change_anything(phone):
    """A foreign page cannot add a header without the browser asking first, which is never answered."""
    key = phone.make()
    for method, path in (("POST", "/api/models"), ("DELETE", f"/api/models/{key}"), ("POST", f"/api/models/{key}/build")):
        assert phone.ask(method, path, {}, **{"X-Ziggurat": None})[0] == 403
    assert phone.ask("OPTIONS", "/api/models")[0] == 501


def test_the_key_survives_a_restart_and_is_private(tmp_path):
    key = server.load_key(tmp_path)
    assert len(key) >= 20 and server.load_key(tmp_path) == key
    assert (tmp_path / "key.txt").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("path", ["/api/models/../../etc", "/model/..%2f..%2fkey.txt", "/model/key", "/api/models/%2e%2e",
                                  "/key.txt", "/api/models/000000000000"])
def test_paths_do_not_lead_out_of_the_folder(phone, path):
    assert phone.ask("GET", path)[0] == 404


# what it accepts

def test_files_are_named_by_number_and_can_be_sent_again(phone):
    key = phone.make(photos=0)
    for name in ("../../evil.jpg", "a.jpg"):
        assert phone.ask("PUT", f"/api/models/{key}/files/3?name={name}", _photo())[0] == 200
    assert [p.name for p in (phone.folder / key / "sent").iterdir()] == ["00003.jpg"]


def test_what_cannot_be_used_is_refused(phone, monkeypatch):
    key = phone.make(photos=0)
    put = f"/api/models/{key}/files/0?name="
    assert phone.ask("PUT", put + "a.exe", b"x")[0] == 415
    assert "too few" in phone.ask("POST", f"/api/models/{key}/build")[1]["problem"]
    monkeypatch.setattr(jobs, "SPARE_BYTES", 10 ** 18)
    assert phone.ask("PUT", put + "a.jpg", b"x")[0] == 507
    assert phone.ask("POST", "/api/models", dict(name="x", mode="moon"))[0] == 400
    assert phone.ask("POST", "/api/models", b"[1]")[0] == 400
    assert list((phone.folder / key / "sent").iterdir()) == []


def test_a_transfer_that_breaks_off_leaves_nothing_behind(phone):
    key = phone.make(photos=0)
    c = http.client.HTTPConnection("127.0.0.1", phone.port, timeout=20)
    c.putrequest("PUT", f"/api/models/{key}/files/0?name=a.jpg")
    for name, value in (("Cookie", phone.cookie), ("X-Ziggurat", "1"), ("Content-Length", "1000")):
        c.putheader(name, value)
    c.endheaders(b"only this")
    c.sock.close()
    time.sleep(0.5)
    assert list((phone.folder / key / "sent").iterdir()) == []


def test_a_video_and_photos_do_not_mix(phone):
    key = phone.make()
    assert phone.ask("PUT", f"/api/models/{key}/files/20?name=a.MOV", b"x")[0] == 200
    assert "either one video" in phone.ask("POST", f"/api/models/{key}/build")[1]["problem"]


# building

def test_a_model_is_built_and_opened(phone):
    key = phone.make(quick=False)
    assert phone.ask("GET", f"/model/{key}")[0] == 404
    phone.ask("POST", f"/api/models/{key}/build")
    model = phone.wait(key, "ready", "failed")
    assert model["state"] == "ready" and model["placed"] == 5
    told = " ".join(model["notes"])
    assert "5 of 9" in told and "wrong place" in told and "not real measurements" in told
    status, body, answer = phone.ask("GET", f"/model/{key}")
    assert status == 200 and b"a model" in body and answer.getheader("Content-Type").startswith("text/html")
    args = json.loads((phone.folder / key / "result" / "args.json").read_text())
    assert args[args.index("--view") + 1] == "upright" and "--dense" in args and "--no-surface" in args and 50 < float(args[args.index("--hfov") + 1]) < 75
    assert phone.ask("PUT", f"/api/models/{key}/files/1?name=a.jpg", _photo())[0] == 409


def test_a_drone_flight_keeps_its_own_way_up_and_gps(phone):
    key = phone.make(mode="drone")
    phone.ask("POST", f"/api/models/{key}/build")
    phone.wait(key, "ready")
    args = json.loads((phone.folder / key / "result" / "args.json").read_text())
    assert "--view" not in args and "--no-surface" not in args and "--hfov" not in args and "--dense" not in args


@pytest.mark.parametrize("mode, quick, meshed", [("object", False, True), ("object", True, False), ("drone", False, False)])
def test_only_full_models_of_things_walked_around_get_a_mesh(phone, mode, quick, meshed):
    key = phone.make(mode=mode, quick=quick, mesh=True)
    phone.ask("POST", f"/api/models/{key}/build")
    model = phone.wait(key, "ready")
    args = json.loads((phone.folder / key / "result" / "args.json").read_text())
    assert ("--mesh" in args) == model["mesh"] == meshed


def test_a_model_without_a_surface_after_all_says_so(phone):
    key = phone.make("flat", quick=False, mesh=True)
    phone.ask("POST", f"/api/models/{key}/build")
    assert any("No surface came out" in n for n in phone.wait(key, "ready")["notes"])


def test_a_surface_can_be_added_to_a_finished_model(phone):
    key = phone.make(quick=False)
    assert phone.ask("POST", f"/api/models/{key}/mesh")[0] == 400          # not built yet
    phone.ask("POST", f"/api/models/{key}/build")
    before = phone.wait(key, "ready")
    assert not before["mesh"] and phone.ask("POST", f"/api/models/{key}/mesh")[0] == 200
    after = phone.wait(key, "ready")
    assert after["mesh"] and after["notes"] == before["notes"] and after["placed"] == 5
    assert b"with a surface" in phone.ask("GET", f"/model/{key}")[1]
    quick = phone.make(quick=True)
    phone.ask("POST", f"/api/models/{quick}/build")
    phone.wait(quick, "ready")
    assert phone.ask("POST", f"/api/models/{quick}/mesh")[0] == 400


@pytest.mark.parametrize("name", ["bad", "slow"])
def test_the_model_stays_when_its_surface_fails_or_is_stopped(phone, name):
    key = phone.make(name, quick=False)
    phone.ask("POST", f"/api/models/{key}/build")
    phone.wait(key, "ready")
    phone.ask("POST", f"/api/models/{key}/mesh")
    if name == "slow":
        assert phone.wait(key, "building")["doing"] == "Building the surface"
        phone.ask("POST", f"/api/models/{key}/stop")
    model = phone.wait(key, "ready")
    assert not model["mesh"] and "No surface was added" in model["notes"][-1]
    assert b"a model" in phone.ask("GET", f"/model/{key}")[1]
    assert not (phone.folder / key / "result" / "with_mesh.html").exists()


def test_a_restart_while_adding_a_surface_keeps_the_model(phone):
    key = phone.make()
    path = phone.folder / key / "model.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "state": "building", "task": "mesh"}))
    assert jobs.Models(phone.folder, ["true"]).get(key)["state"] == "ready"


def test_a_failure_is_explained_and_does_not_stop_the_next(phone):
    bad, good = phone.make("fail"), phone.make()
    for key in (bad, good):
        phone.ask("POST", f"/api/models/{key}/build")
    assert "could not be joined" in phone.wait(bad, "failed")["problem"]
    assert phone.wait(good, "ready")


def _broken_off(phone, name="statue", mesh=True):
    """A model whose build crashed after its points were made."""
    key = phone.make(name, quick=False, mesh=mesh)
    phone.ask("POST", f"/api/models/{key}/build")
    phone.wait(key, "ready")
    result, path = phone.folder / key / "result", phone.folder / key / "model.json"
    (result / "viewer.html").unlink()
    (result / "sfm" / "sparse").mkdir(parents=True, exist_ok=True)
    (result / "map" / "products.json").write_text("{}")
    path.write_text(json.dumps({**json.loads(path.read_text()), "state": "failed", "placed": None}))
    (result / "kept").touch()
    return key, result


@pytest.mark.parametrize("name, words", [("statue", b"with a surface"), ("bad", b"")])
def test_a_build_that_broke_off_at_the_end_is_finished_from_its_points(phone, name, words):
    key, result = _broken_off(phone, name)
    phone.ask("POST", f"/api/models/{key}/build")
    model = phone.wait(key, "ready", "failed")
    if name == "statue":
        assert model["state"] == "ready" and (result / "kept").exists() and model["placed"] == 5
        assert words in phone.ask("GET", f"/model/{key}")[1]
    else:                                                   # no view comes out of them: all over again
        assert not (result / "kept").exists()


def test_a_crash_is_explained_without_its_addresses():
    log = ["[mesh] 2/4 joining 9 points", "libc++abi: terminating due to uncaught exception of type X",
           "*** SIGABRT (@0x19b951650) received by PID 4400", "    @        0x19b988cd0 (unknown)"]
    assert "crashed" in jobs.explain(log) and "0x" not in jobs.explain(log)
    assert jobs.explain(["error: bad lens", "    @        0x19b988cd0 (unknown)"]).endswith("error: bad lens")


def test_one_at_a_time_stop_and_delete(phone):
    first, second = phone.make("wait"), phone.make("wait too")
    for key in (first, second):
        phone.ask("POST", f"/api/models/{key}/build")
    assert phone.wait(first, "building")["doing"]
    assert phone.wait(second, "waiting")["ahead"] == 1
    phone.ask("POST", f"/api/models/{second}/stop")
    assert phone.wait(second, "failed")["problem"] == "Stopped."
    phone.ask("POST", f"/api/models/{first}/stop")
    assert phone.wait(first, "failed")["problem"] == "Stopped."
    phone.ask("POST", f"/api/models/{first}/build")
    phone.wait(first, "building")
    assert phone.ask("DELETE", f"/api/models/{first}")[0] == 200
    assert not (phone.folder / first).exists() and phone.ask("GET", f"/api/models/{first}")[0] == 404
    assert [m["id"] for m in phone.ask("GET", "/api/models")[1]] == [second]


def test_a_build_cut_off_by_a_restart_can_be_started_again(phone):
    key = phone.make()
    path = phone.folder / key / "model.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "state": "building"}))
    again = jobs.Models(phone.folder, ["true"])
    assert again.get(key)["state"] == "failed" and "interrupted" in again.get(key)["problem"]


def test_a_video_with_little_movement_is_said_so():
    few = jobs._plain_warnings(dict(images=3, registered=3, view_mode="upright"), "object")
    assert "only 3 different views" in few[0]
    assert not any("views" in n for n in jobs._plain_warnings(dict(images=30, registered=30, view_mode="upright"), "object"))


def test_progress_follows_the_log():
    log = ["[input] 14 frames, 0 with GPS", "[pairs] 91 of 91", "[camera] focal", "[done] 14/14 images",
           "[dense] 7/14 006.jpg", "[dense] cross view check 7/14 006.jpg", "[products] 9 points"]
    seen = [jobs.progress(log[:n], False) for n in range(len(log) + 1)]
    assert [s[0] for s in seen] == [0, 1, 1, 2, 3, 3, 4, 5] and seen[5][3] == 0.5 and seen[-1][:2] == (5, 6)
    assert jobs.progress(log[:4], True) == (3, 4, "Making the 3D view", None)
    meshing = [*log, "[mesh] 3/4 cutting", "[mesh] 9 triangles in x"]
    assert [jobs.progress(meshing[:n], False, True)[0] for n in (7, 8, 9)] == [5, 5, 6]
    assert jobs.progress(meshing[-2:-1], False, False, "mesh") == (0, 2, "Building the surface", 0.5)
    assert jobs.progress(meshing[-2:-1], False, True, "finish") == (0, 2, "Building the surface", 0.5)
    assert jobs.progress([], False, False, "finish") == (0, 1, "Making the 3D view", None)


# photos as phones make them

def test_photos_held_different_ways_become_one_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "SMALL", 50)
    files = _write(tmp_path / "in", [_photo((80, 60), 6), _photo((80, 60), 6), _photo((80, 60), 1), _photo((60, 80))])
    count, hfov, notes = prepare.prepare_photos(files, tmp_path / "out", keep_gps=False)
    sizes = {Image.open(p).size for p in (tmp_path / "out").iterdir()}
    assert count == 4 and sizes == {(60, 80)} and notes == []
    assert hfov == pytest.approx(2 * np.degrees(np.arctan(43.27 / 2 / 26 * 0.6)), abs=0.1)
    with Image.open(tmp_path / "out" / "photo_0000.jpg") as im:     # turned for real, not only marked
        assert im.getexif().get(0x0112, 1) == 1 and min(im.getpixel((59, 0))) > min(im.getpixel((0, 0)))
        assert im.getexif().get_ifd(0x8769)[0xA405] == 26


def test_only_one_zoom_is_used(tmp_path):
    files = _write(tmp_path / "in", [_photo(focal=26)] * 5 + [_photo(focal=13)] * 2 + [_photo((80, 40), focal=26)])
    count, _, notes = prepare.prepare_photos(files, tmp_path / "out", keep_gps=False)
    assert count == 5 and "2 photos" in notes[0] and "another zoom" in notes[0] and "1 photos" in notes[1]


@pytest.mark.parametrize("keep", [True, False])
def test_position_is_only_kept_for_drones(tmp_path, keep):
    from ziggurat_sfm import telemetry
    prepare.prepare_photos(_write(tmp_path / "in", [_photo(gps=True)]), tmp_path / "out", keep_gps=keep)
    fix = telemetry.read_exif_gps(tmp_path / "out" / "photo_0000.jpg")
    assert (fix[:2] == pytest.approx((45.5, 12.25))) if keep else fix is None


def test_photos_are_put_in_the_order_they_were_taken(tmp_path):
    files = _write(tmp_path / "in", [_photo(taken=f"2026:12:28 10:00:0{s}", colour=(s * 40, 0, 0)) for s in (3, 1, 2)])
    prepare.prepare_photos(files, tmp_path / "out", keep_gps=False)
    red = [Image.open(tmp_path / "out" / f"photo_{k:04d}.jpg").getpixel((40, 30))[0] for k in range(3)]
    assert red == sorted(red)


def test_small_pictures_are_said_so(tmp_path):
    assert "480 x 360" in jobs.prepare.small_note((480, 360), "video is")
    assert jobs.prepare.small_note((1080, 1920), "video is") is None and jobs.prepare.small_note(None, "video is") is None
    (tmp_path / "a.mov").write_bytes(b"not a video")
    assert jobs.prepare.video_size(tmp_path / "a.mov") is None


def test_unreadable_files_are_left_out_and_said_so(tmp_path):
    files = _write(tmp_path / "in", [_photo(), b"not a photo"])
    (tmp_path / "in" / "00009.heic").write_bytes(b"nor this")
    count, _, notes = prepare.prepare_photos([*files, tmp_path / "in" / "00009.heic"], tmp_path / "out", keep_gps=False)
    assert count == 1 and notes[0].startswith("2 of the files")


def test_the_code_on_the_screen_holds_the_link():
    import cv2
    link = "http://192.168.1.23:8484/?k=" + "Ab3_" * 6
    rows = [r[8:-4] for r in server.qr_text(link).split("\n")]
    light = {"\u2588": (1, 1), "\u2580": (1, 0), "\u2584": (0, 1), " ": (0, 0)}
    cells = np.array([[light[c][half] for c in row] for row in rows for half in (0, 1)], np.uint8) * 255
    assert cv2.QRCodeDetector().detectAndDecode(np.kron(cells, np.ones((8, 8), np.uint8)))[0] == link

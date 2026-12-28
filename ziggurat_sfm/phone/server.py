"""ziggurat-sfm-phone: make 3D models from a phone, built on this computer.

    ziggurat-sfm-phone                      show a QR code to open on a phone in the same Wi-Fi
    ziggurat-sfm-phone --folder models/     keep the models somewhere else (default: ~/Ziggurat)

The page is only for whoever has the link, which holds a secret key. It is not encrypted, so use
it on a network you trust."""
import argparse
import hmac
import http.cookies
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .jobs import Models, Problem

PAGE = pathlib.Path(__file__).with_name("page.html")
MAX_FILE = 20_000_000_000
COOKIE = "ziggurat"


def load_key(folder):
    """The secret in the link. Kept, so that a saved link still works after a restart."""
    path = pathlib.Path(folder) / "key.txt"
    if path.exists() and len(path.read_text().strip()) >= 20:
        return path.read_text().strip()
    key = secrets.token_urlsafe(18)
    path.touch(mode=0o600)
    os.chmod(path, 0o600)
    path.write_text(key)
    return key


def icon():
    """The picture for the Home Screen: the Ziggurat triangle."""
    from PIL import Image, ImageDraw

    big = Image.new("RGB", (720, 720), "#0b0e14")
    ImageDraw.Draw(big).polygon([(360, 170), (580, 540), (140, 540)], outline="#7fb0ff", width=52)
    data = io.BytesIO()
    big.resize((180, 180), Image.Resampling.LANCZOS).save(data, "PNG")
    return data.getvalue()


def make_handler(models, key):
    picture = icon()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version, sys_version = "Ziggurat", ""
        timeout = 120

        def log_message(self, *args):                       # the link's key must not end up in a log
            pass

        # answers
        def _send(self, status, body=b"", kind="application/json", extra=()):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                                ("X-Frame-Options", "SAMEORIGIN"), ("Cache-Control", "no-store"), *extra):
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, value, status=200):
            self._send(status, json.dumps(value).encode())

        def _file(self, path):
            with open(path, "rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "SAMEORIGIN")
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                if self.command != "HEAD":
                    shutil.copyfileobj(f, self.wfile, 1 << 20)

        # who may ask
        def _allowed(self, query):
            given = query.get("k", [""])[0]
            if not given:
                try:
                    jar = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
                    given = jar[COOKIE].value if COOKIE in jar else ""
                except http.cookies.CookieError:
                    given = ""
            return hmac.compare_digest(given.encode(), key.encode())

        def _handle(self):
            url = urlsplit(self.path)
            query, path = parse_qs(url.query), unquote(url.path)
            try:
                if path == "/icon.png" and self.command == "GET":       # phones ask for it without the cookie
                    return self._send(200, picture, "image/png")
                if not self._allowed(query):
                    self.close_connection = True
                    return self._send(403, b"Scan the QR code on the computer, or open the full link it shows.",
                                      "text/plain; charset=utf-8")
                # Another website open on the phone cannot send this header, so it cannot act here.
                if self.command not in ("GET", "HEAD") and self.headers.get("X-Ziggurat") != "1":
                    raise Problem("Not allowed.", 403)
                self._route(path, query)
            except Problem as problem:
                self.close_connection = True                # a refused upload may still be on its way
                self._json({"problem": str(problem)}, problem.status)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception as exc:                        # noqa: BLE001
                self.close_connection = True
                print(f"[error] {self.command} {path}: {exc!r}", file=sys.stderr)
                self._json({"problem": "Something went wrong on the computer."}, 500)

        do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _handle

        def _length(self, most):
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise Problem("The size is missing.", 411) from None
            if not 0 <= length <= most:
                raise Problem("That is too large.", 413)
            return length

        def _route(self, path, query):
            get = self.command in ("GET", "HEAD")
            if path == "/" and get:
                cookie = f"{COOKIE}={key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000"
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8", [("Set-Cookie", cookie)])
            if path == "/api/models" and get:
                return self._json([models.view(m["id"]) for m in models.all()])
            if path == "/api/models" and self.command == "POST":
                try:
                    asked = json.loads(self.rfile.read(self._length(10_000)))
                    name, mode = asked.get("name", ""), asked.get("mode")
                    quick, mesh = asked.get("quick"), asked.get("mesh")
                except (ValueError, AttributeError):
                    raise Problem("That could not be read.") from None
                return self._json(models.create(name, mode, quick, mesh), 201)
            found = re.fullmatch(r"/api/models/(\w+)(?:/(\w+)(?:/(\d{1,5}))?)?", path)
            if found:
                model, what, number = found.groups()
                if what is None and get:
                    return self._json(models.view(model))
                if what is None and self.command == "DELETE":
                    models.delete(model)
                    return self._json({})
                if what == "files" and number and self.command == "PUT":
                    models.receive(model, int(number), query.get("name", [""])[0], self.rfile, self._length(MAX_FILE))
                    return self._json({})
                if what in ("build", "stop", "mesh") and self.command == "POST":
                    self.rfile.read(self._length(10_000))
                    getattr(models, what)(model)
                    return self._json(models.view(model))
            found = re.fullmatch(r"/model/(\w+)", path)
            if found and get:
                viewer = models.path(found[1]) / "result" / "viewer.html"
                if viewer.exists():
                    return self._file(viewer)
            raise Problem("There is no such page.", 404)

    return Handler


def local_address():
    """This computer's address in the local network. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def qr_text(link):
    """The link as a QR code made of block characters, dark on light, with its quiet zone."""
    import cv2
    import numpy as np

    code = np.pad(cv2.QRCodeEncoder.create().encode(link) > 127, 2, constant_values=True)
    if len(code) % 2:
        code = np.pad(code, ((0, 1), (0, 0)), constant_values=True)
    marks = {(True, True): "\u2588", (True, False): "\u2580", (False, True): "\u2584", (False, False): " "}
    rows = ("".join(marks[bool(a), bool(b)] for a, b in zip(top, low)) for top, low in zip(code[::2], code[1::2]))
    return "\n".join(f"\x1b[97;40m{row}\x1b[0m" for row in rows)      # white and black in any colour theme


def make_server(folder, port=8484, host="", command=None, view_command=None):
    models = Models(folder, command, view_command)
    key = load_key(folder)
    server = ThreadingHTTPServer((host, port), make_handler(models, key))
    server.daemon_threads = True
    return server, key, models


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ziggurat-sfm-phone", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=pathlib.Path, default=pathlib.Path.home() / "Ziggurat",
                    help="where the models are kept (default: ~/Ziggurat)")
    ap.add_argument("--port", type=int, default=8484)
    args = ap.parse_args(argv)
    try:
        server, key, models = make_server(args.folder, args.port)
    except OSError as exc:
        print(f"error: cannot use port {args.port} ({exc}). Is it already running? Try --port {args.port + 1}",
              file=sys.stderr)
        return 1
    link = f"http://{local_address()}:{args.port}/?k={key}"
    print(qr_text(link))
    print(f"\nScan this with the phone's camera, or open:\n  {link}\n"
          "Phone and computer must be in the same Wi-Fi. Keep the link to yourself: it opens your models.\n"
          f"Models are kept in {args.folder}. Press Control-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        with models.lock:
            if models.running:
                models._kill()
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

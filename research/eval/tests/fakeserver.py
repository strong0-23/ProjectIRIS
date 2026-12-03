"""A local HTTP server for data-pack tests: serves in-memory files or (sparse) files on disk,
honours Range unless told not to, can misbehave on purpose, and counts the bytes it sends per path.

Misbehaviour modes (``FakeServer.mode[path]``):

- ``"ignore-after-probe"``: answers the first ``bytes=0-0`` with 206, every later range with 200
  and the whole file (a host that stops honouring ranges);
- ``"shifted"``: answers 206 but with the bytes (and ``Content-Range``) one byte later than asked;
- ``"no-content-range"``: 206 without a ``Content-Range`` header.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class FakeServer:
    def __init__(self) -> None:
        self.files: dict[str, bytes | Path] = {}
        self.no_range: set[str] = set()
        self.mode: dict[str, str] = {}
        self.sent: dict[str, int] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.base = ""
        self.etag = True

    def add(self, path: str, data: bytes | Path, *, ranges: bool = True) -> str:
        self.files[path] = data
        if not ranges:
            self.no_range.add(path)
        return self.base + path

    def url(self, path: str) -> str:
        return self.base + path


def _size(data: bytes | Path) -> int:
    return data.stat().st_size if isinstance(data, Path) else len(data)


def _slice(data: bytes | Path, start: int, end: int) -> bytes:
    if isinstance(data, Path):
        with data.open("rb") as f:
            f.seek(start)
            return f.read(end - start)
    return data[start:end]


def _handler(srv: FakeServer) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            rng = self.headers.get("Range")
            srv.requests.append((path, rng))
            data = srv.files.get(path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            size = _size(data)
            mode = srv.mode.get(path, "")
            m = re.match(r"bytes=(\d+)-(\d*)$", rng or "")
            if mode == "ignore-after-probe" and rng != "bytes=0-0":
                m = None
            if m and path not in srv.no_range:
                start = int(m.group(1))
                end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
                if mode == "shifted":
                    start, end = start + 1, min(end + 1, size - 1)
                body = _slice(data, start, end + 1)
                self.send_response(206)
                if mode != "no-content-range":
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                if isinstance(data, Path) and size > 1 << 26:
                    # A whole sparse file is never really sent: the client must not read it.
                    self.send_response(200)
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    return
                body = _slice(data, 0, size)
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            if srv.etag:
                self.send_header("ETag", f'"{size}"')
            srv.sent[path] = srv.sent.get(path, 0) + len(body)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


@contextmanager
def serve() -> Iterator[FakeServer]:
    srv = FakeServer()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(srv))
    srv.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        httpd.shutdown()
        httpd.server_close()

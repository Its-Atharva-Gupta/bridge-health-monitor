"""The phone dashboard. Read-only for visitors; commands are only accepted from the Pi itself."""
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).parent / "web"
FILES = {"/" + str(p.relative_to(WEB)): p for p in WEB.rglob("*") if p.is_file()}
mimetypes.add_type("font/woff2", ".woff2")


def make_server(engine, port, host=""):
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, *a):
            pass

        def _send(self, code, body, kind, cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                return self._send(200, json.dumps(engine.snapshot()).encode(), "application/json")
            if path == "/api/history":
                return self._send(200, json.dumps(list(engine.history)).encode(), "application/json")
            f = FILES.get("/index.html" if path == "/" else path)
            if not f:
                return self._send(404, b"Not found", "text/plain")
            kind = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if kind.startswith("text/"):
                kind += "; charset=utf-8"
            self._send(200, f.read_bytes(), kind, "max-age=86400" if f.suffix == ".woff2" else "no-cache")

        do_HEAD = do_GET

        def do_POST(self):
            # The custom header stops a web page open on the Pi from sending commands.
            if self.path != "/api/command" or self.client_address[0] not in ("127.0.0.1", "::1") \
                    or self.headers.get("X-Bridge") != "ctl":
                return self._send(403, b"Commands are only accepted on the Pi itself", "text/plain")
            n = min(int(self.headers.get("Content-Length") or 0), 500)
            reply = engine.command(self.rfile.read(n).decode("utf-8", "replace"))
            self._send(200, reply.encode(), "text/plain; charset=utf-8")

    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), Handler)

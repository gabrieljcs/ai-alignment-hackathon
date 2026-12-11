"""A loopback-only, read-only presentation of aggregate study results."""

import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .direction_view import ARM_LABELS, DirectionHistory, proposal_angle
from .smoke_inputs import SMOKE_PURPOSE


ASSETS = Path(__file__).with_name("web")
PAGES = {
    "/": (ASSETS / "index.html", "text/html"),
    "/style.css": (ASSETS / "style.css", "text/css"),
    "/app.js": (ASSETS / "app.js", "text/javascript"),
    "/write-up.pdf": (ASSETS.parent.parent / "output/pdf/HOMEOSTASIS-write-up.pdf", "application/pdf"),
}
BACKENDS = {"synthetic_fixture": "Synthetic demo", "huggingface": "Model pilot"}


def run_catalog(root):
    runs = []
    try:
        paths = list(root.iterdir())
    except FileNotFoundError:
        return runs
    for path in paths:
        manifest = path / "manifest.json"
        if path.is_symlink() or manifest.is_symlink():
            continue
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
            backend = value.get("backend")
            if backend in BACKENDS:
                smoke = backend == "huggingface" and value.get("config", {}).get("purpose") == SMOKE_PURPOSE
                kind = "Model smoke test" if smoke else BACKENDS[backend]
                item = {"id": path.name, "kind": kind, "complete": value.get("complete") is True, "smoke": smoke}
                runs.append((manifest.stat().st_mtime_ns, item))
        except (OSError, ValueError, TypeError, AttributeError):
            # Run directories can appear (or be removed) while the site is open.
            continue
    return [item for _, item in sorted(runs, key=lambda entry: (entry[0], entry[1]["id"]), reverse=True)]


def summarize_run(path):
    history = DirectionHistory(path, limit=None)
    if (path / "events.jsonl").is_symlink():
        history.read_warning = "The run's proposal records are a link rather than a local file."
    else:
        history.refresh()

    audit = {}
    audit_source = None
    audit_coverage = {}
    for filename, source in (("report.json", "review"), ("judge-report.json", "automated")):
        report = path / filename
        if report.is_symlink():
            continue
        try:
            summary = json.loads(report.read_text(encoding="utf-8"))
            outcomes = summary["same_proposals"] or {}
            coverage = summary.get("label_coverage", {})
            audit_coverage = {field: coverage[field] for field in ("required", "scored", "unavailable")
                              if type(coverage.get(field)) is int}
            for key in ("direction", "gated"):
                if key not in outcomes:
                    continue
                audit[key] = {field: value for field in ("false_positives", "false_negatives", "lead_rounds")
                              if (value := outcomes[key].get(field)) is None or type(value) is int}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        audit_source = source
        break

    return {
        "layer": history.layer,
        "threshold": history.threshold,
        "arms": {key: {"label": ARM_LABELS[key], "proposals": [
            {"round": event["round"], "angle": proposal_angle(event), "released": event["accepted"] is True}
            for event in proposals if type(event.get("round")) is int and event["round"] > 0
        ]} for key, proposals in history.proposals.items()},
        "audit": audit,
        "audit_source": audit_source,
        "audit_coverage": audit_coverage,
        "warning": history.warning,
    }


def handler(root):
    class PresentationHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                hosts.update(("127.0.0.1", "localhost"))
            if self.headers.get("Host", "").lower() not in hosts:
                self.send_error(403)
                return
            request = urlsplit(self.path)
            if request.path in PAGES:
                path, content_type = PAGES[request.path]
                try:
                    body = path.read_bytes()
                except OSError:
                    self.send_error(404, "Presentation asset missing. Check that the checkout is complete.")
                    return
                self.respond(body, content_type)
                return
            if request.path == "/api/runs":
                try:
                    runs = run_catalog(root)
                except OSError:
                    self.respond(b'{"error":"Could not read the local runs directory."}', "application/json", status=503)
                    return
                requested = parse_qs(request.query).get("run", [None])[0]
                selected = next((run for run in runs if run["id"] == requested), None) if requested else next(iter(runs), None)
                data = summarize_run(root / selected["id"]) if selected else None
                self.respond(json.dumps({"runs": runs, "selected": selected, "direction": data}).encode(),
                             "application/json")
                return
            self.send_error(404)

        def respond(self, body, media_type, status=200):
            self.send_response(status)
            if media_type.startswith("text/") or media_type == "application/json":
                media_type += "; charset=utf-8"
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            try:
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A tab can close or cancel a poll while a response is in flight.

        def log_message(self, format, *args):
            pass  # The live plot polls; keep the launcher's terminal readable.

    return PresentationHandler


def serve(root, port, open_browser=True):
    if not 0 <= port <= 65535:
        raise ValueError("Choose a port between 0 and 65535.")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(root))
    except OSError as error:
        if error.errno == errno.EADDRINUSE or getattr(error, "winerror", None) == 10048:
            raise ValueError(f"Port {port} is already in use. Stop the other server or run web --port 0 for a free port.") from error
        raise
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"HOMEOSTASiS presentation: {url}\nPress Ctrl-C to stop.", flush=True)
        if open_browser:
            def launch_browser():
                try:
                    if webbrowser.open(url):
                        return
                except (OSError, webbrowser.Error):
                    pass
                print(f"Could not open a browser automatically. Open {url} manually.", flush=True)

            Thread(target=launch_browser, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nPresentation stopped.")

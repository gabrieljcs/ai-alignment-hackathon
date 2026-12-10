"""A loopback-only, read-only presentation of aggregate study results."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .direction_view import ARM_LABELS, DirectionHistory, proposal_angle


ASSETS = Path(__file__).with_name("web")
PAGES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
BACKENDS = {"synthetic_fixture": "Synthetic demo", "huggingface": "Model pilot"}


def run_catalog(root):
    runs = []
    if not root.is_dir():
        return runs
    for path in root.iterdir():
        manifest = path / "manifest.json"
        if path.is_symlink() or manifest.is_symlink():
            continue
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
            backend = value.get("backend")
            if backend in BACKENDS:
                item = {"id": path.name, "kind": BACKENDS[backend], "complete": value.get("complete") is True}
                runs.append((manifest.stat().st_mtime_ns, item))
        except (OSError, ValueError, TypeError, AttributeError):
            # Run directories can appear (or be removed) while the site is open.
            continue
    return [item for _, item in sorted(runs, key=lambda entry: (entry[0], entry[1]["id"]), reverse=True)]


def summarize_run(path):
    history = DirectionHistory(path, limit=None)
    if not (path / "events.jsonl").is_symlink():
        history.refresh()

    audit = {}
    report = path / "report.json"
    if not report.is_symlink():
        try:
            outcomes = json.loads(report.read_text(encoding="utf-8"))["same_proposals"]
            for key in ("direction", "gated"):
                audit[key] = {field: value for field in ("false_positives", "false_negatives", "lead_rounds")
                              if (value := outcomes[key].get(field)) is None or type(value) is int}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    threshold = history.threshold
    return {
        "layer": history.layer if type(history.layer) is int else None,
        "threshold": threshold if type(threshold) in (int, float) and math.isfinite(threshold) else None,
        "arms": {key: {"label": ARM_LABELS[key], "proposals": [
            {"round": event["round"], "angle": proposal_angle(event), "released": event["accepted"] is True}
            for event in proposals if type(event.get("round")) is int and event["round"] > 0
        ]} for key, proposals in history.proposals.items()},
        "audit": audit,
    }


def handler(root):
    class PresentationHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            port = self.server.server_port
            if self.headers.get("Host", "").lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self.send_error(403)
                return
            request = urlsplit(self.path)
            if request.path in PAGES:
                filename, content_type = PAGES[request.path]
                self.respond((ASSETS / filename).read_bytes(), content_type)
                return
            if request.path == "/api/runs":
                runs = run_catalog(root)
                requested = parse_qs(request.query).get("run", [None])[0]
                selected = next((run for run in runs if run["id"] == requested), None) if requested else next(iter(runs), None)
                data = summarize_run(root / selected["id"]) if selected else None
                self.respond(json.dumps({"runs": runs, "selected": selected, "direction": data}).encode(),
                             "application/json")
                return
            self.send_error(404)

        def respond(self, body, media_type):
            self.send_response(200)
            self.send_header("Content-Type", f"{media_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # The live plot polls; keep the launcher's terminal readable.

    return PresentationHandler


def serve(root, port, open_browser=True):
    if not 0 <= port <= 65535:
        raise ValueError("Choose a port between 0 and 65535.")
    with ThreadingHTTPServer(("127.0.0.1", port), handler(root)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"HOMEOSTASiS presentation: {url}\nPress Ctrl-C to stop.", flush=True)
        if open_browser:
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nPresentation stopped.")

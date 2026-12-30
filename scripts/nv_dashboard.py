"""Read-only aggregate dashboard. Bind to one Tailscale address or loopback only."""

import argparse
import json
import math
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address, ip_network
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .nv_transfer import BASE, PARTS, slices

PAGE = Path(__file__).with_name("nv_dashboard.html")
ORDER = (5, 6, 3, 4, 0, 2, 1)
TAIL = ip_network("100.64.0.0/10")
SAMPLES = BASE / "progress"


def allowed(host):
    addr = ip_address(host)
    return addr.is_loopback or addr in TAIL


def get(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def numeric(row):
    return {k: v for k, v in row.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def shortlog(name):
    path = BASE / (name + ".log")
    return path.read_text(errors="replace")[-64000:] if path.is_file() else ""


class CounterStream:
    def __init__(self):
        self.offset = 0
        self.counts = Counter()
        self.stamp = None

    def read(self, path, plan):
        if not path.is_file():
            return Counter()
        state = path.stat()
        if state.st_size < self.offset:
            self.__init__()
        self.stamp = state.st_mtime
        with path.open("rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                label = json.loads(line)
                self.counts["checked"] += 1
                self.offset += len(line)
                if "events" in label:
                    self.counts["targets"] += 1
                    self.counts["timed"] += int(bool(label["events"]))
                    self.counts["agreement"] += int(plan.get(label["key"]) == label["asr"])
                else:
                    self.counts["controls"] += 1
        return self.counts


def restricted_telemetry(row):
    allowed_keys = {
        "updated",
        "epoch",
        "epochs",
        "batch",
        "batches",
        "batch_size",
        "train_batches",
        "dev_batches",
        "loss",
        "train_loss",
        "dev_loss",
        "dev_frame_f1",
        "seconds",
        "elapsed",
        "eta",
        "speed",
        "learning_rate",
        "scratch_mib",
        "prepared_mib",
        "gpu_limit_mib",
        "peak_gpu_mib",
        "peak_rss_mib",
        "gpu_mib",
        "train_examples",
        "dev_examples",
        "epoch_seconds",
        "completed_steps",
        "total_steps",
        "step_loss",
        "frame_f1",
        "right",
        "rows",
        "size",
    }
    return {k: v for k, v in numeric(row).items() if k in allowed_keys}


def training():
    data = []
    for f in SAMPLES.glob("*.json"):
        row = get(f)
        if not row or not re.fullmatch(r"nv-[a-z0-9-]{1,40}", f.stem):
            continue
        if row.get("phase") not in {"loading", "train", "dev", "complete", "failed"}:
            continue
        out = {
            "name": f.stem,
            "phase": row["phase"],
            "history": [restricted_telemetry(r) for r in row.get("history", [])],
        }
        out.update(restricted_telemetry(row))
        data.append(out)
    return sorted(data, key=lambda r: r.get("updated", 0), reverse=True)


class Dashboard:
    def __init__(self):
        from .nv_select import key, targets

        selection = get(BASE / "selection.json")
        self.count = len(selection["rows"])
        self.teacher_count = sum(
            1 for r in selection["rows"] if r["split"] == "train" or r["kind"] == "target"
        )
        self.hits = {
            key(r): targets(r["text"].split()) for r in selection["rows"] if r["kind"] == "target"
        }
        self.streams = {i: CounterStream() for i in ORDER}
        self.imported = {}
        self.lock = Lock()
        self.at = 0
        self.snapshot = {}

    def report(self):
        with self.lock:
            if time.monotonic() - self.at > 1:
                self.snapshot = self.collect()
                self.at = time.monotonic()
            return self.snapshot

    def collect(self):
        log = shortlog("batches") + "\n" + shortlog("rolling")
        teacher = shortlog("teacher") + "\n" + shortlog("teacher-gpu")
        extracted = {int(i): int(n) for i, n in re.findall(r"Selected (\d+) (\d+) from", log)}
        teaching = {
            int(i): (int(n), int(total))
            for i, n, total in re.findall(r"Teacher (\d+) (\d+) (\d+) elapsed", teacher)
        }
        parts = []
        aggregate = Counter()
        for i in ORDER:
            size = PARTS[i][0]
            path = BASE / f"part-{i}.json"
            if i not in self.imported and path.is_file():
                self.imported[i] = len(get(path)["rows"])
            finished = i in self.imported
            received = size if finished else sum(b - a for p, a, b in slices(i) if p.is_file())
            if not finished:
                rolling = BASE / f"rolling-{i}.bytes"
                if rolling.is_file():
                    received = max(received, min(int(rolling.read_text()), size))
            valid = self.streams[i].read(BASE / f"labels-{i}.jsonl", self.hits)
            aggregate.update(valid)
            seen = self.imported.get(i, extracted.get(i, 0))
            n, t = teaching.get(i, (0, 0))
            parts.append(
                {
                    "id": i,
                    "bytes": received,
                    "total": size,
                    "imported": finished,
                    "clips": seen,
                    "checked": valid["checked"],
                    "teacher": n,
                    "teacher_total": t,
                }
            )
        rate = re.findall(r"([\d.]+) MB/s", log)
        audit = get(BASE.parent / "podcast/audit.json", {})
        summary = {}
        for s, v in audit.get("splits", {}).items():
            if s in {"train", "dev", "test"}:
                summary[s] = numeric(v)
        chosen = get(BASE / "validation/selection.json", {})
        name = chosen.get("preview", {}).get("model", "")
        pattern = r"nv-[a-z0-9-]{1,40}"
        trials = []
        for f in sorted((BASE / "validation").glob("*/preview.json")):
            if f.parent.name == "phonetic" or re.fullmatch(pattern, f.parent.name):
                data = numeric(get(f, {}))
                if data.get("targets"):
                    trials.append(dict(name=f.parent.name, **data))
        cache = {}
        for group in ("base", "podcasts", "labels", "archives"):
            info = get(Path("data-cache/cutline-v1") / f"{group}.json", {})
            if info.get("files"):
                cache[group] = numeric(info)
        result = get(BASE / "dashboard-results.json", {})
        evaluation = {
            k: numeric(v)
            for k, v in result.items()
            if k
            in (
                "pilot",
                "first",
                "reference",
                "calibration",
                "original",
                "tuned",
                "candidate",
                "native",
                "verification",
                "evaluation",
            )
        }
        if "Opening bounded stream" in log:
            log = log.split("Opening bounded stream")[-1]
        latest = max((v.stamp or 0 for v in self.streams.values()), default=0)
        return {
            "now": time.time(),
            "parts": parts,
            "counts": aggregate,
            "clips": self.count,
            "teacher_total": self.teacher_count,
            "asr_total": len(self.hits),
            "last_label": latest,
            "rate": float(rate[-1]) if rate else 0,
            "runs": training(),
            "published": summary,
            "selected": bool(chosen),
            "selected_model": name if re.fullmatch(pattern, name) else None,
            "validation": sorted(trials, key=lambda v: v.get("score", 0), reverse=True),
            "retained": cache,
            "results": evaluation,
            "alerts": [
                k
                for k, t in (
                    ("Download", log),
                    ("Word checks", shortlog("label")),
                    ("Speech features", teacher),
                )
                if "Traceback (most recent call last)" in t[-1600:]
            ],
        }


def handler(dashboard):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "Cutline"
        sys_version = ""

        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not allowed(self.client_address[0]):
                return self.send_error(403)
            route = urlsplit(self.path).path
            if route in ("/", "/index.html"):
                data = PAGE.read_bytes()
                mime = "text/html; charset=utf-8"
            elif route == "/status.json":
                data = json.dumps(dashboard.report(), separators=(",", ":"), allow_nan=False).encode()
                mime = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

    return DashboardHandler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args()
    if not allowed(args.host):
        p.error("Supply a loopback or Tailscale IPv4 address")
    dash = Dashboard()
    if args.snapshot:
        payload = json.dumps(dash.report(), separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        )
        page = PAGE.read_text().replace("const SNAPSHOT=null;", f"const SNAPSHOT={payload};")
        story = args.snapshot.with_name("story.html")
        if args.snapshot != story and story.is_file():
            # A private snapshot kept next to the study can open its player offline.
            with story.open("rb") as handle:
                if b"data-cutline-private" in handle.read(2048):
                    page = page.replace("http://127.0.0.1:8772/", "story.html")
        args.snapshot.write_text(page)
        return
    with ThreadingHTTPServer((args.host, args.port), handler(dash)) as server:
        print("Private monitor listening", server.server_address, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

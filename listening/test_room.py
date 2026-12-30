"""Verify the demo's audience, data boundary, and on-demand PCM interface offline."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Event, Thread

import pytest

from .serve import FILES, LIMIT, device_ips, handler

LOOP = "127.0.0.1"
PCM = bytes(8000)


@contextmanager
def room(worker, allowed=frozenset({LOOP}), **kwargs):
    app = handler(allowed, [{"id": "01"}], {"01": PCM}, worker=worker, **kwargs)
    with ThreadingHTTPServer((LOOP, 0), app) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()

        def fetch(path, body=None, headers=None, method=None):
            with_connection = HTTPConnection(*server.server_address, timeout=3)
            try:
                method = method or ("GET" if body is None else "POST")
                defaults = (
                    {}
                    if method != "POST"
                    else {
                        "Origin": f"http://{LOOP}:{server.server_port}",
                        "X-Cutline": "pcm16",
                        "Content-Type": "application/octet-stream",
                    }
                )
                with_connection.request(method, path, body=body, headers=defaults | (headers or {}))
                result = with_connection.getresponse()
                return result.status, result.read(), result.headers
            finally:
                with_connection.close()

        try:
            yield fetch
        finally:
            server.shutdown()
            thread.join()


def test_private_addresses():
    mac = {"TailscaleIPs": ["fd7a::9", "100.100.1.1"], "UserID": 7}
    peers = {
        model: {"UserID": uid, "OS": model, "TailscaleIPs": ["100.100.1." + suffix, "fd7a::1"]}
        for model, uid, suffix in [("iOS", 7, "2"), ("ios", 8, "3"), ("macOS", 7, "4")]
    }
    status = dict(Self=mac, Peer=peers, BackendState="Running")
    assert device_ips(status) == ("100.100.1.1", {"100.100.1.1", "100.100.1.2"})
    with pytest.raises(RuntimeError):
        device_ips(dict(status, BackendState="Stopped"))
    with pytest.raises(RuntimeError):
        device_ips(dict(status, Peer={}))


def test_static_and_clips():
    with room(None) as fetch:
        for route, (_, mime) in FILES.items():
            code, content, headers = fetch(route)
            assert code == 200 and content
            assert headers["Content-Type"] == mime
            assert "no-store" in headers["Cache-Control"]
            assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert fetch("/pcm/01")[:2] == (200, PCM)
        assert fetch("/pcm/01", method="HEAD")[:2] == (200, b"")
        assert json.loads(fetch("/library.json")[1])["clips"] == [{"id": "01"}]
        assert fetch("/pcm/02")[0] == 404
        assert fetch("/artifacts/audition/index.json")[0] == 404
        assert fetch("/analyze")[0] == 404
        assert fetch("/pcm/01", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert fetch("/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 200
        assert fetch("/library.json", headers={"Host": "wrong.example"})[0] == 403
    with room(None, set()) as fetch:
        assert fetch("/")[0] == 403


def test_comparison_is_one_read_only_document():
    page = b"<html><script>let mix = 1</script></html>"
    with room(None, comparison=page) as fetch:
        code, body, headers = fetch("/")
        assert code == 200 and body == page
        assert "script-src 'sha256-" in headers["Content-Security-Policy"]
        assert "connect-src 'none'" in headers["Content-Security-Policy"]
        assert fetch("/", method="HEAD")[:2] == (200, b"")
        assert fetch("/", headers={"Host": "wrong.example"})[0] == 403
        for path in ["/pcm/01", "/app.js", "/library.json", "/analyze"]:
            assert fetch(path)[0] == 404
        assert fetch("/analyze", PCM, {"X-Cutline": "pcm16"})[0] == 405
    with room(None, set(), comparison=page) as fetch:
        assert fetch("/")[0] == 403
    with pytest.raises(ValueError), room(None, comparison=b"unexpected"):
        pass


def test_only_explicit_mono_upload_starts_inference():
    runs = []

    def fake(data):
        runs.append(data)
        return {"samples": len(data) // 2, "signals": {"stagedtext": []}}

    with room(fake) as fetch:
        for field, val, expected in [
            ("Origin", "null", 403),
            ("X-Cutline", "", 403),
            ("Sec-Fetch-Site", "cross-site", 403),
            ("Content-Type", "audio/wav", 415),
            ("Content-Length", str(LIMIT + 2), 413),
        ]:
            assert fetch("/analyze", PCM, {field: val})[0] == expected
        assert fetch("/analyze", PCM[:-2])[0] == 413
        assert fetch("/analyze", PCM + b"x")[0] == 413
        assert not runs
        code, data, headers = fetch("/analyze", PCM)
        assert code == 200 and json.loads(data)["samples"] == 4000
        assert runs == [PCM]
        assert "no-store" in headers["Cache-Control"]
        assert fetch("/pcm/mine")[0] == 404


def test_one_inference_at_a_time_and_recovers_after_error():
    entered, resume = Event(), Event()

    def fake(data):
        if not entered.is_set():
            entered.set()
            resume.wait(timeout=2)
            raise ValueError("inference error")
        return {"samples": len(data) // 2}

    with room(fake) as fetch:
        codes = []
        t = Thread(target=lambda: codes.append(fetch("/analyze", PCM)[0]))
        t.start()
        try:
            assert entered.wait(timeout=2)
            assert fetch("/analyze", PCM)[0] == 429
            assert fetch("/pcm/01")[0] == 200
        finally:
            resume.set()
            t.join()
        assert codes == [503]
        assert fetch("/analyze", PCM)[0] == 200

"""Test AVFoundation with the project fixtures and a temporary loopback server."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import subprocess
import tempfile
import threading
import sys
import wave

root = Path(__file__).resolve().parents[2]
os.chdir(root)
os.environ.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")


class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def log_message(self, *args):
        pass

    def serve(self, send):
        if self.path not in ["/sample."+ext, "/no-ranges."+ext, "/bad-offset."+ext]:
            self.send_error(404)
            return
        length = clip.stat().st_size
        r = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if self.path.startswith("/no-ranges."):
            r = None
        start, end = (int(r[1]), min(int(r[2] or length), length-1)) if r else (0, length-1)
        if start > end:
            self.send_error(416)
            return
        self.send_response(206 if r else 200)
        self.send_header("Content-Type", "audio/mpeg" if ext == "mp3" else "audio/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end-start+1))
        if r:
            declared = start+1 if self.path.startswith("/bad-offset.") else start
            self.send_header("Content-Range", f"bytes {declared}-{end}/{length}")
        self.end_headers()
        if send and not self.path.startswith("/no-ranges."):
            try:
                with clip.open("rb") as src:
                    src.seek(start)
                    data = src.read(end-start+1)
                self.server.downloaded += len(data)
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass


with tempfile.TemporaryDirectory() as tmp:
    playback = "--playback" in sys.argv
    paired = "--paired" in sys.argv
    tiny = "--tinyasr" in sys.argv
    player = "--player" in sys.argv or tiny
    binary = root / "artifacts/podcasts/checks/analysis/EpisodeCheck" if playback else Path(tmp) / "StreamCheck"
    if player:
        assert not playback and not paired
        binary = root / ("artifacts/podcasts/tinyasr/macosx/FullPlayerCheck" if tiny
                         else "artifacts/podcasts/paired/FullPlayerCheck")
    elif paired:
        assert not playback
        binary = root / "artifacts/podcasts/paired/PairedEpisodeCheck"
    elif not playback:
        subprocess.run(["xcrun", "swiftc", "-j", "1", "-D", "STREAM_CHECK", "-swift-version", "5", "-module-cache-path",
                    "artifacts/podcasts/swiftcache", "podcasts/App/Models.swift", "podcasts/App/AudioWindow.swift", "podcasts/App/RangedAudio.swift",
                    "podcasts/Tests/StreamCheck.swift", "-o", binary], check=True)
    result = 0
    long = "--long" in sys.argv
    source = "podcasts/App/Resources/"+("PodcastMix.wav" if paired or player else "Example.wav")
    repeat = 43 if long else 3
    if long and player:
        source = "podcasts/App/Resources/ComparisonTest.wav"
        repeat = 1
    with wave.open(source, "rb") as wav:
        seconds = repeat * wav.getnframes() / wav.getframerate()
    formats = ["mp3"] if paired else ["mp3", "m4a"]
    if player and "--mp3-only" in sys.argv:
        formats = ["mp3"]
    for ext in formats:
        clip = Path(tmp) / ("sample." + ext)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1",
                        "-stream_loop", str(repeat-1), "-i", source,
                        "-af", "pan=stereo|c0=c0|c1=0.5*c0",
                        "-ac", "2", "-ar", "44100", "-b:a", "128k", clip], check=True)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.downloaded = 0
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/{clip.name}"
                args = [binary, url, str(seconds)] if playback else [binary, clip, url, "long" if long else "short"]
                if player:
                    args = [binary, clip, url, str(seconds)]
                    if tiny:
                        args.append("--tinyasr")
                run = subprocess.run(args, timeout=(1200 if long else 300) if player else (600 if long and playback else 95))
                print(ext, server.downloaded, "bytes in total. File size", clip.stat().st_size, flush=True)
                if player and server.downloaded > clip.stat().st_size + 384*1024:
                    print("Repeated transfer after a detector switch")
                    result = 1
                if long and not playback and not player and server.downloaded >= clip.stat().st_size:
                    print("Excessive data downloaded")
                    result = 1
                result |= run.returncode
            finally:
                server.shutdown()
                worker.join()
    raise SystemExit(result)

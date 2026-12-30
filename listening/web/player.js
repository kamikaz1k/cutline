/* Each user gesture plays a local object URL. No network or inference on A/B taps. */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const E = window.Cutline;
  const clock = seconds => {
    const ds = Math.round(seconds * 10);
    return Math.floor(ds / 600) + ":" + String(Math.floor(ds / 10) % 60).padStart(2, "0") + "." + ds % 10;
  };

  class Player {
    constructor(onHear, onError) {
      const audio = this.audio = $("audio");
      this.onHear = onHear;
      this.onError = onError;
      this.speed = 1;
      this.version = 0;
      this.frame = 0;
      this.bars = [];
      this.ranges = [];
      this.duration = 0;
      this.canvas = $("bars");
      this.ctx = this.canvas.getContext("2d");
      this.resize = new ResizeObserver(() => this.measure());
      this.resize.observe(this.canvas);
      $("seek").oninput = e => this.seek(Number(e.target.value) / 1000 * this.duration);
      $("play").onclick = () => audio.paused ? this.play() : this.stop();
      $("speed").onclick = () => {
        this.speed = this.speed === 1 ? 0.75 : this.speed === 0.75 ? 0.5 : 1;
        audio.defaultPlaybackRate = audio.playbackRate = this.speed;
        $("speed").textContent = this.speed + "×";
        $("speed").classList.toggle("changed", this.speed !== 1);
        $("speed").setAttribute("aria-label", "Playback speed " + this.speed + "×");
      };
      $("repeat").onclick = () => {
        audio.loop = !audio.loop;
        $("repeat").setAttribute("aria-pressed", audio.loop);
      };
      audio.onloadedmetadata = () => {
        audio.playbackRate = this.speed;
        if (this.pendingSeek !== null) this.seek(this.pendingSeek);
      };
      audio.onplay = () => this.sync();
      audio.onplaying = () => {
        this.sync();
        if (!audio.paused && this.url === audio.currentSrc) this.onHear();
      };
      audio.onpause = audio.onended = () => this.sync();
      audio.onseeked = () => this.update();
      audio.onerror = () => {
        if (this.url && audio.error) this.onError("Couldn’t play this audio. Tap Retry to reload it.");
      };
      document.addEventListener("visibilitychange", () => {
        if (document.hidden) this.stop();
      });
      this.clear();
    }
    stop() {
      this.audio.pause();
      this.sync();
    }
    clear() {
      ++this.version;
      this.stop();
      if (this.url) {
        this.audio.removeAttribute("src");
        this.audio.load();
        URL.revokeObjectURL(this.url);
        this.url = null;
      }
      this.pcm = null;
      this.ranges = [];
      this.bars = [];
      this.duration = 0;
      this.pendingSeek = null;
      $("loading").hidden = false;
      $("play").disabled = $("seek").disabled = true;
      this.update();
    }
    set(pcm, ranges, sound, blind) {
      const audio = this.audio;
      this.clear();
      this.pcm = pcm;
      this.duration = pcm.length / E.rate;
      this.ranges = blind ? [] : ranges;
      const out = ranges.length ? E.render(pcm, ranges, sound) : pcm;
      this.url = URL.createObjectURL(new Blob([E.wave(out)], {type:"audio/wav"}));
      audio.src = this.url;
      audio.defaultPlaybackRate = audio.playbackRate = this.speed;
      audio.load();
      $("loading").hidden = true;
      $("play").disabled = $("seek").disabled = false;
      $("length").textContent = clock(this.duration);
      this.measure();
    }
    play(at) {
      if (!this.url) return;
      const token = this.version;
      if (at !== undefined) this.seek(at);
      else if (this.audio.ended || this.audio.currentTime >= this.duration) this.seek(0);
      this.audio.playbackRate = this.speed;
      this.audio.play().catch(err => {
        if (token !== this.version || err.name === "AbortError") return;
        this.sync();
        this.onError("Playback stopped. Tap Retry, then press Play.");
      });
    }
    seek(at) {
      if (!this.url) return;
      if (this.audio.readyState >= 1) {
        this.pendingSeek = null;
        this.audio.currentTime = Math.min(this.duration, Math.max(0, at));
      } else {
        this.pendingSeek = at;
      }
      this.update();
    }
    sync() {
      const playing = !this.audio.paused && !this.audio.ended;
      $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
      $("play").querySelector("use").setAttribute("href", playing ? "#i-pause" : "#i-play");
      cancelAnimationFrame(this.frame);
      const tick = () => {
        this.update();
        if (!this.audio.paused) this.frame = requestAnimationFrame(tick);
      };
      tick();
    }
    measure() {
      const {width, height} = this.canvas.getBoundingClientRect();
      if (!width || !height) return;
      const dpi = Math.min(window.devicePixelRatio || 1, 3);
      this.width = width;
      this.height = height;
      this.canvas.width = Math.round(width * dpi);
      this.canvas.height = Math.round(height * dpi);
      this.ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
      if (this.pcm) this.bars = E.peaks(this.pcm, Math.max(1, Math.round(width / 4.3)));
      this.update();
    }
    update() {
      const t = this.url ? this.pendingSeek ?? this.audio.currentTime : 0;
      const pos = this.duration ? Math.min(1, t / this.duration) : 0;
      $("head").style.left = pos * 100 + "%";
      $("seek").value = Math.round(pos * 1000);
      const stamp = clock(t);
      if ($("elapsed").textContent !== stamp) {
        $("elapsed").textContent = stamp;
        $("seek").setAttribute("aria-valuetext", stamp + " of " + clock(this.duration));
      }
      this.paint(pos);
    }
    paint(pos) {
      const {ctx, width:w, height:h, bars, ranges} = this;
      if (!w) return;
      ctx.clearRect(0, 0, w, h);
      if (!bars.length) return;
      const scale = w / this.pcm.length;
      for (const [a, b] of ranges) {
        ctx.fillStyle = "rgba(255,150,105,.14)";
        ctx.fillRect(a * scale, 5, (b - a) * scale, h - 10);
        ctx.fillStyle = "#ff9669";
        ctx.fillRect(a * scale, h - 6, Math.max(2, (b - a) * scale), 2);
      }
      const step = w / bars.length;
      ctx.lineCap = "round";
      ctx.lineWidth = step * 0.59;
      let cursor = 0;
      for (let i = 0; i < bars.length; ++i) {
        const x = (i + 0.5) * step, r = Math.max(0.5, bars[i] * (h - 16) / 2);
        while (cursor < ranges.length && ranges[cursor][1] * scale < x) cursor++;
        const cut = cursor < ranges.length && ranges[cursor][0] * scale <= x;
        ctx.strokeStyle = cut ? "#ff996e" : x <= pos * w ? "#cdf582" : "#9ebcb0";
        ctx.beginPath();
        ctx.moveTo(x, h / 2 - r);
        ctx.lineTo(x, h / 2 + r);
        ctx.stroke();
      }
    }
  }
  window.CutlinePlayer = Player;
})();

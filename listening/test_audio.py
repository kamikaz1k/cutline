"""Compare the tagged excerpts with the independent Python research renderer."""

import hashlib
import json
import subprocess

import numpy as np

from detection.check_playback import play
from detection.first_sound import cut
from detection.mask500 import load_window, union
from .library import load


def checksum(x):
    return hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()


def test_same_samples_in_browser():
    manifest, waves = load()
    window = load_window()
    # Run JavaScript as used by the phone. Compare hashes and intervals only.
    test = r"""
    const fs=require('node:fs'),e=require('./listening/web/engine.js'),crypto=require('node:crypto');
    const check=v=>crypto.createHash("sha256").update(Buffer.from(v.buffer,v.byteOffset,v.byteLength)).digest("hex");
    const manifest=JSON.parse(fs.readFileSync(0,"utf8"));
    const results=[];
    for(const {clip,b64} of manifest) {
      const pcm=Buffer.from(b64,'base64');
      const x=new Int16Array(pcm.buffer,pcm.byteOffset,clip.samples);
      const inputHash=check(x);
      for (const model of Object.keys(e.models)) {
        for(const ms of e.reference(model)?[250]:e.schedules){
          const edits=e.edits(clip,{ms,model,sound:'tone'});
          const values=[edits.map(([a,b])=>[a,Math.min(x.length,b)])];
          for(const s of ['tone','mute']){
            const rendered=e.render(x,edits,s),w=e.wave(rendered);
            if(w.byteLength!==44+pcm.length || new DataView(w).getUint32(24,true)!==16000)throw Error('Broken WAV');
            values.push(check(new Int16Array(w,44)));
          }
          results.push([clip.id,model,ms,...values]);
        }
      }
      if(check(x)!==inputHash)throw Error('Changed original');
    }
    process.stdout.write(JSON.stringify(results));
    """
    import base64

    samples = [
        dict(clip=clip, b64=base64.b64encode(waves[clip["id"]]).decode()) for clip in manifest
    ]
    stdout = subprocess.run(
        ["node", "-e", test], input=json.dumps(samples).encode(), check=True, stdout=subprocess.PIPE
    ).stdout
    checks = json.loads(stdout)
    assert len(checks) == 32 * (8 * 4 + 2)
    for key, name, delay, spans, beep, mute in checks:
        clip = manifest[int(key) - 1]
        x = np.frombuffer(waves[key], "<i2")
        if name in ("first", "whole"):
            ranges = union([(m[int(name == "first")] * 16, m[2] * 16) for m in clip["marks"]])
        else:
            signals = clip["signals"][name]
            ranges = union([cut(window, delay, t, wait, len(x) + 3840) for _, t, wait in signals])
        ranges = [v for v in ranges if v[0] < len(x)]
        assert spans == [[a, min(b, len(x))] for a, b in ranges]
        y = x.copy()
        z = x.copy()
        for a, b in ranges:
            k = np.arange(min(b, len(x)) - a)
            amp = np.clip(np.minimum(k, b - a - 1 - k) / 80, 0, 1)
            y[a:b] = np.rint(1800 * amp * np.sin(2 * np.pi * 800 * k / 16000))
            z[a:b] = 0
        assert checksum(y) == beep, (key, name, delay)
        assert checksum(z) == mute
        if delay == 500:
            real, _ = play(
                window, x, [[c, t] for c, t, _ in signals], {t: q for _, t, q in signals}
            )
            assert checksum(real) == beep


if __name__ == "__main__":
    test_same_samples_in_browser()
    print("2,176 rendered WAVs matched, including 256 through the original 500 ms playback queue.")

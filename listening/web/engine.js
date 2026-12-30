/* The same integer sample clock and deadlines as detection.first_sound.cut.
   Every mask replaces original samples, including both edges of the fade. */
(function (root) {
  "use strict";
  const rate = 16000;
  const schedules = [99, 250, 350, 500];
  const models = {
    stagedtext: ["Staged + text", "4-bit", "A quick sound check, a later check and a spelling fallback."],
    blend: ["Blend", "4-bit", "Two consecutive sound scores. Fewer interruptions, fewer late recoveries."],
    head: ["Direct", "4-bit", "More sensitive to short sounds. Also makes more false cuts."],
    balanced: ["Balanced", "4-bit", "A higher threshold for the direct sound detector."],
    strict: ["Strict", "4-bit", "Prioritizes fewer false alarms over catching every word."],
    nemo80fast: ["Spelling only", "4-bit", "Waits for the streaming recognizer to spell the word."],
    fp16: ["Staged + text", "FP16", "The original full-size weights with the same decision rules."],
    student: ["Distilled", "5.5 MB", "A small independent detector running on the Mac CPU."],
    first: ["Keep first sound", "Reference", "Covers only the word after its estimated first sound. Uses offline labels."],
    whole: ["Cover whole word", "Reference", "Covers the estimated word with no extra padding. Uses offline labels."],
  };
  const reference = model => model === "whole" || model === "first";

  function valid(slot, hasMarks = true) {
    return slot && Object.hasOwn(models, slot.model) && (hasMarks || !reference(slot.model))
      && schedules.includes(slot.ms) && ["tone", "mute"].includes(slot.sound);
  }

  function interval(tick, wait, delay, length) {
    if (![tick, wait, delay, length].every(Number.isFinite) || wait < 0 || tick < 0
        || !schedules.includes(delay)) throw new RangeError("Invalid edit time");
    const begin = Math.max(0, tick - 500, 20 * Math.ceil((tick + wait + 20 - delay) / 20)) * 16;
    const end = (tick + 240) * 16;
    // Keep the planned end too. A file may run out before the tone fades.
    return begin < Math.min(length, end) ? [begin, end] : null;
  }

  function merge(ranges) {
    const out = [];
    for (const [a, b] of ranges.filter(Boolean).sort((a, b) => a[0] - b[0])) {
      const last = out[out.length - 1];
      if (last && a <= last[1]) last[1] = Math.max(last[1], b);
      else out.push([a, b]);
    }
    return out;
  }

  function edits(clip, slot) {
    if (!slot) return [];
    if (!valid(slot, !!clip.marks)) throw new Error("Unavailable detector");
    if (reference(slot.model)) {
      return merge(clip.marks.map(([start, first, end]) => [
        (slot.model === "first" ? first : start) * 16, end * 16
      ]));
    }
    return merge(clip.signals[slot.model].map(([, tick, wait]) =>
      interval(tick, wait, slot.ms, clip.samples)));
  }

  function different(clip, slots) {
    if (!valid(slots.A, !!clip.marks) || !valid(slots.B, !!clip.marks)) return false;
    const a = edits(clip, slots.A), b = edits(clip, slots.B);
    if (a.length !== b.length) return true;
    if (!a.length) return false;
    if (slots.A.sound !== slots.B.sound) return true;
    // A tone depends on its final 5 ms of fade, even at the edge of a file.
    const stop = end => Math.min(end, clip.samples + (slots.A.sound === "tone" ? 80 : 0));
    return a.some(([start, end], i) => start !== b[i][0] || stop(end) !== stop(b[i][1]));
  }

  function render(source, ranges, sound) {
    const y = source.slice();
    for (const [a, end] of ranges) {
      const b = Math.min(end, y.length);
      if (sound === "mute") y.fill(0, a, b);
      else {
        for (let s = a; s < b; s++) {
          const amp = Math.min(1, (s - a) / 80, (end - s - 1) / 80);
          const value = 1800 * amp * Math.sin(2 * Math.PI * 800 * (s - a) / rate);
          // NumPy rint uses ties-to-even, including the peaks of the 5 ms fade.
          const rounded = Math.round(value);
          y[s] = rounded - value === 0.5 && (rounded & 1) ? rounded - 1 : rounded;
        }
      }
    }
    return y;
  }

  function wave(pcm) {
    const buffer = new ArrayBuffer(44 + pcm.length * 2), view = new DataView(buffer);
    const tag = (i, s) => Array.from(s).forEach((c, j) => view.setUint8(i + j, c.charCodeAt(0)));
    tag(0, "RIFF"); view.setUint32(4, 36 + 2 * pcm.length, true);
    tag(8, "WAVEfmt "); view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    tag(36, "data"); view.setUint32(40, pcm.length * 2, true);
    new Int16Array(buffer, 44).set(pcm);
    return buffer;
  }

  function exposure(mark, ranges) {
    const [start, first, end] = mark;
    const overlaps = ranges.filter(([a,b]) => a < end*16 && b > start*16);
    if (!overlaps.length) return {title:"Word exposed", before:end-start, after:0};
    const [a, b] = overlaps[0];
    const before = Math.max(0, a / 16 - start), after = Math.max(0, end - b / 16);
    let title = !before ? "Fully covered" : a <= first * 16 ? "First sound only" : "Beyond first sound";
    if (after) title = overlaps.length > 1 ? "Gap in the edit" : "Ending exposed";
    return {title, before, after};
  }

  function ratingKey(clipId, slot) {
    return [clipId, slot.model, reference(slot.model) ? "ref" : slot.ms, slot.sound].join("|");
  }

  function paired(records, slots) {
    const {A, B} = slots;
    if (ratingKey("", A) === ratingKey("", B)) return null;
    const tally = {none:[0,0], first:[0,0], word:[0,0], bad:[0,0]};
    const ids = new Set(Array.from(records.values(), r => r.id));
    const pending = [];
    let count = 0;
    for (const id of ids) {
      const a = records.get(ratingKey(id,A)), b = records.get(ratingKey(id,B));
      if (a && b) {
        tally[a.vote][0]++;
        tally[b.vote][1]++;
        count++;
      } else if (a || b) {
        pending.push({id, take:a ? "B" : "A"});
      }
    }
    return {tally, count, pending};
  }

  function peaks(pcm, bins) {
    const values = [];
    let top = 1;
    for (let i = 0; i < bins; i++) {
      let n = 0;
      const stop = Math.floor((i + 1) * pcm.length / bins);
      for (let j = Math.floor(i * pcm.length / bins); j < stop; j++) n = Math.max(n, Math.abs(pcm[j]));
      top = Math.max(n, top);
      values.push(n);
    }
    return values.map(n => Math.pow(n / top, 0.68));
  }

  const api = {rate, schedules, models, reference, valid, edits, different, interval, render, exposure, wave, ratingKey, paired, peaks};
  if (typeof module !== "undefined") module.exports = api;
  else root.Cutline = api;
})(globalThis);

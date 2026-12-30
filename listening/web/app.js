(function () {
  "use strict";
  const E = window.Cutline;
  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const show = (id, visible) => { $(id).hidden = !visible; };
  const press = (el, active) => el.setAttribute("aria-pressed", active);
  const esc = str => String(str).replace(/[<>&"']/g, c => "&#" + c.charCodeAt(0) + ";");
  const svg = name => '<svg aria-hidden="true"><use href="#i-' + name + '"/></svg>';
  const seconds = n => (n / E.rate).toFixed(2) + " s";
  const names = {none:"Nothing", first:"First sound", word:"Heard word", bad:"Wrong cut"};
  const slotName = s => E.models[s.model][0] + " · " + E.models[s.model][1];
  const delayName = s => E.reference(s.model) ? (s.model === "whole" ? "Whole" : "First") : s.ms + " ms";
  const soundName = s => s.sound === "tone" ? "Bleep" : "Mute";
  const clipName = c => c.marks ? "Podcast " + c.id : "My audio";
  const shortNames = {stagedtext:"Staged", blend:"Blend", head:"Direct", balanced:"Balanced",
    strict:"Strict", nemo80fast:"Spelling", fp16:"FP16", student:"Distilled", whole:"Whole", first:"First"};
  const take = (ms, model = "stagedtext", sound = "tone") => ({ms,model,sound});
  const defaults = () => ({A:take(250), B:take(500)});
  const shortcuts = {
    delay:defaults,
    fast:() => ({A:take(99),B:take(250)}),
    first:() => ({A:take(250,"first"),B:take(500,"whole")}),
    blend:() => ({A:take(250),B:take(250,"blend")}),
  };
  const pairKey = pair => ["A","B"].map(k => E.ratingKey("", pair[k])).join("/");
  const savedKey = "cutline.v1";
  let clips = [], mine = null, clip = null, pcm = null, ranges = [], turn = 0, focus = 0;
  let active = "A", blind = false, revealed = false, canAnalyze = false, loading = null;
  let slots = defaults(), podcastPair = null;
  const slot = () => slots[active];
  const selectedKey = () => E.ratingKey(clip.id, slot());
  const records = new Map(), heard = new Set(), played = new Set(), cache = new Map();
  let persistent = true, toastTimer, disposeSheet;
  const sheet = $("sheet");
  const player = new window.CutlinePlayer(() => {
    if (!pcm) return;
    played.add(clip.id);
    if (slot()) heard.add(selectedKey());
    feedback();
  }, fail);

  function restore(includePair = true) {
    try {
      const data = JSON.parse(localStorage.getItem(savedKey));
      records.clear();
      if (!data) return;
      if (includePair && E.valid(data.slots?.A) && E.valid(data.slots?.B)) slots = data.slots;
      for (const r of data.ratings || []) {
        if (!/^(?:\d\d|mine-\d+)$/.test(r.id) || !E.valid(r.slot) ||
            !Object.hasOwn(names, r.vote) || !Number.isFinite(r.date)) continue;
        records.set(E.ratingKey(r.id, r.slot), r);
        played.add(r.id);
      }
    } catch { persistent = false; }
  }
  window.addEventListener("storage", event => {
    if (event.key !== savedKey && event.key !== null) return;
    restore(false);
    feedback();
  });
  function save(editPair = false) {
    try {
      // Opening a preset link and rating what you hear must not replace your saved pair.
      const previous = JSON.parse(localStorage.getItem(savedKey))?.slots;
      const remembered = editPair ? podcastPair || slots : previous || defaults();
      localStorage.setItem(savedKey, JSON.stringify({slots:remembered, ratings:[...records.values()]}));
      persistent = true;
    } catch { persistent = false; }
    if (editPair && location.search) history.replaceState(null, "", location.pathname);
  }
  function toast(message) {
    clearTimeout(toastTimer);
    $("toast").textContent = message;
    show("toast", true);
    toastTimer = setTimeout(() => show("toast", false), 3000);
  }
  function fail(message) {
    $("message").textContent = message;
    show("error", true);
    show("loading", false);
  }
  function closeSheet() {
    const cleanup = disposeSheet;
    disposeSheet = null;
    if (cleanup) cleanup();
    if (sheet.open) sheet.close();
    $("contents").replaceChildren();
  }
  function openSheet(title, html) {
    player.stop();
    if (sheet.open) closeSheet();
    $("sheetTitle").textContent = title;
    $("contents").innerHTML = html;
    sheet.showModal();
    sheet.scrollTop = 0;
  }
  $("close").onclick = closeSheet;
  sheet.oncancel = event => { event.preventDefault(); closeSheet(); };
  sheet.onclick = event => {
    if (event.target !== sheet) return;
    const rect = sheet.getBoundingClientRect();
    if (event.clientY < rect.top || event.clientX < rect.left ||
        event.clientX > rect.right || event.clientY > rect.bottom) closeSheet();
  };

  function fillModels() {
    $("model").replaceChildren();
    const groups = ["Streaming decisions", "Offline comparisons"];
    for (const [index, label] of groups.entries()) {
      if (index && !clip.marks) continue;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const [value, [name, weight]] of Object.entries(E.models)) {
        if (E.reference(value) === !!index) group.append(new Option(name + " · " + weight, value));
      }
      $("model").append(group);
    }
  }
  function feedback() {
    const key = pcm && slot() && selectedKey();
    const r = key && (!blind || revealed) && records.get(key);
    show("badge", records.size > 0);
    show("feedback", active !== "raw");
    $("saved").textContent = r ? (persistent ? "Saved" : "In this tab") :
      (key && !heard.has(key) ? "Listen first" : "");
    all("[data-vote]").forEach(el => {
      el.disabled = !key || !heard.has(key);
      press(el, r && r.vote === el.dataset.vote || false);
    });
  }
  function controls() {
    const s = slot();
    show("settings", !blind && !!s);
    show("originalState", !s);
    show("blindState", blind);
    show("blindBanner", blind);
    show("takes", !blind);
    show("afterVote", blind && revealed);
    $("blind").querySelector("span").textContent = blind ? "Exit test" : "Blind test";
    press($("blind"), blind);
    $("name").textContent = blind ? "Blind clip" : clipName(clip);
    $("library").disabled = $("ratings").disabled = $("add").disabled = blind;
    $("prev").disabled = $("next").disabled = blind;
    $("blindTitle").textContent = revealed ? "Rating recorded" : "Listen without hints";
    $("blindHelp").textContent = revealed ?
      "Compare both versions now, or keep the settings hidden and try another clip." :
      "You’ll hear a random podcast clip with one of your two settings. Rate it before you compare.";
    $("blindBanner").lastChild.nodeValue = revealed ? "Rating saved · Settings hidden" : "Settings hidden until you rate";
    show("presets", !blind);
    const {A, B} = slots;
    const same = pcm && !blind && !E.different(clip, slots);
    const canSkip = same && clips.some(c => E.different(c, slots));
    $("caption").textContent = blind ? "Press Play to listen. Exit test to see the output." :
      same ? "A and B match here." : "Tap a version to replay.";
    if (canSkip) {
      const skip = document.createElement("button");
      skip.textContent = "Find a difference";
      skip.onclick = () => {
        const start = clips.indexOf(clip) + 1;
        choose([...clips.slice(start),...clips.slice(0,start)].find(c => E.different(c,slots)));
      };
      $("caption").append(skip);
    }
    $("cutCount").textContent = blind || !pcm ? "" : !s ? "Unedited" :
      ranges.length ? ranges.length + (ranges.length === 1 ? " cut" : " cuts") : "No cuts";
    $("cutCount").classList.toggle("quiet", !ranges.length);
    all("[data-take]").forEach(el => {
      const name = el.dataset.take;
      press(el, name === active);
      el.disabled = !pcm;
      if (name === "raw") return;
      const take = slots[name], label = el.querySelector("span");
      label.textContent = delayName(take);
      const differentModel = A.model !== B.model && !(E.reference(A.model) && E.reference(B.model));
      if (differentModel || A.sound !== B.sound) {
        const detail = document.createElement("small");
        detail.textContent = [differentModel && shortNames[take.model], A.sound !== B.sound && soundName(take)]
          .filter(Boolean).join(" · ");
        label.append(detail);
      }
    });
    if (s && !blind) {
      $("slotTitle").textContent = "Output " + active;
      $("model").value = s.model;
      const [name, weight, help] = E.models[s.model];
      $("modelTitle").textContent = name;
      $("weight").textContent = weight;
      all("[data-sound]").forEach(el => press(el, el.dataset.sound === s.sound));
      all("[data-delay]").forEach(el => press(el, +el.dataset.delay === s.ms));
      show("delays", !E.reference(s.model));
      show("reference", E.reference(s.model));
      $("reference").textContent = help;
      $("timing").disabled = !pcm;
      $("focus").disabled = !ranges.length;
      $("focus").lastChild.nodeValue = ranges.length > 1 ? "Replay cut " + (focus + 1) + "/" + ranges.length : "Replay cut";
    }
    feedback();
  }
  function render() {
    focus = 0;
    ranges = pcm ? E.edits(clip, slot()) : [];
    if (pcm) player.set(pcm, ranges, slot()?.sound, blind);
    controls();
  }
  async function choose(c, override) {
    if (!c) return;
    const token = ++turn;
    loading?.abort();
    const controller = loading = new AbortController();
    player.clear();
    show("error", false);
    $("loading").textContent = "Loading audio…";
    $("length").textContent = seconds(c.samples);
    clip = c;
    pcm = null;
    if (!c.marks && Object.values(slots).some(s => E.reference(s.model))) {
      podcastPair = slots;
      slots = defaults();
    } else if (c.marks && podcastPair) {
      slots = podcastPair;
      podcastPair = null;
    }
    if (override && E.valid(override, !!c.marks)) slots[active] = {...override};
    fillModels();
    render();
    const timer = setTimeout(() => controller.abort(), 14000);
    try {
      if (c === mine) pcm = mine.pcm;
      else if (cache.has(c.id)) pcm = cache.get(c.id);
      else {
        const response = await fetch("/pcm/" + c.id, {signal:controller.signal});
        if (!response.ok) throw Error();
        const array = new Int16Array(await response.arrayBuffer());
        if (token !== turn) return;
        if (array.length !== c.samples) throw Error();
        cache.set(c.id, array);
        pcm = array;
      }
      render();
    } catch {
      if (token === turn) fail("Can’t load this clip. Check Tailscale and the Mac, then try again.");
    } finally { clearTimeout(timer); }
  }
  function cycle(direction) {
    const list = mine ? [...clips, mine] : clips;
    choose(list[(list.indexOf(clip) + direction + list.length) % list.length]);
  }
  function change(update) {
    if (!slot() || blind) return;
    const resume = !player.audio.paused;
    Object.assign(slot(), update);
    save(true);
    render();
    if (resume) player.play(0);
  }
  all("[data-take]").forEach(el => el.onclick = () => {
    if (!pcm || blind) return;
    if (active !== el.dataset.take) {
      active = el.dataset.take;
      render();
    }
    player.play(0);
  });
  $("next").onclick = () => cycle(1);
  $("prev").onclick = () => cycle(-1);
  $("model").onchange = e => change({model:e.target.value});
  all("[data-sound]").forEach(el => el.onclick = () => change({sound:el.dataset.sound}));
  all("[data-delay]").forEach(el => el.onclick = () => change({ms:+el.dataset.delay}));
  $("focus").onclick = () => {
    if (!ranges.length) return;
    player.play(Math.max(0, ranges[focus][0] / E.rate - 0.65));
    focus = (focus + 1) % ranges.length;
    controls();
  };
  function randomItem(a) { return a[Math.floor(Math.random() * a.length)]; }
  function randomTrial() {
    if (podcastPair) {
      slots = podcastPair;
      podcastPair = null;
    }
    const rest = clips.filter(c => c !== clip);
    const fresh = rest.filter(c => !played.has(c.id));
    const unrated = rest.filter(c => Object.values(slots).some(s => !records.has(E.ratingKey(c.id, s))));
    const c = randomItem(fresh.length ? fresh : unrated.length ? unrated : rest);
    const options = ["A","B"].filter(k => !records.has(E.ratingKey(c.id, slots[k])));
    active = randomItem(options.length ? options : ["A","B"]);
    blind = true;
    revealed = false;
    heard.delete(E.ratingKey(c.id, slot()));
    choose(c);
    if (!fresh.length) toast("You’ve heard these clips before. Repeating the set.");
  }
  function exitTrial() {
    blind = revealed = false;
    render();
  }
  $("blind").onclick = () => blind ? exitTrial() : randomTrial();
  $("reveal").onclick = exitTrial;
  $("another").onclick = randomTrial;
  all("[data-vote]").forEach(el => el.onclick = () => {
    if (!pcm || !slot() || !heard.has(selectedKey())) return;
    const vote = el.dataset.vote, key = selectedKey();
    if (!blind && records.get(key)?.vote === vote) {
      records.delete(key);
      toast("Rating removed");
    } else {
      records.set(key, {id:clip.id, slot:{...slot()}, blind, vote, date:Date.now()});
      if (blind) revealed = true;
    }
    save();
    controls();
  });

  function library() {
    const filters = {
      "All":() => true,
      "A ≠ B":c => E.different(c, slots),
      "/f/":c => c.marks?.some(m => m[3] === 1),
      "Other":c => c.marks?.some(m => m[3] !== 1),
      "Clean":c => !c.marks?.length && !!c.marks,
      "Unrated":c => !rated.has(c.id)
    };
    const rated = new Set([...records.values()].map(r => r.id));
    openSheet("Choose a clip", '<div class="filter"></div><div id="libraryRows"></div>');
    function list(name) {
      all(".filter button").forEach(btn => press(btn, btn.textContent === name));
      const pool = (mine ? [mine,...clips] : clips).filter(filters[name]);
      $("libraryRows").innerHTML = pool.map(c => {
        const kind = c === mine ? "Imported" : !c.marks.length ? "Clean speech" :
          c.marks.length > 1 ? "Two targets" : c.marks[0][3] === 1 ? "Starts with /f/" : "Other sound";
        return '<button class="listItem' + (c === clip ? " current" : "") +
          '"><span class="id">' + (c === mine ? svg("file") : c.id) +
          '</span><strong>' + kind + '</strong>' +
          (rated.has(c.id) ? '<span class="tag">Rated</span>' : '') +
          '<span>' + seconds(c.samples) + '</span>' + svg(c === clip ? "check" : "chevron") + '</button>';
      }).join("") || (name === "A ≠ B" ? "<p>These settings make the same edits on every clip. Choose a different A/B preset.</p>" :
          "<p>Everything in this set has a rating.</p>");
      all("#libraryRows button").forEach((el,i) => el.onclick = () => {
        closeSheet();
        choose(pool[i]);
      });
    }
    for (const name of Object.keys(filters)) {
      const b = document.createElement("button");
      b.textContent = name;
      if (name === "A ≠ B") b.setAttribute("aria-label", "A and B make different edits");
      b.onclick = () => list(name);
      document.querySelector(".filter").append(b);
    }
    list("All");
  }
  $("library").onclick = library;

  $("presets").onclick = () => {
    const tests = [
      ["250 vs 500 ms", "Use the same detector with a shorter or longer playback buffer.", defaults()],
      ["First sound vs whole word", "A lets the first sound through. B covers the entire word. Both use offline estimates.",
        shortcuts.first()],
      ["99 vs 250 ms", "Listen for the extra syllables that a shorter buffer can miss.",
        shortcuts.fast()],
      ["Bleep vs mute", "Replace exactly the same audio with a tone or silence at 250 ms.",
        {A:take(250),B:take(250,"stagedtext","mute")}],
      ["Staged vs blend", "Compare the default rule with fewer interruptions at 250 ms.",
        shortcuts.blend()],
      ["Staged vs direct", "Compare the default rule with a more sensitive detector at 250 ms.",
        {A:take(250),B:take(250,"head")}],
      ["4-bit vs FP16", "Compare the compressed and full-size models at 250 ms.",
        {A:take(250),B:take(250,"fp16")}],
      ["4-bit vs distilled", "Compare the streaming model and the 5.5 MB detector at 500 ms.",
        {A:take(500),B:take(500,"student")}],
    ].filter(([, , pair]) => E.valid(pair.A, !!clip.marks));
    openSheet("A/B presets", '<p>Choose a pair, then tap A or B to play it. You can change each output separately.</p>' +
      tests.map(([title,detail,pair]) => {
        const selected = pairKey(pair) === pairKey(slots);
        return '<button class="listItem preset" aria-pressed="' + selected + '"><span class="choice">' +
          svg(selected ? "check" : "sliders") + '</span><strong>' + title + '<span>' + detail +
          '</span></strong>' + svg("chevron") + '</button>';
      }).join("") +
      (!clip.marks ? '<p>First-sound comparisons need the word timings provided with the podcast clips.</p>' : ""));
    all(".preset").forEach((el,i) => el.onclick = () => {
      closeSheet();
      slots = tests[i][2];
      active = "A";
      save(true);
      render();
      if (E.reference(slots.A.model) && !clip.marks?.length) toast("This clean clip has no target. Try Podcast 01.");
    });
  };

  function timing() {
    const s = slot(), ref = E.reference(s.model), marks = clip.marks;
    let html = '<div class="tip"><b>' + slotName(s) + '</b><p>' + E.models[s.model][2] + '</p></div>';
    const line = (name,value) => '<div class="line"><span>' + name + '</span><b>' + value + '</b></div>';
    if (!ref) {
      html += line("Playback buffer", s.ms + " ms") +
        '<p>The delay simulates how long playback could wait for a decision. The player starts immediately.</p>';
    }
    if (marks) {
      if (!marks.length) {
        html += '<h3>' + (ranges.length ? "Possible false cut" : "Clean control") +
          '</h3><p>No target word is marked in this excerpt.</p>';
      }
      for (const [index, mark] of marks.entries()) {
        const [start, first, end, label] = mark;
        const result = E.exposure(mark, ranges);
        const prefix = marks.length > 1 ? "Word " + (index + 1) + " · " : "";
        html += '<h3>' + prefix + result.title + '</h3>' +
          line("Estimated word", start + "–" + end + " ms") +
          line(label === 1 ? "Estimated /f/" : "Estimated first sound", (first - start) + " ms") +
          line(result.title === "Word exposed" ? "Left audible" : "Audible at start", result.before + " ms");
        if (result.after) {
          html += line(result.title === "Gap in the edit" ? "Past the first cut" : "Audible at end", result.after + " ms");
        }
      }
      html += "<p>Word and sound boundaries are offline estimates. Your listening judgment may differ.</p>";
    } else {
      html += '<p>Your recording has no word labels. The times below show the detector’s actions.</p>';
    }
    html += '<h3>' + soundName(s) + ' timeline</h3>';
    if (!ranges.length) html += '<p>No audio was replaced. This version matches Original.</p>';
    for (const [i, [a,b]] of ranges.entries()) {
      html += line("Cut " + (i + 1), a / 16 + "–" + Math.min(b, clip.samples) / 16 + " ms");
    }
    if (!ref) {
      const alerts = clip.signals[s.model];
      if (alerts.length) {
        html += '<h3>Detector decisions</h3><p>Input time plus the Mac’s measured processing and queue time. Playback uses 20 ms blocks and a 20 ms safety margin.</p>';
        for (const [,tick,wait] of alerts) html += line("At " + tick + " ms", "+" + wait.toFixed(1) + " ms");
      }
    }
    if (clip.source) html += "<p>Source · MSP-PODCAST " + esc(clip.source) + "</p>";
    openSheet("Timing · " + active, html);
  }
  $("timing").onclick = timing;

  function about() {
    const dashboard = new URL("/", location.href);
    dashboard.port = "8767";
    openSheet("How it works",
      '<div class="tip"><b>Try Podcast 01</b><p>Play A at 250 ms, then B at 500 ms. Is the first sound in A enough to recognize the word? Try 99 ms, or slow down to hear the difference.</p></div>' +
      '<h3>What you’re hearing</h3><p>The Mac already ran the detectors on 32 short podcast excerpts. Safari uses those decisions to replace audio in the orange regions. The selected delay simulates a playback buffer. This demo doesn’t filter other apps or measure iPhone latency.</p>' +
      '<h3>Compare two settings</h3><p>A and B each remember a detector, a delay and a sound. Select a version to play and edit it. Scrub the waveform, loop the clip or replay a cut. “Keep first sound” and “Cover whole word” use offline labels to hear ideal edits.</p>' +
      '<h3>Rate what you hear</h3><p>Choose Nothing when no target is audible, First sound for an isolated onset, Heard word if you recognize the word, or Wrong cut for innocent speech that got censored. Tap again to undo. The results button next to My audio shows your ratings.</p>' +
      '<h3>Blind test</h3><p>Pick a clip at random and hear one of A or B with the settings hidden. Unplayed clips come first. Rate it before comparing. The set includes misses, clean speech and false alarms. It was chosen to expose differences, so its scores don’t estimate overall accuracy.</p>' +
      (location.hostname.startsWith("100.") ? '<h3>Full study</h3><p>The <a target="_blank" rel="noreferrer" href="' + esc(dashboard.href) + '">research dashboard</a> shows the 938-word benchmark, processing speed and false alerts when the monitor is running.</p>' : "") +
      '<h3>Recordings</h3><p>Du et al., <a target="_blank" rel="noreferrer" href="https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/tree/cf8532b9fa1875eada6af5d76bd39c882c8ed90b">NaturalVoices</a>, MSP-PODCAST excerpts. The selected recordings are <a target="_blank" rel="noreferrer" href="https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv">tagged CC BY</a>. See <a target="_blank" rel="noreferrer" href="https://creativecommons.org/licenses/by/4.0/">license</a> and Inspect timing for clip IDs. Audio is trimmed and resampled. Edits are for private listening tests.</p>' +
      '<button class="light wide" id="defaults">Restore A and B defaults</button>');
    $("defaults").disabled = blind || !clip;
    $("defaults").onclick = () => {
      slots = defaults();
      active = "A";
      closeSheet();
      render();
      save(true);
    };
  }
  $("about").onclick = about;

  const settingsName = s => slotName(s) + (E.reference(s.model) ? "" : " · " + delayName(s)) + " · " + soundName(s);
  function comparison(pair, next) {
    if (!pair) return "<p>Choose two different settings to compare A and B.</p>";
    let html = "<h3>Same clips · A vs B</h3>";
    for (const name of ["A","B"]) html += '<p class="key"><strong>' + name + "</strong> &nbsp;" + settingsName(slots[name]) + "</p>";
    if (pair.count) {
      html += '<table class="results"><thead><tr><th>' + pair.count + (pair.count === 1 ? ' shared clip' : ' shared clips') +
        '</th><th scope="col">A</th><th scope="col">B</th></tr></thead><tbody>';
      for (const [key, [a,b]] of Object.entries(pair.tally)) {
        html += '<tr><th scope="row">' + names[key] + '</th><td>' + a + '</td><td>' + b + '</td></tr>';
      }
      html += "</tbody></table><p>Only clips you rated with both of these settings count here.</p>";
    } else html += "<p>Rate both versions of the same clip to compare them here.</p>";
    if (next) html += '<button class="wide light" id="completePair">Try ' + next.take + ' on ' +
      (next.id.startsWith("mine-") ? "my audio" : "Podcast " + next.id) + ' ' + svg("chevron") + '</button>';
    return html;
  }
  function results() {
    const ratings = [...records.values()].sort((a,b) => b.date - a.date);
    if (!ratings.length) {
      openSheet("Listening results", '<div class="tip"><b>No ratings yet</b><p>Listen to A or B and choose what came through. You can compare settings here as you go.</p></div><p>Ratings stay in this browser. You can export them as a CSV.</p>');
      return;
    }
    const groups = new Map();
    const lines = ["clip,detector,delay_ms,sound,blind,assessment,time_utc"];
    for (const r of ratings) {
      const s = r.slot, key = E.ratingKey("", s);
      if (!groups.has(key)) groups.set(key, {s, none:0, first:0, word:0, bad:0, total:0, blind:0});
      const group = groups.get(key);
      group[r.vote]++;
      group.total++;
      if (r.blind) group.blind++;
      lines.push([r.id,s.model,E.reference(s.model) ? "" : s.ms,s.sound,!!r.blind,r.vote,new Date(r.date).toISOString()].join(","));
    }
    const hits = new Set(ratings.filter(r => !r.id.startsWith("mine-")).map(r => r.id));
    const pair = E.paired(records, slots);
    const findClip = id => clips.find(c => c.id === id) || (mine?.id === id && mine);
    const next = pair?.pending.find(r => findClip(r.id));
    let html = '<div class="tip"><b>' + hits.size + ' of ' + clips.length + ' podcast clips rated</b><p>' +
      ratings.length + (ratings.length === 1 ? ' rating · ' : ' ratings · ') + ratings.filter(r => r.blind).length + ' blind. One rating per clip and setting. ' +
      (persistent ? 'Saved in this browser.' : 'Kept in this tab only.') + '</p></div>';
    html += comparison(pair, next) + "<h3>All ratings by setting</h3>";
    for (const g of groups.values()) {
      html += '<div class="miniScore"><b>' + slotName(g.s) + '</b><div class="row"><span>' +
        delayName(g.s) + " · " + soundName(g.s) + '</span><span>' + g.total + ' rated</span></div>' +
        '<p>' + g.none + ' nothing · ' + g.first + ' first sound · ' + g.word + ' word · ' + g.bad + ' wrong cut</p></div>';
    }
    html += '<p>Counts are your impressions across the examples you chose. The sets can differ.</p>' +
      '<a class="primary wide action" download="cutline-ratings.csv" id="export">' + svg("save") + 'Export CSV</a><h3>Recent ratings</h3>';
    const recent = ratings.slice(0, 12);
    for (const r of recent) {
      const imported = r.id.startsWith("mine-");
      const disabled = imported && r.id !== mine?.id;
      html += '<button class="listItem"' + (disabled ? ' disabled' : '') + '><span class="id">' +
        (imported ? svg("file") : r.id) + '</span><strong>' + names[r.vote] +
        (r.blind ? ' · Blind' : '') + '<br><span>' + slotName(r.slot) + ' · ' + delayName(r.slot) +
        ' · ' + soundName(r.slot) + '</span></strong>' + svg("chevron") + '</button>';
    }
    openSheet("Listening results", html + '<button class="minor danger wide" id="clear">Clear ratings</button>');
    const url = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"],{type:"text/csv"}));
    $("export").href = url;
    disposeSheet = () => URL.revokeObjectURL(url);
    all("#contents .listItem").forEach((el,i) => el.onclick = () => {
      const r = recent[i], c = findClip(r.id);
      if (!c) return;
      closeSheet();
      if (!slot()) active = "A";
      choose(c, r.slot);
      toast("Loaded this rating’s settings into " + active);
    });
    if (next) $("completePair").onclick = () => {
      closeSheet();
      active = next.take;
      choose(findClip(next.id));
      toast("Tap Play to hear " + active);
    };
    $("clear").onclick = () => {
      openSheet("Clear ratings?", "<p>This removes every rating from this browser. Your A and B settings will stay.</p>" +
        '<button class="wide light danger" id="yes">Remove all ratings</button><button class="wide minor" id="no">Cancel</button>');
      $("yes").onclick = () => { records.clear(); save(); closeSheet(); feedback(); };
      $("no").onclick = results;
    };
  }
  $("ratings").onclick = results;

  async function decode(file) {
    if (!file || !file.size || file.size > 12 * 1024 * 1024) throw Error("Choose a file under 12 MB.");
    const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!Offline) throw Error("Open this page in Safari to decode a recording.");
    const context = new Offline(1, 1, E.rate);
    let decoded;
    try { decoded = await context.decodeAudioData(await file.arrayBuffer()); }
    catch { throw Error("Can’t read this file. Try an M4A, MP3 or WAV recording."); }
    if (decoded.sampleRate !== E.rate || decoded.length < E.rate / 4 ||
        decoded.length > E.rate * 60) throw Error("Choose a clip between 0.25 and 60 seconds long.");
    const data = new Int16Array(decoded.length);
    const channels = Array.from({length:decoded.numberOfChannels}, (_,i) => decoded.getChannelData(i));
    for (let i = 0; i < decoded.length; ++i) {
      let sum = 0;
      for (const ch of channels) sum += ch[i];
      data[i] = Math.max(-32768, Math.min(32767, Math.round(sum / channels.length * 32768)));
    }
    return data;
  }
  function upload() {
    if (!canAnalyze) return openSheet("My audio", "<p>The Mac’s analysis environment is unavailable. You can still use all podcast clips.</p>");
    openSheet("My audio",
      '<div class="tip"><b>Try your own recording</b><p>Choose a short recording from Files, such as a Voice Memo saved as M4A. You can compare all eight detector settings.</p></div>' +
      '<p>When you tap Analyze, Safari sends mono audio to your Mac over Tailscale. The app keeps the clip in this tab until you replace it, remove it or reload. The Mac processes it in memory.</p>' +
      '<div class="upload"><label for="file">0.25–60 seconds · Up to 12 MB</label>' +
      '<input id="file" type="file" accept="audio/*,.m4a,.mp3,.wav,.aac">' +
      '<button id="transmit" class="primary wide" disabled>Analyze on Mac</button>' +
      '<progress id="mineProgress" hidden></progress><p id="uploadStatus" role="status"></p></div>' +
      (mine ? '<div class="line">Current recording <b>' + seconds(mine.samples) + '</b></div><button id="returnMine" class="light wide">Play my clip</button><button id="removeMine" class="minor wide danger">Remove my clip</button>' : ''));
    const file = $("file"), analyze = $("transmit"), status = $("uploadStatus");
    const controller = new AbortController();
    let timer, timeout;
    disposeSheet = () => {
      clearInterval(timer);
      clearTimeout(timeout);
      controller.abort();
    };
    if (mine) {
      $("removeMine").onclick = () => {
        const current = clip === mine;
        mine = null;
        closeSheet();
        if (current) choose(clips[0]);
        toast("Recording removed from this tab");
      };
      $("returnMine").onclick = () => {
        closeSheet();
        choose(mine);
        player.play(0);
      };
    }
    file.onchange = () => {
      analyze.disabled = !file.files.length;
      status.textContent = "";
    };
    analyze.onclick = async () => {
      if (analyze.disabled) return;
      analyze.disabled = file.disabled = true;
      if (mine) $("removeMine").disabled = $("returnMine").disabled = true;
      status.className = "";
      status.textContent = "Preparing audio…";
      show("mineProgress", true);
      try {
        const data = await decode(file.files[0]);
        if (controller.signal.aborted) return;
        const start = performance.now();
        const progress = () => {
          const elapsed = Math.floor((performance.now() - start) / 1000);
          status.textContent = "Running the detectors on your Mac · " + elapsed + " s";
        };
        progress();
        timer = setInterval(progress, 1000);
        timeout = setTimeout(() => controller.abort(), 165000);
        const res = await fetch("/analyze", {method:"POST", signal:controller.signal,
          headers:{"Content-Type":"application/octet-stream","X-Cutline":"pcm16"}, body:data.buffer});
        if (res.status === 429) throw Error("Your Mac is still processing a clip. Try again shortly.");
        if (!res.ok) throw Error("Your Mac couldn’t analyze this recording. Try a shorter clip.");
        const result = await res.json();
        if (controller.signal.aborted) return;
        if (result.samples !== data.length || Object.keys(E.models).some(k =>
          !E.reference(k) && !Array.isArray(result.signals?.[k]))) throw Error("Incomplete analysis. Please retry.");
        mine = {...result, id:"mine-" + Date.now(), marks:null, pcm:data};
        closeSheet();
        if (!slot()) active = "A";
        choose(mine);
        toast("Ready · " + result.elapsed + " s on Mac. Tap Play to compare.");
      } catch (err) {
        if (!status.isConnected) return;
        status.className = "error";
        status.textContent = err.name === "AbortError" ? "Analysis timed out. Try a shorter clip." :
          err.name === "TypeError" ? "Connection lost. Check Tailscale on both devices." : err.message;
        analyze.disabled = file.disabled = false;
        if (mine) $("removeMine").disabled = $("returnMine").disabled = false;
        show("mineProgress", false);
      } finally {
        clearInterval(timer);
        clearTimeout(timeout);
      }
    };
  }
  $("add").onclick = upload;
  async function init() {
    const lock = busy => {
      for (const el of all("main button, main select")) {
        if (el.id !== "about" && el.id !== "retry") el.disabled = busy;
      }
    };
    lock(true);
    show("error", false);
    show("loading", true);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    try {
      const res = await fetch("/library.json", {signal:controller.signal});
      if (!res.ok) throw Error();
      const data = await res.json();
      if (!data.clips?.length) throw Error();
      clips = data.clips;
      canAnalyze = data.canAnalyze;
      const params = new URLSearchParams(location.search), preset = params.get("test");
      if (Object.hasOwn(shortcuts, preset)) slots = shortcuts[preset]();
      lock(false);
      await choose(clips.find(c => c.id === params.get("clip")) || clips[0]);
    } catch { fail("Can’t open the library. Check Tailscale and the Mac, then try again."); }
    finally { clearTimeout(timeout); }
  }
  $("retry").onclick = () => clip ? choose(clip) : init();
  restore();
  init();
})();

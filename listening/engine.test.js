"use strict";

const {test} = require("node:test");
const assert = require("node:assert/strict");
const E = require("./web/engine.js");

const slot = (ms=250, model="stagedtext", sound="tone") => ({ms,model,sound});
const mark = [1680,1820,2080,1];
const clip = {
  id: "01",
  samples: 74560,
  marks: [mark],
  signals: {stagedtext:[[1,2020,9.6021]], head:[], blend:[[1,2020,8.9]]},
};

test("first clip accounts for the queue, guard, block rounding and the end of /f/", () => {
  for (const [delay, start, title, exposure] of [
    [99, 1960, "Beyond first sound", 280],
    [250, 1800, "First sound only", 120],
    [350, 1700, "First sound only", 20],
    [500, 1560, "Fully covered", 0],
  ]) {
    const spans = E.edits(clip, slot(delay));
    assert.deepEqual(spans, [[start*16,2260*16]]);
    assert.deepEqual(E.exposure(mark, spans), {title, before:exposure, after:0});
  }
  assert.equal(E.interval(2020,400,99,clip.samples), null);
  assert.equal(E.interval(2020,10,99,30000), null);
  assert.throws(() => E.interval(2020,-1,99,96000), RangeError);
});

test("streaming decisions do not depend on offline timing labels", () => {
  const noLabel = {...clip,marks:null};
  assert.deepEqual(E.edits(clip, slot()), E.edits(noLabel, slot()));
  assert.deepEqual(E.edits(clip, null), []);
  assert.deepEqual(E.edits(clip, slot(250,"first")), [[1820*16,2080*16]]);
  assert.deepEqual(E.edits(clip, slot(250,"whole")), [[1680*16,2080*16]]);
  assert.deepEqual(E.edits({...clip,marks:[]}, slot(250,"first")), []);
  assert.throws(() => E.edits(noLabel, slot(250,"first")));
  assert.throws(() => E.edits(clip, slot(123)));
  assert.equal(E.exposure(mark, []).title, "Word exposed");
  assert.equal(E.exposure(mark, [[1600*16,1900*16]]).title, "Ending exposed");
});

test("merged alerts preserve unaffected samples including file boundaries", () => {
  const c = {...clip,samples:6000,signals:{head:[[1,20,10],[2,100,56],[1,180,9]]}};
  const ranges = E.edits(c,slot(250,"head"));
  assert.deepEqual(ranges, [[0,420*16]]);
  const source = new Int16Array(6000).fill(1444);
  assert.ok(E.render(source,ranges,"mute").every(x => x === 0));
  assert.ok(source.every(x => x === 1444));
  assert.ok(E.render(source,[], "tone").every(x => x === 1444));
});

test("skip identical edits even across different policies and when there are no alerts", () => {
  assert.equal(E.different(clip, {A:slot(),B:slot(250,"blend")}), false);
  assert.equal(E.different(clip, {A:slot(),B:slot(250,"head")}), true);
  assert.equal(E.different(clip, {A:slot(),B:slot(250,"blend","mute")}), true);
  assert.equal(E.different(clip, {A:slot(250,"head"),B:slot(500,"head","mute")}), false);
  assert.equal(E.different({...clip,marks:null}, {A:slot(250,"first"),B:slot()}), false);
});

test("paired summaries use the same clips and a unique decision per output", () => {
  const A = slot(), B = slot(500), records = new Map();
  const add = (id,s,vote) => records.set(E.ratingKey(id,s),{id,slot:s,vote});
  add("01",A,"word");
  add("01",A,"first");
  add("01",B,"none");
  add("02",A,"bad");
  add("03",slot(350),"word");
  add("04",B,"word");
  assert.deepEqual(E.paired(records,{A,B}), {
    count:1, tally:{none:[0,1],first:[1,0],word:[0,0],bad:[0,0]},
    pending:[{id:"02",take:"B"},{id:"04",take:"A"}]
  });
  assert.equal(E.paired(records,{A,B:A}), null);
  assert.equal(E.ratingKey("01",slot(99,"first")), E.ratingKey("01",slot(500,"first")));
  assert.notEqual(E.ratingKey("01",A), E.ratingKey("01",slot(250,"stagedtext","mute")));
});

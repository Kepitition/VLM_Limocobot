// Tests for the logic inside tools/annotate.html (the <script id="annot-core"> block).
// Run on the laptop: node --test tests/test_annotate_html.js
// (The Thor host has no node; the Python tests run there.)
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.resolve(__dirname, "..");
const HTML = fs.readFileSync(path.join(ROOT, "tools", "annotate.html"), "utf8");

function loadCore() {
  const m = HTML.match(/<script id="annot-core">([\s\S]*?)<\/script>/);
  assert.ok(m, 'annotate.html has a <script id="annot-core"> block');
  const sandbox = { window: {} };
  vm.runInNewContext(m[1], sandbox);
  assert.ok(sandbox.window.AnnotCore, "the core block defines window.AnnotCore");
  return sandbox.window.AnnotCore;
}
const core = loadCore();

// vm objects come from another realm; compare as plain JSON values.
const plain = (v) => JSON.parse(JSON.stringify(v));

test("dragToBox orders a right-to-left, bottom-to-top drag", () => {
  assert.deepEqual(plain(core.dragToBox(200, 150, 100, 50, 640, 480)), [100, 50, 200, 150]);
});

test("dragToBox clamps to the image and rounds to integers", () => {
  assert.deepEqual(plain(core.dragToBox(-20, 470.6, 700, 400.2, 640, 480)), [0, 400, 640, 471]);
});

test("dragToBox treats a click (under 2 px) as no box", () => {
  assert.equal(core.dragToBox(10, 10, 11, 11, 640, 480), null);
});

test("toImagePoint scales from the displayed canvas to image pixels", () => {
  const rect = { left: 100, top: 50, width: 320, height: 240 };
  assert.deepEqual(plain(core.toImagePoint(260, 170, rect, 640, 480)), [320, 240]);
});

test("setBox returns a copy with the new box and leaves the input alone", () => {
  const objects = {
    schema: "objects/v1", image_size: [640, 480],
    images: { "img_a.jpg": [{ object_id: "img_a_bag", label: "bag", bbox_px: [1, 2, 3, 4] }] },
  };
  const out = core.setBox(objects, "img_a.jpg", "img_a_bag", [10, 20, 30, 40]);
  assert.deepEqual(plain(out.images["img_a.jpg"][0].bbox_px), [10, 20, 30, 40]);
  assert.deepEqual(objects.images["img_a.jpg"][0].bbox_px, [1, 2, 3, 4]);
});

test("formatObjects writes the D1 layout: one object per line, Python json spacing", () => {
  const objects = {
    schema: "objects/v1", image_size: [640, 480],
    images: {
      "img_a.jpg": [
        { object_id: "img_a_bag", label: "black bag", bbox_px: [10, 20, 110, 220] },
        { object_id: "img_a_mug", label: "café \"mug\"", bbox_px: [0, 0, 640, 480] },
      ],
      "img_b.jpg": [],
    },
  };
  const want =
    '{\n' +
    '  "schema": "objects/v1",\n' +
    '  "image_size": [640, 480],\n' +
    '  "images": {\n' +
    '    "img_a.jpg": [\n' +
    '      {"object_id": "img_a_bag", "label": "black bag", "bbox_px": [10, 20, 110, 220]},\n' +
    '      {"object_id": "img_a_mug", "label": "caf\\u00e9 \\"mug\\"", "bbox_px": [0, 0, 640, 480]}\n' +
    '    ],\n' +
    '    "img_b.jpg": [\n' +
    '    ]\n' +
    '  }\n' +
    '}\n';
  assert.equal(core.formatObjects(objects), want);
  assert.deepEqual(JSON.parse(core.formatObjects(objects)), objects);
});

test("exporting the repo's objects.json unchanged reproduces the file byte for byte", () => {
  const text = fs.readFileSync(path.join(ROOT, "data", "objects.json"), "utf8");
  assert.equal(core.formatObjects(JSON.parse(text)), text);
});

test("imageUrl uses ANNOT.images_base, else the v1 folder", () => {
  assert.equal(core.imageUrl({}, "img_005.jpg"), "../data/images/img_005.jpg");
  assert.equal(core.imageUrl({ images_base: "../data/bags_v2/images/" }, "v06_kf000.jpg"),
               "../data/bags_v2/images/v06_kf000.jpg");
});

test("exporting the v2 objects.json (bag recordings) unchanged reproduces the file byte for byte", () => {
  const text = fs.readFileSync(path.join(ROOT, "data", "bags_v2", "objects.json"), "utf8");
  assert.equal(core.formatObjects(JSON.parse(text)), text);
});

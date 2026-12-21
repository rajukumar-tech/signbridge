import { test } from "node:test";
import assert from "node:assert/strict";
import { validLabel, validateDataset } from "./dataset.mjs";
const descriptor = Array(630).fill(0);
const clip = [[null, null]];
test("valid dataset is copied into a prototype-free object", () => {
  const result = validateDataset({ hello: { windows: [descriptor], clips: [clip] } });
  assert.equal(Object.getPrototypeOf(result), null);
  assert.equal(result.hello.windows[0].length, 630);
});
test("unsafe labels are rejected", () => {
  for (const label of ["<img>", "__proto__", "constructor", "with space"]) assert.equal(validLabel(label), false);
  assert.throws(() => validateDataset(JSON.parse('{"__proto__":{"windows":[],"clips":[]}}')));
});
test("malformed and nonfinite descriptors are rejected", () => {
  for (const window of [[0], Array(630).fill(Infinity)]) assert.throws(() => validateDataset({hello:{windows:[window],clips:[]}}));
});
test("malformed clip frames are rejected", () => {
  assert.throws(() => validateDataset({hello:{windows:[descriptor],clips:[[[[1,2],null]]]}}));
});

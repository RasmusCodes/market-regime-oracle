// node web/test/run_node.mjs  - parity of the browser engine with the Python reference (used in CI).
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { runChecks } from "./checks.js";

const here = dirname(fileURLToPath(import.meta.url));
const G = JSON.parse(readFileSync(join(here, "golden.json"), "utf8"));
const res = runChecks(G);
let fail = 0;
for (const r of res) {
  if (!r.ok) fail++;
  console.log(`${r.ok ? "ok  " : "FAIL"} ${r.name}  (max |diff| ${r.maxAbsDiff.toExponential(2)}, tol ${r.tol})`);
}
console.log(`${res.length - fail}/${res.length} checks pass`);
process.exit(fail ? 1 : 0);

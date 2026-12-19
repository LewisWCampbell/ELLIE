#!/usr/bin/env node
/**
 * Runs every offline check in the repository and says which failed.
 *
 *   npm test
 *
 * "Every" is read from package.json: each script named verify:*. A new suite is
 * picked up the moment it has a script, so the list here cannot fall behind.
 * None of them needs a key or the network. Suites run one at a time because
 * several open a throwaway database named after the process.
 */
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";

const scripts = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")).scripts;
const steps = [
  ["typecheck", "npm", ["run", "-s", "typecheck"]],
  ["typecheck:evals", "npx", ["tsc", "-p", "tsconfig.check.json"]],
  ...Object.keys(scripts)
    .filter((s) => s.startsWith("verify:"))
    .sort()
    .map((s) => [s, "npm", ["run", "-s", s]]),
  ["check:docs", "npm", ["run", "-s", "check:docs"]],
];

const failed = [];
const started = Date.now();
for (const [name, cmd, args] of steps) {
  const t0 = Date.now();
  const r = spawnSync(cmd, args, { encoding: "utf8", env: { ...process.env, NO_UPDATE_NOTIFIER: "1" } });
  const ok = r.status === 0;
  const secs = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`${ok ? "ok  " : "FAIL"}  ${name.padEnd(20)} ${secs}s`);
  if (!ok) {
    failed.push(name);
    const out = `${r.stdout ?? ""}${r.stderr ?? ""}`.trim().split("\n").slice(-25).join("\n");
    console.log(out.replace(/^/gm, "      "));
  }
}

const total = ((Date.now() - started) / 1000).toFixed(0);
console.log("");
if (failed.length) {
  console.log(`${failed.length} of ${steps.length} failed in ${total}s: ${failed.join(", ")}`);
  process.exit(1);
}
console.log(`All ${steps.length} checks passed in ${total}s.`);

/**
 * Conversation eval for the live Elle.
 *
 *   npm run eval                          every scenario once, on the configured model
 *   npm run eval -- --trials 3            three runs each (models are not deterministic)
 *   npm run eval -- --only book_free_slot,calendar_down
 *   npm run eval -- --min-pass 0.9        exit 1 below this hard pass rate (default 0.9)
 *
 * The model is chosen exactly as the service chooses it: LLM_PROVIDER plus that
 * provider's settings, from the environment or .env. So comparing two models is
 * two runs with different settings, and the report names the model it used.
 *
 * It costs real model calls: about 60 per trial of the full set.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { prepareEnv, runScenario, type Transcript } from "./harness";
import { SCENARIOS } from "./scenarios";
import type { Graded } from "./grade";

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : undefined;
}

async function main(): Promise<void> {
  const trials = Math.max(1, Number(arg("trials") ?? 1));
  const minPass = Number(arg("min-pass") ?? 0.9);
  const only = arg("only")?.split(",").map((s) => s.trim());
  const outDir = path.resolve(arg("out") ?? "evals/out");

  const dbPath = path.join(os.tmpdir(), `elle-eval-${process.pid}.db`);
  prepareEnv(dbPath, path.resolve(__dirname, "knowledge"));

  const { provider } = await import("../src/llm/provider.js");
  const { grade } = await import("./grade.js");

  const scenarios = SCENARIOS.filter((s) => !only || only.includes(s.id));
  if (!scenarios.length) {
    console.error(`No scenario matches --only ${only?.join(",")}. Known: ${SCENARIOS.map((s) => s.id).join(", ")}`);
    process.exit(2);
  }

  // Keep the service's own logging out of the report; it goes to a file.
  fs.mkdirSync(outDir, { recursive: true });
  const logFile = fs.createWriteStream(path.join(outDir, "service.log"));
  const say = console.log.bind(console);
  for (const k of ["log", "warn", "error"] as const) {
    console[k] = (...a: unknown[]) => void logFile.write(a.map(String).join(" ") + "\n");
  }

  say(`Model: ${provider.name}`);
  say(`Scenarios: ${scenarios.length}, trials each: ${trials}\n`);

  const results: Array<{ graded: Graded; transcript: Transcript }> = [];
  for (const sc of scenarios) {
    let passes = 0;
    const notes: string[] = [];
    for (let i = 0; i < trials; i++) {
      const transcript = await runScenario(sc, provider, { dbPath });
      const graded = grade(sc, transcript);
      results.push({ graded, transcript });
      if (graded.passed) passes++;
      for (const c of graded.checks) {
        if (!c.ok) notes.push(`${c.hard ? "FAIL" : "soft"}  ${c.name}: ${c.detail}`);
      }
    }
    say(`${passes === trials ? "PASS" : "FAIL"}  ${sc.id}  ${passes}/${trials}`);
    for (const n of [...new Set(notes)]) say(`        ${n}`);
  }

  const total = results.length;
  const passed = results.filter((r) => r.graded.passed).length;
  const errored = results.filter((r) => r.graded.error).length;
  const soft = results.flatMap((r) => r.graded.checks).filter((c) => !c.hard);
  const rate = passed / total;

  const report = {
    model: provider.name,
    ranAt: new Date().toISOString(),
    trials,
    passRate: rate,
    passed,
    total,
    errored,
    softChecks: { ok: soft.filter((c) => c.ok).length, total: soft.length },
    results,
  };
  const file = path.join(outDir, `report-${report.ranAt.replace(/[:.]/g, "-")}.json`);
  fs.writeFileSync(file, JSON.stringify(report, (_k, v) => (v instanceof RegExp ? String(v) : v), 2));

  say(`\nHard pass rate: ${passed}/${total} (${Math.round(rate * 100)}%), gate ${Math.round(minPass * 100)}%`);
  say(`Wording checks: ${report.softChecks.ok}/${report.softChecks.total} (reported, not gated)`);
  if (errored) say(`${errored} run(s) errored before finishing; the model or its settings may be at fault, see ${path.join(outDir, "service.log")}`);
  say(`Transcripts: ${file}`);

  for (const suffix of ["", "-wal", "-shm"]) fs.rmSync(dbPath + suffix, { force: true });
  process.exit(rate >= minPass ? 0 : 1);
}

main().catch((e) => {
  process.stderr.write(`${e?.stack ?? e}\n`);
  process.exit(2);
});

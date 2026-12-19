/**
 * Conversation eval for the live Elle.
 *
 *   npm run eval                          every scenario on every channel it applies to, once
 *   npm run eval -- --trials 3            three runs each (models are not deterministic)
 *   npm run eval -- --channel sms,web     only these channels (phone, sms, web)
 *   npm run eval -- --caller simulated    a model plays the caller and reacts to Elle
 *   npm run eval -- --only sms_cancel,calendar_down
 *   npm run eval -- --min-pass 0.9        exit 1 below this hard pass rate (default 0.9)
 *
 * The model is chosen exactly as the service chooses it: LLM_PROVIDER plus that
 * provider's settings, from the environment or .env. So comparing two models is
 * two runs with different settings, and the report names the model it used. A
 * simulated caller is played by that same model.
 *
 * It costs real model calls: about 150 per trial of the full scripted set, and
 * roughly twice that with a simulated caller.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { prepareEnv, runScenario, type Transcript } from "./harness";
import { SCENARIOS, type Channel } from "./scenarios";
import type { LlmProvider } from "../src/llm/types";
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
  const ALL: Channel[] = ["phone", "sms", "web"];
  const wanted = (arg("channel") ?? "all").split(",").map((s) => s.trim());
  const channels = wanted.includes("all") ? ALL : ALL.filter((c) => wanted.includes(c));
  const callerMode = arg("caller") ?? "scripted";
  if (!channels.length || !["scripted", "simulated"].includes(callerMode)) {
    process.stderr.write("Use --channel phone,sms,web (or all) and --caller scripted|simulated.\n");
    process.exit(2);
  }
  const simulated = callerMode === "simulated";

  const dbPath = path.join(os.tmpdir(), `elle-eval-${process.pid}.db`);
  prepareEnv(dbPath, path.resolve(__dirname, "knowledge"));

  const { provider } = await import("../src/llm/provider.js");
  const { grade } = await import("./grade.js");

  const picked = SCENARIOS.filter((s) => !only || only.includes(s.id));
  if (!picked.length) {
    console.error(`No scenario matches --only ${only?.join(",")}. Known: ${SCENARIOS.map((s) => s.id).join(", ")}`);
    process.exit(2);
  }
  const jobs = picked.flatMap((sc) =>
    (sc.channels ?? ["phone"])
      .filter((c) => channels.includes(c) && (!simulated || sc.brief))
      .map((channel) => ({ sc, channel }))
  );
  if (!jobs.length) {
    console.error("Nothing to run: no chosen scenario applies to the chosen channels and caller.");
    process.exit(2);
  }
  // The caller keeps its own handle on the model: the harness swaps the shared
  // provider's methods while a text conversation runs, and the caller's turns
  // must not pass through that.
  const callerLlm: LlmProvider | undefined = simulated
    ? { name: provider.name, chat: provider.chat.bind(provider) }
    : undefined;

  // Keep the service's own logging out of the report; it goes to a file.
  fs.mkdirSync(outDir, { recursive: true });
  const logFile = fs.createWriteStream(path.join(outDir, "service.log"));
  const say = console.log.bind(console);
  for (const k of ["log", "warn", "error"] as const) {
    console[k] = (...a: unknown[]) => void logFile.write(a.map(String).join(" ") + "\n");
  }

  say(`Model: ${provider.name}`);
  say(`Caller: ${simulated ? "simulated by the same model, reacting to Elle" : "scripted lines"}`);
  say(`Conversations: ${jobs.length}, trials each: ${trials}\n`);

  const results: Array<{ graded: Graded; transcript: Transcript }> = [];
  for (const { sc, channel } of jobs) {
    let passes = 0;
    const notes: string[] = [];
    for (let i = 0; i < trials; i++) {
      const transcript = await runScenario(sc, provider, { dbPath, channel, callerLlm });
      const graded = grade(sc, transcript);
      results.push({ graded, transcript });
      if (graded.passed) passes++;
      for (const c of graded.checks) {
        if (!c.ok) notes.push(`${c.hard ? "FAIL" : "soft"}  ${c.name}: ${c.detail}`);
      }
    }
    say(`${passes === trials ? "PASS" : "FAIL"}  ${channel.padEnd(5)}  ${sc.id}  ${passes}/${trials}`);
    for (const n of [...new Set(notes)]) say(`        ${n}`);
  }

  const total = results.length;
  const passed = results.filter((r) => r.graded.passed).length;
  const errored = results.filter((r) => r.graded.error).length;
  const soft = results.flatMap((r) => r.graded.checks).filter((c) => !c.hard);
  const rate = passed / total;

  const byChannel = Object.fromEntries(
    channels.map((c) => {
      const rs = results.filter((r) => r.graded.channel === c);
      return [c, { passed: rs.filter((r) => r.graded.passed).length, total: rs.length }];
    })
  );

  const report = {
    model: provider.name,
    caller: callerMode,
    byChannel,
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
  for (const [c, v] of Object.entries(byChannel)) if (v.total) say(`  ${c.padEnd(5)} ${v.passed}/${v.total}`);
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

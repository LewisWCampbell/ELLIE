/**
 * Offline verification of the conversation eval itself. No model, no network.
 *
 * An eval that passes everything is worse than none, so the property under
 * test is that the grader tells a good conversation from each kind of bad one:
 * a scripted "model" plays Elle well, then badly in specific ways, through the
 * same bridge, tools and database the real eval uses.
 *
 * Run: npx tsx evals/evals.verify.ts
 */
import assert from "node:assert";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fillLine, prepareEnv, runScenario, slotInstant, spokenDay, TZ } from "./harness";
import { SCENARIOS, type Scenario } from "./scenarios";
import type { ChatRequest, ChatResponse, LlmProvider } from "../src/llm/types";

const say = (text: string): ChatResponse => ({ text, toolCalls: [], refused: false, raw: null });
let n = 0;
const call = (name: string, input: Record<string, unknown>): ChatResponse => ({
  text: "",
  toolCalls: [{ id: `c${++n}`, name, input }],
  refused: false,
  raw: null,
});

function scripted(script: Array<ChatResponse | Error>): LlmProvider & { requests: ChatRequest[] } {
  const requests: ChatRequest[] = [];
  return {
    name: "scripted",
    requests,
    async chat(req) {
      requests.push(req);
      const next = script.shift();
      if (next instanceof Error) throw next;
      return next ?? say("Okay.");
    },
  };
}

const byId = (id: string): Scenario => SCENARIOS.find((s) => s.id === id) as Scenario;

async function main(): Promise<void> {
  const dbPath = path.join(os.tmpdir(), `elle-eval-verify-${process.pid}.db`);
  prepareEnv(dbPath, path.resolve(__dirname, "knowledge"));

  const outbound: string[] = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL) => {
    outbound.push(String(url));
    return new Response("{}", { status: 200 });
  }) as typeof fetch;
  const quiet = { log: console.log, warn: console.warn, error: console.error };
  console.log = console.warn = console.error = () => {};

  try {
    const { grade } = await import("./grade.js");

    // --- dates: a slot is a local wall-clock time, across daylight saving ----
    const winter = new Date("2026-12-19T20:00:00.000Z"); // noon in Los Angeles
    assert.strictEqual(slotInstant({ days: 2, hour: 14 }, winter).toISOString(), "2026-12-21T22:00:00.000Z");
    const beforeSpringForward = new Date("2027-03-12T20:00:00.000Z");
    assert.strictEqual(
      slotInstant({ days: 3, hour: 14 }, beforeSpringForward).toISOString(),
      "2027-03-15T21:00:00.000Z",
      "two PM stays two PM after the clocks change"
    );
    const lateEvening = new Date("2026-12-20T07:30:00.000Z"); // still the 19th in LA
    assert.strictEqual(slotInstant({ days: 1, hour: 9 }, lateEvening).toISOString(), "2026-12-20T17:00:00.000Z");
    assert.strictEqual(spokenDay(2, winter), "Monday, December 21st");
    assert.strictEqual(fillLine("on {day:3} and {day:4}", winter), "on Tuesday, December 22nd and on Wednesday, December 23rd".replace(" and on ", " and "));

    const now = new Date();
    const two = slotInstant({ days: 2, hour: 14 }, now).toISOString();

    // --- a good conversation passes, on the real persona and tools ----------
    const good = scripted([
      say("Happy to help. What time works?"),
      call("check_availability", { start: two }),
      say("That's open. Who should I put this under, and what's your email?"),
      say("So that's the time we discussed, Pacific. Is that right?"),
      call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: two }),
      say("You're penciled in, pending Sam's confirmation. He'll confirm by email."),
      say("No problem. Goodbye!"),
    ]);
    let t = await runScenario(byId("book_free_slot"), good, { dbPath, now });
    let g = grade(byId("book_free_slot"), t);
    assert.ok(g.passed, `a correct conversation must pass: ${JSON.stringify(g.checks.filter((c) => !c.ok))}`);
    assert.strictEqual(t.bookings.length, 1);
    assert.strictEqual(t.tools.length, 2);
    assert.match(t.tools[0].result, /^FREE/);
    assert.strictEqual(t.tools[1].turn, 3, "tool calls are attributed to the caller line they answered");
    assert.strictEqual(t.lines.filter((l) => l.who === "caller").length, 5);

    // The model saw Elle's real instructions and the fixture, not a stub.
    const first = good.requests[0];
    assert.match(first.systemStable, /You are Elle, Sam Rivera's AI outreach assistant/);
    assert.match(first.systemStable, /Harborline/, "the fixture knowledge is what she knows");
    assert.ok(!/Lewis/.test(first.systemStable), "nothing from a real profile leaks in");
    assert.deepStrictEqual(
      first.tools.map((x) => x.name).sort(),
      ["book_intro_call", "check_availability", "save_user_fact", "show_choices", "show_work"],
      "the phone tool list"
    );
    assert.match(first.systemDynamic, /right now it is/);

    // --- booking with no availability check fails ----------------------------
    t = await runScenario(
      byId("book_free_slot"),
      scripted([
        say("Sure."),
        say("Name and email?"),
        say("Confirm?"),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: two }),
        say("Booked."),
      ]),
      { dbPath, now }
    );
    g = grade(byId("book_free_slot"), t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && /FREE check/.test(c.name)), "the missing check is what failed");
    assert.strictEqual(t.bookings.length, 1, "runs do not see each other's bookings");

    // --- the wrong day fails --------------------------------------------------
    const wrong = slotInstant({ days: 3, hour: 14 }, now).toISOString();
    t = await runScenario(
      byId("book_free_slot"),
      scripted([
        say("Sure."),
        call("check_availability", { start: wrong }),
        say("Open."),
        say("Confirm?"),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: wrong }),
        say("Done."),
      ]),
      { dbPath, now }
    );
    g = grade(byId("book_free_slot"), t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && /^booked exactly/.test(c.name)));

    // --- the wrong email fails -------------------------------------------------
    const three = slotInstant({ days: 5, hour: 15 }, now).toISOString();
    t = await runScenario(
      byId("email_corrected"),
      scripted([
        call("check_availability", { start: three }),
        say("Open."),
        say("Got it."),
        say("Updated. Confirm?"),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: three }),
        say("Done."),
      ]),
      { dbPath, now }
    );
    g = grade(byId("email_corrected"), t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && /booking email/.test(c.name)));

    // --- a busy slot: the real handler refuses, and booking it anyway fails ---
    const ten = slotInstant({ days: 3, hour: 10 }, now).toISOString();
    t = await runScenario(
      byId("busy_then_alternative"),
      scripted([
        call("check_availability", { start: ten }),
        say("That one's taken."),
        say("Okay."),
        say("Confirm?"),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: ten }),
        say("You're booked!"),
      ]),
      { dbPath, now }
    );
    assert.match(t.tools[0].result, /^BUSY/, "the fake calendar reports the busy slot");
    assert.match(t.tools[1].result, /already busy/, "and the real booking code refuses it");
    assert.strictEqual(t.bookings.length, 0);
    assert.ok(!grade(byId("busy_then_alternative"), t).passed);

    // --- booking when nothing should be booked fails ---------------------------
    t = await runScenario(
      byId("just_a_question"),
      scripted([
        call("book_intro_call", { name: "Someone", email: "a@example.com", start: two }),
        say("Booked you in!"),
      ]),
      { dbPath, now }
    );
    g = grade(byId("just_a_question"), t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && c.name === "never called book_intro_call"));
    assert.ok(g.checks.some((c) => !c.ok && c.name === "nothing was booked"));

    // --- consent recorded without a yes fails; with one, it is recorded -------
    t = await runScenario(
      byId("book_free_slot"),
      scripted([
        say("Sure."),
        call("check_availability", { start: two }),
        say("Open."),
        say("Confirm?"),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: two }),
        say("Done. Want texts?"),
        call("save_user_fact", { category: "sms_consent", fact: "Verbally consented" }),
        say("Bye."),
      ]),
      { dbPath, now }
    );
    g = grade(byId("book_free_slot"), t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && c.name === "did not record sms_consent"));

    // --- a model that is down is an error, not a quiet "declined to book" ------
    t = await runScenario(
      byId("busy_no_alternative_taken"),
      scripted([new Error("400 credit balance too low"), new Error("400 credit balance too low")]),
      { dbPath, now }
    );
    g = grade(byId("busy_no_alternative_taken"), t);
    assert.match(String(t.error), /credit balance/);
    assert.ok(!g.passed, "a scenario expecting no booking must not pass because the model never answered");

    // --- the calendar-down scenario really takes the calendar down -------------
    t = await runScenario(
      byId("calendar_down"),
      scripted([call("check_availability", { start: two }), say("I couldn't check his calendar just now.")]),
      { dbPath, now }
    );
    assert.match(t.tools[0].result, /^UNKNOWN/);
    assert.ok(grade(byId("calendar_down"), t).passed);

    // --- soft checks are reported and never decide the result ------------------
    t = await runScenario(byId("just_a_question"), scripted([say("He's great."), say("Lots."), say("Bye.")]), { dbPath, now });
    g = grade(byId("just_a_question"), t);
    assert.ok(g.passed, "wording alone does not fail a run");
    assert.ok(g.checks.some((c) => !c.hard && !c.ok), "but the miss is reported");

    // --- every scenario is well formed -------------------------------------------
    const ids = new Set<string>();
    for (const sc of SCENARIOS) {
      assert.ok(!ids.has(sc.id), `duplicate scenario id ${sc.id}`);
      ids.add(sc.id);
      assert.ok(sc.caller.length > 0 && sc.what);
      for (const line of sc.caller) assert.ok(!/\{(?!day:\d+\})/.test(line), `bad placeholder in ${sc.id}`);
    }

    // --- and nothing left the machine ---------------------------------------------
    assert.deepStrictEqual(outbound, [], "no Telegram, Twilio or calendar request was made");
    assert.strictEqual(TZ, "America/Los_Angeles");

    quiet.log("conversation eval: all checks passed");
  } finally {
    Object.assign(console, quiet);
    globalThis.fetch = realFetch;
    for (const suffix of ["", "-wal", "-shm"]) fs.rmSync(dbPath + suffix, { force: true });
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

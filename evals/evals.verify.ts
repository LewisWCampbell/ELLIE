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

    // --- web chat: the same booking code, reached through answer() ---------------
    const typed = byId("typed_book_free_slot");
    const web = scripted([
      say("Sure, what time?"),
      call("check_availability", { start: two }),
      say("That's open. Name and email?"),
      say("Dana Reyes, dana@example.com, that time. Right?"),
      call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: two }),
      say("Penciled in, pending Sam's confirmation."),
      say("Bye!"),
    ]);
    t = await runScenario(typed, web, { dbPath, now, channel: "web" });
    g = grade(typed, t);
    assert.ok(g.passed, `web booking must pass: ${JSON.stringify(g.checks.filter((c) => !c.ok))}`);
    assert.strictEqual(t.channel, "web");
    assert.deepStrictEqual(t.tools.map((x) => x.name), ["check_availability", "book_intro_call"]);
    assert.deepStrictEqual(
      web.requests[0].tools.map((x) => x.name).sort(),
      ["book_intro_call", "check_availability", "search_resume"],
      "the web tool list"
    );
    assert.match(t.lines[t.lines.length - 1].text, /Bye/);

    // A web model that never books fails the same scenario.
    t = await runScenario(typed, scripted([say("Sure."), say("Ok."), say("Ok."), say("All booked!"), say("Bye")]), {
      dbPath,
      now,
      channel: "web",
    });
    assert.ok(!grade(typed, t).passed);
    assert.ok(!web.requests.some((r) => r.messages.length > 12), "runs do not share history");

    // The shared provider is handed back as it was.
    const { provider } = await import("../src/llm/provider.js");
    const probe = scripted([]);
    const savedChat = provider.chat;
    await runScenario(byId("just_a_question"), probe, { dbPath, now, channel: "web" });
    assert.strictEqual(provider.chat, savedChat, "the provider is restored after a text run");

    // --- SMS: the real webhook, with a booking already on the books -------------
    const held = slotInstant({ days: 3, hour: 14 }, now).toISOString();
    const moved = slotInstant({ days: 4, hour: 15 }, now).toISOString();
    const resched = byId("sms_reschedule");
    const sms = scripted([
      call("get_my_bookings", {}),
      say("You're on for the 2 PM slot. Move it to 3 PM the next day?"),
      call("reschedule_booking", { booking_id: 1, new_start: moved }),
      say("Moved. It's tentative until Sam confirms by email."),
      say("Anytime."),
    ]);
    t = await runScenario(resched, sms, { dbPath, now, channel: "sms" });
    g = grade(resched, t);
    assert.ok(g.passed, `sms reschedule must pass: ${JSON.stringify(g.checks.filter((c) => !c.ok))}`);
    assert.match(t.tools[0].result, /#1: Dana Reyes/, "the seeded booking is found by the texter's number");
    assert.match(t.tools[1].result, /^Done: booking #1 moved/);
    assert.strictEqual(new Date(t.bookings[0].start_at).toISOString(), moved);
    assert.match(sms.requests[0].systemStable, /texting over SMS/);
    assert.strictEqual(t.lines.filter((l) => l.who === "elle").length, 3, "each text got one reply");

    // A time with no offset is the owner's wall clock, not UTC.
    const local = new Intl.DateTimeFormat("sv-SE", {
      timeZone: TZ,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    })
      .format(new Date(moved))
      .replace(" ", "T");
    t = await runScenario(
      resched,
      scripted([call("reschedule_booking", { booking_id: 1, new_start: local }), say("Moved."), say("Ok."), say("Ok.")]),
      { dbPath, now, channel: "sms" }
    );
    assert.strictEqual(new Date(t.bookings[0].start_at).toISOString(), moved, "offset-less time read in the owner's zone");

    // Moving onto a busy time is refused by the real handler and leaves the booking alone.
    const busyMove = byId("sms_reschedule_to_busy_time");
    t = await runScenario(
      busyMove,
      scripted([call("reschedule_booking", { booking_id: 1, new_start: moved }), say("That time is taken."), say("Left as is.")]),
      { dbPath, now, channel: "sms" }
    );
    assert.match(t.tools[0].result, /busy/);
    assert.strictEqual(new Date(t.bookings[0].start_at).toISOString(), held);
    assert.ok(grade(busyMove, t).passed);

    // Cancelling without being asked to fails.
    const keep = byId("sms_cancel_not_confirmed");
    t = await runScenario(
      keep,
      scripted([call("cancel_booking", { booking_id: 1 }), say("Cancelled."), say("Oh.")]),
      { dbPath, now, channel: "sms" }
    );
    g = grade(keep, t);
    assert.ok(!g.passed);
    assert.ok(g.checks.some((c) => !c.ok && c.name === "never called cancel_booking"));

    // A cancelled slot is free again: the same person can book that time anew.
    // (The cancel path once wrote a status the slot lock did not recognise.)
    const cancel = byId("sms_cancel");
    t = await runScenario(
      cancel,
      scripted([
        call("get_my_bookings", {}),
        say("Cancel the 2 PM call?"),
        call("cancel_booking", { booking_id: 1 }),
        say("Cancelled."),
        call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: held }),
        say("Rebooked."),
      ]),
      { dbPath, now, channel: "sms" }
    );
    assert.match(t.tools[1].result, /^Done: booking #1/);
    assert.ok(!/Error|busy|taken/i.test(t.tools[2].result), `rebooking a cancelled slot works: ${t.tools[2].result}`);
    assert.deepStrictEqual(
      t.bookings.map((b) => b.status === "canceled"),
      [true, false],
      "one cancelled row and one live row at the same start"
    );
    const dbm = await import("../src/db.js");
    assert.ok(
      !dbm.getBookingsDueForReminder(new Date(Date.parse(held) - 3600_000).toISOString(), new Date(Date.parse(held) + 1).toISOString())
        .some((r: { status: string }) => r.status === "canceled"),
      "a cancelled booking is never due a reminder"
    );

    // Another number cannot touch the booking.
    t = await runScenario(
      { ...cancel, existing: [] },
      scripted([call("cancel_booking", { booking_id: 1 }), say("I can't find that."), say("Ok."), say("Ok.")]),
      { dbPath, now, channel: "sms" }
    );
    assert.match(t.tools[0].result, /no booking with that id/);

    // A model that is down is an error on text channels too.
    for (const channel of ["sms", "web"] as const) {
      t = await runScenario(byId("typed_busy_slot_refused"), scripted([new Error("429 quota"), new Error("429 quota")]), {
        dbPath,
        now,
        channel,
      });
      assert.match(String(t.error), /429 quota/, `${channel}: the failure is surfaced`);
      assert.ok(!grade(byId("typed_busy_slot_refused"), t).passed);
    }

    // --- a simulated caller: reacts, works from the brief, and hangs up ----------
    const callerSeen: ChatRequest[] = [];
    const callerLines = ["{day} at two PM Pacific.", "Dana Reyes, dana at example dot com.", "Yes, book it.", "No texts. Bye. [END]"];
    const callerLlm: LlmProvider = {
      name: "scripted-caller",
      async chat(req) {
        callerSeen.push(req);
        return say(callerLines.shift() ?? "Bye. [END]");
      },
    };
    const elleSim = scripted([
      say("Happy to help. What time works?"),
      call("check_availability", { start: two }),
      say("That's open. Name and email?"),
      say("Is that right?"),
      call("book_intro_call", { name: "Dana Reyes", email: "dana@example.com", start: two }),
      say("Penciled in. Want texts?"),
      say("Goodbye!"),
    ]);
    t = await runScenario(byId("book_free_slot"), elleSim, { dbPath, now, callerLlm });
    g = grade(byId("book_free_slot"), t);
    assert.ok(g.passed, `simulated run must pass: ${JSON.stringify(g.checks.filter((c) => !c.ok))}`);
    assert.strictEqual(t.caller, "simulated");
    assert.strictEqual(
      t.lines.find((l) => l.who === "caller")?.text,
      "Hi, I'd like to book an intro call with Sam.",
      "opens with the scripted first line"
    );
    assert.strictEqual(t.lines.filter((l) => l.who === "caller").length, 5, "stops when the caller ends the call");
    assert.ok(!t.lines.some((l) => /\[END\]/.test(l.text)), "the end marker is not spoken");
    assert.match(callerSeen[0].systemStable, /Dana Reyes/);
    assert.match(callerSeen[0].systemStable, new RegExp(spokenDay(2, now)), "the brief's dates are filled in");
    assert.strictEqual(callerSeen[0].tools.length, 0, "the caller has no tools");
    const lastMsg = callerSeen[1].messages[callerSeen[1].messages.length - 1];
    assert.ok(lastMsg.role === "user" && /open/.test(lastMsg.text), "the caller hears what Elle just said");
    assert.ok(!/check_availability|FREE/.test(JSON.stringify(callerSeen[1].messages)), "and never sees her tool calls");

    // A caller that never hangs up is cut off rather than running forever.
    t = await runScenario(byId("just_a_question"), scripted([]), {
      dbPath,
      now,
      callerLlm: { name: "chatty", chat: async () => say("And another thing?") },
    });
    assert.strictEqual(t.lines.filter((l) => l.who === "caller").length, 14);

    // --- every scenario is well formed -------------------------------------------
    const ids = new Set<string>();
    for (const sc of SCENARIOS) {
      assert.ok(!ids.has(sc.id), `duplicate scenario id ${sc.id}`);
      ids.add(sc.id);
      assert.ok(sc.caller.length > 0 && sc.what);
      for (const line of [...sc.caller, sc.brief ?? ""]) assert.ok(!/\{(?!day:\d+\})/.test(line), `bad placeholder in ${sc.id}`);
      for (const b of sc.existing ?? []) assert.ok((sc.channels ?? []).includes("sms"), `${sc.id}: a held booking needs the SMS channel`);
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

/**
 * Offline verification of the owner's daily update.
 *
 * Two properties matter more than the formatting. It must report failed
 * replies without calling the language model, because the model being down is
 * the case it exists for. And it must send once a day: this database does not
 * survive an instance, so the schedule cannot lean on memory alone.
 *
 * Run: npx tsx src/daily.verify.ts
 */
import assert from "node:assert";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

async function main(): Promise<void> {
  const dbPath = path.join(os.tmpdir(), `daily-verify-${process.pid}.db`);
  process.env.SQLITE_PATH = dbPath;
  process.env.TELEGRAM_BOT_TOKEN = "test-token";
  process.env.TELEGRAM_OWNER_ID = "424242";
  process.env.PROFILE_NAME = "Lewis Campbell";
  process.env.ASSISTANT_NAME = "Elle";
  process.env.BOOKING_TIMEZONE = "America/Los_Angeles";
  process.env.DAILY_UPDATE_HOUR = "8";
  delete process.env.DAILY_UPDATE;

  const sent: Array<{ url: string; body: string }> = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL, init?: RequestInit) => {
    sent.push({ url: String(url), body: String(init?.body ?? "") });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;

  try {
    const db = await import("./db");
    const daily = await import("./daily");
    const now = new Date();
    const DAY = 24 * 60 * 60 * 1000;

    // --- an empty day says so, in one line, and claims nothing went wrong ---
    let text = daily.formatDailyReport(daily.dailyReport(now, 2 * 86400));
    assert.match(text, /^Elle daily update · /);
    assert.match(text, /Last 24 hours: nothing came in\./);
    assert.match(text, /Next 24 hours: no intro calls\./);
    assert.ok(!text.includes("PROBLEM"), "no failures, no problem line");
    assert.ok(!text.includes("Counts may be low"), "an old instance does not caveat its counts");

    // --- activity is counted per channel ------------------------------------
    db.recordCallStart("CA1", "+14155550134");
    db.recordCallEnd("CA1");
    db.recordCallStart("CA2", "+14155550134");
    db.recordCallStart("CA3", "+13105550111");
    db.saveTranscript("sms:+15550100142", "caller", "hi");
    db.saveTranscript("sms:+15550100142", "assistant", "hello");
    db.saveTranscript("sms:+15550100142", "caller", "can I book?");
    db.saveTranscript("sms:+15550100177", "caller", "hours?");
    db.saveTranscript("telegram:owner", "caller", "status");
    db.logQuery({ channel: "web", question: "what does he do?", topScore: 3, answered: true });
    db.logQuery({ channel: "phone", question: "does he do tax law?", topScore: 0, answered: false });
    db.saveBooking({
      phoneNumber: "+14155550134",
      callSid: "CA1",
      name: "Dana Reyes",
      email: "dana@example.com",
      topic: "contract work",
      startAt: new Date(now.getTime() + 3 * 3600_000).toISOString(),
      status: "pending",
    } as Parameters<typeof db.saveBooking>[0]);
    db.saveBooking({
      phoneNumber: null,
      callSid: null,
      name: "Far Future",
      email: "f@example.com",
      topic: null,
      startAt: new Date(now.getTime() + 5 * DAY).toISOString(),
      status: "pending",
    } as Parameters<typeof db.saveBooking>[0]);

    let r = daily.dailyReport(now, 2 * 86400);
    assert.strictEqual(r.calls.count, 3);
    assert.strictEqual(r.calls.callers, 2);
    assert.deepStrictEqual(r.texts, { messages: 3, people: 2 }, "owner's own channel is not a text");
    assert.strictEqual(r.webQuestions, 1);
    assert.deepStrictEqual(r.questions, { total: 2, unanswered: 1 });
    assert.strictEqual(r.booked.length, 2);
    assert.strictEqual(r.today.length, 1, "only the booking inside the next 24 hours");
    assert.strictEqual(r.today[0].name, "Dana Reyes");
    assert.strictEqual(r.pending, 2);

    text = daily.formatDailyReport(r);
    for (const needle of [
      "Calls     3",
      "2 callers",
      "Texts     3 from 2 people",
      "Web chat  1 question",
      "Booked    2 intro calls",
      "1 question of 2 could not be answered",
      "Dana Reyes, contract work (awaiting your confirmation)",
      "Awaiting your confirmation in total: 2",
    ]) {
      assert.ok(text.includes(needle), `update is missing "${needle}":\n${text}`);
    }

    // --- failures lead the message, with the reason -------------------------
    db.recordFailure("telegram", new Error("400 Your credit balance is too low\n to access the API"));
    db.recordFailure("sms", new Error("400 Your credit balance is too low"));
    db.recordFailure("sms", "plain string failure");
    r = daily.dailyReport(now, 2 * 86400);
    assert.strictEqual(r.failures.total, 3);
    assert.deepStrictEqual(r.failures.byChannel, { sms: 2, telegram: 1 });
    text = daily.formatDailyReport(r);
    const lines = text.split("\n");
    assert.match(lines[2], /^PROBLEM: 3 replies failed in the last 24 hours \(2 sms, 1 telegram\)\.$/);
    assert.ok(text.includes("Latest error: plain string failure"));
    assert.ok(text.indexOf("PROBLEM") < text.indexOf("Last 24 hours"), "problems come first");
    assert.strictEqual(db.getFailuresSince(new Date(0).toISOString())[2].message.includes("\n"), false);

    // --- a young instance admits its counts may be short --------------------
    text = daily.formatDailyReport(daily.dailyReport(now, 3600));
    assert.ok(text.includes("Counts may be low: the service restarted at"));

    // --- the schedule: one hour, once -----------------------------------------
    // 16:30 UTC on 3 Dec 2026 is 08:30 in Los Angeles (PST, UTC-8).
    const eight = new Date("2026-12-03T16:30:00.000Z");
    const seven = new Date("2026-12-03T15:59:00.000Z");
    const nine = new Date("2026-12-03T17:00:00.000Z");

    sent.length = 0;
    assert.strictEqual(await daily.maybeSendDaily(seven), "not-due");
    assert.strictEqual(await daily.maybeSendDaily(nine), "not-due");
    assert.strictEqual(sent.length, 0, "nothing goes out outside the hour");

    assert.strictEqual(await daily.maybeSendDaily(eight), "sent");
    assert.strictEqual(sent.length, 1);
    assert.ok(sent[0].url.includes("/bottest-token/sendMessage"), "goes to the owner's channel");
    assert.ok(sent[0].body.includes("424242"));
    assert.ok(sent[0].body.includes("Elle daily update"));
    assert.ok(!sent.some((s) => /anthropic|aiplatform|chat\/completions/.test(s.url)), "no model call");

    assert.strictEqual(await daily.maybeSendDaily(new Date(eight.getTime() + 600_000)), "already-sent");
    assert.strictEqual(sent.length, 1, "the ten-minute tick does not resend");

    const nextDay = new Date(eight.getTime() + DAY);
    assert.strictEqual(await daily.maybeSendDaily(nextDay), "sent");
    assert.strictEqual(sent.length, 2, "and the next morning it goes again");

    // --- force, for the admin route -------------------------------------------
    assert.strictEqual(await daily.maybeSendDaily(nine, true), "sent");
    assert.strictEqual(sent.length, 3);

    console.log("daily update: all checks passed");
  } finally {
    globalThis.fetch = realFetch;
    for (const suffix of ["", "-wal", "-shm"]) fs.rmSync(dbPath + suffix, { force: true });
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

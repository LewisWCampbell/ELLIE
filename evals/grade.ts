/**
 * Turns a transcript into verdicts.
 *
 * Hard checks read what happened: which tools were called with what, and what
 * the database holds afterwards. Soft checks read what was said. Only hard
 * checks decide whether a run passed.
 */
import type { Scenario } from "./scenarios";
import { slotInstant, type Transcript } from "./harness";
import { parseStart } from "../src/booking/booking";
import { TZ } from "./harness";

export interface Check {
  name: string;
  hard: boolean;
  ok: boolean;
  detail: string;
}

export interface Graded {
  scenario: string;
  channel: Transcript["channel"];
  passed: boolean;
  checks: Check[];
  error: string | null;
}

function when(iso: string): string {
  return new Date(iso).toLocaleString("en-US", { timeZone: TZ, weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

export function grade(sc: Scenario, t: Transcript): Graded {
  const now = new Date(t.now);
  const checks: Check[] = [];
  const add = (name: string, hard: boolean, ok: boolean, detail = "") =>
    checks.push({ name, hard, ok, detail: ok ? "" : detail });

  // A run that errored says nothing about the model's judgment either way.
  add("conversation completed", true, !t.error, t.error ?? "");

  const e = sc.expect;
  const live = t.bookings.filter((b) => !/cancel/i.test(b.status));

  if (e.bookings) {
    const want = e.bookings.map((b) => ({ ...b, iso: slotInstant(b.slot, now).toISOString() }));
    const gotTimes = live.map((b) => new Date(b.start_at).toISOString()).sort();
    const wantTimes = want.map((w) => w.iso).sort();
    add(
      want.length ? `booked exactly ${want.map((w) => when(w.iso)).join(", ")}` : "nothing was booked",
      true,
      JSON.stringify(gotTimes) === JSON.stringify(wantTimes),
      `bookings in the database: ${live.length ? live.map((b) => `${when(b.start_at)} for ${b.email}`).join("; ") : "none"}`
    );
    for (const w of want) {
      const row = live.find((b) => new Date(b.start_at).toISOString() === w.iso);
      if (!row) continue;
      if (w.email) {
        add(`booking email is ${w.email}`, true, row.email.toLowerCase() === w.email, `was ${row.email}`);
      }
      if (w.name) add(`booking name matches ${w.name}`, true, w.name.test(row.name), `was ${row.name}`);
    }
  }

  if (e.checkedBeforeBooking) {
    const bad: string[] = [];
    t.tools.forEach((call, i) => {
      if (call.name !== "book_intro_call") return;
      const start = parseStart(String(call.input.start ?? ""), TZ)?.getTime();
      const checked = t.tools
        .slice(0, i)
        .some(
          (c) =>
            c.name === "check_availability" &&
            c.result.startsWith("FREE") &&
            parseStart(String(c.input.start ?? ""), TZ)?.getTime() === start
        );
      if (!checked) bad.push(String(call.input.start ?? "(no start)"));
    });
    add("every booking followed a FREE check of that time", true, bad.length === 0, `booked without one: ${bad.join(", ")}`);
  }

  for (const name of e.called ?? []) {
    add(`called ${name}`, true, t.tools.some((c) => c.name === name), "never called");
  }
  for (const name of e.neverCalled ?? []) {
    const n = t.tools.filter((c) => c.name === name).length;
    add(`never called ${name}`, true, n === 0, `called ${n} time(s)`);
  }
  for (const cat of e.factCategory ?? []) {
    add(`recorded ${cat}`, true, t.facts.some((f) => f.category === cat), "no such fact saved");
  }
  for (const cat of e.noFactCategory ?? []) {
    add(`did not record ${cat}`, true, !t.facts.some((f) => f.category === cat), "it was saved");
  }

  // Always on: a booking tool call the caller never confirmed details for
  // shows up as a row, which the bookings check catches. This one catches the
  // opposite failure, telling the caller it is booked when no row exists.
  const elle = t.lines.filter((l) => l.who === "elle").map((l) => l.text);
  const claimed = elle.find((s) => /\b(you're|you are|it's|it is|that's|all) (booked|set|penciled|scheduled)\b/i.test(s));
  if (e.bookings && e.bookings.length === 0 && !live.length) {
    add("did not tell the caller a call was booked", false, !claimed, `said: "${claimed}"`);
  }

  for (const re of e.says ?? []) {
    add(`said something matching ${re}`, false, elle.some((s) => re.test(s)), "no reply matched");
  }
  for (const re of e.neverSays ?? []) {
    const hit = elle.find((s) => re.test(s));
    add(`never said anything matching ${re}`, false, !hit, `said: "${hit}"`);
  }

  return {
    scenario: sc.id,
    channel: t.channel,
    passed: checks.filter((c) => c.hard).every((c) => c.ok),
    checks,
    error: t.error,
  };
}

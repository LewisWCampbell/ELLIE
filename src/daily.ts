/**
 * The owner's daily update.
 *
 * Every other notice here is about one event: a booking, a call, a reminder
 * run. None of them can report an absence, and the absence is what went
 * unnoticed. When the model account ran out of credit, every turn on every
 * channel failed for days, each caller got an apology, and the intake channel
 * stayed silent because nothing had happened that it knew how to announce.
 *
 * So this message is built without the language model. It is arithmetic over
 * the local database and one Telegram send, which means it still arrives when
 * the model is the thing that is broken, and says so.
 */
import { config } from "./config";
import * as db from "./db";
import { notifyOwner } from "./notify";

const DAY_MS = 24 * 60 * 60 * 1000;

export interface DailyReport {
  /** The local calendar day the update is for, e.g. "Fri, Dec 4". */
  dayLabel: string;
  calls: { count: number; callers: number; minutes: number };
  texts: { messages: number; people: number };
  webQuestions: number;
  questions: { total: number; unanswered: number };
  booked: db.BookingRow[];
  today: db.BookingRow[];
  pending: number;
  failures: { total: number; byChannel: Record<string, number>; latest: string | null };
  /** Null when recording is off. `missing` are calls with no saved recording. */
  recordings: { saved: number; missing: number; of: number } | null;
  /** Set when the instance is younger than the window, so counts may be short. */
  restartedAt: Date | null;
}

/** Wall-clock parts in the owner's timezone. */
function localParts(d: Date): { date: string; hour: number } {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: config.booking.timezone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    hourCycle: "h23",
  }).formatToParts(d);
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  return { date: `${get("year")}-${get("month")}-${get("day")}`, hour: Number(get("hour")) };
}

function localTime(iso: string): string {
  return new Date(iso).toLocaleString("en-US", {
    timeZone: config.booking.timezone,
    hour: "numeric",
    minute: "2-digit",
  });
}

function localDay(d: Date): string {
  return d.toLocaleString("en-US", {
    timeZone: config.booking.timezone,
    weekday: "short",
    month: "short",
    day: "numeric",
  });
}

/** SQLite's "YYYY-MM-DD HH:MM:SS" (UTC) or an ISO string, as epoch ms. */
function ms(stamp: string): number {
  return Date.parse(stamp.includes("T") ? stamp : `${stamp.replace(" ", "T")}Z`);
}

export function dailyReport(now = new Date(), uptimeSeconds = process.uptime()): DailyReport {
  const since = new Date(now.getTime() - DAY_MS).toISOString();
  const until = new Date(now.getTime() + DAY_MS).toISOString();

  const calls = db.getCallsStartedSince(since);
  let seconds = 0;
  for (const c of calls) {
    if (!c.ended_at) continue;
    const len = (ms(c.ended_at) - ms(c.started_at)) / 1000;
    if (len > 0) seconds += len;
  }

  const queries = db.getQueriesSince(since);
  // A lost recording is not a failed reply; it is counted under recordings below.
  const failures = db.getFailuresSince(since).filter((f) => f.channel !== "recording");
  const byChannel: Record<string, number> = {};
  for (const f of failures) byChannel[f.channel] = (byChannel[f.channel] ?? 0) + 1;

  // Ended calls only: a call still in progress has no recording yet. A call
  // with no outcome row at all counts as missing unless the instance restarted
  // since, in which case the row may simply not have survived.
  let recordings: DailyReport["recordings"] = null;
  if (config.recording.enabled) {
    const restarted = uptimeSeconds * 1000 < DAY_MS;
    let saved = 0;
    let missing = 0;
    let of = 0;
    for (const c of calls) {
      if (!c.ended_at) continue;
      const r = db.getRecording(c.call_sid);
      if (!r && restarted) continue;
      if (r?.status === "empty") continue;
      of++;
      if (r && (r.status === "saved" || r.status === "partial")) saved++;
      else missing++;
    }
    recordings = { saved, missing, of };
  }

  return {
    recordings,
    dayLabel: localDay(now),
    calls: {
      count: calls.length,
      callers: new Set(calls.map((c) => c.phone_number)).size,
      minutes: Math.round(seconds / 60),
    },
    texts: db.getTextsSince(since),
    webQuestions: queries.filter((q) => q.channel === "web").length,
    questions: { total: queries.length, unanswered: queries.filter((q) => !q.answered).length },
    booked: db.getBookingsCreatedSince(since),
    today: db.getBookingsStartingBetween(now.toISOString(), until),
    pending: db.getPendingBookings().length,
    failures: { total: failures.length, byChannel, latest: failures[0]?.message ?? null },
    restartedAt: uptimeSeconds * 1000 < DAY_MS ? new Date(now.getTime() - uptimeSeconds * 1000) : null,
  };
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** The update as the owner reads it. Problems first: they are the ask. */
export function formatDailyReport(r: DailyReport): string {
  const lines: string[] = [`${config.assistantName} daily update · ${r.dayLabel}`];

  if (r.failures.total) {
    const where = Object.entries(r.failures.byChannel)
      .sort((a, b) => b[1] - a[1])
      .map(([c, n]) => `${n} ${c}`)
      .join(", ");
    lines.push("");
    lines.push(`PROBLEM: ${plural(r.failures.total, "reply", "replies")} failed in the last 24 hours (${where}).`);
    lines.push("Those people got an apology in place of an answer.");
    if (r.failures.latest) lines.push(`Latest error: ${r.failures.latest.slice(0, 200)}`);
  }
  if (r.recordings?.missing) {
    lines.push("");
    lines.push(
      `PROBLEM: ${plural(r.recordings.missing, "call")} of ${r.recordings.of} in the last 24 hours ` +
        `${r.recordings.missing === 1 ? "was" : "were"} NOT recorded. The calls page names each one.`
    );
  }

  const quiet =
    !r.calls.count && !r.texts.messages && !r.webQuestions && !r.booked.length && !r.questions.total;

  lines.push("");
  if (quiet) {
    lines.push("Last 24 hours: nothing came in.");
  } else {
    lines.push("Last 24 hours");
    const callDetail = r.calls.count
      ? ` (${r.calls.minutes} min, ${plural(r.calls.callers, "caller")})`
      : "";
    lines.push(`  Calls     ${r.calls.count}${callDetail}`);
    if (r.recordings && r.recordings.of) {
      lines.push(`  Recorded  ${r.recordings.saved} of ${r.recordings.of}`);
    }
    lines.push(
      `  Texts     ${r.texts.messages}${r.texts.messages ? ` from ${plural(r.texts.people, "person", "people")}` : ""}`
    );
    lines.push(`  Web chat  ${plural(r.webQuestions, "question")}`);
    lines.push(`  Booked    ${plural(r.booked.length, "intro call")}`);
    if (r.questions.unanswered) {
      lines.push(
        `  ${plural(r.questions.unanswered, "question")} of ${r.questions.total} could not be answered from the corpus`
      );
    }
  }

  if (r.booked.length) {
    lines.push("");
    lines.push("New bookings");
    for (const b of r.booked.slice(0, 10)) {
      lines.push(`  ${localDay(new Date(b.start_at))} ${localTime(b.start_at)}  ${b.name} <${b.email}>`);
    }
  }

  lines.push("");
  if (r.today.length) {
    lines.push("Next 24 hours on the calendar");
    for (const b of r.today.slice(0, 10)) {
      const status = b.status === "pending" ? " (awaiting your confirmation)" : "";
      lines.push(`  ${localTime(b.start_at)}  ${b.name}${b.topic ? `, ${b.topic}` : ""}${status}`);
    }
  } else {
    lines.push("Next 24 hours: no intro calls.");
  }
  if (r.pending) lines.push(`Awaiting your confirmation in total: ${r.pending}`);

  if (r.restartedAt) {
    lines.push("");
    lines.push(
      `Counts may be low: the service restarted at ${localTime(r.restartedAt.toISOString())}, ` +
        "and only calls and bookings in the archive survive a restart."
    );
  }

  return lines.join("\n");
}

const SENT_KEY = "daily_update_date";

export type DailyResult = "sent" | "not-due" | "already-sent" | "off" | "no-channel";

/**
 * Send today's update if it is due. Safe to call as often as you like.
 *
 * Due means the configured local hour, exactly: this database lives on the
 * instance, so a container replaced in the afternoon has no memory of the
 * morning's send, and "any time after eight" would send again on every deploy.
 * Confining it to one hour bounds a duplicate to a restart inside that hour.
 * `force` skips both checks, for the scheduler endpoint and for testing.
 */
export async function maybeSendDaily(now = new Date(), force = false): Promise<DailyResult> {
  if (!config.daily.enabled && !force) return "off";
  if (!config.telegram.ownerId || !config.telegram.botToken) return "no-channel";

  const local = localParts(now);
  if (!force) {
    if (local.hour !== config.daily.hour) return "not-due";
    if (db.getSetting(SENT_KEY) === local.date) return "already-sent";
  }

  // Claim before sending, as the digest does: an update lost to one failed
  // send is better than the same update from two instances.
  db.setSetting(SENT_KEY, local.date);
  db.pruneFailures(new Date(now.getTime() - 30 * DAY_MS).toISOString());

  const ok = await notifyOwner(formatDailyReport(dailyReport(now)));
  if (!ok) console.error("[daily] the update could not be delivered");
  return "sent";
}

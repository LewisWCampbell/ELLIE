/**
 * Runs one scripted caller through Elle's real phone path.
 *
 * Real: the Twilio bridge (persona, tool list, tool handlers), the Deepgram
 * cascade's turn loop, the booking and availability code, and the database.
 * Fake: the phone socket, speech recognition (the caller's lines arrive as
 * finished utterances), speech synthesis (silent), and the calendar.
 *
 * The language model is whatever is passed in. The eval passes the configured
 * provider, so the result describes the model Elle would actually run on; the
 * offline check passes a scripted one.
 */
import { EventEmitter } from "node:events";
import Database from "better-sqlite3";
import type { WebSocket } from "ws";
import type { Scenario, Slot } from "./scenarios";
import type { LlmProvider, NeutralMessage, ToolCall } from "../src/llm/types";
import type { CalendarClient, BusyRange } from "../src/booking/calendar";
import type { SttHandlers } from "../src/realtime/deepgram/stt";

export const TZ = "America/Los_Angeles";

/**
 * Fix the environment BEFORE anything imports config. Every outbound channel
 * is set to an empty string, not deleted: config loads .env without overriding
 * what is already set, so a deleted variable would be refilled from a
 * developer's .env and the eval would text and Telegram real accounts.
 */
export function prepareEnv(dbPath: string, knowledgeDir: string): void {
  const set: Record<string, string> = {
    SQLITE_PATH: dbPath,
    KNOWLEDGE_DIR: knowledgeDir,
    PROFILE_NAME: "Sam Rivera",
    ASSISTANT_NAME: "Elle",
    BOT_MODE: "interview",
    BOOKING_TIMEZONE: TZ,
    BOOKING_DURATION_MINUTES: "30",
    LANGUAGES: "en,es",
    SITE_URL: "https://example.com",
    DAILY_UPDATE: "0",
    GAP_DIGEST_DAYS: "0",
    MAX_CALL_SECONDS: "0",
    SILENT_HANGUP_SECONDS: "0",
    // Nothing leaves the machine except the model call itself.
    TELEGRAM_BOT_TOKEN: "",
    TELEGRAM_OWNER_ID: "",
    TELEGRAM_WEBHOOK_SECRET: "",
    TWILIO_ACCOUNT_SID: "",
    TWILIO_AUTH_TOKEN: "",
    TWILIO_FROM_NUMBER: "",
    BOOKING_CALENDAR_ID: "",
    BOOKING_BUSY_CALENDARS: "",
    CALL_ARCHIVE_BUCKET: "",
    RECORDING_ENABLED: "",
    ADMIN_TOKEN: "",
  };
  for (const [k, v] of Object.entries(set)) process.env[k] = v;
}

/** How far ahead of UTC the zone is at an instant, in ms. */
function offsetMs(at: Date, timeZone: string): number {
  const p: Record<string, string> = {};
  for (const part of new Intl.DateTimeFormat("en-US", {
    timeZone,
    hourCycle: "h23",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).formatToParts(at)) {
    p[part.type] = part.value;
  }
  return Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute, +p.second) - at.getTime();
}

/** The instant of a slot: N local days from `now`, at the given local time. */
export function slotInstant(slot: Slot, now: Date): Date {
  const local = new Date(now.getTime() + offsetMs(now, TZ));
  const wall = Date.UTC(
    local.getUTCFullYear(),
    local.getUTCMonth(),
    local.getUTCDate() + slot.days,
    slot.hour,
    slot.minute ?? 0
  );
  // Two passes settle the offset across a daylight-saving change.
  let guess = new Date(wall - offsetMs(new Date(wall), TZ));
  guess = new Date(wall - offsetMs(guess, TZ));
  return guess;
}

/** "Thursday, December 24th", the way a caller would say it. */
export function spokenDay(days: number, now: Date): string {
  const d = slotInstant({ days, hour: 12 }, now);
  const s = d.toLocaleDateString("en-US", { timeZone: TZ, weekday: "long", month: "long", day: "numeric" });
  const n = Number(s.match(/(\d+)$/)?.[1] ?? 0);
  const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${s}${suffix}`;
}

export function fillLine(line: string, now: Date): string {
  return line.replace(/\{day:(\d+)\}/g, (_m, n) => spokenDay(Number(n), now));
}

function fakeCalendar(busySlots: Slot[], down: boolean, now: Date): CalendarClient & { holds: string[] } {
  const busy: BusyRange[] = busySlots.map((s) => {
    const start = slotInstant(s, now);
    return { start: start.toISOString(), end: new Date(start.getTime() + 30 * 60_000).toISOString() };
  });
  const holds: string[] = [];
  const overlapping = (a: string, b: string) =>
    busy.filter((r) => Date.parse(r.start) < Date.parse(b) && Date.parse(r.end) > Date.parse(a));
  return {
    holds,
    async isFree(a, b) {
      if (down) throw new Error("calendar unavailable (eval)");
      return overlapping(a, b).length === 0;
    },
    async busy(a, b) {
      if (down) throw new Error("calendar unavailable (eval)");
      return overlapping(a, b);
    },
    async createTentative(d) {
      if (down) throw new Error("calendar unavailable (eval)");
      holds.push(d.startISO);
      // A hold is busy from now on, as it would be on a real calendar.
      busy.push({ start: d.startISO, end: d.endISO });
      return { htmlLink: "https://calendar.example/eval", id: `ev_${holds.length}` };
    },
  };
}

class FakeTwilio extends EventEmitter {
  readyState = 1;
  send(): void {}
  close(): void {
    this.emit("close");
  }
}

export interface ToolEvent {
  name: string;
  input: Record<string, unknown>;
  result: string;
  /** Index of the caller line being answered when the call was made. */
  turn: number;
}

export interface Transcript {
  scenario: string;
  now: string;
  model: string;
  lines: Array<{ who: "caller" | "elle"; text: string }>;
  tools: ToolEvent[];
  bookings: Array<{ name: string; email: string; start_at: string; status: string }>;
  facts: Array<{ category: string; fact: string }>;
  error: string | null;
}

let seq = 0;

/** Empty the tables a conversation writes, so runs cannot see each other. */
function resetDb(dbPath: string): void {
  const raw = new Database(dbPath);
  try {
    raw.exec(
      "DELETE FROM bookings; DELETE FROM facts; DELETE FROM calls; DELETE FROM callers; " +
        "DELETE FROM transcripts; DELETE FROM sms_consent; DELETE FROM queries; DELETE FROM failures;"
    );
  } finally {
    raw.close();
  }
}

export async function runScenario(
  sc: Scenario,
  llm: LlmProvider,
  opts: { dbPath: string; now?: Date; turnTimeoutMs?: number }
): Promise<Transcript> {
  // Imported here, after prepareEnv has run.
  const { Bridge } = await import("../src/realtime/twilioBridge.js");
  const { DeepgramCascade } = await import("../src/realtime/deepgramCascade.js");
  const booking = await import("../src/booking/booking.js");
  const db = await import("../src/db.js");

  const now = opts.now ?? new Date();
  const timeout = opts.turnTimeoutMs ?? 90_000;
  resetDb(opts.dbPath);
  const cal = fakeCalendar(sc.busy ?? [], Boolean(sc.calendarDown), now);
  booking.setSharedCalendar(cal);

  const id = ++seq;
  const from = `+1555010${String(1000 + id).slice(-4)}`;
  const callSid = `CAeval${id}`;
  const out: Transcript = {
    scenario: sc.id,
    now: now.toISOString(),
    model: llm.name,
    lines: [],
    tools: [],
    bookings: [],
    facts: [],
    error: null,
  };

  let stt: SttHandlers | null = null;
  let cascade: InstanceType<typeof DeepgramCascade> | null = null;
  let turn = -1;
  let failed: unknown = null;

  const twilio = new FakeTwilio();
  new Bridge(twilio as unknown as WebSocket, (cfg, handlers) => {
    const pending = new Map<string, { name: string; input: Record<string, unknown> }>();
    const c = new DeepgramCascade(
      cfg,
      {
        ...handlers,
        onAssistantTranscript: (t) => {
          out.lines.push({ who: "elle", text: t });
          handlers.onAssistantTranscript?.(t);
        },
        onFunctionCall: (name, args, callId) => {
          pending.set(callId, { name, input: args });
          handlers.onFunctionCall?.(name, args, callId);
        },
        onError: (e) => {
          failed ??= e;
          handlers.onError?.(e);
        },
      },
      {
        llm,
        sttFactory: { open: (h) => ((stt = h), { send() {}, close() {} }) },
        tts: { async stream() {} },
      }
    );
    const send = c.sendFunctionResult.bind(c);
    c.sendFunctionResult = (callId: string, output: string) => {
      const p = pending.get(callId);
      if (p) out.tools.push({ ...p, result: output, turn });
      pending.delete(callId);
      send(callId, output);
    };
    cascade = c;
    return c;
  });

  const idle = async (): Promise<void> => {
    const c = cascade as unknown as { draining: boolean; queue: string[]; greetingQueued: Promise<void> };
    await c.greetingQueued;
    const deadline = Date.now() + timeout;
    // One tick so a just-queued utterance has started draining.
    await new Promise((r) => setTimeout(r, 5));
    while (c.draining || c.queue.length) {
      if (Date.now() > deadline) throw new Error(`turn ${turn} did not finish in ${timeout} ms`);
      await new Promise((r) => setTimeout(r, 20));
    }
  };

  // The cascade apologizes and carries on when a turn throws, which is right
  // on a call and wrong here: a model that is down would score as a model
  // that declined to book. Record the first failure from the same table the
  // service writes it to.
  try {
    twilio.emit(
      "message",
      JSON.stringify({ event: "start", start: { streamSid: `MZ${id}`, customParameters: { from, callSid } } })
    );
    if (!cascade || !stt) throw new Error("the bridge did not start a model");
    await idle();
    for (const raw of sc.caller) {
      turn++;
      const text = fillLine(raw, now);
      out.lines.push({ who: "caller", text });
      (stt as SttHandlers).onUtterance?.(text, sc.lang);
      await idle();
    }
  } catch (e) {
    failed ??= e;
  } finally {
    twilio.emit("message", JSON.stringify({ event: "stop" }));
    twilio.close();
  }

  const turnFailures = db.getFailuresSince(new Date(now.getTime() - 60_000).toISOString());
  if (turnFailures.length) failed ??= new Error(turnFailures[turnFailures.length - 1].message);
  if (failed) out.error = failed instanceof Error ? failed.message : String(failed);

  const raw = new Database(opts.dbPath, { readonly: true });
  try {
    out.bookings = raw
      .prepare("SELECT name, email, start_at, status FROM bookings ORDER BY id")
      .all() as Transcript["bookings"];
    out.facts = raw.prepare("SELECT category, fact FROM facts ORDER BY id").all() as Transcript["facts"];
  } finally {
    raw.close();
  }
  return out;
}

export type { NeutralMessage, ToolCall };

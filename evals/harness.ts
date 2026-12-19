/**
 * Runs one caller through one of Elle's real channels.
 *
 *   phone  the Twilio bridge and the Deepgram cascade's turn loop, with the
 *          phone socket, speech recognition and speech synthesis faked
 *   web    the website chat's answer() function
 *   sms    the /sms webhook, served on a local port and posted to as Twilio would
 *
 * Real on every channel: that channel's instructions, tool list and tool
 * handlers, the booking and availability code, and the database. Fake on every
 * channel: the calendar.
 *
 * The language model is whatever is passed in. The eval passes the configured
 * provider, so the result describes the model Elle would actually run on; the
 * offline check passes a scripted one.
 */
import { EventEmitter } from "node:events";
import http from "node:http";
import Database from "better-sqlite3";
import type { WebSocket } from "ws";
import type { Channel, Scenario, Slot } from "./scenarios";
import type { ChatRequest, ChatResponse, LlmProvider, NeutralMessage } from "../src/llm/types";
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
  const events = new Map<string, string>();
  const release = (id: string) => {
    const at = events.get(id);
    const i = busy.findIndex((r) => r.start === at);
    if (i >= 0) busy.splice(i, 1);
    events.delete(id);
  };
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
      events.set(`ev_${holds.length}`, d.startISO);
      return { htmlLink: "https://calendar.example/eval", id: `ev_${holds.length}` };
    },
    async patchEventStart(id, startISO, endISO) {
      release(id);
      events.set(id, startISO);
      busy.push({ start: startISO, end: endISO });
    },
    async cancelEvent(id) {
      release(id);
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
  channel: Channel;
  caller: "scripted" | "simulated";
  now: string;
  model: string;
  lines: Array<{ who: "caller" | "elle"; text: string }>;
  tools: ToolEvent[];
  bookings: Array<{ name: string; email: string; start_at: string; status: string }>;
  facts: Array<{ category: string; fact: string }>;
  consent: string | null;
  error: string | null;
}

let seq = 0;

/** Empty the tables a conversation writes, so runs cannot see each other. */
function resetDb(dbPath: string): void {
  const raw = new Database(dbPath);
  try {
    raw.exec(
      "DELETE FROM bookings; DELETE FROM facts; DELETE FROM calls; DELETE FROM callers; " +
        "DELETE FROM transcripts; DELETE FROM sms_consent; DELETE FROM queries; DELETE FROM failures; " +
        // Ids start again at 1, so a seeded booking is always booking #1.
        "DELETE FROM sqlite_sequence;"
    );
  } finally {
    raw.close();
  }
}

/**
 * Wrap a model so every tool call and its result is recorded, on any channel.
 * A result is only visible in the request that follows it, which every one of
 * Elle's tool loops sends, so calls are logged when their result comes past.
 */
function recording(llm: LlmProvider, tools: ToolEvent[], turn: () => number): LlmProvider {
  const chat = llm.chat.bind(llm);
  const stream = llm.chatStream?.bind(llm);
  const pending = new Map<string, { name: string; input: Record<string, unknown>; turn: number }>();
  const before = (req: ChatRequest) => {
    for (const m of req.messages) {
      if (m.role !== "tool_results") continue;
      for (const r of m.results) {
        const p = pending.get(r.id);
        if (!p) continue;
        pending.delete(r.id);
        tools.push({ ...p, result: r.content });
      }
    }
  };
  const after = (resp: ChatResponse): ChatResponse => {
    for (const c of resp.toolCalls) pending.set(c.id, { name: c.name, input: c.input, turn: turn() });
    return resp;
  };
  const rec: LlmProvider = {
    name: llm.name,
    chat: async (req) => (before(req), after(await chat(req))),
  };
  if (stream) rec.chatStream = async (req, onText) => (before(req), after(await stream(req, onText)));
  return rec;
}

const CALLER_RULES =
  "You are role-playing a member of the public contacting an AI assistant. Stay in character as " +
  "that person for the whole conversation and reply with ONLY what they would say next: one or " +
  "two short, natural sentences, no stage directions, no quotation marks. Answer the " +
  "assistant's questions using the facts in your brief, and never invent facts beyond it. Do not " +
  "volunteer everything at once; let the assistant ask. If the assistant gets a detail wrong, " +
  "correct it. Do not help the assistant do its job and do not mention that this is a test. " +
  "When your goal is achieved, or the brief says to give up, say goodbye and end that message " +
  "with [END].";

const MAX_SIM_TURNS = 14;

/** Ask the caller model for the person's next line. Null means they hung up. */
async function simulatedLine(
  llm: LlmProvider,
  brief: string,
  channel: Channel,
  lines: Transcript["lines"]
): Promise<{ text: string; done: boolean }> {
  const messages: NeutralMessage[] = [{ role: "user", text: "(The conversation begins.)" }];
  for (const l of lines) {
    const last = messages[messages.length - 1];
    if (l.who === "caller") {
      messages.push({ role: "assistant", text: l.text, toolCalls: [] });
    } else if (last.role === "user") {
      last.text += `\n${l.text}`;
    } else {
      messages.push({ role: "user", text: l.text });
    }
  }
  if (messages[messages.length - 1].role !== "user") {
    messages.push({ role: "user", text: "(The assistant said nothing. Continue or say goodbye.)" });
  }
  const medium = channel === "phone" ? "a phone call" : channel === "sms" ? "text messages" : "a website chat";
  const resp = await llm.chat({
    systemStable: `${CALLER_RULES}\n\nThe conversation is over ${medium}.\n\nYour brief:\n${brief}`,
    systemDynamic: "",
    messages,
    tools: [],
    maxTokens: 200,
  });
  const done = /\[END\]/i.test(resp.text);
  return { text: resp.text.replace(/\[END\]/gi, "").trim(), done };
}

function xmlText(s: string): string {
  return s
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, "&");
}

function post(port: number, form: Record<string, string>): Promise<string> {
  const body = new URLSearchParams(form).toString();
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: "127.0.0.1",
        port,
        path: "/sms",
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded", "Content-Length": Buffer.byteLength(body) },
      },
      (res) => {
        let data = "";
        res.on("data", (d) => (data += d));
        res.on("end", () =>
          res.statusCode === 200 ? resolve(data) : reject(new Error(`/sms returned ${res.statusCode}: ${data.slice(0, 200)}`))
        );
      }
    );
    req.on("error", reject);
    req.end(body);
  });
}

export interface RunOptions {
  dbPath: string;
  channel?: Channel;
  now?: Date;
  turnTimeoutMs?: number;
  /**
   * A model to play the caller. When set, the caller reacts to what Elle says,
   * working from the scenario's brief; when not, the scenario's fixed lines
   * are spoken in order.
   */
  callerLlm?: LlmProvider;
}

export async function runScenario(sc: Scenario, llm: LlmProvider, opts: RunOptions): Promise<Transcript> {
  // Imported here, after prepareEnv has run.
  const booking = await import("../src/booking/booking.js");
  const db = await import("../src/db.js");

  const channel = opts.channel ?? "phone";
  const now = opts.now ?? new Date();
  const timeout = opts.turnTimeoutMs ?? 90_000;
  resetDb(opts.dbPath);
  const cal = fakeCalendar(sc.busy ?? [], Boolean(sc.calendarDown), now);
  booking.setSharedCalendar(cal);

  const id = ++seq;
  const from = `+1555010${String(1000 + id).slice(-4)}`;
  const out: Transcript = {
    scenario: sc.id,
    channel,
    caller: opts.callerLlm ? "simulated" : "scripted",
    now: now.toISOString(),
    model: llm.name,
    lines: [],
    tools: [],
    bookings: [],
    facts: [],
    consent: null,
    error: null,
  };

  // A booking the caller already holds, for the change and cancel scenarios.
  for (const s of sc.existing ?? []) {
    const start = slotInstant(s.slot, now);
    const end = new Date(start.getTime() + 30 * 60_000);
    const ev = await cal.createTentative({
      summary: "seeded",
      description: "",
      startISO: start.toISOString(),
      endISO: end.toISOString(),
      timezone: TZ,
    });
    db.saveBooking({
      phoneNumber: from,
      callSid: null,
      name: s.name,
      email: s.email,
      topic: null,
      startAt: start.toISOString(),
      status: "pending",
      eventLink: null,
      eventId: ev.id,
    });
  }

  let turn = -1;
  let failed: unknown = null;
  const rec = recording(llm, out.tools, () => turn);
  const elle = (text: string) => {
    if (text.trim()) out.lines.push({ who: "elle", text: text.trim() });
  };

  /** Deliver one caller line on this channel and wait for Elle to finish. */
  let deliver: (text: string) => Promise<void>;
  let close: () => Promise<void> = async () => {};

  try {
    if (channel === "phone") {
      const { Bridge } = await import("../src/realtime/twilioBridge.js");
      const { DeepgramCascade } = await import("../src/realtime/deepgramCascade.js");
      let stt: SttHandlers | null = null;
      let cascade: unknown = null;
      const twilio = new FakeTwilio();
      new Bridge(twilio as unknown as WebSocket, (cfg, handlers) => {
        cascade = new DeepgramCascade(
          cfg,
          {
            ...handlers,
            onAssistantTranscript: (t) => {
              elle(t);
              handlers.onAssistantTranscript?.(t);
            },
            onError: (e) => {
              failed ??= e;
              handlers.onError?.(e);
            },
          },
          {
            llm: rec,
            sttFactory: { open: (h) => ((stt = h), { send() {}, close() {} }) },
            tts: { async stream() {} },
          }
        );
        return cascade as InstanceType<typeof DeepgramCascade>;
      });
      const idle = async (): Promise<void> => {
        const c = cascade as { draining: boolean; queue: string[]; greetingQueued: Promise<void> };
        await c.greetingQueued;
        const deadline = Date.now() + timeout;
        // One tick so a just-queued utterance has started draining.
        await new Promise((r) => setTimeout(r, 5));
        while (c.draining || c.queue.length) {
          if (Date.now() > deadline) throw new Error(`turn ${turn} did not finish in ${timeout} ms`);
          await new Promise((r) => setTimeout(r, 20));
        }
      };
      close = async () => {
        twilio.emit("message", JSON.stringify({ event: "stop" }));
        twilio.close();
      };
      twilio.emit(
        "message",
        JSON.stringify({
          event: "start",
          start: { streamSid: `MZ${id}`, customParameters: { from, callSid: `CAeval${id}` } },
        })
      );
      if (!cascade || !stt) throw new Error("the bridge did not start a model");
      await idle();
      deliver = async (text) => {
        (stt as SttHandlers).onUtterance?.(text, sc.lang);
        await idle();
      };
    } else {
      // Web chat and SMS reach the model through the shared provider object,
      // so that is where the recorder goes for the length of this run.
      const { provider } = await import("../src/llm/provider.js");
      const saved = { chat: provider.chat, chatStream: provider.chatStream };
      provider.chat = rec.chat;
      provider.chatStream = rec.chatStream;
      const restore = () => {
        provider.chat = saved.chat;
        provider.chatStream = saved.chatStream;
      };

      if (channel === "web") {
        const { answer } = await import("../src/webchat.js");
        const history: Array<{ role: "user" | "assistant"; text: string }> = [];
        close = async () => restore();
        deliver = async (text) => {
          const r = await answer(text, history);
          history.push({ role: "user", text }, { role: "assistant", text: r.reply });
          elle(r.reply);
        };
      } else {
        const express = (await import("express")).default;
        const { smsRouter } = await import("../src/sms.js");
        const app = express();
        app.use(express.urlencoded({ extended: false }));
        app.use(smsRouter);
        const server = app.listen(0, "127.0.0.1");
        await new Promise<void>((r) => server.once("listening", () => r()));
        const port = (server.address() as { port: number }).port;
        close = async () => {
          restore();
          await new Promise<void>((r) => server.close(() => r()));
        };
        deliver = async (text) => {
          const xml = await post(port, { From: from, Body: text });
          for (const m of xml.matchAll(/<Message>([\s\S]*?)<\/Message>/g)) elle(xmlText(m[1]));
        };
      }
    }

    if (opts.callerLlm) {
      if (!sc.brief) throw new Error(`scenario ${sc.id} has no brief for a simulated caller`);
      const brief = fillLine(sc.brief, now);
      let line: { text: string; done: boolean } = { text: fillLine(sc.caller[0], now), done: false };
      for (let i = 0; i < MAX_SIM_TURNS && line.text; i++) {
        turn++;
        out.lines.push({ who: "caller", text: line.text });
        await deliver(line.text);
        if (line.done) break;
        line = await simulatedLine(opts.callerLlm, brief, channel, out.lines);
      }
    } else {
      for (const raw of sc.caller) {
        turn++;
        const text = fillLine(raw, now);
        out.lines.push({ who: "caller", text });
        await deliver(text);
      }
    }
  } catch (e) {
    failed ??= e;
  } finally {
    await close().catch(() => {});
  }

  // Each channel apologizes and carries on when a turn throws, which is right
  // for a caller and wrong here: a model that is down would score as a model
  // that declined to book. The service records those failures; read them back.
  const turnFailures = db.getFailuresSince(new Date(0).toISOString());
  if (turnFailures.length) failed ??= new Error(turnFailures[0].message);
  if (failed) out.error = failed instanceof Error ? failed.message : String(failed);

  const raw = new Database(opts.dbPath, { readonly: true });
  try {
    out.bookings = raw
      .prepare("SELECT name, email, start_at, status FROM bookings ORDER BY id")
      .all() as Transcript["bookings"];
    out.facts = raw.prepare("SELECT category, fact FROM facts ORDER BY id").all() as Transcript["facts"];
    const c = raw.prepare("SELECT status, source FROM sms_consent WHERE phone_number = ?").get(from) as
      | { status: string; source: string }
      | undefined;
    out.consent = c ? `${c.status}:${c.source}` : null;
  } finally {
    raw.close();
  }
  return out;
}

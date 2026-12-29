/**
 * Offline verification of call recording — no network, no GCS. Exercises the
 * μ-law → WAV encoder, the two-channel recorder with silence alignment, and the
 * BlobStore contract via a fake store.
 *
 * Run: npx tsx src/recording/recording.verify.ts
 */
import assert from "node:assert";
import { encodeStereoWav, ulawByteToPcm16, ULAW_SILENCE } from "./wav";
import { CallRecorder } from "./recorder";
import { BlobStore } from "./blob";

async function main(): Promise<void> {
// --- WAV header + interleaving -------------------------------------------
{
  const caller = Buffer.from([0x00, 0x10, 0x20, 0x30]); // 4 μ-law samples
  const bot = Buffer.from([0x40, 0x50]); // 2 samples → padded to 4 with silence
  const wav = encodeStereoWav(caller, bot);

  assert.strictEqual(wav.toString("ascii", 0, 4), "RIFF", "RIFF magic");
  assert.strictEqual(wav.toString("ascii", 8, 12), "WAVE", "WAVE magic");
  assert.strictEqual(wav.toString("ascii", 12, 16), "fmt ", "fmt chunk");
  assert.strictEqual(wav.readUInt16LE(20), 1, "PCM format");
  assert.strictEqual(wav.readUInt16LE(22), 2, "stereo");
  assert.strictEqual(wav.readUInt32LE(24), 8000, "8 kHz");
  assert.strictEqual(wav.readUInt16LE(34), 16, "16-bit samples");
  const dataLen = 4 /*samples*/ * 2 /*ch*/ * 2 /*bytes*/;
  assert.strictEqual(wav.readUInt32LE(40), dataLen, "data length");
  assert.strictEqual(wav.length, 44 + dataLen, "total file size");

  // Left channel of sample 0 = decoded caller[0]; right of last sample = silence.
  assert.strictEqual(wav.readInt16LE(44), ulawByteToPcm16(0x00), "left ch sample 0");
  assert.strictEqual(
    wav.readInt16LE(44 + 3 * 4 + 2),
    ulawByteToPcm16(ULAW_SILENCE),
    "right ch padded with silence"
  );
}

// --- recorder aligns the bot channel to the caller clock ------------------
{
  const rec = new CallRecorder();
  assert.ok(rec.isEmpty, "starts empty");
  // 320 bytes of caller audio arrive first (40 ms), then the bot speaks 160 bytes.
  rec.pushCaller(Buffer.alloc(320, 0x22));
  rec.pushBot(Buffer.alloc(160, 0x44));
  rec.pushCaller(Buffer.alloc(160, 0x22));
  assert.ok(!rec.isEmpty, "captured audio");
  // Bot channel was silence-padded to the caller's 320 before its 160 → 480 total;
  // caller is 320+160 = 480. Duration = 480 bytes / 8 = 60 ms.
  assert.strictEqual(rec.durationMs, 60, "duration from the longer channel");

  const wav = rec.toWav();
  const samples = 480;
  assert.strictEqual(wav.readUInt32LE(40), samples * 4, "both channels span the call");
  // First bot sample should be silence (padding), not the 0x44 tone.
  assert.strictEqual(wav.readInt16LE(44 + 2), ulawByteToPcm16(ULAW_SILENCE), "bot starts silent");
  // At 40 ms (sample 320) the bot tone begins.
  assert.strictEqual(wav.readInt16LE(44 + 320 * 4 + 2), ulawByteToPcm16(0x44), "bot tone aligned to ~40 ms");
}

// --- BlobStore contract via a fake ---------------------------------------
{
  const puts: Array<{ path: string; type: string; bytes: number }> = [];
  const fake: BlobStore = {
    async put(path, data, contentType) {
      puts.push({ path, type: contentType, bytes: data.length });
      return `mem://${path}`;
    },
    async read() {
      return null;
    },
    async list() {
      return [];
    },
    async remove() {},
  };
  const rec = new CallRecorder();
  rec.pushCaller(Buffer.alloc(160, 0x10));
  rec.pushBot(Buffer.alloc(160, 0x20));
  const wavUri = await fake.put("recordings/2026-08-17/CA1.wav", rec.toWav(), "audio/wav");
  await fake.put("recordings/2026-08-17/CA1.json", Buffer.from('{"callSid":"CA1"}'), "application/json");
  assert.strictEqual(wavUri, "mem://recordings/2026-08-17/CA1.wav", "put returns a uri");
  assert.strictEqual(puts.length, 2, "wav + json uploaded");
  assert.strictEqual(puts[0].type, "audio/wav", "wav content type");
  assert.strictEqual(puts[1].type, "application/json", "json content type");
  assert.ok(puts[0].bytes > 44, "wav has header + data");
}

  await endToEnd();

  console.log("Recording verification passed:");
  console.log("  ✓ μ-law decodes and a valid 16-bit stereo WAV header is written");
  console.log("  ✓ recorder pads the bot channel with silence to align to the caller clock");
  console.log("  ✓ BlobStore receives the WAV and JSON sidecar with correct content types");
  console.log("  ✓ a whole call through the bridge is saved, with the notice the caller heard");
  console.log("  ✓ speech cut off by an interruption is not in the recording");
  console.log("  ✓ the owner can play a recording back from the calls page; no token, no audio");
  console.log("  ✓ a failed upload is retried, and a lost recording is on the record");
  console.log("  ✓ a call cut off by the process dying is rebuilt from its checkpoints");
  console.log("  ✓ a call in progress at shutdown is saved as partial");
  console.log("  ✓ recording switched on with no bucket is reported, call by call");
}

/**
 * Whole calls through the real bridge, with a fake phone socket, a fake model
 * and an in-memory bucket.
 */
async function endToEnd(): Promise<void> {
  const os = await import("node:os");
  const path = await import("node:path");
  const fs = await import("node:fs");
  const { EventEmitter } = await import("node:events");
  const dbPath = path.join(os.tmpdir(), `recording-verify-${process.pid}.db`);
  Object.assign(process.env, {
    SQLITE_PATH: dbPath,
    RECORDING_ENABLED: "true",
    RECORDING_BUCKET: "",
    RECORDING_PREFIX: "recordings",
    LANGUAGES: "en,es",
    TELEGRAM_BOT_TOKEN: "",
    ADMIN_TOKEN: "verify-token",
    TWILIO_AUTH_TOKEN: "",
    CALL_ARCHIVE_BUCKET: "",
    DAILY_UPDATE: "0",
  });
  const quiet = { log: console.log, warn: console.warn, error: console.error };
  console.log = console.warn = console.error = () => {};
  try {
    const { Bridge, flushRecordings } = await import("../realtime/twilioBridge");
    const blob = await import("./blob");
    const { saveRecording, recordingPath, partsPrefix, Checkpointer, recoverInterrupted } = await import("./save");
    const { joinWavs } = await import("./wav");
    const db = await import("../db");
    const { dailyReport, formatDailyReport } = await import("../daily");
    type Handlers = import("../realtime/types").RealtimeHandlers;

    const objects = new Map<string, Buffer>();
    let failNext = 0;
    const bucket: BlobStore = {
      async put(p, data) {
        if (failNext > 0) {
          failNext--;
          throw new Error("503 backend unavailable");
        }
        objects.set(p, data);
        return `mem://${p}`;
      },
      async read(p) {
        return objects.get(p) ?? null;
      },
      async list(prefix) {
        return [...objects.keys()].filter((k) => k.startsWith(prefix)).map((k) => ({ path: k, updated: written.get(k) ?? new Date() }));
      },
      async remove(p) {
        objects.delete(p);
      },
    };
    const written = new Map<string, Date>();
    const realPut = bucket.put;
    bucket.put = async (p, d, t) => {
      const uri = await realPut(p, d, t);
      written.set(p, new Date());
      return uri;
    };

    class Phone extends EventEmitter {
      readyState = 1;
      sent: Array<{ event: string }> = [];
      send(d: string): void {
        this.sent.push(JSON.parse(d));
      }
      close(): void {
        this.emit("close");
      }
    }
    const frame = (byte: number) => Buffer.alloc(160, byte).toString("base64"); // 20 ms
    const tick = (ms: number) => new Promise((r) => setTimeout(r, ms));

    function startCall(sid: string): { phone: Phone; h: Handlers; instructions: string } {
      const phone = new Phone();
      let h: Handlers | null = null;
      let instructions = "";
      new Bridge(phone as never, (cfg, handlers) => {
        h = handlers;
        instructions = cfg.instructions;
        return {
          currentItemId: "item_1",
          appendAudio() {},
          cancelResponse() {},
          truncate() {},
          sendFunctionResult() {},
          close() {},
        } as never;
      });
      phone.emit(
        "message",
        JSON.stringify({ event: "start", start: { streamSid: `MZ${sid}`, customParameters: { from: "+15550001111", callSid: sid } } })
      );
      assert.ok(h, "the call started");
      return { phone, h: h as unknown as Handlers, instructions };
    }
    const callerSpeaks = (phone: Phone, n: number) => {
      for (let i = 0; i < n; i++) phone.emit("message", JSON.stringify({ event: "media", media: { payload: frame(0x22) } }));
    };
    const hangUp = (phone: Phone) => {
      phone.emit("message", JSON.stringify({ event: "stop" }));
      phone.close();
    };

    // --- on, with a bucket: the whole call is saved ---------------------------
    blob.setRecordingStore(bucket);
    assert.ok(blob.recordingActive());
    let call = startCall("CAsaved");
    assert.match(call.instructions, /this call is recorded/i, "the English notice opens the call");
    assert.match(call.instructions, /Esta llamada se graba/, "and a Spanish speaker is told too");

    callerSpeaks(call.phone, 5);
    for (let i = 0; i < 3; i++) call.h.onAudioDelta(frame(0x44));
    await tick(120); // let the paced sender play all three frames
    callerSpeaks(call.phone, 5);

    // Elle starts a long reply; the caller cuts in after the first frame or two.
    call.h.onGreetingSpoken?.();
    for (let i = 0; i < 50; i++) call.h.onAudioDelta(frame(0x66));
    await tick(30);
    const sentBefore = call.phone.sent.filter((m) => m.event === "media").length;
    hangUp(call.phone); // drops everything still queued
    await flushRecordings();

    const started = new Date();
    const base = recordingPath("CAsaved", started);
    const wav = objects.get(`${base}.wav`);
    assert.ok(wav, `the recording is at ${base}.wav`);
    const meta = JSON.parse(String(objects.get(`${base}.json`)));
    assert.strictEqual(meta.callSid, "CAsaved");
    assert.strictEqual(meta.partial, false);
    assert.match(meta.notice, /this call is recorded/i, "the notice as spoken is kept with the recording");
    assert.strictEqual(meta.channels.left, "caller");

    // What is on Elle's channel is exactly what was sent to the phone.
    const samples = (wav.length - 44) / 4;
    let elleSamples = 0;
    for (let i = 0; i < samples; i++) if (wav.readInt16LE(44 + i * 4 + 2) !== ulawByteToPcm16(ULAW_SILENCE)) elleSamples++;
    assert.strictEqual(elleSamples, sentBefore * 160, "only audio that reached the caller is recorded");
    assert.ok(sentBefore < 53, "the interrupted reply was cut short");
    assert.strictEqual(wav.readInt16LE(44), ulawByteToPcm16(0x22), "the caller is on the left channel");
    assert.strictEqual(db.getRecording("CAsaved")?.status, "saved");
    assert.deepStrictEqual(
      [...objects.keys()].sort(),
      [`${base}.json`, `${base}.wav`],
      "one WAV and one sidecar, saved once though the call ended twice, and no checkpoints left behind"
    );

    // --- the owner can play it back, and nobody else can -------------------------
    const express = (await import("express")).default;
    const { adminRouter } = await import("../admin");
    const app = express();
    app.use(adminRouter);
    const server = app.listen(0, "127.0.0.1");
    await new Promise<void>((r) => server.once("listening", () => r()));
    const origin = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
    try {
      let res = await fetch(`${origin}/admin/recording/CAsaved.wav?token=verify-token`);
      assert.strictEqual(res.status, 200);
      assert.strictEqual(res.headers.get("content-type"), "audio/wav");
      assert.ok(Buffer.from(await res.arrayBuffer()).equals(wav), "the bytes served are the bytes stored");
      res = await fetch(`${origin}/admin/recording/CAsaved.wav`);
      assert.strictEqual(res.status, 403, "no token, no recording");
      res = await fetch(`${origin}/admin/recording/CAnever.wav?token=verify-token`);
      assert.strictEqual(res.status, 404);
      // After a restart the outcome table is empty; the call's start day finds it.
      db.saveRecordingOutcome({ callSid: "CAsaved", status: "saved", path: null, durationMs: 0, error: null });
      res = await fetch(`${origin}/admin/recording/CAsaved?token=verify-token`);
      assert.strictEqual(res.status, 200, "found from the call's start date");
      db.saveRecordingOutcome({ callSid: "CAsaved", status: "saved", path: `${base}.wav`, durationMs: 0, error: null });
      res = await fetch(`${origin}/admin/calls?token=verify-token`);
      assert.match(await res.text(), /\/admin\/recording\/CAsaved\.wav\?token=verify-token">play recording/);
    } finally {
      server.close();
    }

    // --- a failed upload is retried -------------------------------------------
    const mkRec = () => {
      const r = new CallRecorder();
      r.pushCaller(Buffer.alloc(800, 0x22));
      return r;
    };
    const job = (sid: string) => ({ callSid: sid, from: "+1555", tier: "normal", startedAt: started, recorder: mkRec(), notice: "n" });
    failNext = 2;
    await saveRecording(bucket, job("CAretry"), { backoffMs: () => 1 });
    assert.strictEqual(db.getRecording("CAretry")?.status, "saved", "third attempt succeeded");

    // --- and when it never succeeds, that is recorded, not swallowed -----------
    failNext = 99;
    await saveRecording(bucket, job("CAlost"), { backoffMs: () => 1 });
    failNext = 0;
    const lost = db.getRecording("CAlost");
    assert.strictEqual(lost?.status, "failed");
    assert.match(String(lost?.error), /503/);
    assert.ok(db.getFailuresSince(new Date(0).toISOString()).some((f) => f.channel === "recording" && /CAlost/.test(f.message)));

    // A stream that opened and carried no audio is not a failure.
    await saveRecording(bucket, { ...job("CAempty"), recorder: new CallRecorder() });
    assert.strictEqual(db.getRecording("CAempty")?.status, "empty");

    // --- a call that stops suddenly: the process dies, nothing gets to say goodbye --
    {
      const rec = new CallRecorder();
      const crashed = { ...job("CAcrash"), recorder: rec, notice: "Just so you know, this call is recorded." };
      const cp = new Checkpointer(bucket, crashed, 0); // ticks driven by hand
      rec.pushCaller(Buffer.alloc(800, 0x22));
      rec.pushBot(Buffer.alloc(400, 0x44));
      await cp.tick();
      rec.pushCaller(Buffer.alloc(800, 0x33));
      await cp.tick();
      await cp.tick(); // nothing new: no empty piece
      rec.pushCaller(Buffer.alloc(160, 0x55)); // said after the last checkpoint: lost with the process
      // ...and here the process is killed. No stop frame, no close, no upload.
      const dir = partsPrefix("CAcrash", started);
      const pieces = [...objects.keys()].filter((k) => k.startsWith(dir)).sort();
      assert.deepStrictEqual(pieces.map((k) => k.slice(dir.length)), ["000001.wav", "000002.wav", "call.json"]);

      // Too fresh to tell from a live call: left alone.
      assert.deepStrictEqual(await recoverInterrupted(bucket), []);
      assert.ok(objects.has(`${dir}000001.wav`));

      // Later, any instance finds the pieces and rebuilds the recording.
      const later = new Date(Date.now() + 10 * 60_000);
      assert.deepStrictEqual(await recoverInterrupted(bucket, later), ["CAcrash"]);
      const crashBase = recordingPath("CAcrash", started);
      const got = objects.get(`${crashBase}.wav`) as Buffer;
      assert.strictEqual((got.length - 44) / 4, 1600, "everything up to the last checkpoint is there");
      assert.strictEqual(got.readUInt32LE(40), got.length - 44, "and it is a well formed WAV");
      assert.strictEqual(got.readInt16LE(44), ulawByteToPcm16(0x22), "first piece first");
      assert.strictEqual(got.readInt16LE(44 + 800 * 4), ulawByteToPcm16(0x33), "second piece after it");
      // Elle spoke after the caller's first 800 samples, so that is where she is,
      // across the boundary between the two pieces.
      assert.strictEqual(got.readInt16LE(44 + 900 * 4 + 2), ulawByteToPcm16(0x44), "Elle's side kept in step");
      assert.strictEqual(got.readInt16LE(44 + 400 * 4 + 2), ulawByteToPcm16(ULAW_SILENCE));
      assert.strictEqual(got.readInt16LE(44 + 1300 * 4 + 2), ulawByteToPcm16(ULAW_SILENCE));
      const crashMeta = JSON.parse(String(objects.get(`${crashBase}.json`)));
      assert.strictEqual(crashMeta.partial, true);
      assert.match(crashMeta.recovered, /stopped suddenly/);
      assert.strictEqual(crashMeta.from, "+1555", "who called survives the crash");
      assert.match(crashMeta.notice, /recorded/);
      assert.strictEqual(db.getRecording("CAcrash")?.status, "partial");
      assert.ok(![...objects.keys()].some((k) => k.startsWith(dir)), "the pieces are cleaned up");
      assert.deepStrictEqual(await recoverInterrupted(bucket, later), [], "a second sweep finds nothing to do");
      assert.strictEqual(joinWavs([]).length, 44);

      // Through the bridge: a live call writes checkpoints as it goes.
      const live = startCall("CAlive");
      callerSpeaks(live.phone, 10);
      const liveDir = partsPrefix("CAlive", new Date());
      await tick(20);
      assert.ok(objects.has(`${liveDir}call.json`), "the call announces itself to recovery as it starts");
      assert.deepStrictEqual(await recoverInterrupted(bucket, later, 0).then((r) => r.includes("CAlive")), false, "nothing to rebuild before the first piece");
      hangUp(live.phone);
      await flushRecordings();
      assert.ok(objects.has(`${recordingPath("CAlive", new Date())}.wav`));

      // The final upload failing leaves every piece, so recovery loses nothing.
      const rec2 = new CallRecorder();
      rec2.pushCaller(Buffer.alloc(1600, 0x22));
      const j2 = { ...job("CAupfail"), recorder: rec2 };
      const cp2 = new Checkpointer(bucket, j2, 0);
      await cp2.tick();
      rec2.pushCaller(Buffer.alloc(800, 0x33));
      const realPut2 = bucket.put;
      bucket.put = async (p, d, t) => {
        if (!p.includes("-in-progress/")) throw new Error("503 backend unavailable");
        return realPut2(p, d, t);
      };
      await saveRecording(bucket, { ...j2, checkpoints: cp2 }, { backoffMs: () => 1 });
      bucket.put = realPut2;
      assert.strictEqual(db.getRecording("CAupfail")?.status, "failed");
      assert.deepStrictEqual(await recoverInterrupted(bucket, later), ["CAupfail"]);
      const up = objects.get(`${recordingPath("CAupfail", started)}.wav`) as Buffer;
      assert.strictEqual((up.length - 44) / 4, 2400, "the whole call, including what came after the last timed checkpoint");
      assert.strictEqual(db.getRecording("CAupfail")?.status, "partial", "the failed outcome is replaced");
      db.saveRecordingOutcome({ callSid: "CAupfail", status: "empty", path: null, durationMs: 0, error: null });
    }

    // --- shutdown mid-call keeps what there is ---------------------------------
    call = startCall("CAmidcall");
    callerSpeaks(call.phone, 10);
    await flushRecordings();
    assert.strictEqual(db.getRecording("CAmidcall")?.status, "partial");
    assert.strictEqual(JSON.parse(String(objects.get(`${recordingPath("CAmidcall", started)}.json`))).partial, true);
    const before = objects.size;
    hangUp(call.phone);
    await flushRecordings();
    assert.strictEqual(objects.size, before, "hanging up afterwards does not save it a second time");

    // --- the daily update counts them -------------------------------------------
    db.recordCallStart("CAlost", "+1555");
    db.recordCallEnd("CAlost");
    let report = dailyReport(new Date(Date.now() + 1000), 10 * 86400);
    assert.deepStrictEqual(report.recordings, { saved: 3, missing: 1, of: 4 });
    assert.strictEqual(report.failures.total, 0, "a lost recording is not counted as a failed reply");
    const text = formatDailyReport(report);
    assert.match(text, /PROBLEM: 1 call of 4 in the last 24 hours was NOT recorded/);
    assert.match(text, /Recorded  3 of 4/);

    // --- switched on with no bucket: calls go ahead, and each is reported -------
    blob.setRecordingStore(undefined); // back to configuration: enabled, no bucket
    assert.ok(blob.recordingMisconfigured() && !blob.recordingActive());
    call = startCall("CAnobucket");
    assert.ok(!/this call is recorded/i.test(call.instructions), "no notice is spoken when nothing is being recorded");
    callerSpeaks(call.phone, 3);
    hangUp(call.phone);
    assert.strictEqual(db.getRecording("CAnobucket")?.status, "failed");
    assert.match(String(db.getRecording("CAnobucket")?.error), /RECORDING_BUCKET/);
    report = dailyReport(new Date(Date.now() + 1000), 10 * 86400);
    assert.strictEqual(report.recordings?.missing, 2);
  } finally {
    Object.assign(console, quiet);
    for (const suffix of ["", "-wal", "-shm"]) fs.rmSync(dbPath + suffix, { force: true });
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

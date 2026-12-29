import { config } from "../config";
import * as db from "../db";
import { BlobStore } from "./blob";
import { CallRecorder } from "./recorder";
import { joinWavs } from "./wav";

/**
 * Saving a finished call's recording, and keeping account of whether it worked.
 *
 * A recording that fails to upload is gone: the audio only ever existed in this
 * process's memory. So the upload is retried, and whatever the outcome it is
 * written to the `recordings` table, which is what lets the daily update and
 * the calls page say "12 of 12 calls recorded" or name the ones that were not.
 */

export interface RecordingJob {
  callSid: string;
  from: string;
  tier: string;
  startedAt: Date;
  recorder: CallRecorder;
  /** The notice the caller heard at the start of the call, word for word. */
  notice: string;
  /** True when the service was shutting down and the call was still going. */
  partial?: boolean;
  /** The call's checkpoints, removed once the whole recording is saved. */
  checkpoints?: Checkpointer;
}

export interface SaveOptions {
  attempts?: number;
  /** Wait before retry n (1-based). Injectable so tests do not sleep. */
  backoffMs?: (n: number) => number;
  now?: () => Date;
}

/** Where a call's two objects live. The day is the day the call started, UTC. */
export function recordingPath(callSid: string, startedAt: Date): string {
  return `${config.recording.prefix}/${startedAt.toISOString().slice(0, 10)}/${callSid}`;
}

/**
 * Where a call's pieces are kept while it is in progress. A separate top-level
 * prefix from the finished recordings, so finding leftover pieces never means
 * listing every recording ever made.
 */
export function partsPrefix(callSid: string, startedAt: Date): string {
  return `${config.recording.prefix}-in-progress/${startedAt.toISOString().slice(0, 10)}/${callSid}/`;
}

function sidecar(job: Omit<RecordingJob, "recorder">, extra: Record<string, unknown>): Buffer {
  return Buffer.from(
    JSON.stringify(
      {
        callSid: job.callSid,
        from: job.from,
        tier: job.tier,
        startedAt: job.startedAt.toISOString(),
        channels: { left: "caller", right: config.assistantName },
        notice: job.notice,
        ...extra,
        transcript: db.getTranscripts(job.callSid),
      },
      null,
      2
    )
  );
}

/**
 * Saves a call piece by piece while it is in progress.
 *
 * A finished call is uploaded whole when the caller hangs up, but until then
 * the audio exists only in this process. If the process dies without warning
 * (out of memory, a crash, the machine reclaimed) the whole call would go with
 * it. So every few seconds the newest stretch is written to the bucket; after
 * a sudden stop, recoverInterrupted() joins the pieces into the recording, and
 * what is lost is at most the last few seconds.
 */
export class Checkpointer {
  private n = 0;
  private busy: Promise<void> = Promise.resolve();
  private timer: NodeJS.Timeout | null = null;
  private readonly prefix: string;

  constructor(private store: BlobStore, private job: RecordingJob, everyMs = CHECKPOINT_MS) {
    this.prefix = partsPrefix(job.callSid, job.startedAt);
    // Who and when, written first: recovery needs it and cannot ask this process.
    this.busy = this.store
      .put(`${this.prefix}call.json`, sidecar(job, {}), "application/json")
      .then(() => undefined)
      .catch((e) => console.error(`[recording] could not start checkpoints for ${job.callSid}:`, e));
    if (everyMs > 0) {
      this.timer = setInterval(() => this.tick(), everyMs);
      this.timer.unref?.();
    }
  }

  /** Write whatever is new. One upload at a time; a slow one is not piled onto. */
  tick(): Promise<void> {
    const run = this.busy.then(async () => {
      const wav = this.job.recorder.takeSegment();
      if (!wav) return;
      const name = `${this.prefix}${String(++this.n).padStart(6, "0")}.wav`;
      try {
        await this.store.put(name, wav, "audio/wav");
      } catch (e) {
        // The audio is still in memory and in the final upload; only the
        // crash protection for this stretch is missing.
        console.error(`[recording] checkpoint ${this.n} failed for ${this.job.callSid}:`, e);
      }
    });
    this.busy = run;
    return run;
  }

  /** Stop the timer and wait for the upload in flight. */
  async stop(): Promise<void> {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    await this.busy;
  }

  /** The whole recording is safely saved; the pieces are no longer needed. */
  async discard(): Promise<void> {
    await this.stop();
    await removeAll(this.store, this.prefix);
  }
}

/** How often a call in progress is checkpointed. */
export const CHECKPOINT_MS = 5000;
/** Pieces untouched for this long belong to a call whose process is gone. */
export const ORPHAN_AFTER_MS = 2 * 60 * 1000;

async function removeAll(store: BlobStore, prefix: string): Promise<void> {
  try {
    for (const o of await store.list(prefix)) await store.remove(o.path);
  } catch (e) {
    console.error(`[recording] could not clean up ${prefix}:`, e);
  }
}

/**
 * Rebuild the recordings of calls that stopped suddenly.
 *
 * Looks for pieces no process is still adding to, joins each call's pieces
 * into one recording, files it where a normal recording goes, marks it as cut
 * short, and removes the pieces. Safe to run on every instance and repeatedly:
 * live calls are skipped because their pieces are fresh, and a call rebuilt by
 * one instance has no pieces left for the next to find.
 */
export async function recoverInterrupted(
  store: BlobStore,
  now = new Date(),
  orphanAfterMs = ORPHAN_AFTER_MS
): Promise<string[]> {
  const root = `${config.recording.prefix}-in-progress/`;
  const byCall = new Map<string, Array<{ path: string; updated: Date }>>();
  for (const o of await store.list(root)) {
    const dir = o.path.slice(0, o.path.lastIndexOf("/") + 1);
    byCall.set(dir, [...(byCall.get(dir) ?? []), o]);
  }
  const recovered: string[] = [];
  for (const [dir, objects] of byCall) {
    const newest = Math.max(...objects.map((o) => o.updated.getTime()));
    if (now.getTime() - newest < orphanAfterMs) continue; // still being written
    const [day, callSid] = dir.slice(root.length).split("/");
    try {
      const pieces: Buffer[] = [];
      for (const o of objects.filter((x) => x.path.endsWith(".wav")).sort((a, b) => a.path.localeCompare(b.path))) {
        const data = await store.read(o.path);
        if (data) pieces.push(data);
      }
      const base = `${config.recording.prefix}/${day}/${callSid}`;
      // If the full recording made it after all, the pieces are just leftovers.
      if (pieces.length && !(await store.read(`${base}.wav`))) {
        const wav = joinWavs(pieces);
        const durationMs = Math.round((wav.length - 44) / 4 / 8);
        let call: Record<string, unknown> = { callSid };
        try {
          call = JSON.parse(String((await store.read(`${dir}call.json`)) ?? "{}"));
        } catch {
          /* recover the audio even if the note about it is unreadable */
        }
        const meta = {
          ...call,
          callSid,
          recordedAt: now.toISOString(),
          durationMs,
          partial: true,
          recovered: "the service stopped suddenly during this call; rebuilt from checkpoints, the last few seconds may be missing",
          transcript: db.getTranscripts(callSid),
        };
        await store.put(`${base}.wav`, wav, "audio/wav");
        await store.put(`${base}.json`, Buffer.from(JSON.stringify(meta, null, 2)), "application/json");
        db.saveRecordingOutcome({ callSid, status: "partial", path: `${base}.wav`, durationMs, error: null });
        console.log(`[recording] recovered ${callSid} from ${pieces.length} checkpoints (${durationMs} ms)`);
        recovered.push(callSid);
      }
      for (const o of objects) await store.remove(o.path);
    } catch (e) {
      console.error(`[recording] could not recover ${callSid}:`, e);
      db.recordFailure("recording", new Error(`${callSid}: recovery failed: ${e instanceof Error ? e.message : e}`));
    }
  }
  return recovered;
}

const pending = new Set<Promise<unknown>>();

/** Uploads still in flight. Shutdown waits on this. */
export function pendingRecordings(): Promise<unknown> {
  return Promise.allSettled([...pending]);
}

/** A call that should have been recorded and could not be. */
export function noteUnrecorded(callSid: string, why: string): void {
  db.saveRecordingOutcome({ callSid, status: "failed", path: null, durationMs: 0, error: why });
  db.recordFailure("recording", new Error(`${callSid}: ${why}`));
}

export function saveRecording(store: BlobStore, job: RecordingJob, opts: SaveOptions = {}): Promise<void> {
  const p = run(store, job, opts);
  pending.add(p);
  void p.finally(() => pending.delete(p));
  return p;
}

async function run(store: BlobStore, job: RecordingJob, opts: SaveOptions): Promise<void> {
  const { callSid, recorder } = job;
  // One last piece first, so that if the upload below fails the checkpoints
  // hold the whole call and recovery loses nothing.
  await job.checkpoints?.tick();
  await job.checkpoints?.stop();
  if (recorder.isEmpty) {
    await job.checkpoints?.discard();
    // The stream opened and no audio ever arrived: nothing to keep, and not a failure.
    db.saveRecordingOutcome({ callSid, status: "empty", path: null, durationMs: 0, error: null });
    return;
  }
  const attempts = opts.attempts ?? 3;
  const backoff = opts.backoffMs ?? ((n) => 500 * 2 ** (n - 1));
  const now = opts.now ?? (() => new Date());
  const base = recordingPath(callSid, job.startedAt);
  const wav = recorder.toWav();
  const meta = sidecar(job, {
    recordedAt: now().toISOString(),
    durationMs: recorder.durationMs,
    partial: Boolean(job.partial),
  });

  let last: unknown = null;
  for (let n = 1; n <= attempts; n++) {
    try {
      const uri = await store.put(`${base}.wav`, wav, "audio/wav");
      await store.put(`${base}.json`, meta, "application/json");
      db.saveRecordingOutcome({
        callSid,
        status: job.partial ? "partial" : "saved",
        path: `${base}.wav`,
        durationMs: recorder.durationMs,
        error: null,
      });
      console.log(`[recording] ${callSid} -> ${uri} (${recorder.durationMs} ms${job.partial ? ", partial" : ""})`);
      await job.checkpoints?.discard();
      return;
    } catch (e) {
      last = e;
      console.error(`[recording] upload attempt ${n}/${attempts} failed for ${callSid}:`, e);
      if (n < attempts) await new Promise((r) => setTimeout(r, backoff(n)));
    }
  }
  const why = last instanceof Error ? last.message : String(last);
  db.saveRecordingOutcome({ callSid, status: "failed", path: null, durationMs: recorder.durationMs, error: why });
  // The checkpoints are left where they are: the recovery sweep will rebuild
  // the call from them, and replace this outcome when it does.
  db.recordFailure("recording", new Error(`${callSid}: upload failed after ${attempts} attempts: ${why}`));
}

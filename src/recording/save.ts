import { config } from "../config";
import * as db from "../db";
import { BlobStore } from "./blob";
import { CallRecorder } from "./recorder";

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
  if (recorder.isEmpty) {
    // The stream opened and no audio ever arrived: nothing to keep, and not a failure.
    db.saveRecordingOutcome({ callSid, status: "empty", path: null, durationMs: 0, error: null });
    return;
  }
  const attempts = opts.attempts ?? 3;
  const backoff = opts.backoffMs ?? ((n) => 500 * 2 ** (n - 1));
  const now = opts.now ?? (() => new Date());
  const base = recordingPath(callSid, job.startedAt);
  const wav = recorder.toWav();
  const meta = Buffer.from(
    JSON.stringify(
      {
        callSid,
        from: job.from,
        tier: job.tier,
        startedAt: job.startedAt.toISOString(),
        recordedAt: now().toISOString(),
        durationMs: recorder.durationMs,
        partial: Boolean(job.partial),
        channels: { left: "caller", right: config.assistantName },
        notice: job.notice,
        transcript: db.getTranscripts(callSid),
      },
      null,
      2
    )
  );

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
      return;
    } catch (e) {
      last = e;
      console.error(`[recording] upload attempt ${n}/${attempts} failed for ${callSid}:`, e);
      if (n < attempts) await new Promise((r) => setTimeout(r, backoff(n)));
    }
  }
  const why = last instanceof Error ? last.message : String(last);
  db.saveRecordingOutcome({ callSid, status: "failed", path: null, durationMs: recorder.durationMs, error: why });
  db.recordFailure("recording", new Error(`${callSid}: upload failed after ${attempts} attempts: ${why}`));
}

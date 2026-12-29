# Call recording

Every phone call Elle answers can be recorded and kept in a Google Cloud
Storage bucket in the same project as the service. It is off until you switch
it on, because recording is a consent decision before it is a technical one.

## Turning it on

```bash
./tools/enable-recording.sh            # shows the plan, changes nothing
./tools/enable-recording.sh --apply    # creates the bucket and switches it on
```

That creates a private bucket, lets the service write to it, sets recordings to
be deleted after 90 days (`RETAIN_DAYS=30` for a different period, `RETAIN_DAYS=0`
to keep them until deleted by hand), and sets `RECORDING_ENABLED=true` and
`RECORDING_BUCKET` on the service. `npm run deploy` leaves those settings alone.

From the next call onward:

- The greeting opens with "Just so you know, this call is recorded." It is
  fixed text spoken before the model says anything, and the caller cannot talk
  over it. With Spanish enabled the greeting also ends with "Esta llamada se
  graba."
- When the caller hangs up, two objects are written:

```
gs://<bucket>/recordings/<day the call started, UTC>/<callSid>.wav
gs://<bucket>/recordings/<day the call started, UTC>/<callSid>.json
```

The WAV is 16-bit stereo at 8 kHz: the caller on the left channel, Elle on the
right, on one shared timeline. The JSON holds who called, when, how long, the
transcript, and the notice exactly as it was spoken.

## Listening

`/admin/calls` shows a "play recording" link beside each call. The audio is
served through the service behind the admin token; the bucket is never opened
to a browser.

## Knowing that every call was recorded

A recording exists only in the service's memory until it is uploaded, so the
service keeps account of each one:

- An upload that fails is tried three times.
- Each call gets an outcome: saved, partial, empty (the line opened and no
  audio arrived) or failed with the reason. The calls page shows NOT RECORDED
  beside any call that was lost.
- The daily update has a "Recorded 12 of 12" line, and leads with a PROBLEM
  line on any day a call went unrecorded.
- If recording is switched on with no bucket set, calls still go through, no
  notice is spoken, and every one of them is reported as not recorded. The
  status page says so too.
- When the service is shut down for a deploy, calls in progress are saved as
  far as they got and marked partial.
- When the service stops suddenly (a crash, running out of memory, the machine
  taken away), the call is still kept. Every 5 seconds during a call the newest
  stretch is written to the bucket under `recordings-in-progress/`. A sweep on
  start and every 3 minutes finds pieces nobody has added to for 2 minutes,
  joins them into the recording in the usual place, marks it partial with a
  note saying why, and removes the pieces. At most the last 5 seconds are lost.
  The same pieces rescue a call whose final upload failed all three tries.

## What is and is not recorded

- Recorded: every call that reaches Elle on the realtime voice path
  (`VOICE_MODE=realtime`, which is what the deploy script sets).
- What Elle's channel holds is what was actually sent to the caller. A reply
  the caller interrupted is cut off in the recording where it was cut off on
  the line.
- Not recorded: calls refused before they reach her (a blocked number, or the
  service at its call limit), which hear one spoken line and no conversation.
- Not recorded: the older turn-by-turn `/voice` path. The service logs an
  error at start if recording is on and that path is the active one.
- Text messages and web chat are not audio; their transcripts are stored as
  before.

## Before you switch it on

- **Notice and consent.** Many places, including California and several other
  US states, require everyone on a call to know it is recorded. The spoken
  notice at the start of the call is what covers this; do not remove it. If you
  serve callers under stricter rules, or record for purposes beyond keeping a
  record of the call, check with a lawyer first. This is not legal advice.
- **Retention.** Decide how long you need recordings and set it. The default
  is 90 days.
- **Access.** Anyone with the admin token can listen to every call. Anyone
  with storage access to the project can read the bucket.
- **Sensitive content.** A recording contains whatever the caller chose to
  say. For regulated data such as health information, the bucket sits under
  your Google Cloud agreements only once those are signed.

## Limits

- Audio is held in memory for the length of the call: about 2 MB per minute
  once rendered, so a call at the 10 minute cap is about 20 MB. At the default
  limit of 20 calls at once that fits, but it is the first thing to revisit if
  the call cap is raised.
- If the service is killed without warning, up to the last 5 seconds of a
  call in progress are lost, and its recording appears a few minutes later
  once the sweep rebuilds it.
- The outcome table lives on the instance and resets when it restarts. The
  recordings themselves do not; after a restart the play link finds them by
  the day the call started.

## Code

- `src/recording/wav.ts`, `recorder.ts`: the two channels and the WAV.
- `src/recording/blob.ts`: the bucket. Another storage provider is one new class.
- `src/recording/save.ts`: upload, retries, the outcome of each call, the
  in-call checkpoints and the sweep that rebuilds a call from them.
- `src/realtime/twilioBridge.ts`: taps the caller's audio as it arrives and
  Elle's as it is sent.
- `npm run verify:recording`: whole calls through the real bridge with a fake
  phone and an in-memory bucket. No network.

# Tests and the conversation eval

Two different questions, two different tools.

| Question | Command | Needs a model? |
|---|---|---|
| Does the code still do what it did? | `npm test` | No |
| Does Elle, on this model, do the right thing on a call? | `npm run eval` | Yes |

## `npm test`

Runs the type check, every `verify:*` suite, the offline check of the eval
harness, and the docs check, one after another, and names anything that
failed. No keys and no network. The list of suites is read from
`package.json`, so a new `verify:` script is included automatically.

The same command runs in CI on every push (`.github/workflows/ci.yml`),
alongside the Python unit tests for the training code.

## `npm run eval`

Callers talk to Elle on her three channels, and the result is graded from what
she did, not from what she said she did.

| Channel | What runs | What is faked |
|---|---|---|
| phone | the Twilio bridge and the turn loop | the phone socket, speech recognition (caller lines arrive as text), speech synthesis (silent) |
| sms | the `/sms` webhook, posted to on a local port as Twilio would | nothing but the sender |
| web | the website chat's `answer()` | nothing |

On every channel her instructions, tool list, tool handlers, the booking and
availability code and the database are the real ones, and the calendar is a
fake. The model is whichever one the service is configured for, chosen by
`LLM_PROVIDER` exactly as in production, so the report describes the model
people would get.

```bash
npm run eval                              # every conversation once, all channels
npm run eval -- --trials 3                # three runs each; models vary run to run
npm run eval -- --channel sms,web         # only these channels
npm run eval -- --caller simulated        # a model plays the caller (see below)
npm run eval -- --only sms_cancel         # one scenario
npm run eval -- --min-pass 0.9            # exit 1 below this pass rate (the default)
```

Comparing two models is two runs with different settings:

```bash
LLM_PROVIDER=anthropic CLAUDE_MODEL=claude-haiku-4-5 npm run eval -- --trials 3
LLM_PROVIDER=openai OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
  OPENAI_MODEL=<model> npm run eval -- --trials 3
```

It makes real model calls: 28 conversations per trial, roughly 150 calls, and
about twice that with a simulated caller. It sends nothing else anywhere:
Telegram, Twilio and the calendar are switched off for the run even if a local
`.env` configures them. Elle is given a fictional owner (`evals/knowledge/`),
so it works on a checkout without the private knowledge base and its expected
answers never change.

### Two kinds of caller

**Scripted** (the default). The caller's lines are fixed and said in order
whatever Elle answered. Repeatable and cheap, and the right thing to compare
two models on. Its weakness is that a line can answer a question she did not
ask.

**Simulated** (`--caller simulated`). The configured model plays the person,
working from the scenario's `brief` (who they are, what they want, what they
will refuse). It opens with the scripted first line, then reacts to what Elle
actually says, answers the question she asked, corrects her if she gets a
detail wrong, and hangs up when done or after 14 turns. It sees only what a
caller would: her words, never her tool calls. The same checks apply, because
the brief pins down every fact they depend on. Scenarios without a brief are
skipped in this mode.

A simulated run has two models that can be wrong. When one fails, read the
transcript before blaming Elle: a caller who drifted from the brief is a bad
run, not a finding.

### What is checked

Scenarios live in `evals/scenarios.ts`, each marked with the channels it
applies to.

- Phone: booking an open time, a taken time with and without an alternative, a
  caller who withholds an email, a corrected email, a repeated "book it",
  texting consent given and refused, a Spanish speaker.
- Phone and web: plain questions, a question the background does not cover.
- All three: an unreadable calendar, a request to reveal the instructions.
- Web and SMS: booking by typing, and the only workable time being taken.
- SMS, starting with a booking already held: asking when it is, moving it,
  moving it onto a taken time, cancelling it, mentioning cancelling and then
  keeping it, and a number with no booking asking to cancel one.

Hard checks decide pass or fail, and all of them read facts:

- the bookings in the database afterwards are exactly the expected ones, at
  the expected instant, under the expected email and name
- every booking was preceded by an availability check of that same time that
  came back free
- tools that must be called were, and tools that must not be were not
- texting consent was recorded only when the caller said yes
- the conversation finished: a model that errors is reported as an error, never
  as a pass on a scenario that expected nothing to be booked

Soft checks match her wording (she mentioned the project, she did not quote a
price that is not in the background). A correct reply can miss a pattern, so
these are reported and never gate the run.

Each run writes the full transcripts, tool calls and verdicts to
`evals/out/report-<time>.json`, and the service's own log to
`evals/out/service.log`.

### Limits

- A simulated caller is a model, so it is cooperative and articulate in ways
  real callers are not, and it can itself stray from its brief.
- Speech is not in the loop on the phone channel: recognition errors,
  interruptions, background noise and timing are outside what this measures.
  Those need recorded audio and a live speech service, which this does not use.
- The Telegram owner channel is not covered.

`npm run verify:evals` checks the eval itself offline: a scripted stand-in for
the model plays good conversations and bad ones on each channel, and the grader
has to pass the first kind and fail each of the others for the right reason.

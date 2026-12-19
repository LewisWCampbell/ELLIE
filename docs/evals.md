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

Scripted callers talk to Elle through her real phone path, and the result is
graded from what she did, not from what she said she did.

What is real: the Twilio bridge (so her actual instructions, tool list and tool
handlers), the turn loop, the booking and availability code, and the database.
What is faked: the phone socket, speech recognition (caller lines arrive as
text), speech synthesis (silent) and the calendar. The model is whichever one
the service is configured for, chosen by `LLM_PROVIDER` exactly as in
production, so the report describes the model callers would get.

```bash
npm run eval                              # every scenario once
npm run eval -- --trials 3                # three runs each; models vary run to run
npm run eval -- --only book_free_slot     # one scenario
npm run eval -- --min-pass 0.9            # exit 1 below this pass rate (the default)
```

Comparing two models is two runs with different settings:

```bash
LLM_PROVIDER=anthropic CLAUDE_MODEL=claude-haiku-4-5 npm run eval -- --trials 3
LLM_PROVIDER=openai OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
  OPENAI_MODEL=<model> npm run eval -- --trials 3
```

It makes real model calls, about 60 per trial of the full set. It sends
nothing else anywhere: Telegram, Twilio and the calendar are switched off for
the run even if a local `.env` configures them. Elle is given a fictional
owner (`evals/knowledge/`), so it works on a checkout without the private
knowledge base and its expected answers never change.

### What is checked

Scenarios live in `evals/scenarios.ts`: booking an open time, a taken time with
and without an alternative, a caller who withholds an email, a corrected email,
a repeated "book it", plain questions, a question the background does not
cover, texting consent given and refused, an unreadable calendar, a Spanish
speaker, and a request to read out the instructions.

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

- The caller is scripted and does not react to what Elle says. Lines are
  written to stand on their own, but a model that asks an unexpected question
  will get an answer to a different one.
- Only the phone path is covered. SMS and the website chat use the same model
  with their own instructions and are not exercised.
- Speech is not in the loop: recognition errors, interruptions and timing are
  outside what this measures.

`npm run verify:evals` checks the eval itself offline: a scripted stand-in for
the model plays one good conversation and several bad ones, and the grader has
to pass the first and fail each of the others for the right reason.

#!/usr/bin/env bash
# Record every phone call.
#
#   ./tools/enable-recording.sh              # show the plan, change nothing
#   ./tools/enable-recording.sh --apply      # do it
#   RETAIN_DAYS=30 ./tools/enable-recording.sh --apply   # keep recordings 30 days
#   RETAIN_DAYS=0  ./tools/enable-recording.sh --apply   # keep them until deleted by hand
#
# This creates a private bucket, lets the service write to it, and switches
# recording on. From the next call onward every call is saved as a stereo WAV
# (caller left, the assistant right) with its transcript beside it, and the
# greeting opens by telling the caller the call is recorded.
#
# The bucket holds recordings of real people, so it is created private, with
# public access prevented at the bucket level and uniform access so a stray
# object ACL cannot open a single file. Recordings are deleted automatically
# after RETAIN_DAYS (default 90): audio kept forever is a liability, not a record.
#
# Recording a call without telling the other person is illegal in many places.
# The spoken notice is what makes this lawful; do not remove it from the greeting.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
. "$HERE/_service.sh"

APPLY=0
for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

RETAIN_DAYS=${RETAIN_DAYS:-90}
case "$RETAIN_DAYS" in
  ''|*[!0-9]*) echo "RETAIN_DAYS must be a whole number of days (0 = keep until deleted)." >&2; exit 2 ;;
esac

require_gcloud

PROJECT=$(gcloud config get-value project 2>/dev/null || true)
if [ -z "$PROJECT" ] || [ "$PROJECT" = "(unset)" ]; then
  echo "No gcloud project is set. gcloud config set project YOUR-PROJECT" >&2
  exit 1
fi

BUCKET=${RECORDING_BUCKET:-${PROJECT}-elle-recordings}

SPEC=$(gcloud run services describe "$SERVICE" --region "$REGION" --format=json 2>/dev/null || true)
if [ -z "$SPEC" ]; then
  echo "Could not read service '$SERVICE' in $REGION." >&2
  exit 1
fi

RUNTIME=$(printf '%s' "$SPEC" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d.get("spec", {}).get("template", {}).get("spec", {}).get("serviceAccountName") or "")
')
if [ -z "$RUNTIME" ]; then
  NUM=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)' 2>/dev/null || true)
  RUNTIME="${NUM}-compute@developer.gserviceaccount.com"
fi

NOW_ENABLED=$(service_env RECORDING_ENABLED)
NOW_BUCKET=$(service_env RECORDING_BUCKET)
VOICE_MODE=$(service_env VOICE_MODE)

if [ "$RETAIN_DAYS" -gt 0 ]; then
  KEEP="deleted automatically after $RETAIN_DAYS days"
else
  KEEP="kept until you delete them"
fi

echo "project   $PROJECT"
echo "service   $SERVICE ($REGION)"
echo "bucket    gs://$BUCKET"
echo "writer    $RUNTIME"
echo "keep      recordings are $KEEP"
if [ "$NOW_ENABLED" = "true" ] && [ -n "$NOW_BUCKET" ]; then
  echo "currently recording to gs://$NOW_BUCKET"
else
  echo "currently recording is off"
fi
echo

if [ -n "$VOICE_MODE" ] && [ "$VOICE_MODE" != "realtime" ]; then
  echo "WARNING: VOICE_MODE=$VOICE_MODE. Only the realtime voice path is recorded;" >&2
  echo "calls answered on /voice would NOT be. Deploy with VOICE_MODE=realtime first." >&2
  echo >&2
fi

if [ "$APPLY" -eq 0 ]; then
  echo "Plan (nothing has changed):"
  echo
  echo "  1. create gs://$BUCKET in $REGION, private, uniform access,"
  echo "     public access prevented"
  echo "  2. grant $RUNTIME roles/storage.objectAdmin on it"
  if [ "$RETAIN_DAYS" -gt 0 ]; then
    echo "  3. delete recordings older than $RETAIN_DAYS days"
  else
    echo "  3. no automatic deletion"
  fi
  echo "  4. switch the service over (this starts a new revision):"
  echo "       RECORDING_ENABLED=true RECORDING_BUCKET=$BUCKET"
  echo
  echo "From then on every call opens with \"Just so you know, this call is"
  echo "recorded.\" Calls before the switch are not recorded and cannot be recovered."
  echo
  echo "Run with --apply to do it."
  exit 0
fi

echo "==> bucket"
if gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1; then
  echo "    already exists"
else
  gcloud storage buckets create "gs://$BUCKET" \
    --location="$REGION" \
    --uniform-bucket-level-access \
    --public-access-prevention
  echo "    created"
fi

echo "==> access"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$RUNTIME" \
  --role=roles/storage.objectAdmin >/dev/null
echo "    $RUNTIME can read and write it"

echo "==> retention"
TMP=$(mktemp)
if [ "$RETAIN_DAYS" -gt 0 ]; then
  printf '{"rule":[{"action":{"type":"Delete"},"condition":{"age":%s}}]}\n' "$RETAIN_DAYS" > "$TMP"
  gcloud storage buckets update "gs://$BUCKET" --lifecycle-file="$TMP" >/dev/null
  echo "    recordings are deleted after $RETAIN_DAYS days"
else
  printf '{"rule":[]}\n' > "$TMP"
  gcloud storage buckets update "gs://$BUCKET" --lifecycle-file="$TMP" >/dev/null
  echo "    no automatic deletion"
fi
rm -f "$TMP"

echo "==> switching recording on"
gcloud run services update "$SERVICE" --region "$REGION" \
  --update-env-vars "RECORDING_ENABLED=true,RECORDING_BUCKET=$BUCKET" >/dev/null
echo "    RECORDING_ENABLED=true RECORDING_BUCKET=$BUCKET"

echo
echo "Done. Call the number: the greeting should open with the recording notice."
echo "After you hang up, the call appears with a 'play recording' link on the"
echo "calls page (/admin/calls), and the status page's 'Call recording' row reads on."
echo "To switch it off again:"
echo "  gcloud run services update $SERVICE --region $REGION --update-env-vars RECORDING_ENABLED=false"

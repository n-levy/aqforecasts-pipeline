#!/bin/sh
# Store the GitHub token for the Cloudflare trigger, safely.
#
# Use: copy the token (GitHub, aqforecasts-trigger) to the clipboard, then in
# Terminal, in this folder, run:   sh set-token.sh
#
# The token is read from the clipboard only. It is never printed, never
# written to a file and never appears in the shell history. The script checks
# the token against GitHub first and stores it only if it works.

REPO="n-levy/aqforecasts-pipeline"
API="https://api.github.com/repos/$REPO"
TOKEN="$(pbpaste | tr -d '[:space:]')"

case "$TOKEN" in
  github_pat_*) ;;
  *) echo "The clipboard does not hold a fine-grained GitHub token (it should start with github_pat_). Copy the token and run again."; exit 1 ;;
esac

code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" "$API")
echo "1. Can the token see $REPO?            HTTP $code (need 200)"
[ "$code" = "200" ] || { echo "Stopped: the token cannot see the repository. Check its owner (n-levy) and repository selection."; exit 1; }

code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
  -H "Content-Type: application/json" -d '{"ref":"main","inputs":{"dry_run":"true"}}' "$API/actions/workflows/lock-day.yml/dispatches")
echo "2. Can the token start a workflow?       HTTP $code (need 204)"
[ "$code" = "204" ] || { echo "Stopped: the token cannot start workflows. Check that Actions is 'Read and write'."; exit 1; }
echo "   (This started one dry-run lock; if today is already locked it just says so.)"

printf '%s' "$TOKEN" | npx wrangler@latest secret put GITHUB_TOKEN
echo "3. Stored in the Cloudflare Worker. The next trigger time will use it."

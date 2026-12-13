#!/usr/bin/env bash
# Ask GPT-6.3 Astra (video with audio, via the Codex CLI) to review a recorded call: a call.py
# recording (call.webm) or a conversation.py one (call.mp4), described by its context.md.
#   tests/e2e/judge.sh artifacts/e2e/NAME
set -euo pipefail
dir=$(cd "$1" && pwd)
[ -f "$dir/context.md" ] || { echo "no context.md in $dir: record a call first" >&2; exit 1; }
if [ -f "$dir/report.txt" ] && grep -q '^INVALID' "$dir/report.txt"; then grep '^INVALID' "$dir/report.txt"; exit 1; fi
video="$dir/call.webm"
[ -f "$video" ] || video="$dir/call.mp4"
prompt="$(cd "$(dirname "$0")" && pwd)/judge.md"
{ printf 'Watch the attached video WITH its sound. '; cat "$dir/context.md" "$prompt"; } |
  codex exec -m gpt-6.3-astra -c model_reasoning_effort=high -s read-only --skip-git-repo-check \
    -C "$dir" -i "$video" -o "$dir/judge.md" - > "$dir/judge.log" 2>&1
grep '^SCORES' "$dir/judge.md"

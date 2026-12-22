#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] nix build .#default"
PKG_OUT="$(nix build .#default --no-link --print-out-paths)"
BIN="$PKG_OUT/bin/llm-quota"

echo "[2/5] check exit code 255 when no provider binary is in PATH"
EMPTY_BIN="$(mktemp -d)"
trap 'rm -rf "$EMPTY_BIN"' EXIT
set +e
OUTPUT=$(env -u LLM_QUOTA_AGY_BIN PATH="$EMPTY_BIN" "$BIN" usage get-antigravity-usage 2>&1)
STATUS=$?
set -e
echo "$OUTPUT"
if [ "$STATUS" -ne 255 ]; then
  echo "expected exit code 255, got $STATUS"
  exit 1
fi

echo "[3/5] check subcommands are exposed"
HELP_OUTPUT=$("$BIN" usage help 2>&1)
for sub in get-antigravity-usage get-claude-usage get-codex-usage get-grok-usage list-usages; do
  echo "$HELP_OUTPUT" | grep -q "$sub"
done

echo "[4/5] check custom binary name (agt.agent001) with stub executable"
cat > "$EMPTY_BIN/agt.agent001" <<'EOF'
#!/bin/sh
if [ "$1" != "usage" ] || [ "$2" != "--json" ]; then
  echo "unexpected args: $*" >&2
  exit 1
fi
printf '%s\n' '{"status":"SUCCESS","command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":[{"id":"gemini-weekly","name":"Weekly Limit Remaining","window":"weekly","remaining_fraction":0.92,"reset_time":"2026-12-06T15:25:30Z"},{"id":"gemini-5h","name":"Five Hour Limit Remaining","window":"5h","remaining_fraction":0.99,"reset_time":"2026-12-01T01:31:18Z"}]}]}}}'
EOF
chmod +x "$EMPTY_BIN/agt.agent001"

STUB_OUTPUT=$(PATH="$EMPTY_BIN" "$BIN" usage get-antigravity-usage --binary agt.agent001)
echo "$STUB_OUTPUT" | grep -q '"Binary": "agt.agent001"'
echo "$STUB_OUTPUT" | grep -q '"RemainingPercent": 92.0'

echo "[5/5] package verification passed"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] nix build .#default"
nix build .#default >/dev/null

echo "[2/5] check exit code 255 when no provider binary is in PATH"
EMPTY_BIN="$(mktemp -d)"
set +e
OUTPUT=$(env -u LLM_QUOTA_AGY_BIN PATH="$EMPTY_BIN" ./result/bin/llm-quota usage get-antigravity-usage 2>&1)
STATUS=$?
set -e
echo "$OUTPUT"
if [ "$STATUS" -ne 255 ]; then
  rm -rf "$EMPTY_BIN"
  echo "expected exit code 255, got $STATUS"
  exit 1
fi

echo "[3/5] check subcommands are exposed"
HELP_OUTPUT=$(./result/bin/llm-quota usage help 2>&1)
for sub in get-antigravity-usage get-claude-usage get-codex-usage get-grok-usage list-usages; do
  echo "$HELP_OUTPUT" | grep -q "$sub"
done

echo "[4/5] check custom binary name (agt.agent001) with stub executable"
cat > "$EMPTY_BIN/agt.agent001" <<'EOF'
#!/bin/sh
printf 'Gemini Models\tWeekly Limit Remaining\t92%%\t2026-12-06T15:25:30Z\n'
printf 'Gemini Models\tFive Hour Limit Remaining\t99%%\t2026-12-01T01:31:18Z\n'
EOF
chmod +x "$EMPTY_BIN/agt.agent001"

STUB_OUTPUT=$(PATH="$EMPTY_BIN" ./result/bin/llm-quota usage get-antigravity-usage --binary agt.agent001)
echo "$STUB_OUTPUT" | grep -q '"Binary": "agt.agent001"'
echo "$STUB_OUTPUT" | grep -q '"RemainingPercent": 92.0'
rm -rf "$EMPTY_BIN"

echo "[5/5] package verification passed"

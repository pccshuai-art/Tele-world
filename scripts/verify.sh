#!/usr/bin/env bash
# Verify Tele-world has no action-CFG logic, stays self-contained, and compiles.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
PATTERN='action_guidance|enable_action_condition_null|drop_action_condition|\baction_cfg\b|Action CFG'

# docs/ACTION_CFG.md intentionally documents the removed feature, so exclude it.
HITS="$(grep -rniE "$PATTERN" src configs \
  --include='*.py' --include='*.json' --include='*.yaml' --include='*.toml' || true)"
if [ -n "$HITS" ]; then
  echo "FAIL [no-action-cfg]: action-CFG token found in src/ or configs/:"
  echo "$HITS"
  fail=1
else
  echo "ok   [no-action-cfg]: no action-CFG token in src/ or configs/"
fi

# All internal Python imports must stay inside the bundled teleworld package.
EXT="$(grep -rnE '^[[:space:]]*(from|import) (cosmos_framework|imaginaire|projects)\.' \
  src --include='*.py' || true)"
if [ -n "$EXT" ]; then
  echo "FAIL [self-contained]: external package import found:"
  echo "$EXT"
  fail=1
else
  echo "ok   [self-contained]: no external cosmos_framework/imaginaire imports"
fi

# Syntax check every Python file without executing it.
PY_OK=1
N=0
# PYTHONDONTWRITEBYTECODE keeps the syntax check from leaving __pycache__ trees.
while IFS= read -r -d '' f; do
  N=$((N + 1))
  PYTHONDONTWRITEBYTECODE=1 python3 -c 'import sys; compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1], "exec")' "$f" \
    >/dev/null 2>&1 || { echo "FAIL [syntax]: $f"; PY_OK=0; }
done < <(find src -name '*.py' -print0)
if [ "$PY_OK" -eq 1 ]; then
  echo "ok   [syntax]: all $N Python files compile"
else
  fail=1
fi

# Checkpoint-facing auto_map target module must be present.
if grep -q 'teleworld.runtime.inference.model' configs/humanego_edge_15hz.json \
  && [ -f src/teleworld/runtime/inference/model.py ]; then
  echo "ok   [checkpoint-compat]: auto_map target module exists"
else
  echo "FAIL [checkpoint-compat]: auto_map target missing"
  fail=1
fi

exit "$fail"

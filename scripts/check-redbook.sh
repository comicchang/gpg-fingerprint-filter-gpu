#!/usr/bin/env bash
# Lightweight guard for the project redbook.
# It does not prove correctness; it only stops the most common regressions:
# missing header/watermark, a redbook without [H] citations, and the
# user-rejected "performance attribution" wording creeping back in.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RB="$ROOT/docs/GOLDEN-RULES.md"
TB="$ROOT/docs/TROUBLESHOOTING-PLAYBOOK.md"
AP="$ROOT/docs/SPEC-APPENDIX.md"

for f in "$RB" "$TB" "$AP"; do
    [ -f "$f" ] || { echo "redbook-check: missing $f" >&2; exit 1; }
done

grep -q '当前版本' "$RB" || { echo "redbook-check: missing version header" >&2; exit 1; }
grep -q '已合入水位线' "$RB" || { echo "redbook-check: missing watermark" >&2; exit 1; }
grep -Eq '\[H\] 20[0-9]{2}-' "$RB" || { echo "redbook-check: no dated [H] citations" >&2; exit 1; }

# The user's current rule is to stop comparing Slang with the manual path and
# stop attributing the 5.2x result; both must stay visible.
grep -q '不再讨论 Slang 与手工路径' "$RB" || { echo "redbook-check: missing 'stop comparing Slang/manual' rule" >&2; exit 1; }
grep -q '不再做 5.2×/unroll 归因' "$RB" || { echo "redbook-check: missing the no-attribution rule" >&2; exit 1; }

if grep -Eiq 'not a Slang-specific|not a better algorithm|unroll is the 5\.2' "$RB" "$TB"; then
    echo "redbook-check: rejected attribution wording found in redbook" >&2
    exit 1
fi

version=$(grep -m1 '当前版本' "$RB" | sed -E 's/.*`([^`]+)`.*/\1/')
echo "redbook-check: OK ($version)"

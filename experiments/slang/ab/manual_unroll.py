#!/usr/bin/env python3
"""Expand the three dynamic-round loops in the dumped Vulkan ed25519 GLSL.

The production generator emits `#pragma unroll` before these loops, but glslang/shaderc
does not honor it for this shader: the SPIR-V keeps dynamic `wA[(i)&15]` indexing and
runs ~5x slower than the fully expanded form on MoltenVK. This script is a control for
the Slang A/B, not a production code path.

Usage: manual_unroll.py <input.glsl> <output.glsl>
"""

import re
import sys


def replace_once(src: str, pattern: str, replacement: str, label: str) -> str:
    out, count = re.subn(pattern, replacement, src, count=1, flags=re.S)
    if count != 1:
        raise SystemExit(f"manual_unroll: could not find {label} loop")
    return out


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src = open(sys.argv[1], encoding="utf-8").read()

    pre14 = "\n".join(
        f"        RND0_2(job.c0.wk_2_15[{i}], job.c0.wk_2_15[{i}]);" for i in range(14)
    )
    src = replace_once(
        src,
        r"\s*#pragma unroll\s*\n\s*for \(int i = 0; i < 14; i\+\+\) \{\s*\n"
        r"\s*u32 wk = job\.c0\.wk_2_15\[i\];\s*\n\s*RND0_2\(wk, wk\);\s*\n\s*\}",
        "\n" + pre14,
        "14-round RND0",
    )

    mid = "\n".join(
        f"        {{ u32 wiA = EXPAND_W(wA, {i}); u32 wiB = EXPAND_W(wB, {i}); "
        f"RND2_2(wiA + SHA1_K2, wiB + SHA1_K2); }}"
        for i in range(41, 60)
    )
    src = replace_once(
        src,
        r"\s*#pragma unroll\s*\n\s*for \(int i = 41; i < 60; i\+\+\) \{\s*\n"
        r"\s*u32 wiA = EXPAND_W\(wA, i\);\s*\n\s*u32 wiB = EXPAND_W\(wB, i\);\s*\n"
        r"\s*RND2_2\(wiA \+ SHA1_K2, wiB \+ SHA1_K2\);\s*\n\s*\}",
        "\n" + mid,
        "41..59 RND2",
    )

    tail = "\n".join(
        f"        {{ u32 wiA = EXPAND_W(wA, {i}); u32 wiB = EXPAND_W(wB, {i}); "
        f"RND1_2(wiA + SHA1_K3, wiB + SHA1_K3); }}"
        for i in range(60, 80)
    )
    src = replace_once(
        src,
        r"\s*#pragma unroll\s*\n\s*for \(int i = 60; i < 80; i\+\+\) \{\s*\n"
        r"\s*u32 wiA = EXPAND_W\(wA, i\);\s*\n\s*u32 wiB = EXPAND_W\(wB, i\);\s*\n"
        r"\s*RND1_2\(wiA \+ SHA1_K3, wiB \+ SHA1_K3\);\s*\n\s*\}",
        "\n" + tail,
        "60..79 RND1",
    )

    if "#pragma unroll" in src:
        raise SystemExit("manual_unroll: an unexpected #pragma unroll remains")
    open(sys.argv[2], "w", encoding="utf-8").write(src)


if __name__ == "__main__":
    main()
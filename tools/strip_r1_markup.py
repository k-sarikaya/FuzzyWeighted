"""Deterministically strip legacy R1 \\rev{...} and table color-hook markup.

Keeps preamble definitions (\\newcommand{\\rev}, \\def\\rev, \\newif\\ifmarked)
intact so that fresh R2 edits can be wrapped cleanly with \\rev{...}.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"


def unwrap_rev(text: str) -> str:
    """Replace every \\rev{<inner>} with <inner>, respecting nested braces."""
    out: list[str] = []
    i = 0
    n = len(text)
    needle = r"\rev{"
    while i < n:
        pos = text.find(needle, i)
        if pos == -1:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        j = pos + len(needle)
        depth = 1
        while j < n and depth > 0:
            ch = text[j]
            if ch == "\\" and j + 1 < n and text[j + 1] in ("{", "}", "\\"):
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth != 0:
            raise ValueError(f"Unbalanced braces starting at offset {pos}")
        inner = text[pos + len(needle):j - 1]
        out.append(unwrap_rev(inner))
        i = j
    return "".join(out)


def strip_color_hook(text: str) -> str:
    return re.sub(r"^[ \t]*\\ifmarked\\color\{blue\}\\fi[ \t]*\r?\n", "", text, flags=re.MULTILINE)


def process_tex(path: Path) -> int:
    raw = path.read_text(encoding="utf-8")
    marker = r"\begin{document}"
    if marker in raw:
        idx = raw.index(marker)
        head, body = raw[:idx], raw[idx:]
    else:
        head, body = "", raw
    count_rev = body.count(r"\rev{")
    cleaned_body = strip_color_hook(unwrap_rev(body))
    if cleaned_body != body:
        path.write_text(head + cleaned_body, encoding="utf-8")
    return count_rev


def main() -> None:
    targets = [
        MS / "manuscript.tex",
        MS / "supplementary.tex",
        MS / "table_rts_cost_c1_menu_v14.tex",
        MS / "table_rts_cost_v14.tex",
        MS / "table_rts_envelope_v14.tex",
        MS / "table_rts_mf_for_v14.tex",
    ]
    total = 0
    for p in targets:
        n = process_tex(p)
        total += n
        print(f"stripped {n:2d} \\rev{{}} from {p.name}")
    print(f"total \\rev{{}} unwrapped: {total}")


if __name__ == "__main__":
    main()

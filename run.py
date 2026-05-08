#!/usr/bin/env python3
"""
Convert miner.txt (Chrome DevTools object dump and/or broken JSON prefix) -> valid JSON.

Usage:
  python run.py miner.txt                     # writes miner.fixed.json beside input
  python run.py miner.txt -o custom.json

Input shapes supported:
  1) Full manager/console paste: top lines like `{,…}`, then `items`, `:`, condensed `[{...}]`,
     optional `[0 … 99]` range headers, then repeated index / `:` / expanded fields (current miner.txt).
  2) Legacy: partially valid `{"items":[...]}` plus the same expanded dump appended.

Output: {"items": [ ... ]} matching miner.json style.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any, List


FIELD_ORDER = [
    "annotation_score",
    "created_at",
    "f1_score",
    "final_score",
    "id",
    "log",
    "miner_hotkey",
    "miner_uid",
    "precision",
    "recall",
    "response_time",
    "task_id",
    "validator_hotkey",
    "validator_uid",
    "vcf_score",
    "weight",
]


def _parse_numeric_token(text: str) -> int | float:
    """Parse DevTools number text; use int when the token has no fractional part (JSON matches manager style)."""
    st = text.strip()
    if re.fullmatch(r"-?\d+", st):
        return int(st)
    return float(st)

def _fix_missing_commas_between_props(text: str) -> str:
    """Add missing commas between object properties ('log' strings often lack a trailing comma)."""
    keys = "|".join(re.escape(k) for k in FIELD_ORDER)
    key_line = re.compile(rf'^\s*"(?:{keys})"\s*:')
    lines = text.splitlines()
    out: List[str] = []
    for i, line in enumerate(lines):
        if i > 0 and key_line.match(line):
            prev = out[-1].rstrip()
            if prev.endswith((":", ",", "{", "[", "}")) or prev.endswith("},"):
                pass
            elif not prev.endswith(","):
                out[-1] = out[-1].rstrip() + ","
        out.append(line)
    return "\n".join(out)


def _fix_prefix_commas(text: str) -> str:
    """Insert missing commas between adjacent `}` `{` array elements."""
    pattern = re.compile(r"(\})\s*\n(\s*\{)")
    prev_out: str | None = None
    out = text
    while out != prev_out:
        prev_out = out
        out = pattern.sub(r"\1,\n\2", out)
    return out


def _find_expanded_item_start(lines: List[str]) -> int:
    """
    First line index where a DevTools array element begins: digit, then ':', then (after optional
    condensed `{...}` line) the key `annotation_score`.
    Skips miner_uid / validator_uid values (digit line whose previous nonempty line is ':').
    """
    n = len(lines)
    for idx in range(n):
        stripped = lines[idx].strip()
        if not stripped.isdigit():
            continue
        j = idx - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        if j >= 0 and lines[j].strip() == ":":
            continue
        k = idx + 1
        while k < n and not lines[k].strip():
            k += 1
        if k >= n or lines[k].strip() != ":":
            continue
        m = _skip_condensed_summary(lines, k + 1)
        while m < n and not lines[m].strip():
            m += 1
        if m < n and lines[m].strip() == "annotation_score":
            return idx
    return -1


def _looks_like_full_devtools_root(lines: List[str]) -> bool:
    """Paste that starts as an expanded console object `{,…}` with `items` key (unquoted)."""
    nonempty: List[str] = []
    for ln in lines[:120]:
        if ln.strip():
            nonempty.append(ln.strip())
            if len(nonempty) >= 2:
                break
    if len(nonempty) < 2:
        return False
    first, second = nonempty[0], nonempty[1]
    return first.startswith("{") and second == "items"


def _find_console_start(lines: List[str]) -> int:
    """First line index that looks like a DevTools array index (digit-only, not after ':')."""

    def prev_nonempty(prev_idx: int) -> tuple[str, int]:
        k = prev_idx
        while k >= 0:
            ln = lines[k].rstrip()
            if ln.strip():
                return ln, k
            k -= 1
        return "", -1

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            continue
        prev_line, _ = prev_nonempty(idx - 1)
        if prev_line.strip() == ":":
            continue
        if not stripped.isdigit():
            continue
        if idx < 40:
            continue
        prev_st = prev_line.strip()
        if prev_st.endswith("}") or prev_st.endswith("},"):
            return idx
    return -1


def _read_scalar_or_string(lines: List[str], i: int, key: str) -> tuple[Any, int]:
    """Consume value for key starting at lines[i]; return (parsed_value, next_index)."""

    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        raise ValueError(f"unexpected EOF expecting value for {key}")

    def next_non_blank(start: int) -> int:
        j = start
        while j < len(lines) and not lines[j].strip():
            j += 1
        return j

    i = next_non_blank(i)

    string_keys = {
        "created_at",
        "id",
        "log",
        "miner_hotkey",
        "task_id",
        "validator_hotkey",
    }
    int_keys = {"miner_uid", "validator_uid"}
    float_keys = {
        "annotation_score",
        "f1_score",
        "final_score",
        "precision",
        "recall",
        "response_time",
        "vcf_score",
        "weight",
    }

    if key in string_keys:
        if key == "log":
            return _read_json_string(lines, i, next_field="miner_hotkey")
        s, j = _read_json_string(lines, i, next_field=None)
        return s, j

    if key in int_keys:
        return int(lines[i].strip()), i + 1

    if key in float_keys:
        return _parse_numeric_token(lines[i]), i + 1

    raise ValueError(f"unknown field {key}")


def _read_json_string(
    lines: List[str], i: int, next_field: str | None
) -> tuple[str, int]:
    """
    Read a JSON-style double-quoted string that may span lines.
    If next_field is set and the string never closes, treat as truncated when that key appears.
    """
    buffer: List[str] = []
    state = "find_open"
    escape = False
    line_pos = 0
    cur = i

    while cur < len(lines):
        ln = lines[cur]
        if state == "find_open":
            stripped = ln.lstrip()
            if not stripped:
                cur += 1
                continue
            if stripped[0] != '"':
                raise ValueError(f"expected opening quote at line {cur + 1}")
            pos = ln.find('"')
            state = "in_string"
            line_pos = pos + 1
        else:
            line_pos = 0

        while cur < len(lines) and state == "in_string":
            ln = lines[cur]
            j = line_pos
            while j < len(ln):
                ch = ln[j]
                if escape:
                    escape = False
                    if ch == "n":
                        buffer.append("\n")
                    elif ch == "t":
                        buffer.append("\t")
                    elif ch == "r":
                        buffer.append("\r")
                    elif ch in '"\\':
                        buffer.append(ch)
                    else:
                        buffer.append("\\")
                        buffer.append(ch)
                    j += 1
                    continue
                if ch == "\\":
                    escape = True
                    j += 1
                    continue
                if ch == '"':
                    return "".join(buffer), cur + 1
                buffer.append(ch)
                j += 1

            if next_field is not None and cur + 1 < len(lines):
                nxt = lines[cur + 1].strip()
                if nxt == next_field:
                    return "".join(buffer), cur + 1

            cur += 1
            line_pos = 0

        if state == "find_open":
            continue

    return "".join(buffer), cur


def _skip_condensed_summary(lines: List[str], i: int) -> int:
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].lstrip().startswith("{"):
        i += 1
    return i


def _parse_console_items(lines: List[str], start: int) -> List[dict[str, Any]]:
    items: List[dict[str, Any]] = []
    i = start
    n = len(lines)

    while i < n:
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break
        if lines[i].strip() in ("]", "}", "],", "},"):
            break

        idx_line = lines[i].strip()
        if idx_line.startswith("[") and "]" in idx_line and re.search(r"\d", idx_line):
            i += 1
            continue
        if not idx_line.isdigit():
            raise ValueError(f"expected array index at line {i + 1}, got {idx_line!r}")
        i += 1
        while i < n and not lines[i].strip():
            i += 1
        if i >= n or lines[i].strip() != ":":
            raise ValueError(f"expected ':' after index at line {i + 1}")
        i += 1
        i = _skip_condensed_summary(lines, i)

        obj: dict[str, Any] = {}
        for key in FIELD_ORDER:
            while i < n and not lines[i].strip():
                i += 1
            if i >= n:
                raise ValueError(f"EOF while reading key {key}")
            if lines[i].strip() != key:
                raise ValueError(
                    f"expected key {key!r} at line {i + 1}, got {lines[i].strip()!r}"
                )
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            if i >= n or lines[i].strip() != ":":
                raise ValueError(f"expected ':' after {key} at line {i + 1}")
            i += 1
            val, i = _read_scalar_or_string(lines, i, key)
            obj[key] = val

        items.append(obj)

        while i < n and not lines[i].strip():
            i += 1
        if i < n and lines[i].strip() in ("]", "}"):
            break

    return items


def convert_text(text: str) -> dict[str, Any]:
    raw_lines = text.splitlines()

    # Case A: Full DevTools paste (current miner.txt from manager): no JSON wrapper.
    if _looks_like_full_devtools_root(raw_lines):
        start = _find_expanded_item_start(raw_lines)
        if start < 0:
            raise ValueError("full DevTools paste detected but could not locate first expanded item")
        console_lines = raw_lines[start:]
        while console_lines and not console_lines[-1].strip():
            console_lines.pop()
        if console_lines and console_lines[-1].strip() == "}":
            console_lines.pop()
            while console_lines and not console_lines[-1].strip():
                console_lines.pop()
        if console_lines and console_lines[-1].strip() == "]":
            console_lines.pop()
        items = _parse_console_items(console_lines, 0)
        return {"items": items}

    # Case B: Hybrid — valid-ish JSON prefix then pasted expansion after a closing brace line.
    console_start = _find_console_start(raw_lines)

    if console_start >= 0:
        prefix_lines = raw_lines[:console_start]
        prefix_text = "\n".join(prefix_lines).rstrip()
        console_lines = raw_lines[console_start:]
    else:
        prefix_text = text.rstrip()
        console_lines = []

    core = _fix_prefix_commas(_fix_missing_commas_between_props(prefix_text))
    core = core.rstrip()
    while core.endswith(","):
        core = core[:-1].rstrip()

    parsed: dict[str, Any] | None = None
    last_err: json.JSONDecodeError | None = None
    for suffix in ("", "\n    ]\n}", "\n]\n}"):
        try:
            parsed = json.loads(core + suffix)
            break
        except json.JSONDecodeError as exc:
            last_err = exc

    if parsed is None:
        raise ValueError(f"could not parse JSON prefix: {last_err}") from last_err

    prefix_items = list(parsed.get("items", []))

    if console_lines:
        while console_lines and not console_lines[-1].strip():
            console_lines.pop()
        if console_lines and console_lines[-1].strip() == "}":
            console_lines = console_lines[:-1]
            while console_lines and not console_lines[-1].strip():
                console_lines.pop()
        if console_lines and console_lines[-1].strip() == "]":
            console_lines = console_lines[:-1]
        suffix_items = _parse_console_items(console_lines, 0)
        all_items = prefix_items + suffix_items
    else:
        all_items = prefix_items

    return {"items": all_items}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repair miner manager export (.txt dump) -> valid JSON.",
    )
    parser.add_argument("input", help="Path to miner.txt (dump from manager/console)")
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON path (default: <input basename>.fixed.json beside input)",
        default=None,
    )
    args = parser.parse_args()

    in_path = args.input
    out_path = args.output
    if out_path is None:
        if in_path.lower().endswith(".txt"):
            base = in_path[:-4]
        else:
            base = in_path + ""
        out_path = base + ".json"

    with open(in_path, "r", encoding="utf-8", newline="") as f:
        text = f.read()

    try:
        result = convert_text(text)
    except Exception as e:
        sys.stderr.write(f"convert failed: {e}\n")
        return 1

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
        f.write("\n")

    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

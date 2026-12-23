from __future__ import annotations

import re
from typing import List


_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")
_CLAUSE_SPLIT = re.compile(r"(?<=[，,、：:])")


def clean_minutes(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", " ", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"[*_~]{1,3}", "", text)
    text = re.sub(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", " ", text, flags=re.M)

    lines = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            lines.append("")
            continue
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
            line = "，".join(cells)
        line = re.sub(r"^\s*([-*+]|\d+[.)、])\s+", "", line)
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _split_keep(pattern: re.Pattern, text: str) -> List[str]:
    parts = [p.strip() for p in pattern.split(text) if p and p.strip()]
    return parts


def _pack(units: List[str], max_chars: int) -> List[str]:
    packed: List[str] = []
    buf = ""
    for unit in units:
        if not buf:
            buf = unit
            continue
        joiner = "" if buf[-1] in "。！？!?；;，,、：:" else "。"
        if len(buf) + len(joiner) + len(unit) <= max_chars:
            buf += joiner + unit
        else:
            packed.append(buf)
            buf = unit
    if buf:
        packed.append(buf)
    return packed


def split_minutes(text: str, max_chars: int = 48) -> List[str]:
    cleaned = clean_minutes(text)
    if not cleaned:
        return []

    sentences: List[str] = []
    for block in cleaned.split("\n"):
        block = block.strip()
        if not block:
            continue
        sentences.extend(_split_keep(_SENT_SPLIT, block) or [block])

    units: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            units.append(sent)
            continue
        clauses = _split_keep(_CLAUSE_SPLIT, sent) or [sent]
        packed = _pack(clauses, max_chars)
        for item in packed:
            if len(item) <= max_chars:
                units.append(item)
            else:
                for i in range(0, len(item), max_chars):
                    units.append(item[i : i + max_chars])
    return _pack(units, max_chars)

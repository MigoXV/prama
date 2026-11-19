"""SCLITE word networks, including alternatives and inferred segmentation."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, replace

from prama._sclite_types import ScliteError


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float = 0.0
    end: float = 0.0
    conf: float = 0.0
    weight: float = -1.0
    optional: bool = False
    tag1: str = ""
    tag2: str = ""

    @property
    def spelling(self):
        return self.text[1:-1] if self.optional else self.text


def parse_word(raw, *metadata):
    parts = re.split(r"(?<!\\);", raw, maxsplit=2)
    value, tag1, tag2 = (parts + ["", ""])[:3]
    value = value.replace("\\", "")
    if len(value) > 1:
        value = value.removesuffix("*")
    return Word(
        value, *metadata, tag1=tag1.replace("\\", ""), tag2=tag2.replace("\\", "")
    )


def transcript(text):
    """Parse slash as a branch separator only inside an alternative."""
    stack = []
    sequence = []
    for token in re.findall(r"[{}]|[^\s{}]+", text, re.ASCII):
        if token == "{":
            stack.append((sequence, []))
            sequence = []
        elif token == "}" and stack:
            parent, alternatives = stack.pop()
            alternatives.append(sequence)
            parent.append(alternatives)
            sequence = parent
        else:
            parts = token.split("/") if stack else [token]
            for index, part in enumerate(parts):
                if index:
                    stack[-1][1].append(sequence)
                    sequence = []
                if part:
                    sequence.append(parse_word(part))
    if stack:
        raise ScliteError("unterminated SCLITE alternative")
    return sequence


class Network:
    """Each arc points back to the incoming arcs of its start node."""

    def __init__(self, sequence, expand, lexicon):
        self.words = [Word("")]
        self.previous = [()]
        self.ends = self._sequence(sequence, (0,))
        self._expand(expand)
        if lexicon:
            self._infer(lexicon)

    def _add(self, word, incoming):
        self.words.append(word)
        self.previous.append(incoming)
        return (len(self.words) - 1,)

    def _sequence(self, seq, incoming):
        for item in seq:
            if isinstance(item, Word):
                incoming = self._add(item, incoming)
            else:
                incoming = tuple(
                    arc
                    for branch in item
                    for arc in self._sequence(branch or [Word("@")], incoming)
                )
        return incoming

    def _expand(self, expand):
        words, previous = self.words, self.previous
        outgoing = defaultdict(list)
        end_of = {arc: node for node in [*previous[1:], self.ends] for arc in node}
        for arc in range(1, len(words)):
            outgoing[previous[arc]].append(arc)
        # SCTK expands arcs in a depth-first traversal. Replacing an arc
        # appends its new tail to the destination's incoming list.
        priority = {}
        stack, visited = [(0,)], {(0,)}
        while stack:
            for arc in outgoing[stack.pop()]:
                priority[arc] = len(priority)
                end = end_of[arc]
                if end not in visited:
                    stack.append(end)
                    visited.add(end)
        self.words, self.previous = [words[0]], [()]
        ends, replaced = {0: (0,)}, set()

        def mapped(arcs):
            ordered = sorted(
                arcs, key=lambda arc: priority[arc] if arc in replaced else -1
            )
            return tuple(k for arc in ordered for k in ends[arc])

        for arc, word in enumerate(words[1:], 1):
            units = list(expand(word))
            if [w.text for w in units] != [word.text] or (
                units and units[0].tag1 != word.tag1
            ):
                replaced.add(arc)
            incoming = mapped(previous[arc])
            for unit in units:
                incoming = self._add(unit, incoming)
            ends[arc] = incoming
        self.ends = mapped(self.ends)

    def _infer(self, lexicon):
        # Node keys are their original incoming arcs. New dictionary arcs must
        # be appended in breadth-first start-node order for SCTK tie breaking.
        outgoing = defaultdict(list)
        incoming = defaultdict(list)
        end_of = {arc: node for node in [*self.previous[1:], self.ends] for arc in node}
        for arc, start in enumerate(self.previous[1:], 1):
            outgoing[start].append((end_of[arc], self.words[arc]))
        longest = max(map(len, lexicon), default=0)
        queue = deque([(0,)])
        seen = {(0,)}
        while queue:
            start = queue.popleft()
            for end, word in list(outgoing[start]):
                if end not in seen:
                    seen.add(end)
                    queue.append(end)
                stack = [(end, word, 1)]
                while stack:
                    node, prefix, depth = stack.pop()
                    if depth >= longest:
                        continue
                    children = []
                    for after, suffix in outgoing[node]:
                        optional = prefix.optional and suffix.optional
                        parts = (prefix.spelling, suffix.spelling)
                        value = "".join(p for p in parts if optional or p != "@")
                        if len(value) > longest:
                            continue
                        combined = Word(
                            f"({value})" if optional else value,
                            prefix.start,
                            suffix.end,
                            (prefix.conf + suffix.conf) / 2,
                            prefix.weight + suffix.weight,
                            optional,
                        )
                        if combined.text in lexicon:
                            incoming[after].append((start, combined))
                        children.append((after, combined, depth + 1))
                    stack.extend(reversed(children))
        words, previous = self.words, self.previous
        self.words, self.previous = [words[0]], [()]
        ends = {(0,): (0,)}
        for node in sorted(seen - {(0,)}, key=max):
            arcs = [(previous[i], words[i]) for i in node] + incoming[node]
            ends[node] = tuple(self._add(w, ends[start])[0] for start, w in arcs)
        self.ends = ends[self.ends]


def expand_word(word, flags, mode, options, weights):
    optional = (
        options.optional_deletion
        and word.text.startswith("(")
        and word.text.endswith(")")
    )
    if optional:
        word = replace(word, optional=True)
    if weights is not None:
        weight = 0.0 if optional or word.text == "@" else weights(word.text)
        word = replace(word, weight=weight)
    if flags and len(word.text.encode(mode.codec, "surrogateescape")) > 1:
        units = mode.units(word.spelling, flags)
        if units != [word.text]:
            start = word.start
            duration = (word.end - start) / max(1, len(units))
            for unit in units:
                value = f"({unit})" if optional else unit
                yield Word(value, start, start + duration, word.conf, -1, optional)
                start += duration
            return
    yield word

"""Exact banded alignment adapted from manas-lite, and SCTK graph alignment."""

from array import array
from struct import Struct

from prama._sclite_types import EVAL_LABELS, ScliteError, ScliteToken

from .graph import Network, Word, expand_word

MAX_ALIGNMENT_CELLS = 20_000_000
INF = float("inf")
_FLOAT = Struct("f")


def f32(value):
    return _FLOAT.unpack(_FLOAT.pack(value))[0]


def linear(ref, hyp, cancelled):
    if [w.text for w in ref] == [w.text for w in hyp]:
        return list(zip(ref, hyp))
    if not ref:
        return [(None, word) for word in hyp]
    if not hyp:
        return [(word, None) for word in ref]
    n, m = len(ref), len(hyp)
    band = min(max(n, m), max(16, abs(n - m)))
    while True:
        offsets, traces = [0], [bytearray([1] * (min(m, band) + 1))]
        previous = [j * 3 for j in range(len(traces[0]))]
        previous_start = 0
        cells = len(previous)
        for i, word in enumerate(ref, 1):
            if cancelled and cancelled():
                raise ScliteError("alignment cancelled")
            start, end = max(0, i - band), min(m, i + band)
            cells += end - start + 1
            if cells > MAX_ALIGNMENT_CELLS:
                raise ScliteError(
                    "文本过长且差异较大，精确对齐超过资源上限；请拆分音频后评测。"
                )
            current, trace = [], bytearray(end - start + 1)
            for j in range(start, end + 1):
                if j == 0:
                    current.append(i * 3)
                    trace[0] = 2
                    continue
                diagonal_index, delete_index = (
                    j - 1 - previous_start,
                    j - previous_start,
                )
                diagonal = (
                    previous[diagonal_index]
                    + (0 if word.text == hyp[j - 1].text else 4)
                    if 0 <= diagonal_index < len(previous)
                    else INF
                )
                delete = (
                    previous[delete_index] + 3
                    if 0 <= delete_index < len(previous)
                    else INF
                )
                insert = current[-1] + 3 if current else INF
                if diagonal <= delete and diagonal <= insert:
                    current.append(diagonal)
                elif delete < insert:
                    current.append(delete)
                    trace[j - start] = 2
                else:
                    current.append(insert)
                    trace[j - start] = 1
            offsets.append(start)
            traces.append(trace)
            previous, previous_start = current, start
        # 任何越出带宽的路径至少含 band+1 个代价为 3 的间隙。
        # 满足严格下界时，带内结果即全局最优；否则扩宽重算，绝不近似打分。
        if band == max(n, m) or previous[m - previous_start] < 3 * (band + 1):
            break
        band = min(max(n, m), band * 2)
    tokens = []
    i, j = n, m
    while i or j:
        step = traces[i][j - offsets[i]]
        if step == 0:
            tokens.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif step == 1:
            tokens.append((None, hyp[j - 1]))
            j -= 1
        else:
            tokens.append((ref[i - 1], None))
            i -= 1
    return tokens[::-1]


def matches(a, b, fragments):
    x, y = a.spelling, b.spelling
    if fragments:
        for fragment, full in ((x, y), (y, x)):
            if len(fragment) > 1 and fragment.startswith("-"):
                return full.endswith(fragment[1:])
            if len(fragment) > 1 and fragment.endswith("-"):
                return full.startswith(fragment[:-1])
    return x == y


def gap_cost(word, options):
    if word.text == "@":
        return f32(0.001)
    if options.time_align:
        return f32(word.end - word.start)
    if options.wwl_path:
        return f32(word.weight)
    return 2 if word.optional else 3


def diagonal_cost(a, b, options):
    equal = matches(a, b, options.fragment_correct)
    if options.time_align:
        return f32(
            abs(a.start - b.start) + abs(a.end - b.end) + (0 if equal else 0.001)
        )
    if options.wwl_path:
        return 0 if equal else f32(a.weight + b.weight)
    if a.text == b.text == "@":
        return 1
    return 0 if equal else 4


def graph_path(ref, hyp, options, cancelled):
    n, m = len(ref.words), len(hyp.words)
    if n * m > MAX_ALIGNMENT_CELLS // 4:
        raise ScliteError("exact word network alignment exceeds the cell limit")
    costs = [array("f", [INF]) * m for _ in range(n)]
    back = [array("I", [0]) * m for _ in range(n)]
    costs[0][0] = 0
    ref_gap = [gap_cost(word, options) for word in ref.words]
    hyp_gap = [gap_cost(word, options) for word in hyp.words]
    for i, a in enumerate(ref.words):
        if cancelled and cancelled():
            raise ScliteError("alignment cancelled")
        for j, b in enumerate(hyp.words):
            if not (i or j):
                continue
            best, pi, pj = INF, 0, 0
            if i and j:
                pi, pj = min(
                    ((x, y) for x in ref.previous[i] for y in hyp.previous[j]),
                    key=lambda xy: costs[xy[0]][xy[1]],
                )
                best = f32(costs[pi][pj] + diagonal_cost(a, b, options))
            # Strict comparisons retain diagonal > insertion > deletion priority.
            if j:
                y = min(hyp.previous[j], key=costs[i].__getitem__)
                insertion = f32(costs[i][y] + hyp_gap[j])
                if insertion < best:
                    best, pi, pj = insertion, i, y
            if i:
                x = min(ref.previous[i], key=lambda k: costs[k][j])
                deletion = f32(costs[x][j] + ref_gap[i])
                if deletion < best:
                    best, pi, pj = deletion, x, j
            costs[i][j] = best
            back[i][j] = pi * m + pj
    i, j = min(
        ((x, y) for x in ref.ends for y in hyp.ends), key=lambda xy: costs[xy[0]][xy[1]]
    )
    path = []
    while i or j:
        pi, pj = divmod(back[i][j], m)
        path.append(
            (ref.words[i] if pi != i else None, hyp.words[j] if pj != j else None)
        )
        i, j = pi, pj
    path.reverse()
    return path


def align(ref, hyp, options, mode, weights, lexicon, cancelled=None):
    networks = []
    for side, sequence in ((2, ref), (1, hyp)):
        infer = options.infer_word_seg == side
        flags = (
            (1 if options.infer_flags == 1 else 3)
            if infer
            else options.char_align_flags
        )

        def expand(word, flags=flags):
            return expand_word(word, flags, mode, options, weights)

        networks.append(Network(sequence, expand, lexicon if infer else None))
    a, b = networks
    ordinary = not (
        options.time_align
        or weights
        or options.fragment_correct
        or options.optional_deletion
    )
    if ordinary and all(
        net.ends == (len(net.words) - 1,)
        and all(
            p == (i - 1,) and net.words[i].text != "@"
            for i, p in enumerate(net.previous[1:], 1)
        )
        for net in networks
    ):
        path = linear(a.words[1:], b.words[1:], cancelled)
    else:
        path = graph_path(a, b, options, cancelled)
    tokens = []
    tags = {}
    for left, right in path:
        if (left is None or left.text == "@") and (right is None or right.text == "@"):
            continue
        if right is None and left.optional:
            right = Word("", weight=0)
            code = 1
        elif left is None and right.optional:
            left = Word("", weight=0)
            code = 1
        elif left is None:
            code = 4
        elif right is None:
            code = 8
        else:
            code = 1 if matches(left, right, options.fragment_correct) else 2
        for side, word in (("ref", left), ("hyp", right)):
            if word and (word.tag1 or word.tag2):
                tags[len(tokens), side] = (
                    mode.display(word.tag1),
                    mode.display(word.tag2),
                )
        tokens.append(
            ScliteToken(
                code,
                EVAL_LABELS[code],
                mode.display(left.text) if left else None,
                mode.display(right.text) if right else None,
                left.start if left else 0,
                left.end if left else 0,
                right.start if right else 0,
                right.end if right else 0,
                left.conf if left else 0,
                right.conf if right else 0,
                left.weight if left else 0,
                right.weight if right else 0,
            )
        )
    return tuple(tokens), tags

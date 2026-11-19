"""Read SCLITE transcripts and partition timed words into scoring units."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby

from prama._sclite_types import IdType, ScliteError

from .alignment import f32
from .graph import Word, parse_word, transcript


@dataclass
class Utterance:
    speaker: str
    identifier: str
    reference: list
    hypothesis: list
    labels: str = ""
    file: str = ""
    channel: str = ""
    start: float = 0.0
    end: float = 0.0


def lines(data):
    return (
        line
        for line in data.split("\n")
        if line.strip() and not line.startswith((";;", "**"))
    )


def trn_lines(data):
    # SCTK's TRN reader commits a record at the terminating newline.
    for line in lines(data.rpartition("\n")[0]):
        left, right = line.rfind("("), line.rfind(")")
        if left < 0 or right <= left + 1:
            raise ScliteError("invalid TRN utterance id")
        yield line[left : right + 1], line[:left].strip()


def trn(ref, hyp, options):
    hyps = list(trn_lines(hyp))
    wanted = {identifier for identifier, _ in hyps}
    refs = {}
    for identifier, text in trn_lines(ref):
        if identifier in wanted and refs.setdefault(identifier, text) != text:
            raise ScliteError(f"conflicting reference for {identifier}")
    if len(hyps) != len(refs):
        raise ScliteError("missing reference or duplicate hypothesis id")
    for identifier, text in hyps:
        if options.id_type == IdType.SP:
            speaker = identifier
        elif options.id_type in (IdType.WSJ, IdType.ATIS):
            speaker = identifier[1:4]
        else:
            separator = "-" if "-" in identifier else "_"
            if separator not in identifier:
                raise ScliteError(f"cannot extract speaker from {identifier}")
            speaker = identifier[1 : identifier.index(separator)]
        yield Utterance(
            speaker, identifier, transcript(refs[identifier]), transcript(text)
        )


def parse_ctm(data):
    rows = [line.split() for line in lines(data)]
    has_conf = any(len(row) >= 6 and row[5].lower() != "na" for row in rows)
    channels = {}
    for row in rows:
        if len(row) < 5:
            raise ScliteError("CTM requires file, channel, start, duration and word")
        file, channel, start, duration, raw = row[:5]
        marker = raw.upper() in {"<ALT_BEGIN>", "<ALT>", "<ALT_END>"}
        t1 = 0.0 if marker and start == "*" else float(start.removeprefix("&&"))
        dur = 0.0 if marker and duration == "*" else float(duration)
        conf = (
            f32(float(row[5]))
            if len(row) >= 6 and row[5].lower() != "na"
            else (0 if has_conf else -1)
        )
        channels.setdefault((file, channel), []).append(
            parse_word(raw, t1, t1 + dur, conf)
        )
    return channels


def timed_units(words):
    """Keep a CTM alternate together at segment and chunk boundaries."""
    branches = None
    for word in words:
        marker = word.text.upper()
        if marker == "<ALT_BEGIN>" and branches is None:
            branches = [[]]
        elif marker == "<ALT>" and branches is not None:
            branches.append([])
        elif marker == "<ALT_END>" and branches is not None:
            if not any(branches):
                raise ScliteError("empty CTM alternative")
            yield branches
            branches = None
        elif marker in {"<ALT_BEGIN>", "<ALT>", "<ALT_END>"}:
            raise ScliteError("misplaced CTM alternative marker")
        elif branches is None:
            yield word
        else:
            branches[-1].append(word)
    if branches is not None:
        raise ScliteError("unterminated CTM alternative")


def timed_sequence(units, left_to_right):
    if left_to_right:
        return units
    return [
        unit if isinstance(unit, Word) else [branch[::-1] for branch in unit]
        for unit in reversed(units)
    ]


def bounds(unit):
    if isinstance(unit, Word):
        return unit.start, unit.end, (unit.start + unit.end) / 2
    words = [w for branch in unit for w in branch]
    return (
        min(w.start for w in words),
        max(w.end for w in words),
        max((w.start + w.end) / 2 for w in words),
    )


def stm(ref, hyp, options):
    segments = {}
    for line in lines(ref):
        fields = line.split(maxsplit=5)
        if len(fields) < 5:
            raise ScliteError("STM requires file, channel, speaker, start and end")
        file, channel, speaker, start, end = fields[:5]
        text = fields[5] if len(fields) > 5 else ""
        labels = ""
        if text.startswith("<"):
            fields = text.split(maxsplit=1)
            labels, text = fields[0], fields[1] if len(fields) == 2 else ""
        segments.setdefault((file, channel), []).append(
            (speaker, f32(float(start)), f32(float(end)), labels, text)
        )
    channels = parse_ctm(hyp)
    ids = Counter()
    for (file, channel), rows in segments.items():
        units = list(timed_units(channels.pop((file, channel), [])))
        times = [bounds(unit) for unit in units]
        enabled = [
            not options.reduce_ref_segments
            or not times
            or (times[0][0] < end and times[-1][1] > start)
            for _, start, end, _, _ in rows
        ]
        if options.reduce_hyp_words:
            lower = min(
                (row[1] for row, ok in zip(rows, enabled) if ok), default=float("inf")
            )
            upper = max(
                (row[2] for row, ok in zip(rows, enabled) if ok), default=-float("inf")
            )
            kept = [
                (u, t) for u, t in zip(units, times) if t[0] <= upper and t[1] >= lower
            ]
            units, times = [u for u, _ in kept], [t for _, t in kept]
        pos = 0
        for i, (speaker, start, end, labels, text) in enumerate(rows):
            if not enabled[i]:
                continue
            begin = pos
            while pos < len(units) and (i == len(rows) - 1 or times[pos][2] < end):
                pos += 1
            if (
                "IGNORE_TIME_SEGMENT_IN_SCORING" in text.upper()
                or "IGNORETIMESEGMENTINSCORING" in text.upper()
            ):
                continue
            identifier = f"({speaker}-{ids[speaker]:03d})"
            ids[speaker] += 1
            yield Utterance(
                speaker,
                identifier,
                transcript(text),
                timed_sequence(units[begin:pos], options.left_to_right),
                labels,
                file,
                channel,
                start,
                end,
            )
    if channels:
        raise ScliteError("hypothesis contains an unknown file or channel")


def alternative_flags(words):
    flags = []
    inside = False
    for w in words:
        marker = w.text.upper()
        flags.append(inside or marker.startswith("<ALT"))
        if marker == "<ALT_BEGIN>":
            inside = True
        elif marker == "<ALT_END>":
            inside = False
    return flags


def chunks(ref, hyp):
    """SCTK chop_WTOKE_2 counts raw CTM rows, including alternative markers."""
    flags = alternative_flags(ref)
    ri = hi = 0
    while ri < len(ref) or hi < len(hyp):
        length = 50
        while True:
            if len(ref) - ri <= length and len(hyp) - hi <= length:
                r, h = len(ref) - 1, len(hyp) - 1
                break
            r = min(ri + length, len(ref) - 1)
            h = min(hi + length, len(hyp) - 1)

            def back_ref(r, start=ri):
                while r >= start and flags[r]:
                    r -= 1
                return r

            r = back_ref(r)
            # Synchronize in one direction. Reconsider direction only after
            # stepping over a reference alternative (its markers have time 0).
            skipped = True
            while skipped and r >= ri and h >= hi:
                skipped = False
                if ref[r].start > hyp[h].start:
                    while r >= ri and ref[r].start > hyp[h].end and not skipped:
                        previous = back_ref(r - 1)
                        skipped = previous < r - 1
                        r = previous
                else:
                    while h >= hi and hyp[h].start > ref[r].end:
                        h -= 1
            while r > ri and h > hi:
                rnext = ref[r + 1].start if r + 1 < len(ref) else float("inf")
                hnext = hyp[h + 1].start if h + 1 < len(hyp) else float("inf")
                if max(ref[r].end, hyp[h].end) <= min(rnext, hnext):
                    break
                skipped = True
                while skipped and r >= ri and h >= hi:
                    skipped = False
                    if ref[r].start > hyp[h].start:
                        if r > ri:
                            previous = back_ref(r - 1)
                            skipped = previous < r - 1
                            r = previous
                        while (
                            not skipped
                            and r >= ri
                            and h >= hi
                            and hyp[h].start > ref[r].end
                        ):
                            h -= 1
                    else:
                        if h > hi:
                            h -= 1
                        while not skipped and r >= ri and ref[r].start > hyp[h].end:
                            previous = back_ref(r - 1)
                            skipped = previous < r - 1
                            r = previous
            if r > ri or h > hi:
                break
            length *= 2
        yield (ri, r + 1), (hi, h + 1)
        ri, hi = r + 1, h + 1


def chunk_sequence(words, flags, start, stop, direction):
    # A hypothesis chop can start or finish inside an alternative. Read the
    # branches present in this chunk, just as Network_create_from_WTOKE does.
    selected = words[start:stop]
    if selected and flags[start] and selected[0].text.upper() != "<ALT_BEGIN>":
        selected = [Word("<ALT_BEGIN>"), *selected]
    if selected and flags[stop - 1] and selected[-1].text.upper() != "<ALT_END>":
        if selected[-1].text.upper() == "<ALT>":
            selected = selected[:-1]
        selected = [*selected, Word("<ALT_END>")]
    return timed_sequence(list(timed_units(selected)), direction)


def ctm(ref, hyp, options):
    refs, hyps = parse_ctm(ref), parse_ctm(hyp)
    if list(refs) != list(hyps):
        raise ScliteError("CTM file/channel out of synchronization")
    for (file, channel), reference in refs.items():
        group = f"{file}-{channel}"
        hypothesis = hyps[file, channel]
        rf, hf = alternative_flags(reference), alternative_flags(hypothesis)
        for i, (r, h) in enumerate(chunks(reference, hypothesis)):
            yield Utterance(
                group,
                f"({group}-{i:04d})",
                chunk_sequence(reference, rf, *r, options.left_to_right),
                chunk_sequence(hypothesis, hf, *h, options.left_to_right),
                file=file,
                channel=channel,
            )


def sort_gaps(tokens, tags):
    ordered = []
    for is_gap, run in groupby(
        enumerate(tokens), key=lambda item: item[1].eval in (4, 8)
    ):
        if is_gap:
            run = sorted(
                run,
                key=lambda entry: (
                    entry[1].ref_start if entry[1].eval == 8 else entry[1].hyp_start
                ),
            )
        ordered.extend(run)
    indices = {old: new for new, (old, _) in enumerate(ordered)}
    return tuple(t for _, t in ordered), {
        (indices[i], side): tag for (i, side), tag in tags.items()
    }

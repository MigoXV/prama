"""Batch and stream scoring share the same utterance and statistics pipeline."""

import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from prama._sclite_client import (
    ScliteResult,
    _coerce_format,
    _coerce_report_type,
    _locked,
)
from prama._sclite_types import (
    Format,
    ReportType,
    ScliteError,
    ScliteGroup,
    ScliteOptions,
    ScliteRecord,
    ScliteUtterance,
    _counts,
    _record_counts,
)

from .alignment import align
from .formats import ctm, sort_gaps, stm, trn
from .text import TextMode


def combine(a, b):
    return _counts(
        a.correct + b.correct,
        a.substitutions + b.substitutions,
        a.deletions + b.deletions,
        a.insertions + b.insertions,
        a.sentence_count + b.sentence_count,
        a.sentence_errors + b.sentence_errors,
    )


class PythonResult(ScliteResult):
    def __init__(self, options, ref_format):
        self._lock = threading.RLock()
        self._closed = False
        self.options = options
        self.creation_date = time.ctime()
        self.ref_format = ref_format
        self.indices = {}
        self.records = []
        self.totals = []
        self.total = _counts()
        self.sequence = 0
        self.tags = {}
        self.definitions = []
        self.has_ref_conf = self.has_hyp_conf = False
        self.weight_description = ""

    def append(self, name, utterance, tokens):
        index = self.indices.setdefault(name, len(self.indices))
        if index == len(self.records):
            self.records.append([])
            self.totals.append(_counts())
        item = _record_counts(tokens)
        self.total = combine(self.total, item)
        self.totals[index] = combine(self.totals[index], item)
        event = ScliteRecord(
            self.sequence,
            index,
            len(self.records[index]),
            name,
            utterance,
            tokens,
            item,
            self.total,
        )
        self.sequence += 1
        self.records[index].append(event)
        return event

    @_locked
    def close(self):
        self._closed = True
        self.tags.clear()
        self.records.clear()
        self.indices.clear()
        self.totals.clear()

    def _ensure_open(self):
        if self._closed:
            raise ScliteError("sclite result is closed")

    @_locked
    def summary(self):
        self._ensure_open()
        return self.total

    @_locked
    def groups(self):
        self._ensure_open()
        return [ScliteGroup(name, self.totals[i]) for name, i in self.indices.items()]

    def _group(self, index):
        self._ensure_open()
        if not 0 <= index < len(self.records):
            raise ScliteError("group index out of range")
        return self.records[index]

    def _record(self, group_index, utterance_index):
        group = self._group(group_index)
        if not 0 <= utterance_index < len(group):
            raise ScliteError("utterance index out of range")
        return group[utterance_index]

    @_locked
    def utterances(self, group_index=0):
        return [event.utterance for event in self._group(group_index)]

    @_locked
    def utterance(self, group_index=0, utterance_index=0):
        return self._record(group_index, utterance_index).utterance

    @_locked
    def tokens(self, group_index=0, utterance_index=0):
        return list(self._record(group_index, utterance_index).tokens)

    @_locked
    def report_text(self, report_type=ReportType.PRA):
        from .reports import render

        self._ensure_open()
        return render(self, _coerce_report_type(report_type))


def validate(rf, hf, o):
    if (rf, hf) not in (
        (Format.TRN, Format.TRN),
        (Format.STM, Format.CTM),
        (Format.CTM, Format.CTM),
    ):
        raise ScliteError("unsupported format combination")
    if o.id_type not in range(1, 7):
        raise ScliteError("invalid id_type")
    if o.lm_path is not None:
        raise ScliteError("language model support is not compiled in")
    if o.infer_word_seg not in (0, 1, 2) or (o.infer_word_seg and not o.lexicon_path):
        raise ScliteError("invalid inferred segmentation options")
    if o.time_align and rf != Format.CTM:
        raise ScliteError("time alignment requires CTM/CTM")
    if (o.reduce_ref_segments or o.reduce_hyp_words) and rf != Format.STM:
        raise ScliteError("segment reduction requires STM/CTM")
    if o.char_align_flags not in range(8) or (
        rf == Format.CTM and (o.char_align_flags or o.infer_word_seg)
    ):
        raise ScliteError("invalid character or inferred alignment options")
    if o.wwl_path and (o.time_align or o.char_align_flags or o.infer_word_seg):
        raise ScliteError("incompatible word weight options")


def load_weights(path, mode):
    if path is None:
        return None, ""
    weights = {}
    default = 0.0
    heading = f"{path} Col 1"
    if str(path) == "unity":
        default = 1.0
        heading = "Unity Weighting"
    else:
        for line in (
            Path(path).read_bytes().decode(mode.codec, "surrogateescape").splitlines()
        ):
            if line.startswith(";;"):
                match = re.search(r"Default missing weight\s+'([^']+)'", line)
                header = re.search(r"'Word Spelling'\s+'([^']*)'", line, re.I)
                if header:
                    heading = header[1]
                if match:
                    default = float(match[1])
            elif line.strip():
                word, weight, *_ = line.split()
                weights[word] = float(weight)

    def weight(word):
        return sum(weights.get(part, default) for part in word.split("=") if part)

    return weight, f'{path} Column "{heading}"'


def score(
    ref, hyp, *, ref_format, hyp_format, options=None, deliver=None, cancelled=None
):
    rf, hf = _coerce_format(ref_format), _coerce_format(hyp_format)
    o = replace(options) if options else ScliteOptions()
    validate(rf, hf, o)
    mode = TextMode(o)
    result = PythonResult(o, rf)
    try:
        weights, result.weight_description = load_weights(o.wwl_path, mode)
        lexicon = set()
        if o.infer_word_seg:
            lexicon = {
                line.split()[0]
                for line in Path(o.lexicon_path)
                .read_bytes()
                .decode(mode.codec, "surrogateescape")
                .splitlines()
                if line.strip() and not line.startswith(";;")
            }
        reader = {Format.TRN: trn, Format.STM: stm, Format.CTM: ctm}[rf]
        reference, hypothesis = mode.read(ref), mode.read(hyp)
        for data in (ref, hyp):
            original = (
                data.decode("utf-8", "replace") if isinstance(data, bytes) else data
            )
            for definition in re.findall(
                r'^;;\s+(LABEL|CATEGORY)\s+"([^"]*)"\s+"([^"]*)"\s+"([^"]*)"',
                original,
                re.M | re.I,
            ):
                if definition not in result.definitions:
                    result.definitions.append(definition)

        def has_conf(text):
            return any(
                len(row) >= 6 and row[5].lower() != "na"
                for row in (
                    line.split()
                    for line in text.splitlines()
                    if line and not line.startswith(";")
                )
            )

        result.has_ref_conf = rf == Format.CTM and has_conf(reference)
        result.has_hyp_conf = hf == Format.CTM and has_conf(hypothesis)
        for row in reader(reference, hypothesis, o):
            if cancelled and cancelled():
                raise ScliteError("alignment cancelled")
            tokens, tags = align(
                row.reference, row.hypothesis, o, mode, weights, lexicon, cancelled
            )
            if rf == Format.CTM:
                tokens, tags = sort_gaps(tokens, tags)
            utterance = ScliteUtterance(
                mode.display(row.identifier),
                mode.display(row.labels),
                mode.display(row.file),
                mode.display(row.channel),
                row.start,
                row.end,
                0.0,
                0.0,
                len(tokens),
            )
            event = result.append(mode.display(row.speaker), utterance, tokens)
            if tags:
                result.tags[event.sequence] = tags
            if o.feedback >= 1:
                print(f"Alignment {event.sequence + 1} for speaker {event.group_name}")
            if deliver:
                deliver(event)
    except (ValueError, OSError) as exc:
        raise ScliteError(str(exc)) from exc
    return result

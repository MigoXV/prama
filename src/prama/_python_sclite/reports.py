"""Render SCTK scoring reports from completed, detached alignment records."""

import math
from statistics import mean, median, stdev
from xml.etree import ElementTree as ET

from prama._sclite_types import Format, ReportType


def values(c, raw):
    errors = c.substitutions + c.deletions + c.insertions
    scores = [c.correct, c.substitutions, c.deletions, c.insertions, errors]
    if raw or not c.ref_words:
        return [
            c.sentence_count,
            c.ref_words,
            *scores,
            c.sentence_errors
            if raw
            else 100 * c.sentence_errors / max(1, c.sentence_count),
        ]
    return [
        c.sentence_count,
        c.ref_words,
        *(100 * v / c.ref_words for v in scores),
        100 * c.sentence_errors / max(1, c.sentence_count),
    ]


def nce(records, counts):
    if not counts.hyp_words:
        return 0.0
    p = counts.correct / counts.hyp_words
    if p in (0, 1):
        return float("nan")
    entropy = -counts.hyp_words * (p * math.log2(p) + (1 - p) * math.log2(1 - p))
    log_prob = 0.0
    for record in records:
        for token in record.tokens:
            if token.hyp_word:
                conf = min(max(token.hyp_conf, 1e-7), 1 - 1e-7)
                log_prob += math.log2(conf if token.eval == 1 else 1 - conf)
    return 1 + log_prob / entropy


def summary(result, raw):
    rows = [values(c, raw) for c in result.totals]
    total = values(result.total, raw)
    headings = "SPKR  # Snt  # Wrd  Corr  Sub  Del  Ins  Err  S.Err"
    if result.has_hyp_conf:
        headings += "  NCE"
        for row, events, c in zip(rows, result.records, result.totals):
            row.append(nce(events, c))
        total.append(nce((e for group in result.records for e in group), result.total))
    title = result.options.title or "memory"
    units = "RAW COUNTS" if raw else "PERCENTAGES"
    if result.options.char_align_flags:
        headings = headings.replace("# Wrd", "# Chr")
    output = [f"SYSTEM SUMMARY {units} by SPEAKER — {title}", headings]

    def line(label, numbers):
        output.append(label + "  " + "  ".join(f"{x:.3f}" for x in numbers))

    for speaker, row in zip(result.indices, rows):
        line(speaker, row)
    line("Sum" if raw else "Sum/Avg", total)
    if rows:
        columns = [
            [v for v, row in zip(col, rows) if raw or not 2 <= i <= 6 or row[1]]
            for i, col in enumerate(zip(*rows))
        ]
        for label, fn in (("Mean", mean), ("S.D.", stdev), ("Median", median)):
            line(
                label,
                [
                    fn(col)
                    if col
                    and (fn != stdev or len(col) > 1)
                    and all(map(math.isfinite, col))
                    else 0
                    for col in columns
                ],
            )
    return "\n".join(output) + "\n"


def alignment_report(result, full):
    out = ["NIST_TEXT_ALIGNMENT", "VERSION 0.1", ""] if full else []
    out.extend(
        [
            "DUMP OF SYSTEM ALIGNMENT STRUCTURE",
            f"System name: {result.options.title or 'memory'}",
        ]
    )
    if full:
        out.extend(
            [
                "Ref file: memory",
                "Hyp file: memory",
                f'Creation date: "{result.creation_date}"',
                f"Speaker Count: {len(result.indices)}",
            ]
        )
        if result.weight_description:
            out.append(f'Word Weight Aligned by file: "{result.weight_description}"')
        if result.options.fragment_correct:
            out.append("Fragment Correct Flag Set")
        if result.options.optional_deletion:
            out.append("Optionally Deletable Flag Set")
        for kind, identifier, title, desc in result.definitions:
            out.append(
                f'{kind.title()}: id: "{identifier}" title: "{title}" description: "{desc}"'
            )
    for speaker, group in zip(result.indices, result.records):
        out.append(f"Speaker: {speaker}  #utts: {len(group)}")
    records = [r for group in result.records for r in group]
    if full:
        records.sort(key=lambda r: r.sequence)
        if not records:
            out.append("No utterances found")
    for record in records:
        out.append(f"Speaker: {record.group_name}  utt# {record.utterance_index}")
        u, c = record.utterance, record.counts
        out.append(f"id: {u.id}")
        if u.file:
            out.append(f"File: {u.file}  Channel: {u.channel}  Labels: {u.labels}")
        if result.ref_format == Format.STM:
            out.append(f"Ref times: {u.ref_start:.3f} {u.ref_end:.3f}")
        out.append(
            f"Scores: (#C #S #D #I) {c.correct} {c.substitutions} {c.deletions} {c.insertions}"
        )
        fields = [[], [], []]
        for t in record.tokens:
            ref, hyp = t.ref_word, t.hyp_word
            a = ref if ref is not None else "*" * max(1, len(hyp))
            b = hyp if hyp is not None else "*" * max(1, len(ref))
            width = max(len(a), len(b), 1)
            for column, value in zip(
                fields, (a, b, " " if t.eval == 1 else t.eval_label[0].upper())
            ):
                column.append(value.ljust(width))
        out.extend(
            label + " ".join(col)
            for label, col in zip(("REF:  ", "HYP:  ", "Eval: "), fields)
        )
        if full and (u.file or result.options.wwl_path):
            for t in record.tokens:
                out.append(
                    f"{t.eval_label}  ref={t.ref_start:.3f}+{t.ref_end:.3f} "
                    f"hyp={t.hyp_start:.3f}+{t.hyp_end:.3f} "
                    f"confidence={t.ref_conf:g},{t.hyp_conf:g} weights={t.ref_weight:g},{t.hyp_weight:g}"
                )
        out.append("")
    return "\n".join(out) + "\n"


def sgml(result):
    o = result.options
    root = ET.Element(
        "SYSTEM",
        title=o.title or "memory",
        format="2.4",
        ref_fname="memory",
        hyp_fname="memory",
        creation_date=result.creation_date,
        frag_corr=str(o.fragment_correct).upper(),
        opt_del=str(o.optional_deletion).upper(),
        weight_ali=str(bool(o.wwl_path)).upper(),
        weight_filename=result.weight_description,
    )
    for kind, identifier, title, desc in result.definitions:
        ET.SubElement(root, kind.upper(), id=identifier, title=title, desc=desc)
    aux = []
    for name, enabled in (
        ("r_t1+t2", result.ref_format == Format.CTM),
        ("h_t1+t2", result.ref_format != Format.TRN),
        ("r_conf", result.has_ref_conf),
        ("h_conf", result.has_hyp_conf),
        ("r_weight", o.wwl_path),
        ("h_weight", o.wwl_path),
    ):
        if enabled:
            aux.append(name)
    for speaker, group in zip(result.indices, result.records):
        sp = ET.SubElement(root, "SPEAKER", id=speaker)
        for record in group:
            u = record.utterance
            path = ET.SubElement(
                sp,
                "PATH",
                id=u.id,
                word_cnt=str(u.token_count),
                sequence=str(record.sequence),
            )
            for name in ("labels", "file", "channel"):
                if getattr(u, name):
                    path.set(name, getattr(u, name))
            if result.ref_format == Format.STM:
                path.set("R_T1", f"{u.ref_start:.3f}")
                path.set("R_T2", f"{u.ref_end:.3f}")
            for name, enabled in (
                ("char_align", o.char_align_flags),
                ("case_sense", o.case_sensitive),
                ("ref_weight", o.wwl_path),
                ("hyp_weight", o.wwl_path),
            ):
                if enabled:
                    path.set(name, "1")
            if aux:
                path.set("word_aux", ",".join(aux))
            aligned = []
            tags = result.tags.get(record.sequence, {})
            for index, t in enumerate(record.tokens):
                fields = [t.eval_label[0].upper()]
                for side, word in (("ref", t.ref_word), ("hyp", t.hyp_word)):
                    if word is None:
                        fields.append("")
                    else:
                        parts = (word, *tags.get((index, side), ()))
                        fields.append(
                            '"' + ";".join(v.replace(";", r"\;") for v in parts) + '"'
                        )
                for name in aux:
                    side = "ref" if name.startswith("r_") else "hyp"
                    if getattr(t, side + "_word") is None:
                        fields.append("")
                    elif name.endswith("t1+t2"):
                        fields.append(
                            f"{getattr(t, side + '_start'):.3f}+{getattr(t, side + '_end'):.3f}"
                        )
                    else:
                        fields.append(f"{getattr(t, side + name[1:]):.6f}")
                aligned.append(",".join(fields))
            path.text = "\n" + ":".join(aligned) + "\n"
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", short_empty_elements=False) + "\n"


def render(result, kind):
    if kind in (ReportType.SYS, ReportType.RAW):
        return summary(result, kind == ReportType.RAW)
    if kind == ReportType.SGML:
        return sgml(result)
    return alignment_report(result, kind == ReportType.PRF)

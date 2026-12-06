import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree

import pytest

from prama import _sclite_client as clients
from prama.evaluator import get_wer
from prama.sclite import Format, IdType, ScliteClient, ScliteError, ScliteOptions


@pytest.mark.parametrize("metric", ["wer", "cer"])
def test_fixed_native_token_paths(metric):
    fixture = json.loads(
        (Path(__file__).parents[1] / "data/sclite_reference.json").read_text()
    )
    cases = fixture["cases"]
    expected = fixture["expected"][metric]
    # The fixture captures SCTK alignment on whitespace-tokenized input.
    reference, hypothesis = (
        "".join(
            f"{' '.join(case[side].split())} (utt{index:04d})\n"
            for index, case in enumerate(cases, 1)
        )
        for side in ("reference", "hypothesis")
    )
    options = ScliteOptions(
        id_type=IdType.SP, encoding="UTF-8", char_align_flags=int(metric == "cer")
    )
    with (
        ScliteClient(backend="python") as client,
        client.iter_align_texts(
            reference, hypothesis, ref_format="trn", hyp_format="trn", options=options
        ) as stream,
    ):
        payload = []
        for record in stream:
            summary = asdict(record.counts)
            summary.pop("accuracy")
            summary.pop("wer")
            payload.append(
                dict(
                    summary=summary,
                    tokens=[
                        dict(label=t.eval_label, ref=t.ref_word, hyp=t.hyp_word)
                        for t in record.tokens
                    ],
                )
            )
        result_summary = stream.result().summary()
    digest = hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    assert digest == expected["sha256"]
    for key, value in expected["summary"].items():
        measured = (
            100 * result_summary.sentence_errors / len(cases)
            if key == "ser"
            else getattr(result_summary, key)
        )
        assert measured == pytest.approx(value)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("missing"),
        OSError("wrong architecture"),
        AttributeError("missing symbol"),
    ],
)
def test_automatic_warning_once_under_concurrency(monkeypatch, caplog, error):
    def fail(path):
        raise error

    monkeypatch.setattr(clients, "load_sclite_library", fail)
    monkeypatch.setattr(clients, "_warned", set())
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert (
            list(pool.map(lambda _: get_wer(["a"], ["b"]).wer, range(12)))
            == [100.0] * 12
        )
    messages = [r for r in caplog.records if r.name == "prama.sclite"]
    assert len(messages) == 1 and messages[0].levelname == "WARNING"
    assert str(error) in messages[0].message and "Python" in messages[0].message
    with pytest.raises(type(error)):
        ScliteClient(backend="native")
    with pytest.raises(type(error)):
        ScliteClient("explicit.so")


def test_python_selection_and_reports(monkeypatch, caplog):
    monkeypatch.setattr(
        clients, "load_sclite_library", lambda *_: pytest.fail("attempted native load")
    )
    with pytest.raises(ValueError):
        ScliteClient("explicit.so", backend="python")
    with ScliteClient(backend="python") as c:
        with pytest.raises(ScliteError):
            c.align_texts("", "", ref_format="txt", hyp_format="txt")
        result = c.align_texts(
            ';; LABEL "O" "overall" "whole segment"\nF A sp 0 2 <O> one;TAG two\n',
            "F A 0.5 1 one 0.9\n",
            ref_format="stm",
            hyp_format="ctm",
            options=ScliteOptions(fragment_correct=True),
        )
    assert result.summary().deletions == 1
    assert "sp" in result.report_text("sys")
    assert "Sum" in result.report_text("raw")
    assert "REF:" in result.report_text("pra")
    full = result.report_text("prf")
    assert "NIST_TEXT_ALIGNMENT" in full and "Fragment Correct Flag Set" in full
    assert 'Label: id: "O" title: "overall" description: "whole segment"' in full
    path = ElementTree.fromstring(result.report_text("sgml")).find("./SPEAKER/PATH")
    assert path.get("labels") == "<o>" and path.get("word_aux") == "h_t1+t2,h_conf"
    assert 'C,"one;tag;","one",0.500+1.500,0.900000' in path.text
    result.close()
    with pytest.raises(ScliteError, match="closed"):
        result.groups()
    assert not caplog.records


def test_legacy_library_only_falls_back_for_streams(monkeypatch, caplog):
    class Legacy:
        def sclite_context_new(self):
            return 1

        def sclite_context_free(self, ctx):
            pass

    monkeypatch.setattr(
        clients, "load_sclite_library", lambda path: (Legacy(), "old.so")
    )
    kwargs = dict(ref_format="trn", hyp_format="trn")
    with ScliteClient() as client:
        assert client.backend == "native"
        with client.iter_align_texts("a (s_1)\n", "a (s_1)\n", **kwargs) as stream:
            assert len(list(stream)) == 1
            assert stream.result().summary().correct == 1
    assert "streaming" in caplog.text
    with ScliteClient(backend="native") as client, pytest.raises(ScliteError):
        client.iter_align_texts("", "", **kwargs)


def test_python_stream_close_cancels_and_joins():
    data = "".join(f"a (s_{i})\n" for i in range(1000))
    with ScliteClient(backend="python") as c:
        stream = c.iter_align_texts(data, data, ref_format="trn", hyp_format="trn")
        record = next(stream)
        with ThreadPoolExecutor() as pool:
            pool.submit(c.close).result(timeout=5)
        assert record.tokens[0].ref_word == "a"
        assert not stream._thread.is_alive()
        with pytest.raises(ScliteError):
            stream.result()


@pytest.mark.parametrize("backend", ["native", "python"])
def test_thread_isolation(backend):
    if backend == "native":
        from prama.sclite import find_sclite_library

        try:
            find_sclite_library()
        except (ImportError, FileNotFoundError):
            pytest.skip("native library absent")

    def run(i):
        with ScliteClient(backend=backend) as c:
            with c.iter_align_texts(
                "I (s_1)\n",
                "ı (s_1)\n",
                ref_format=Format.TRN,
                hyp_format=Format.TRN,
                options=ScliteOptions(
                    encoding="UTF-8",
                    language_profile=("babel_turkish" if i % 2 else "generic"),
                ),
            ) as stream:
                assert list(stream)[0].counts.correct == i % 2
                assert stream.result().summary().correct == i % 2

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(run, range(30)))


@pytest.mark.parametrize("backend", ["python", "native"])
def test_trn_record_termination(backend):
    try:
        client = ScliteClient(backend=backend)
    except FileNotFoundError:
        pytest.skip("native library absent")
    with (
        client,
        client.align_texts(
            "one (s_1)\ntwo (s_2)",
            "one (s_1)\ntwo (s_2)",
            ref_format="trn",
            hyp_format="trn",
        ) as result,
    ):
        assert result.summary().sentence_count == 1


def test_native_input_error_does_not_switch_backend(caplog):
    with ScliteClient() as client:
        if client.backend != "native":
            pytest.skip("native library absent")
        with pytest.raises(ScliteError):
            client.align_texts("", "", ref_format="stm", hyp_format="txt")
        assert not caplog.records


def test_bad_discovered_library_does_not_hide_working_native(tmp_path, monkeypatch):
    from prama import _sclite_native

    try:
        packaged = _sclite_native.find_sclite_library()
    except FileNotFoundError:
        pytest.skip("native library absent")
    wrong = tmp_path / "invalid.so"
    wrong.write_bytes(b"not a shared library")
    monkeypatch.setattr(
        _sclite_native, "candidate_lib_paths", lambda path: iter([wrong, packaged])
    )
    with ScliteClient() as client:
        assert client.backend == "native"
        assert client.lib_path == packaged

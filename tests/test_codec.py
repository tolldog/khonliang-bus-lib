"""Tests for the opt-in TOON codec (khonliang_bus.codec).

Conformance cases are the official TOON spec v4.4.0 encode fixtures,
vendored unchanged under ``tests/fixtures/toon_spec_v4.4.0`` (MIT, see
the LICENSE there; source:
https://github.com/toon-format/spec/tree/v4.4.0/tests/fixtures/encode).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from khonliang_bus import codec

try:
    import toon_format
except ImportError:  # the codec's TOON paths need the [toon] extra
    toon_format = None

requires_toon = pytest.mark.skipif(toon_format is None, reason="toon-format not installed")

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "toon_spec_v4.4.0"


def _spec_cases():
    for path in sorted(FIXTURE_DIR.glob("*.json")):
        for case in json.loads(path.read_text(encoding="utf-8"))["tests"]:
            yield pytest.param(case, id=f"{path.stem}: {case['name']}")


SPEC_CASES = list(_spec_cases())


@requires_toon
def test_fixtures_present():
    # Guard against the parametrized tests silently collecting nothing.
    assert len(SPEC_CASES) > 100


@requires_toon
@pytest.mark.parametrize("case", SPEC_CASES)
def test_encode_matches_spec_fixture(case):
    delimiter = case.get("options", {}).get("delimiter", ",")
    assert codec.encode_toon(case["input"], delimiter=delimiter) == case["expected"]


@requires_toon
@pytest.mark.parametrize("case", SPEC_CASES)
def test_spec_fixture_round_trips(case):
    assert codec.decode_toon(case["expected"]) == case["input"]


@requires_toon
def test_spec_version_pinned_to_backend():
    assert codec.TOON_SPEC_VERSION == "4.4"
    assert toon_format.__toon_spec__ == codec.TOON_SPEC_VERSION


@requires_toon
def test_backend_with_other_spec_is_rejected(monkeypatch):
    monkeypatch.setattr(toon_format, "__toon_spec__", "4.2")
    with pytest.raises(codec.ToonUnavailableError, match="pinned to '4.4'"):
        codec.encode_toon({"a": 1})


def test_missing_backend_is_reported(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "toon_format", None)
    with pytest.raises(codec.ToonUnavailableError, match=r"khonliang-bus-lib\[toon\]"):
        codec.decode_toon("a: 1")


# A representative tool payload: a reviewer findings list, using the
# finding schema reviewer providers emit (severity, category, title,
# body, path, line, suggestion), with nulls and punctuation that force
# quoting.
FINDINGS_PAYLOAD = {
    "pr": "khonliang-bus-lib#31",
    "summary": "3 blocking, 5 non-blocking findings",
    "findings": [
        {
            "severity": severity,
            "category": category,
            "title": title,
            "body": body,
            "path": path,
            "line": line,
            "suggestion": suggestion,
        }
        for severity, category, title, body, path, line, suggestion in [
            ("high", "correctness", "Unchecked None from args.get",
             "detail may be None when the caller passes null; str(None) yields 'none'.",
             "khonliang_bus/agent.py", 706, "Treat None as not provided."),
            ("high", "security", "Token logged at debug level",
             "The bearer token is interpolated into a debug log line.",
             "khonliang_bus/client.py", 88, "Redact the token before logging."),
            ("high", "correctness", "Race on reconnect",
             "Two reconnect tasks can run concurrently after a socket error.",
             "khonliang_bus/connector.py", 214, "Guard reconnect with a lock."),
            ("medium", "performance", "Schema deep-copied per call",
             "Skill parameters are deep-copied on every welcome request.",
             "khonliang_bus/agent.py", 155, None),
            ("medium", "maintainability", "Duplicated detail validation",
             "compact|brief|full parsing is repeated in two handlers.",
             "khonliang_bus/agent.py", 970, "Extract a helper."),
            ("low", "style", "Inconsistent error key",
             "Some handlers return error, others message.",
             None, None, None),
            ("low", "docs", "Stale README example",
             "The quick start still passes --bus explicitly.",
             "README.md", 42, "Drop the flag."),
            ("low", "tests", "Missing negative test",
             "No test covers an unknown detail level.",
             "tests/test_agent.py", None, "Add one."),
        ]
    ],
}


def test_payload_envelope_default_is_json_passthrough():
    envelope = codec.encode_payload(FINDINGS_PAYLOAD)
    assert envelope == {"format": "json", "data": FINDINGS_PAYLOAD}
    assert codec.decode_payload(envelope) is FINDINGS_PAYLOAD


@requires_toon
def test_payload_envelope_toon_round_trips():
    envelope = codec.encode_payload(FINDINGS_PAYLOAD, format="toon")
    assert envelope["format"] == "toon"
    assert envelope["data"].splitlines()[2] == (
        "findings[8]{severity,category,title,body,path,line,suggestion}:"
    )
    assert codec.decode_payload(envelope) == FINDINGS_PAYLOAD


@pytest.mark.parametrize("bad", ["yaml", "", None, "TOON"])
def test_payload_envelope_rejects_unknown_format(bad):
    with pytest.raises(ValueError, match="json|toon"):
        codec.encode_payload({"a": 1}, format=bad)
    with pytest.raises(ValueError, match="json|toon"):
        codec.decode_payload({"format": bad, "data": "a: 1"})


@pytest.mark.parametrize(
    "envelope",
    [{"format": "json"}, {"format": "toon"}, {"format": "toon", "data": b"a: 1"}, {"data": 1}],
)
def test_decode_payload_rejects_malformed_envelope(envelope):
    with pytest.raises(ValueError):
        codec.decode_payload(envelope)


@requires_toon
def test_decode_payload_rejects_malformed_toon():
    with pytest.raises(ValueError):
        codec.decode_payload({"format": "toon", "data": "tags[3]: a,b"})


@requires_toon
def test_toon_saves_tokens_on_findings_payload(monkeypatch):
    tiktoken = pytest.importorskip("tiktoken")
    from tiktoken import load

    def skip_cache_miss(_blobpath: str) -> bytes:
        pytest.skip("o200k_base tokenizer data is not cached locally")

    # Keep tiktoken's cache lookup and hash check, but never fetch on a miss.
    monkeypatch.setattr(load, "read_file", skip_cache_miss)
    enc = tiktoken.get_encoding("o200k_base")

    def tokens(text: str) -> int:
        return len(enc.encode(text))

    toon_tokens = tokens(codec.encode_toon(FINDINGS_PAYLOAD))
    compact_json = tokens(json.dumps(FINDINGS_PAYLOAD, separators=(",", ":")))
    indented_json = tokens(json.dumps(FINDINGS_PAYLOAD, indent=2))
    print(
        f"\nfindings payload, o200k_base tokens: toon={toon_tokens} "
        f"json_compact={compact_json} json_indent2={indented_json} "
        f"saving_vs_compact={1 - toon_tokens / compact_json:.1%}"
    )
    assert toon_tokens < 0.8 * compact_json

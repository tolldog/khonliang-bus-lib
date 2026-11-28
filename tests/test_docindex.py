import json

import pytest

from khonliang_bus import (
    HeadingSegment,
    QuoteAnchor,
    QuoteMatch,
    encode_tree_v1,
    extract_markdown_sections,
    make_quote_anchor,
    match_quote_anchor,
    normalize_text,
    section_hash,
    tree_hash,
    verify_quote_anchor,
)


@pytest.fixture
def markdown_source():
    return (
        "---\r\n# frontmatter\r\n---\r\nPré\u2028amble\r"
        "# Café ###\r\nbody e\u0301  \r\n```md\r\n# hidden\r\n```\r\n"
        "### Deep\rdeep\r\n# Café\r\ntwo\r\n\r\nOther  title\r\n-----\r\nlast"
    )


def test_normalization_preserves_all_other_bytes():
    assert normalize_text("\ufeffe\u0301\r\né\r  \t\u0085\u2028") == (
        b"\xef\xbb\xbfe\xcc\x81\n\xc3\xa9\n  \t\xc2\x85\xe2\x80\xa8"
    )
    assert section_hash("\r\n") == section_hash(b"\n")
    assert section_hash("e\u0301") != section_hash("é")
    with pytest.raises(UnicodeDecodeError):
        normalize_text(b"\xc0\xaf")
    with pytest.raises(UnicodeEncodeError):
        section_hash("\ud800")


def test_tree_v1_golden_wire_layout():
    children = [((HeadingSegment("é", 2, 3),), "00" * 32)]
    assert encode_tree_v1(None, children).hex() == (
        "747265652d763100"  # domain
        "00"                # no body
        "00000001"          # child count
        "00000001"          # relative path segment count
        "00000002"          # level
        "00000003"          # ordinal
        "00000002c3a9"      # UTF-8 byte length and label
        "02" + "00" * 32    # child digest
    )
    assert tree_hash(None, children) == "60a1459c07ad7547c822a1fe40c43a482266d25c6f0cbc1e115057cc92325af1"
    assert tree_hash(None) != tree_hash(section_hash(b""))
    with pytest.raises(ValueError, match="distinct"):
        encode_tree_v1(None, children * 2)
    with pytest.raises(ValueError, match="SHA-256"):
        encode_tree_v1("FF" * 32)
    with pytest.raises(ValueError, match="level"):
        encode_tree_v1(None, [((HeadingSegment("bad", 7, 1),), "00" * 32)])


def test_markdown_golden_fixture(markdown_source):
    sections = extract_markdown_sections(markdown_source.encode("utf-8"))
    root, first, deep, second, last = sections
    cafe = HeadingSegment("Café", 1, 1)
    assert [s.path for s in sections] == [
        (), (cafe,), (cafe, HeadingSegment("Deep", 3, 1)),
        (HeadingSegment("Café", 1, 2),),
        (HeadingSegment("Café", 1, 2), HeadingSegment("Other  title", 2, 1)),
    ]
    assert root.body == "---\n# frontmatter\n---\nPré\u2028amble\n".encode()
    assert first.body == "body e\u0301  \n```md\n# hidden\n```\n".encode()
    assert [s.body for s in (deep, second, last)] == [b"deep\n", b"two\n\n", b"last"]
    assert root.tree_hash == "85a0f6e388402441a843e9ed49943e0ac0f801801e502d5a9c68eedcbb426c65"
    assert root.section_hash == "f2ee709478442476606d888a97abe503396f0d626cb35b73c55acfc638e9ac7c"
    assert first.section_hash == "3b57e9f234686991242dbc3aa11722e5f34faa82d5859146652bcb702c9e202e"
    assert deep.tree_hash == "5bb4e2107b8ae6de81d2e6ed2ae3dc0f98e284ec098a146420f935f695fb7068"
    assert first.tree_hash == "ad8eb79c265096cf1467173168128ea555f328b52eb0ae230805032c138d0a76"
    assert last.tree_hash == "648fd1cf12c534a00cdcb858ccc9c19725567fa210caafa21addda0782e33598"
    canonical = normalize_text(markdown_source)
    for s in sections:
        assert s.body == canonical[s.start_byte:s.end_byte]
    assert sections == extract_markdown_sections(canonical)


def test_markdown_preamble_fences_and_heading_boundaries():
    source = (
        "~~~~\n# hidden\n~~~\n# still hidden\n~~~~~\n"
        "\nLine  one\nLine two\n=\nbody\n\n---\n"
        "#\n    # indented\n#literal\n~~~ trailing\n# hidden until EOF"
    )
    root, setext, empty_atx = extract_markdown_sections(source)
    assert b"# still hidden" in root.body
    assert setext.path == (HeadingSegment("Line  one\nLine two", 1, 1),)
    assert setext.body == b"body\n\n---\n"
    assert empty_atx.path == (HeadingSegment("", 1, 1),)
    assert empty_atx.body.endswith(b"# hidden until EOF")
    plain, = extract_markdown_sections("plain\r\ntext")
    assert plain.path == () and plain.body == b"plain\ntext"


def test_structure_changes_preserve_unmodified_subtrees():
    root, a, child, b = extract_markdown_sections("# A\nsame\n### child\nchild\n# B\nb\n")
    renamed, a_renamed, _, _ = extract_markdown_sections("# Renamed\nsame\n### child\nchild\n# B\nb\n")
    reordered, b_first, a_second, _ = extract_markdown_sections("# B\nb\n# A\nsame\n### child\nchild\n")
    changed, a_changed, child_changed, b_unchanged = extract_markdown_sections(
        "# A\nsame\n### child\nchanged\n# B\nb\n"
    )
    assert len({root.tree_hash, renamed.tree_hash, reordered.tree_hash, changed.tree_hash}) == 4
    assert a.tree_hash == a_renamed.tree_hash == a_second.tree_hash
    assert a.section_hash == a_changed.section_hash
    assert a.tree_hash != a_changed.tree_hash
    assert child.tree_hash != child_changed.tree_hash
    assert b.tree_hash == b_first.tree_hash == b_unchanged.tree_hash


def test_anchor_wire_hint_verification_and_unique_fallback():
    body = "🍵 alfa\r\nﬁrst ✓ fin"
    start = len("🍵 alfa\n".encode())
    end = start + len("ﬁrst ✓".encode())
    anchor = make_quote_anchor(body, start, end, context_chars=2)
    assert anchor.to_wire() == {
        "version": 1, "exact": "ﬁrst ✓", "prefix": "a\n", "suffix": " f",
        "offset_hint": [start, end],
    }
    assert QuoteAnchor.from_wire(json.loads(json.dumps(anchor.to_wire()))) == anchor
    assert verify_quote_anchor(body, anchor)
    assert match_quote_anchor(body, anchor) == QuoteMatch("matched", (start, end))
    shifted = "é" + body
    assert not verify_quote_anchor(shifted, anchor)
    assert match_quote_anchor(shifted, anchor) == QuoteMatch("matched", (start + 2, end + 2))
    assert match_quote_anchor(body.replace(" fin", " stop"), anchor) == QuoteMatch("missing")


def test_anchor_ambiguity_and_invalid_utf8_bounds():
    assert match_quote_anchor("aaa", QuoteAnchor("aa")) == QuoteMatch("ambiguous")
    assert match_quote_anchor("<q> (q)", QuoteAnchor("q", "(", ")")) == QuoteMatch("matched", (5, 6))
    with pytest.raises(ValueError, match="ambiguous"):
        make_quote_anchor("x*x", 0, 1, context_chars=0)
    with pytest.raises(UnicodeDecodeError):
        make_quote_anchor("é", 1, 2)
    with pytest.raises(ValueError, match="byte offset hint"):
        QuoteAnchor("é", offset_hint=(0, 1))
    with pytest.raises(ValueError, match="version"):
        QuoteAnchor.from_wire({"version": True})

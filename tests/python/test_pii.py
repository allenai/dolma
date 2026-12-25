import time
from unittest import TestCase

from dolma.core.data_types import Document
from dolma.taggers.pii import FastPiiRegex, PiiRegexV1


class TestPiiUrlRegex(TestCase):
    def setUp(self):
        self.pii = PiiRegexV1()
        self.fast_pii = FastPiiRegex()

    def test_url_regex_word_boundary_and_matching(self):
        self.assertNotIn("\x08", self.pii.url_regex.pattern)
        self.assertNotIn("\x08", FastPiiRegex.URL_REGEX)

        positive_cases = [
            ("Visit https://allenai.org/papers today.", "https://allenai.org/papers"),
            ("See http://example.com/path?a=1&b=2, please!", "http://example.com/path?a=1&b=2"),
            ("Check www.example.com/foo(bar(baz)) now.", "www.example.com/foo(bar(baz))"),
            (
                "Read https://en.wikipedia.org/wiki/Python_(programming_language)!",
                "https://en.wikipedia.org/wiki/Python_(programming_language)",
            ),
            ("Bare domain example.com/test/123.", "example.com/test/123"),
        ]
        for text, expected in positive_cases:
            for tagger in (self.pii, self.fast_pii):
                match = tagger.url_regex.search(text)
                self.assertIsNotNone(match, msg=f"Expected match in {text!r}")
                assert match is not None
                self.assertEqual(match.group(0), expected)
                self.assertTrue(tagger._contains_url(text))

        negative_cases = [
            "Call 555-123-4567 today for details.",
            "Plain text with parentheses (foo (bar)) and dots...",
        ]
        for text in negative_cases:
            for tagger in (self.pii, self.fast_pii):
                self.assertIsNone(tagger.url_regex.search(text))
                self.assertFalse(tagger._contains_url(text))

    def test_phone_postprocess_filters_url_docs(self):
        doc_no_url = Document(source="", version="", id="1", text="Call me at 555-123-4567 today.")
        spans_no_url = [s for s in self.pii.predict(doc_no_url).spans if s.type == self.pii.PHONE]
        self.assertEqual(len(spans_no_url), 1)

        doc_with_url = Document(
            source="",
            version="",
            id="2",
            text="Call me at 555-123-4567 or visit https://allenai.org/papers today.",
        )
        spans_with_url = [s for s in self.pii.predict(doc_with_url).spans if s.type == self.pii.PHONE]
        self.assertEqual(spans_with_url, [])

    def test_url_regex_no_catastrophic_backtracking(self):
        adversarial_inputs = [
            "see http://a" + "." * 2000,
            "http://x(" + "a" * 2000,
            "http://a(" + "b" * 2000,
            "http://a((" + "b" * 2000,
            "http://a" + "(x)" * 1000 + "." * 100,
            "www." + "." * 2000,
        ]
        for payload in adversarial_inputs:
            for tagger in (self.pii, self.fast_pii):
                t0 = time.perf_counter()
                tagger.url_regex.findall(payload)
                tagger._contains_url(payload)
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 0.5, msg=f"Slow regex scan ({elapsed:.3f}s) on len={len(payload)}")

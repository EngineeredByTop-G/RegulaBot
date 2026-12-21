import unittest
from pathlib import Path
from types import SimpleNamespace
from policy_input import display_text, extract_policy


class PolicyTests(unittest.TestCase):
    def test_short_policy(self):
        saved = []
        def read(name):
            saved.append(Path(name))
            self.assertEqual(saved[0].read_bytes(), b"sample")
            return [SimpleNamespace(page_content="One")]
        self.assertEqual(extract_policy(b"sample", read), ("One", False))
        self.assertFalse(saved[0].exists())

    def test_on_error(self):
        saved = []
        def read(name):
            saved.append(Path(name))
            raise ValueError("Unreadable document")
        with self.assertRaises(ValueError):
            extract_policy(b"sample", read)
        self.assertFalse(saved[0].exists())

    def test_empty(self):
        with self.assertRaises(ValueError):
            extract_policy(b"", lambda _: [])

    def test_visible_limit(self):
        parts = [SimpleNamespace(page_content=str(i)) for i in range(31)]
        text, truncated = extract_policy(b"sample", lambda _: parts)
        self.assertTrue(truncated)
        self.assertEqual(text.split("\n\n"), list(map(str, range(30))))

    def test_display_as_text(self):
        self.assertEqual(display_text("<b>Review</b> & 2"), "&lt;b&gt;Review&lt;/b&gt; &amp; 2")

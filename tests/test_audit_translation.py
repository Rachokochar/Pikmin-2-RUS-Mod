import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'tools'))
from audit_translation import readable, tokens


class TokensTest(unittest.TestCase):
    def test_text_and_valid_control(self):
        raw = b'ab\x1a\x04\x01\x02c'
        self.assertEqual(list(tokens(raw)), [
            ('text', b'ab'), ('control', b'\x1a\x04\x01\x02'), ('text', b'c'),
        ])
        self.assertEqual(readable(raw, 'ascii'), 'ab{1a040102}c')

    def test_empty_control_is_rejected(self):
        with self.assertRaises(ValueError):
            list(tokens(b'a\x1a\x00b'))

    def test_truncated_and_short_controls_are_rejected(self):
        for raw in (b'a\x1a', b'\x1a\x01', b'a\x1a\x05\x01b'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                list(tokens(raw))

    def test_empty_and_plain_text(self):
        self.assertEqual(list(tokens(b'')), [])
        self.assertEqual(readable(b'abc', 'ascii'), 'abc')


if __name__ == '__main__':
    unittest.main()

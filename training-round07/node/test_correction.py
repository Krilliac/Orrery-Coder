import unittest
from correction import minimal_edit, minimal_edit_chars


class CorrectionTests(unittest.TestCase):
    def test_exact_unique_changes(self):
        cases = [("a\nb\nc\n", "a\nx\nc\n"), ("a\nb\n", "a\nx\nb\n"),
                 ("a\nb\n", "x\na\nb\n"), ("a\nb\n", "a\nb\nx\n"),
                 ("a\nb\n", "a\n"), ("a\n", ""), ("x\na\nx\n", "x\na\ny\n"),
                 ("a\nb\nc\nd\n", "x\nb\nc\ny\n"), ("alpha", "beta"),
                 ("x\nx\nx\n", "x\ny\nx\n"), ("a\r\nb\r\n", "a\r\nc\r\n"),
                 ("\u03b1\n\u03b2\n", "\u03b1\n\u03b3\n"), ("aaa", "aab"),
                 ("aaaaa", "aaaba"), ("aaa", "baa")]
        for source, target in cases:
            for correction in (minimal_edit, minimal_edit_chars):
                with self.subTest(source=source, target=target, correction=correction.__name__):
                    old, new = correction(source, target)
                    self.assertTrue(old)
                    self.assertEqual(source.count(old), 1)
                    self.assertEqual(source.find(old), source.rfind(old))
                    self.assertEqual(source.replace(old, new, 1), target)
                    self.assertLessEqual(len(old)+len(new), len(source)+len(target))

    def test_invalid_inputs(self):
        for source, target in (("", "x"), ("x", "x")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                minimal_edit(source, target)


if __name__ == "__main__":
    unittest.main()

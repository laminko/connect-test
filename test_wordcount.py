"""Unit tests for wordcount.py. Run: python3 -m unittest -v test_wordcount"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import wordcount

SCRIPT = Path(__file__).resolve().parent / "wordcount.py"


def counts(lines, words, characters):
    return {"lines": lines, "words": words, "characters": characters}


def count_bytes(data):
    return wordcount.count(io.BytesIO(data))


class CountTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(count_bytes(b""), counts(0, 0, 0))

    def test_simple_text(self):
        self.assertEqual(count_bytes(b"hello world\nfoo\n"), counts(2, 3, 16))

    def test_no_trailing_newline_is_not_a_line(self):
        # Same as wc: a line is counted by its newline character.
        self.assertEqual(count_bytes(b"one two"), counts(0, 2, 7))

    def test_whitespace_runs_and_blank_lines(self):
        self.assertEqual(count_bytes(b"  a \t b  \n\n c\n"), counts(3, 3, 14))

    def test_characters_are_code_points_not_bytes(self):
        data = "héllo 日本語\n".encode("utf-8")
        self.assertEqual(len(data), 17)
        self.assertEqual(count_bytes(data), counts(1, 2, 10))

    def test_crlf_counts_carriage_return_as_character(self):
        self.assertEqual(count_bytes(b"a\r\nb\r\n"), counts(2, 2, 6))

    def test_invalid_utf8_raises(self):
        with self.assertRaises(UnicodeDecodeError):
            count_bytes(b"bad \xff byte\n")


class FormatTextTests(unittest.TestCase):
    def test_one_field_per_line(self):
        self.assertEqual(
            wordcount.format_text(counts(1, 2, 3)),
            "lines: 1\nwords: 2\ncharacters: 3",
        )


class CliTests(unittest.TestCase):
    """Run the real script in a subprocess."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name, data):
        path = self.tmp / name
        path.write_bytes(data)
        return str(path)

    def run_cli(self, *args, stdin=b""):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            input=stdin,
            capture_output=True,
            env=env,
            timeout=30,
        )
        return proc.returncode, proc.stdout.decode("utf-8"), proc.stderr.decode("utf-8")

    def test_file_argument_prints_counts(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli(path)
        self.assertEqual((code, out, err), (0, "lines: 2\nwords: 3\ncharacters: 16\n", ""))

    def test_json_flag_prints_json_object(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--json", path)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), counts(2, 3, 16))

    def test_json_for_empty_file_is_exact(self):
        path = self.write("empty.txt", b"")
        code, out, err = self.run_cli(path, "--json")
        self.assertEqual(
            (code, out, err), (0, '{"lines": 0, "words": 0, "characters": 0}\n', "")
        )

    def test_no_file_reads_standard_input(self):
        code, out, err = self.run_cli(stdin="héllo wörld\nfoo\n".encode("utf-8"))
        self.assertEqual((code, out, err), (0, "lines: 2\nwords: 3\ncharacters: 16\n", ""))

    def test_standard_input_with_json(self):
        code, out, err = self.run_cli("--json", stdin=b"a b c")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), counts(0, 3, 5))

    def test_invalid_utf8_on_standard_input_exits_1(self):
        code, out, err = self.run_cli(stdin=b"\xff\n")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "wordcount: error: standard input is not valid UTF-8 text\n")

    def test_missing_file_exits_1(self):
        code, out, err = self.run_cli(str(self.tmp / "missing.txt"))
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("wordcount: error: cannot read"), err)

    def test_directory_exits_1(self):
        code, out, err = self.run_cli(str(self.tmp))
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("wordcount: error: cannot read"), err)

    def test_invalid_utf8_file_exits_1(self):
        path = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli(path)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("not valid UTF-8", err)


if __name__ == "__main__":
    unittest.main()

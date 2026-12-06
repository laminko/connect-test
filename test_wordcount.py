"""Unit tests for wordcount.py. Run: python3 -m unittest -v test_wordcount"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import wordcount

SCRIPT = Path(__file__).resolve().parent / "wordcount.py"


def counts(lines, words, characters):
    return {"lines": lines, "words": words, "characters": characters}


def count_bytes(data, top=0):
    return wordcount.count(io.BytesIO(data), top)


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

    def test_no_top_key_by_default(self):
        self.assertNotIn("top", count_bytes(b"a b a\n"))

    def test_top_merges_case_and_edge_punctuation(self):
        result = count_bytes(b"The cat. the CAT, the dog!\n", top=2)
        self.assertEqual(result["words"], 6)
        self.assertEqual(
            result["top"], [{"word": "the", "count": 3}, {"word": "cat", "count": 2}]
        )

    def test_byte_order_mark_counts_as_character_but_not_in_top_word(self):
        result = count_bytes(b"\xef\xbb\xbfThe cat saw the dog\n", top=1)
        self.assertEqual((result["words"], result["characters"]), (5, 21))
        self.assertEqual(result["top"], [{"word": "the", "count": 2}])

    def test_token_without_letter_or_digit_is_a_word_but_not_in_top(self):
        result = count_bytes(b"a -- | === a 42\n", top=5)
        self.assertEqual(result["words"], 6)
        self.assertEqual(
            result["top"], [{"word": "a", "count": 2}, {"word": "42", "count": 1}]
        )


class NormalizeTests(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(wordcount.normalize("HeLLo"), "hello")

    def test_strips_edge_punctuation(self):
        self.assertEqual(wordcount.normalize('"(Hello),"'), "hello")

    def test_keeps_inner_punctuation(self):
        self.assertEqual(wordcount.normalize("Don't"), "don't")
        self.assertEqual(wordcount.normalize("e-mail."), "e-mail")

    def test_strips_unicode_punctuation(self):
        self.assertEqual(wordcount.normalize("«Bonjour»"), "bonjour")
        self.assertEqual(wordcount.normalize("¡Hola!"), "hola")

    def test_strips_format_characters(self):
        self.assertEqual(wordcount.normalize("\ufeffThe"), "the")
        self.assertEqual(wordcount.normalize("word\u200b"), "word")

    def test_punctuation_only_becomes_empty(self):
        self.assertEqual(wordcount.normalize("--"), "")
        self.assertEqual(wordcount.normalize("…"), "")


class TopWordsTests(unittest.TestCase):
    def test_highest_count_first_ties_alphabetical(self):
        self.assertEqual(
            wordcount.top_words(Counter({"b": 2, "a": 2, "c": 3}), 3),
            [{"word": "c", "count": 3}, {"word": "a", "count": 2}, {"word": "b", "count": 2}],
        )

    def test_n_larger_than_distinct_words_returns_all(self):
        self.assertEqual(
            wordcount.top_words(Counter({"x": 1}), 5), [{"word": "x", "count": 1}]
        )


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

    def run_cli(self, *args, stdin=b"", env_extra=None):
        env = dict(os.environ, **(env_extra or {}))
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

    def test_top_text_output(self):
        code, out, err = self.run_cli("--top", "2", stdin=b"b a b c b a\n")
        self.assertEqual(
            (code, out, err),
            (0, "lines: 1\nwords: 6\ncharacters: 12\ntop 2 words:\n  b: 3\n  a: 2\n", ""),
        )

    def test_top_with_json(self):
        code, out, err = self.run_cli("--json", "--top", "1", stdin=b"x y x")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out),
            {"lines": 0, "words": 3, "characters": 5, "top": [{"word": "x", "count": 2}]},
        )

    def test_top_must_be_a_positive_integer(self):
        for value in ("0", "-1", "abc"):
            with self.subTest(value=value):
                code, out, err = self.run_cli("--top", value)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("must be a positive integer", err)

    def test_output_is_utf8_even_when_stdout_is_latin1(self):
        code, out, err = self.run_cli(
            "--top", "1", stdin="日本 日本 ü\n".encode("utf-8"),
            env_extra={"PYTHONIOENCODING": "latin-1"},
        )
        self.assertEqual(
            (code, out, err),
            (0, "lines: 1\nwords: 3\ncharacters: 8\ntop 1 words:\n  日本: 2\n", ""),
        )

    def test_error_message_is_utf8_even_when_stderr_is_latin1(self):
        missing = str(self.tmp / "日本.txt")
        code, out, err = self.run_cli(missing, env_extra={"PYTHONIOENCODING": "latin-1"})
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith(f"wordcount: error: cannot read {missing!r}"), err)

    def test_missing_file_exits_2(self):
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli(missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_file_in_missing_directory_exits_2(self):
        missing = str(self.tmp / "no-dir" / "a.txt")
        code, out, err = self.run_cli("--json", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_help_lists_exit_status(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("2 for a usage error or a file that does not exist", " ".join(out.split()))

    def test_version_flag_prints_name_and_version(self):
        code, out, err = self.run_cli("--version")
        self.assertEqual((code, out, err), (0, "wordcount 1.0\n", ""))

    def test_version_flag_reads_no_input(self):
        # Invalid UTF-8 on stdin and a missing file would both be errors if read.
        missing = str(self.tmp / "missing.txt")
        for args in (("--version",), ("--version", missing), (missing, "--version")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, stdin=b"\xff\n")
                self.assertEqual((code, out, err), (0, "wordcount 1.0\n", ""))

    def test_directory_exits_1(self):
        code, out, err = self.run_cli(str(self.tmp))
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("wordcount: error: cannot read"), err)

    def test_invalid_utf8_file_exits_1(self):
        path = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli(path)
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("wordcount: error:"), err)
        self.assertIn("not valid UTF-8", err)


@unittest.skipUnless(os.name == "posix", "needs POSIX file descriptors and pipes")
class ClosedStreamTests(unittest.TestCase):
    """Closed stdin/stdout (shell `<&-`, `>&-`) and a reader that quits early."""

    def run_with_closed_fd(self, fd, *args):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            stdin=subprocess.DEVNULL if fd != 0 else None,
            capture_output=True,
            preexec_fn=lambda: os.close(fd),
            timeout=30,
        )
        return proc.returncode, proc.stderr.decode("utf-8")

    def test_closed_stdin_exits_1_with_message(self):
        self.assertEqual(
            self.run_with_closed_fd(0),
            (1, "wordcount: error: cannot read standard input: it is closed\n"),
        )

    def test_closed_stdout_exits_1_with_message(self):
        self.assertEqual(
            self.run_with_closed_fd(1, os.devnull),
            (1, "wordcount: error: cannot write standard output: it is closed\n"),
        )

    def test_broken_pipe_exits_1_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "many.txt"
            # About 600 KB of output: more than a pipe buffer holds.
            path.write_text(" ".join(f"w{i}" for i in range(50000)) + "\n")
            proc = subprocess.Popen(
                [sys.executable, str(SCRIPT), "--top", "50000", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            proc.stdout.close()  # the reader quits before reading anything
            err = proc.stderr.read()
            proc.stderr.close()
            self.assertEqual((proc.wait(timeout=30), err), (1, b""))


if __name__ == "__main__":
    unittest.main()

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
from unittest import mock

import wordcount

SCRIPT = Path(__file__).resolve().parent / "wordcount.py"


def counts(lines, words, characters):
    return {"lines": lines, "words": words, "characters": characters}


def count_bytes(
    data, top=0, min_length=1, with_bytes=False, exclude=frozenset(), max_length=None
):
    return wordcount.count(io.BytesIO(data), top, min_length, with_bytes, exclude, max_length)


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

    def test_min_length_is_the_length_of_the_normalized_word_in_characters(self):
        # '"It,"' is 4 characters, but its word "it" is 2: left out.
        # "日本" is 6 bytes, but 2 characters: left out. "Cat" has exactly 3: kept.
        data = '"It," it is. 日本 Cat cat\n'.encode("utf-8")
        result = count_bytes(data, top=5, min_length=3)
        self.assertEqual(result["top"], [{"word": "cat", "count": 2}])
        # The counts do not change.
        self.assertEqual(
            {key: result[key] for key in wordcount.FIELDS}, count_bytes(data)
        )

    def test_max_length_is_the_length_of_the_normalized_word_in_characters(self):
        # '"Cats,"' is 7 characters, but its word "cats" is 4: kept.
        # "日本語" is 9 bytes, but 3 characters: kept. "house" has 5: left out.
        data = '"Cats," cats 日本語 house house\n'.encode("utf-8")
        result = count_bytes(data, top=5, max_length=4)
        self.assertEqual(
            result["top"], [{"word": "cats", "count": 2}, {"word": "日本語", "count": 1}]
        )
        # The counts do not change.
        self.assertEqual(
            {key: result[key] for key in wordcount.FIELDS}, count_bytes(data)
        )

    def test_exclude_leaves_out_normalized_words_but_not_their_counts(self):
        # '"The,"' and "THE" are the word "the": all 3 are left out.
        data = b'"The," cat THE the dog cat\n'
        result = count_bytes(data, top=5, exclude=frozenset({"the"}))
        self.assertEqual(
            result["top"], [{"word": "cat", "count": 2}, {"word": "dog", "count": 1}]
        )
        # The counts do not change.
        self.assertEqual(
            {key: result[key] for key in wordcount.FIELDS}, count_bytes(data)
        )

    def test_bytes_are_the_raw_bytes_of_the_input(self):
        # Like `wc -c`: a multi-byte character, a BOM and "\r" all count.
        for data, characters in (
            (b"", 0),
            ("héllo 日本語\n".encode("utf-8"), 10),
            (b"\xef\xbb\xbfa\r\nb", 5),
        ):
            with self.subTest(data=data):
                result = count_bytes(data, with_bytes=True)
                self.assertEqual((result["characters"], result["bytes"]), (characters, len(data)))
                # The other counts do not change.
                self.assertEqual(
                    {key: result[key] for key in wordcount.FIELDS}, count_bytes(data)
                )

    def test_no_bytes_key_by_default(self):
        self.assertNotIn("bytes", count_bytes(b"a b\n", top=1))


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

    def test_min_length_leaves_out_shorter_words_before_the_top_n_are_selected(self):
        # "a" and "an" are the most frequent, but too short: the 2 places
        # go to the most frequent words of 3 or more characters.
        frequencies = Counter({"a": 5, "an": 4, "the": 3, "cat": 1, "dog": 1})
        self.assertEqual(
            wordcount.top_words(frequencies, 2, min_length=3),
            [{"word": "the", "count": 3}, {"word": "cat", "count": 1}],
        )

    def test_exclude_leaves_out_words_before_the_top_n_are_selected(self):
        frequencies = Counter({"the": 5, "and": 4, "cat": 3, "dog": 2, "end": 1})
        self.assertEqual(
            wordcount.top_words(frequencies, 2, exclude=frozenset({"the", "and"})),
            [{"word": "cat", "count": 3}, {"word": "dog", "count": 2}],
        )

    def test_max_length_leaves_out_longer_words_before_the_top_n_are_selected(self):
        # "elephant" and "house" are the most frequent, but too long: the 2
        # places go to the most frequent words of 4 or fewer characters.
        frequencies = Counter({"elephant": 5, "house": 4, "cat": 3, "tree": 3, "a": 1})
        self.assertEqual(
            wordcount.top_words(frequencies, 2, max_length=4),
            [{"word": "cat", "count": 3}, {"word": "tree", "count": 3}],
        )

    def test_min_length_max_length_and_exclude_all_apply(self):
        # min_length == max_length keeps the words of exactly that length.
        frequencies = Counter({"a": 5, "the": 4, "cat": 3, "dog": 2, "house": 6})
        self.assertEqual(
            wordcount.top_words(
                frequencies, 5, min_length=3, exclude=frozenset({"the"}), max_length=3
            ),
            [{"word": "cat", "count": 3}, {"word": "dog", "count": 2}],
        )

    def test_exclude_and_min_length_both_apply(self):
        frequencies = Counter({"a": 5, "the": 4, "cat": 3, "dog": 2})
        self.assertEqual(
            wordcount.top_words(frequencies, 5, min_length=2, exclude=frozenset({"the"})),
            [{"word": "cat", "count": 3}, {"word": "dog", "count": 2}],
        )


class WordListTests(unittest.TestCase):
    def test_splits_on_commas_and_normalizes_each_word(self):
        self.assertEqual(
            wordcount.word_list('The, "and" ,a.,THE'), frozenset({"the", "and", "a"})
        )

    def test_keeps_inner_punctuation_like_the_top_words(self):
        self.assertEqual(wordcount.word_list("don't,e-mail"), frozenset({"don't", "e-mail"}))

    def test_rejects_an_item_that_is_not_one_word(self):
        for value in ("", " ", "a,", ",a", "a,,b", "a b", "--", "a,…"):
            with self.subTest(value=value):
                with self.assertRaises(wordcount.argparse.ArgumentTypeError) as caught:
                    wordcount.word_list(value)
                self.assertEqual(
                    str(caught.exception),
                    f"must be a comma-separated list of words, got {value!r}",
                )


class LongestWordTests(unittest.TestCase):
    def test_returns_the_longest_word(self):
        self.assertEqual(wordcount.longest_word(Counter(["ab", "abcd", "abc"])), "abcd")

    def test_a_tie_goes_to_the_word_seen_first(self):
        # Not the most frequent one, not the first in alphabetical order.
        frequencies = Counter({"xyz": 1, "abc": 5})
        self.assertEqual(wordcount.longest_word(frequencies), "xyz")

    def test_no_word_returns_none(self):
        self.assertIsNone(wordcount.longest_word(Counter()))


class FormatTextTests(unittest.TestCase):
    def test_one_field_per_line(self):
        self.assertEqual(
            wordcount.format_text(counts(1, 2, 3)),
            "lines: 1\nwords: 2\ncharacters: 3",
        )

    def test_bytes_line_follows_characters_and_comes_before_the_top_words(self):
        result = dict(counts(1, 2, 3), bytes=5, top=[{"word": "x", "count": 2}])
        self.assertEqual(
            wordcount.format_text(result, top=1, fields=wordcount.FIELDS_WITH_BYTES),
            "lines: 1\nwords: 2\ncharacters: 3\nbytes: 5\ntop 1 words:\n  x: 2",
        )


class FormatTableTests(unittest.TestCase):
    def test_one_line_per_file_then_total_aligned_to_widest_number(self):
        rows = [("a.txt", counts(2, 3, 16)), ("b b.txt", counts(98, 7, 100))]
        self.assertEqual(
            wordcount.format_table(rows, counts(100, 10, 116)),
            "  2   3  16 a.txt\n 98   7 100 b b.txt\n100  10 116 total",
        )

    def test_top_words_follow_the_total_line(self):
        total = dict(counts(1, 2, 3), top=[{"word": "x", "count": 2}])
        self.assertEqual(
            wordcount.format_table([], total, top=5),
            "1 2 3 total\ntop 5 words:\n  x: 2",
        )

    def test_lines_field_only_is_aligned_to_the_lines_total(self):
        # Width comes from the lines total (12: 2 digits), not from the
        # widest row (7: 1 digit) or the characters total (1016: 4 digits).
        rows = [("a.txt", counts(5, 3, 16)), ("b b.txt", counts(7, 7, 1000))]
        self.assertEqual(
            wordcount.format_table(rows, counts(12, 10, 1016), fields=("lines",)),
            " 5 a.txt\n 7 b b.txt\n12 total",
        )

    def test_bytes_column_follows_characters_and_sets_the_width(self):
        # Width comes from the bytes total (1006: 4 digits), the largest total.
        rows = [
            ("a.txt", dict(counts(2, 3, 6), bytes=1000)),
            ("b.txt", dict(counts(1, 1, 3), bytes=6)),
        ]
        total = dict(counts(3, 4, 9), bytes=1006)
        self.assertEqual(
            wordcount.format_table(rows, total, fields=wordcount.FIELDS_WITH_BYTES),
            "   2    3    6 1000 a.txt\n   1    1    3    6 b.txt\n   3    4    9 1006 total",
        )

    def test_without_total_the_width_comes_from_the_largest_file_number(self):
        # The total (110: 3 digits) is not printed: the width is 2 (60).
        rows = [("a.txt", counts(5, 3, 60)), ("b.txt", counts(7, 7, 50))]
        self.assertEqual(
            wordcount.format_table(rows, counts(12, 10, 110), with_total=False),
            " 5  3 60 a.txt\n 7  7 50 b.txt",
        )

    def test_without_total_and_rows_only_the_top_words_are_left(self):
        # Every file failed: no line at all, or only the top words.
        self.assertEqual(
            wordcount.format_table([], counts(0, 0, 0), with_total=False), ""
        )
        total = dict(counts(0, 0, 0), top=[])
        self.assertEqual(
            wordcount.format_table([], total, top=5, with_total=False), "top 5 words:"
        )


class FormatCsvTests(unittest.TestCase):
    def test_header_line_then_one_line_of_numbers(self):
        self.assertEqual(
            wordcount.format_csv(counts(2, 3, 16)), "lines,words,characters\n2,3,16"
        )

    def test_bytes_column_follows_characters(self):
        total = dict(counts(1, 2, 3), bytes=5)
        self.assertEqual(
            wordcount.format_csv(total, wordcount.FIELDS_WITH_BYTES),
            "lines,words,characters,bytes\n1,2,3,5",
        )

    def test_rows_add_a_file_column_and_a_total_line(self):
        rows = [("a.txt", counts(2, 3, 16)), ("b b.txt", counts(1, 3, 14))]
        self.assertEqual(
            wordcount.format_csv(counts(3, 6, 30), rows=rows),
            "file,lines,words,characters\na.txt,2,3,16\nb b.txt,1,3,14\ntotal,3,6,30",
        )

    def test_rows_without_total_have_no_total_line(self):
        rows = [("a.txt", counts(2, 3, 16)), ("b b.txt", counts(1, 3, 14))]
        self.assertEqual(
            wordcount.format_csv(counts(3, 6, 30), rows=rows, with_total=False),
            "file,lines,words,characters\na.txt,2,3,16\nb b.txt,1,3,14",
        )

    def test_names_are_quoted_when_they_need_it(self):
        rows = [('a,"b".txt', counts(1, 1, 1)), ("c\nd.txt", counts(0, 0, 0))]
        self.assertEqual(
            wordcount.format_csv(counts(1, 1, 1), rows=rows),
            'file,lines,words,characters\n"a,""b"".txt",1,1,1\n"c\nd.txt",0,0,0\ntotal,1,1,1',
        )


class FormatTsvTests(unittest.TestCase):
    """format_csv with delimiter="\\t", as --tsv uses it."""

    def test_header_line_then_one_line_of_numbers(self):
        self.assertEqual(
            wordcount.format_csv(counts(2, 3, 16), delimiter="\t"),
            "lines\twords\tcharacters\n2\t3\t16",
        )

    def test_bytes_column_follows_characters(self):
        total = dict(counts(1, 2, 3), bytes=5)
        self.assertEqual(
            wordcount.format_csv(total, wordcount.FIELDS_WITH_BYTES, delimiter="\t"),
            "lines\twords\tcharacters\tbytes\n1\t2\t3\t5",
        )

    def test_rows_add_a_file_column_and_a_total_line(self):
        rows = [("a.txt", counts(2, 3, 16)), ("b b.txt", counts(1, 3, 14))]
        self.assertEqual(
            wordcount.format_csv(counts(3, 6, 30), rows=rows, delimiter="\t"),
            "file\tlines\twords\tcharacters\na.txt\t2\t3\t16\nb b.txt\t1\t3\t14\n"
            "total\t3\t6\t30",
        )

    def test_names_are_quoted_only_with_a_tab_a_double_quote_or_a_line_break(self):
        rows = [
            ("a,b.txt", counts(1, 1, 1)),
            ('a\t"b".txt', counts(1, 1, 1)),
            ("c\nd.txt", counts(0, 0, 0)),
        ]
        self.assertEqual(
            wordcount.format_csv(counts(2, 2, 2), rows=rows, delimiter="\t"),
            "file\tlines\twords\tcharacters\na,b.txt\t1\t1\t1\n"
            '"a\t""b"".txt"\t1\t1\t1\n"c\nd.txt"\t0\t0\t0\ntotal\t2\t2\t2',
        )


class CliTestCase(unittest.TestCase):
    """Run the real script in a subprocess, with files in a temporary directory."""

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


class CliTests(CliTestCase):
    """No file (standard input) or one file."""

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

    def test_top_with_min_length_text_output(self):
        code, out, err = self.run_cli(
            "--top", "2", "--min-length", "3", stdin=b"a a a an an the the cat\n"
        )
        self.assertEqual(
            (code, out, err),
            (0, "lines: 1\nwords: 8\ncharacters: 24\ntop 2 words:\n  the: 2\n  cat: 1\n", ""),
        )

    def test_top_with_min_length_and_json(self):
        code, out, err = self.run_cli(
            "--json", "--min-length", "3", "--top", "5", stdin=b'"It," it is. Cat cat\n'
        )
        self.assertEqual(
            (code, out, err),
            (
                0,
                '{"lines": 1, "words": 5, "characters": 21,'
                ' "top": [{"word": "cat", "count": 2}]}\n',
                "",
            ),
        )

    def test_min_length_must_be_a_positive_integer(self):
        for value in ("0", "-1", "abc"):
            with self.subTest(value=value):
                code, out, err = self.run_cli("--top", "1", "--min-length", value)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(
                    f"argument --min-length: must be a positive integer, got {value!r}", err
                )

    def test_min_length_is_not_allowed_without_top(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args in (
            ("--min-length", "3"),
            ("--min-length", "3", "--json"),
            ("--lines-only", "--min-length", "3"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        "wordcount: error: argument --min-length: requires argument --top\n"
                    ),
                    err,
                )

    def test_top_with_max_length_text_output(self):
        code, out, err = self.run_cli(
            "--top", "3", "--max-length", "5", stdin=b"a an the cat house elephant house\n"
        )
        self.assertEqual(
            (code, out, err),
            (
                0,
                "lines: 1\nwords: 7\ncharacters: 34\n"
                "top 3 words:\n  house: 2\n  a: 1\n  an: 1\n",
                "",
            ),
        )

    def test_top_with_min_length_max_length_and_json(self):
        code, out, err = self.run_cli(
            "--json", "--top", "5", "--min-length", "2", "--max-length", "3",
            stdin=b"a an the cat house elephant house\n",
        )
        self.assertEqual(
            (code, out, err),
            (
                0,
                '{"lines": 1, "words": 7, "characters": 34, "top": ['
                '{"word": "an", "count": 1}, {"word": "cat", "count": 1},'
                ' {"word": "the", "count": 1}]}\n',
                "",
            ),
        )

    def test_max_length_must_be_a_positive_integer(self):
        for value in ("0", "-1", "abc"):
            with self.subTest(value=value):
                code, out, err = self.run_cli("--top", "1", "--max-length", value)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(
                    f"argument --max-length: must be a positive integer, got {value!r}", err
                )

    def test_max_length_is_not_allowed_without_top(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args in (
            ("--max-length", "3"),
            ("--max-length", "3", "--json"),
            ("--lines-only", "--max-length", "3"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        "wordcount: error: argument --max-length: requires argument --top\n"
                    ),
                    err,
                )

    def test_max_length_must_be_at_least_min_length(self):
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli(
            "--top", "1", "--min-length", "4", "--max-length", "3", missing
        )
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("usage: wordcount "), err)
        self.assertTrue(
            err.endswith(
                "wordcount: error: argument --max-length: must be at least"
                " --min-length (4), got 3\n"
            ),
            err,
        )
        # Equal is allowed: the words of exactly that length.
        code, out, err = self.run_cli(
            "--top", "5", "--min-length", "3", "--max-length", "3", stdin=b"a cat dog house\n"
        )
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(out.endswith("top 5 words:\n  cat: 1\n  dog: 1\n"), out)

    def test_top_with_exclude_text_output(self):
        # Case and edge punctuation do not matter, in the list or in the text.
        code, out, err = self.run_cli(
            "--top", "2", "--exclude", "The, AND", stdin=b"the cat and the dog. And cat\n"
        )
        self.assertEqual(
            (code, out, err),
            (0, "lines: 1\nwords: 7\ncharacters: 29\ntop 2 words:\n  cat: 2\n  dog: 1\n", ""),
        )

    def test_exclude_can_be_repeated_and_combined_with_min_length_and_json(self):
        code, out, err = self.run_cli(
            "--json", "--exclude", "the", "--top", "5", "--exclude=dog,cow",
            "--min-length", "2", stdin=b"a a the the dog cat cat cow end\n",
        )
        self.assertEqual(
            (code, out, err),
            (
                0,
                '{"lines": 1, "words": 9, "characters": 32,'
                ' "top": [{"word": "cat", "count": 2}, {"word": "end", "count": 1}]}\n',
                "",
            ),
        )

    def test_exclude_must_be_a_list_of_words(self):
        for value in ("", "a,,b", "the,", "--"):
            with self.subTest(value=value):
                code, out, err = self.run_cli("--top", "1", f"--exclude={value}")
                self.assertEqual((code, out), (2, ""))
                self.assertIn(
                    f"argument --exclude: must be a comma-separated list of words, got {value!r}",
                    err,
                )

    def test_exclude_is_not_allowed_without_top(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args in (
            ("--exclude", "the"),
            ("--exclude", "the", "--json"),
            ("--exclude", "the", "--min-length", "3"),
            ("--lines-only", "--exclude", "the"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertIn("wordcount: error: argument --", err)
                self.assertTrue(err.endswith("requires argument --top\n"), err)

    def test_bytes_text_output(self):
        # "é" and each of 日本語 are more than 1 byte: 10 characters, 17 bytes.
        path = self.write("a.txt", "héllo 日本語\n".encode("utf-8"))
        code, out, err = self.run_cli("--bytes", path)
        self.assertEqual(
            (code, out, err), (0, "lines: 1\nwords: 2\ncharacters: 10\nbytes: 17\n", "")
        )

    def test_bytes_with_json(self):
        # The BOM (3 bytes) and "\r" are characters and bytes.
        code, out, err = self.run_cli("--json", "--bytes", stdin=b"\xef\xbb\xbfa\r\nb")
        self.assertEqual(
            (code, out, err),
            (0, '{"lines": 1, "words": 2, "characters": 5, "bytes": 7}\n', ""),
        )

    def test_bytes_comes_before_the_top_words(self):
        code, out, err = self.run_cli("--top", "1", "--bytes", stdin="x 日 x\n".encode("utf-8"))
        self.assertEqual(
            (code, out, err),
            (0, "lines: 1\nwords: 3\ncharacters: 6\nbytes: 8\ntop 1 words:\n  x: 2\n", ""),
        )

    def test_bytes_with_invalid_utf8_file_still_exits_1(self):
        path = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli("--bytes", path)
        self.assertEqual(
            (code, out, err), (1, "", f"wordcount: error: {path!r} is not valid UTF-8 text\n")
        )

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

    def test_help_shows_usage_examples(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("\nexamples:\n  wordcount notes.txt ", out)
        self.assertIn("  wordcount --top 5 notes.txt ", out)

    def test_help_describes_min_length(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--min-length N with --top, leave out words shorter than N characters",
            " ".join(out.split()),
        )

    def test_help_describes_max_length(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--max-length N with --top, leave out words longer than N characters",
            " ".join(out.split()),
        )

    def test_help_describes_exclude(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--exclude WORDS with --top, leave out these words (comma-separated,",
            " ".join(out.split()),
        )

    def test_help_describes_bytes(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--bytes also print the size in bytes", " ".join(out.split()))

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

    def test_lines_only_prints_just_the_line_count(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--lines-only", path)
        self.assertEqual((code, out, err), (0, "2\n", ""))

    def test_lines_only_reads_standard_input(self):
        # Same line rule as without the flag: text after the last "\n" is not a line.
        for data, expected in ((b"a\nb\nc", "2\n"), (b"", "0\n")):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--lines-only", stdin=data)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_lines_only_is_not_allowed_with_json_top_or_bytes(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args, flag in (
            (("--lines-only", "--json"), "--json"),
            (("--json", "--lines-only"), "--json"),
            (("--lines-only", "--top", "1"), "--top"),
            (("--top", "1", "--lines-only"), "--top"),
            (("--lines-only", "--bytes"), "--bytes"),
            (("--bytes", "--lines-only"), "--bytes"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        "wordcount: error: argument --lines-only:"
                        f" not allowed with argument {flag}\n"
                    ),
                    err,
                )

    def test_words_only_prints_just_the_word_count(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--words-only", path)
        self.assertEqual((code, out, err), (0, "3\n", ""))

    def test_words_only_reads_standard_input(self):
        # Same word rule as without the flag: runs of non-whitespace.
        for data, expected in ((b"  a \t b\n\n c", "3\n"), (b"", "0\n"), (b"-- | x\n", "3\n")):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--words-only", stdin=data)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_words_only_is_not_allowed_with_json_top_bytes_csv_tsv_or_lines_only(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args, flag in (
            (("--words-only", "--json"), "--json"),
            (("--json", "--words-only"), "--json"),
            (("--words-only", "--top", "1"), "--top"),
            (("--top", "1", "--words-only"), "--top"),
            (("--words-only", "--bytes"), "--bytes"),
            (("--bytes", "--words-only"), "--bytes"),
            (("--words-only", "--csv"), "--csv"),
            (("--csv", "--words-only"), "--csv"),
            (("--words-only", "--tsv"), "--tsv"),
            (("--tsv", "--words-only"), "--tsv"),
            (("--words-only", "--lines-only"), "--lines-only"),
            (("--lines-only", "--words-only"), "--lines-only"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        "wordcount: error: argument --words-only:"
                        f" not allowed with argument {flag}\n"
                    ),
                    err,
                )

    def test_words_only_keeps_input_errors(self):
        code, out, err = self.run_cli("--words-only", stdin=b"\xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli("--words-only", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_help_describes_words_only(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--words-only print only the number of words", " ".join(out.split()))

    def test_chars_only_prints_just_the_character_count(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--chars-only", path)
        self.assertEqual((code, out, err), (0, "16\n", ""))

    def test_chars_only_reads_standard_input(self):
        # Same character rule as without the flag: code points, not bytes;
        # "\r\n" is 2 and a BOM is 1.
        for data, expected in (
            ("héllo 日本語\n".encode("utf-8"), "10\n"),
            (b"a\r\nb", "4\n"),
            (b"\xef\xbb\xbfx", "2\n"),
            (b"", "0\n"),
        ):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--chars-only", stdin=data)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_chars_only_is_not_allowed_with_json_top_bytes_csv_tsv_lines_or_words_only(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args, flag in (
            (("--chars-only", "--json"), "--json"),
            (("--json", "--chars-only"), "--json"),
            (("--chars-only", "--top", "1"), "--top"),
            (("--top", "1", "--chars-only"), "--top"),
            (("--chars-only", "--bytes"), "--bytes"),
            (("--bytes", "--chars-only"), "--bytes"),
            (("--chars-only", "--csv"), "--csv"),
            (("--csv", "--chars-only"), "--csv"),
            (("--chars-only", "--tsv"), "--tsv"),
            (("--tsv", "--chars-only"), "--tsv"),
            (("--chars-only", "--lines-only"), "--lines-only"),
            (("--lines-only", "--chars-only"), "--lines-only"),
            (("--chars-only", "--words-only"), "--words-only"),
            (("--words-only", "--chars-only"), "--words-only"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        "wordcount: error: argument --chars-only:"
                        f" not allowed with argument {flag}\n"
                    ),
                    err,
                )

    def test_chars_only_keeps_input_errors(self):
        code, out, err = self.run_cli("--chars-only", stdin=b"\xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli("--chars-only", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_help_describes_chars_only(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--chars-only print only the number of characters", " ".join(out.split())
        )

    def test_longest_prints_just_the_longest_word(self):
        path = self.write("a.txt", b"The quick, brown fox jumps.\nWONDERFUL!\n")
        code, out, err = self.run_cli("--longest", path)
        self.assertEqual((code, out, err), (0, "wonderful\n", ""))

    def test_longest_reads_standard_input(self):
        # Words are normalized like the --top words; the length is in
        # characters, not bytes; a tie goes to the first word.
        for data, expected in (
            (b"abc xyz\n", "abc\n"),
            (b"xyz abc\n", "xyz\n"),
            (b'"Hello," said ME.\n', "hello\n"),
            ("\ufeffcaf\u00e9 abcde\n".encode("utf-8"), "abcde\n"),
            # 3 characters (9 bytes) are shorter than 4 characters.
            ("\u65e5\u672c\u8a9e abcd\n".encode("utf-8"), "abcd\n"),
            (b"don't -------- e-mail", "e-mail\n"),
        ):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--longest", stdin=data)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_longest_prints_nothing_without_a_word(self):
        for data in (b"", b"\n\n", b"-- |\n", "\u2014 \u2026".encode("utf-8")):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--longest", stdin=data)
                self.assertEqual((code, out, err), (0, "", ""))

    def test_longest_is_not_allowed_with_json_top_bytes_csv_tsv_or_only_flags(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for other, flag in (
            (("--json",), "--json"),
            (("--top", "1"), "--top"),
            (("--bytes",), "--bytes"),
            (("--csv",), "--csv"),
            (("--tsv",), "--tsv"),
            (("--lines-only",), "--lines-only"),
            (("--words-only",), "--words-only"),
            (("--chars-only",), "--chars-only"),
        ):
            for args in (("--longest",) + other, other + ("--longest",)):
                with self.subTest(args=args):
                    code, out, err = self.run_cli(*args, missing)
                    self.assertEqual((code, out), (2, ""))
                    self.assertTrue(err.startswith("usage: wordcount "), err)
                    self.assertTrue(
                        err.endswith(
                            "wordcount: error: argument --longest:"
                            f" not allowed with argument {flag}\n"
                        ),
                        err,
                    )

    def test_longest_keeps_input_errors(self):
        code, out, err = self.run_cli("--longest", stdin=b"word \xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli("--longest", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_help_describes_longest(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--longest print only the longest word", " ".join(out.split()))

    def test_unique_prints_just_the_number_of_different_words(self):
        path = self.write("a.txt", b"The cat saw the CAT, and the dog.\n")
        code, out, err = self.run_cli("--unique", path)
        self.assertEqual((code, out, err), (0, "5\n", ""))

    def test_unique_reads_standard_input(self):
        # Words are normalized like the --top words; tokens with no letter
        # or digit are left out.
        for data, expected in (
            (b"one\n", "1\n"),
            (b"a b a b c\n", "3\n"),
            (b'"Hello," HELLO hello. said me\n', "3\n"),
            ("\ufeffcaf\u00e9 CAF\u00c9!\n".encode("utf-8"), "1\n"),
            (b"don't -------- e-mail | dont\n", "3\n"),
            (b"x\ny\n\nx\n", "2\n"),
        ):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--unique", stdin=data)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_unique_prints_zero_without_a_word(self):
        for data in (b"", b"\n\n", b"-- |\n", "\u2014 \u2026".encode("utf-8")):
            with self.subTest(data=data):
                code, out, err = self.run_cli("--unique", stdin=data)
                self.assertEqual((code, out, err), (0, "0\n", ""))

    def test_unique_is_not_allowed_with_json_top_bytes_csv_tsv_only_flags_or_longest(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for other, flag in (
            (("--json",), "--json"),
            (("--top", "1"), "--top"),
            (("--bytes",), "--bytes"),
            (("--csv",), "--csv"),
            (("--tsv",), "--tsv"),
            (("--lines-only",), "--lines-only"),
            (("--words-only",), "--words-only"),
            (("--chars-only",), "--chars-only"),
            (("--longest",), "--longest"),
        ):
            for args in (("--unique",) + other, other + ("--unique",)):
                with self.subTest(args=args):
                    code, out, err = self.run_cli(*args, missing)
                    self.assertEqual((code, out), (2, ""))
                    self.assertTrue(err.startswith("usage: wordcount "), err)
                    self.assertTrue(
                        err.endswith(
                            "wordcount: error: argument --unique:"
                            f" not allowed with argument {flag}\n"
                        ),
                        err,
                    )

    def test_unique_keeps_input_errors(self):
        code, out, err = self.run_cli("--unique", stdin=b"word \xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli("--unique", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )

    def test_help_describes_unique(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--unique print only the number of different words", " ".join(out.split())
        )

    def test_no_total_changes_nothing_for_one_input(self):
        # One input has no total line: the output is the same as without it.
        path = self.write("a.txt", b"hello world\nfoo\n")
        for args, stdin in (
            ((path,), b""),
            ((), b"hello world\nfoo\n"),
            (("--lines-only", path), b""),
            (("--csv", path), b""),
            (("--top", "1", path), b""),
        ):
            with self.subTest(args=args):
                expected = self.run_cli(*args, stdin=stdin)
                self.assertEqual(expected[0], 0)
                self.assertEqual(self.run_cli("--no-total", *args, stdin=stdin), expected)

    def test_no_total_is_not_allowed_with_json_longest_or_unique(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for flag in ("--json", "--longest", "--unique"):
            for args in (("--no-total", flag), (flag, "--no-total")):
                with self.subTest(args=args):
                    code, out, err = self.run_cli(*args, missing)
                    self.assertEqual((code, out), (2, ""))
                    self.assertTrue(err.startswith("usage: wordcount "), err)
                    self.assertTrue(
                        err.endswith(
                            "wordcount: error: argument --no-total:"
                            f" not allowed with argument {flag}\n"
                        ),
                        err,
                    )

    def test_help_describes_no_total(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "--no-total with two or more files, leave out the total line",
            " ".join(out.split()),
        )

    def test_csv_prints_a_header_line_and_one_line_of_counts(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--csv", path)
        self.assertEqual((code, out, err), (0, "lines,words,characters\n2,3,16\n", ""))

    def test_csv_reads_standard_input(self):
        code, out, err = self.run_cli("--csv", stdin=b"")
        self.assertEqual((code, out, err), (0, "lines,words,characters\n0,0,0\n", ""))

    def test_csv_with_bytes(self):
        code, out, err = self.run_cli("--bytes", "--csv", stdin="日本\n".encode("utf-8"))
        self.assertEqual(
            (code, out, err), (0, "lines,words,characters,bytes\n1,1,3,7\n", "")
        )

    def test_csv_prints_nothing_on_an_input_error(self):
        code, out, err = self.run_cli("--csv", stdin=b"\xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )

    def test_csv_is_not_allowed_with_json_top_or_lines_only(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args, flag in (
            (("--csv", "--json"), "--json"),
            (("--json", "--csv"), "--json"),
            (("--csv", "--top", "1"), "--top"),
            (("--top", "1", "--csv"), "--top"),
            (("--csv", "--lines-only"), "--lines-only"),
            (("--lines-only", "--csv"), "--lines-only"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        f"wordcount: error: argument --csv: not allowed with argument {flag}\n"
                    ),
                    err,
                )

    def test_help_describes_csv(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--csv print the result as CSV", " ".join(out.split()))

    def test_tsv_prints_a_header_line_and_one_line_of_counts(self):
        path = self.write("a.txt", b"hello world\nfoo\n")
        code, out, err = self.run_cli("--tsv", path)
        self.assertEqual((code, out, err), (0, "lines\twords\tcharacters\n2\t3\t16\n", ""))

    def test_tsv_reads_standard_input(self):
        code, out, err = self.run_cli("--tsv", stdin=b"")
        self.assertEqual((code, out, err), (0, "lines\twords\tcharacters\n0\t0\t0\n", ""))

    def test_tsv_with_bytes(self):
        code, out, err = self.run_cli("--bytes", "--tsv", stdin="日本\n".encode("utf-8"))
        self.assertEqual(
            (code, out, err), (0, "lines\twords\tcharacters\tbytes\n1\t1\t3\t7\n", "")
        )

    def test_tsv_prints_nothing_on_an_input_error(self):
        code, out, err = self.run_cli("--tsv", stdin=b"\xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )

    def test_tsv_is_not_allowed_with_json_top_csv_or_lines_only(self):
        # The file is missing: if it were read before the check, the error
        # would be "cannot read ..." with no usage line.
        missing = str(self.tmp / "missing.txt")
        for args, flag in (
            (("--tsv", "--json"), "--json"),
            (("--json", "--tsv"), "--json"),
            (("--tsv", "--top", "1"), "--top"),
            (("--top", "1", "--tsv"), "--top"),
            (("--tsv", "--csv"), "--csv"),
            (("--csv", "--tsv"), "--csv"),
            (("--tsv", "--lines-only"), "--lines-only"),
            (("--lines-only", "--tsv"), "--lines-only"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("usage: wordcount "), err)
                self.assertTrue(
                    err.endswith(
                        f"wordcount: error: argument --tsv: not allowed with argument {flag}\n"
                    ),
                    err,
                )

    def test_help_describes_tsv(self):
        code, out, err = self.run_cli("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--tsv print the result as tab-separated values", " ".join(out.split()))

    def test_lines_only_keeps_input_errors(self):
        code, out, err = self.run_cli("--lines-only", stdin=b"\xff\n")
        self.assertEqual(
            (code, out, err),
            (1, "", "wordcount: error: standard input is not valid UTF-8 text\n"),
        )
        missing = str(self.tmp / "missing.txt")
        code, out, err = self.run_cli("--lines-only", missing)
        self.assertEqual(
            (code, out, err),
            (2, "", f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
        )


class SeveralFilesTests(CliTestCase):
    """Two or more files: one line per file and a total line, like `wc`."""

    def two_files(self):
        a = self.write("a.txt", b"hello world\nfoo\n")  # 2 3 16
        b = self.write("b.txt", b"one two three\n")  # 1 3 14
        return a, b

    def missing(self, name="missing.txt"):
        path = str(self.tmp / name)
        return path, f"wordcount: error: cannot read {path!r}: No such file or directory\n"

    def test_one_line_per_file_and_a_total_line(self):
        a, b = self.two_files()
        code, out, err = self.run_cli(a, b)
        self.assertEqual(
            (code, out, err), (0, f" 2  3 16 {a}\n 1  3 14 {b}\n 3  6 30 total\n", "")
        )

    def test_options_can_come_between_files(self):
        a, b = self.two_files()
        code, out, err = self.run_cli(a, "--top", "1", b, "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out)["total"], dict(counts(3, 6, 30), top=[{"word": "foo", "count": 1}])
        )

    def test_json_is_one_object_with_files_and_total(self):
        a, b = self.two_files()
        code, out, err = self.run_cli("--json", a, b)
        self.assertEqual((code, err, out.count("\n")), (0, "", 1))
        self.assertEqual(
            json.loads(out),
            {
                "files": [dict(file=a, **counts(2, 3, 16)), dict(file=b, **counts(1, 3, 14))],
                "total": counts(3, 6, 30),
            },
        )

    def test_top_counts_the_words_of_all_files(self):
        a = self.write("a.txt", b"b a b\n")
        b = self.write("b.txt", b"B c\n")
        code, out, err = self.run_cli("--top", "2", a, b)
        self.assertEqual(
            (code, out, err),
            (0, f" 1  3  6 {a}\n 1  2  4 {b}\n 2  5 10 total\ntop 2 words:\n  b: 3\n  a: 1\n", ""),
        )

    def test_top_with_json_is_in_the_total(self):
        a = self.write("a.txt", b"x y\n")
        b = self.write("b.txt", b"x\n")
        code, out, err = self.run_cli("--json", "--top", "1", a, b)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out)["total"], dict(counts(2, 3, 6), top=[{"word": "x", "count": 2}])
        )

    def test_max_length_applies_to_the_top_words_of_all_files(self):
        a = self.write("a.txt", b"x abc abcd\n")
        b = self.write("b.txt", b"ABCD abc x x\n")
        code, out, err = self.run_cli("--top", "5", "--max-length", "3", a, b)
        self.assertEqual(
            (code, out, err),
            (
                0,
                f" 1  3 11 {a}\n 1  4 13 {b}\n 2  7 24 total\n"
                "top 5 words:\n  x: 3\n  abc: 2\n",
                "",
            ),
        )

    def test_min_length_applies_to_the_top_words_of_all_files(self):
        a = self.write("a.txt", b"x ab abc\n")
        b = self.write("b.txt", b"ABC ab x x\n")
        code, out, err = self.run_cli("--top", "5", "--min-length", "2", a, b)
        self.assertEqual(
            (code, out, err),
            (
                0,
                f" 1  3  9 {a}\n 1  4 11 {b}\n 2  7 20 total\n"
                "top 5 words:\n  ab: 2\n  abc: 2\n",
                "",
            ),
        )

    def test_exclude_applies_to_the_top_words_of_all_files(self):
        a = self.write("a.txt", b"the x y\n")
        b = self.write("b.txt", b"The x\n")
        code, out, err = self.run_cli("--top", "5", "--exclude", "the", a, b)
        self.assertEqual(
            (code, out, err),
            (
                0,
                f" 1  3  8 {a}\n 1  2  6 {b}\n 2  5 14 total\n"
                "top 5 words:\n  x: 2\n  y: 1\n",
                "",
            ),
        )

    def test_bytes_adds_a_column_after_characters(self):
        # Like `wc -mc`. 日本 is 2 characters but 6 bytes; the width comes
        # from the bytes total (23: 2 digits).
        a = self.write("a.txt", b"hello world\nfoo\n")  # 2 3 16 16
        b = self.write("b.txt", "日本\n".encode("utf-8"))  # 1 1 3 7
        code, out, err = self.run_cli(a, b, "--bytes")
        self.assertEqual(
            (code, out, err),
            (0, f" 2  3 16 16 {a}\n 1  1  3  7 {b}\n 3  4 19 23 total\n", ""),
        )

    def test_bytes_with_json_is_in_every_file_and_the_total(self):
        a = self.write("a.txt", b"hello world\nfoo\n")
        b = self.write("b.txt", "日本\n".encode("utf-8"))
        missing, message = self.missing()
        code, out, err = self.run_cli("--json", "--bytes", a, missing, b)
        self.assertEqual((code, err), (2, message))
        self.assertEqual(
            json.loads(out),
            {
                "files": [
                    dict(file=a, **counts(2, 3, 16), bytes=16),
                    dict(file=b, **counts(1, 1, 3), bytes=7),
                ],
                "total": dict(counts(3, 4, 19), bytes=23),
            },
        )

    def test_csv_has_a_file_column_one_line_per_file_and_a_total_line(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli(a, "--csv", missing, b, "--bytes")
        self.assertEqual(
            (code, out, err),
            (
                2,
                f"file,lines,words,characters,bytes\n{a},2,3,16,16\n{b},1,3,14,14\n"
                "total,3,6,30,30\n",
                message,
            ),
        )

    def test_csv_quotes_a_file_name_with_a_comma(self):
        a = self.write("a,b.txt", b"x\n")
        b = self.write("c.txt", b"")
        code, out, err = self.run_cli("--csv", a, b)
        self.assertEqual(
            (code, out, err),
            (0, f'file,lines,words,characters\n"{a}",1,1,2\n{b},0,0,0\ntotal,1,1,2\n', ""),
        )

    def test_tsv_has_a_file_column_one_line_per_file_and_a_total_line(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli(a, "--tsv", missing, b, "--bytes")
        self.assertEqual(
            (code, out, err),
            (
                2,
                f"file\tlines\twords\tcharacters\tbytes\n{a}\t2\t3\t16\t16\n"
                f"{b}\t1\t3\t14\t14\ntotal\t3\t6\t30\t30\n",
                message,
            ),
        )

    def test_tsv_quotes_a_file_name_with_a_tab_but_not_with_a_comma(self):
        a = self.write("a\tb.txt", b"x\n")
        b = self.write("c,d.txt", b"")
        code, out, err = self.run_cli("--tsv", a, b)
        self.assertEqual(
            (code, out, err),
            (
                0,
                f'file\tlines\twords\tcharacters\n"{a}"\t1\t1\t2\n{b}\t0\t0\t0\n'
                "total\t1\t1\t2\n",
                "",
            ),
        )

    def test_missing_file_exits_2_and_the_other_files_still_count(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli(a, missing, b)
        self.assertEqual(
            (code, out, err),
            (2, f" 2  3 16 {a}\n 1  3 14 {b}\n 3  6 30 total\n", message),
        )

    def test_invalid_utf8_file_exits_1_and_the_other_files_still_count(self):
        a, _ = self.two_files()
        bad = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli(bad, a)
        self.assertEqual(
            (code, out, err),
            (
                1,
                f" 2  3 16 {a}\n 2  3 16 total\n",
                f"wordcount: error: {bad!r} is not valid UTF-8 text\n",
            ),
        )

    def test_missing_file_exit_status_wins_over_other_errors(self):
        bad = self.write("bad.bin", b"\xff\n")
        missing, missing_message = self.missing()
        messages = {
            bad: f"wordcount: error: {bad!r} is not valid UTF-8 text\n",
            missing: missing_message,
        }
        for args in ((bad, missing), (missing, bad)):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual(
                    (code, out, err), (2, "0 0 0 total\n", "".join(messages[p] for p in args))
                )

    def test_every_file_missing_prints_a_zero_total(self):
        missing1, message1 = self.missing("m1.txt")
        missing2, message2 = self.missing("m2.txt")
        code, out, err = self.run_cli(missing1, missing2)
        self.assertEqual((code, out, err), (2, "0 0 0 total\n", message1 + message2))

    def test_lines_only_prints_lines_and_name_per_file_then_total(self):
        # Like `wc -l a b`. 5 + 7 = 12 lines: the width (2 digits) comes
        # from the total, not from the widest file.
        a = self.write("a.txt", b"x\n" * 5)
        b = self.write("b.txt", b"one two\nthree\n" + b"y\n" * 5)
        expected = f" 5 {a}\n 7 {b}\n12 total\n"
        for args in (("--lines-only", a, b), (a, "--lines-only", b), (a, b, "--lines-only")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_lines_only_missing_file_exits_2_and_the_other_files_still_count(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli("--lines-only", a, missing, b)
        self.assertEqual((code, out, err), (2, f"2 {a}\n1 {b}\n3 total\n", message))
        missing2, message2 = self.missing("m2.txt")
        code, out, err = self.run_cli("--lines-only", missing, missing2)
        self.assertEqual((code, out, err), (2, "0 total\n", message + message2))

    def test_lines_only_invalid_utf8_file_exits_1(self):
        # The file is decoded as UTF-8, as without --lines-only.
        a, b = self.two_files()
        bad = self.write("bad.bin", b"bad \xff byte\n")
        message = f"wordcount: error: {bad!r} is not valid UTF-8 text\n"
        code, out, err = self.run_cli("--lines-only", bad)
        self.assertEqual((code, out, err), (1, "", message))
        code, out, err = self.run_cli("--lines-only", a, bad, b)
        self.assertEqual((code, out, err), (1, f"2 {a}\n1 {b}\n3 total\n", message))

    def test_words_only_prints_words_and_name_per_file_then_total(self):
        # Like `wc -w a b`. 3 + 7 = 10 words: the width (2 digits) comes
        # from the total, not from the widest file.
        a = self.write("a.txt", b"hello world\nfoo\n")
        b = self.write("b.txt", b"one two three four five six seven\n")
        expected = f" 3 {a}\n 7 {b}\n10 total\n"
        for args in (("--words-only", a, b), (a, "--words-only", b), (a, b, "--words-only")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_words_only_missing_or_invalid_file_and_the_other_files_still_count(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli("--words-only", a, missing, b)
        self.assertEqual((code, out, err), (2, f"3 {a}\n3 {b}\n6 total\n", message))
        bad = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli("--words-only", a, bad)
        self.assertEqual(
            (code, out, err),
            (1, f"3 {a}\n3 total\n", f"wordcount: error: {bad!r} is not valid UTF-8 text\n"),
        )

    def test_chars_only_prints_characters_and_name_per_file_then_total(self):
        # Like `wc -m a b`. 16 + 98 = 114 characters: the width (3 digits)
        # comes from the total, not from the widest file. 日本 is 2
        # characters (6 bytes).
        a = self.write("a.txt", b"hello world\nfoo\n")
        b = self.write("b.txt", "日本".encode("utf-8") + b"x" * 95 + b"\n")
        expected = f" 16 {a}\n 98 {b}\n114 total\n"
        for args in (("--chars-only", a, b), (a, "--chars-only", b), (a, b, "--chars-only")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_chars_only_missing_or_invalid_file_and_the_other_files_still_count(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli("--chars-only", a, missing, b)
        self.assertEqual((code, out, err), (2, f"16 {a}\n14 {b}\n30 total\n", message))
        bad = self.write("bad.bin", b"bad \xff byte\n")
        code, out, err = self.run_cli("--chars-only", a, bad)
        self.assertEqual(
            (code, out, err),
            (1, f"16 {a}\n16 total\n", f"wordcount: error: {bad!r} is not valid UTF-8 text\n"),
        )

    def test_longest_prints_one_word_for_all_files(self):
        a = self.write("a.txt", b"alpha\n")
        b = self.write("b.txt", b"omega gamma\n")
        c = self.write("c.txt", b"Wonderful.\n")
        for args, expected in (
            (("--longest", a, b), "alpha\n"),  # a tie: the first file wins
            ((b, "--longest", a), "omega\n"),
            ((a, b, c, "--longest"), "wonderful\n"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_longest_missing_or_invalid_file_and_the_other_files_still_count(self):
        a, _ = self.two_files()
        c = self.write("c.txt", b"elephants\n")
        missing, message = self.missing()
        code, out, err = self.run_cli("--longest", a, missing, c)
        self.assertEqual((code, out, err), (2, "elephants\n", message))
        bad = self.write("bad.bin", b"enormous \xff byte\n")
        code, out, err = self.run_cli("--longest", bad, a)
        self.assertEqual(
            (code, out, err),
            (1, "hello\n", f"wordcount: error: {bad!r} is not valid UTF-8 text\n"),
        )

    def test_unique_prints_one_number_for_all_files(self):
        a = self.write("a.txt", b"alpha beta\n")
        b = self.write("b.txt", b"Beta gamma\n")
        c = self.write("c.txt", b"-- |\n")
        for args, expected in (
            (("--unique", a, b), "3\n"),  # "beta" is in both files
            ((b, "--unique", a), "3\n"),
            ((a, a, "--unique"), "2\n"),
            (("--unique", c, c), "0\n"),
        ):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_unique_missing_or_invalid_file_and_the_other_files_still_count(self):
        a, b = self.two_files()  # hello world foo / one two three
        missing, message = self.missing()
        code, out, err = self.run_cli("--unique", a, missing, b)
        self.assertEqual((code, out, err), (2, "6\n", message))
        bad = self.write("bad.bin", b"enormous \xff byte\n")
        code, out, err = self.run_cli("--unique", bad, a)
        self.assertEqual(
            (code, out, err),
            (1, "3\n", f"wordcount: error: {bad!r} is not valid UTF-8 text\n"),
        )

    def test_no_total_leaves_out_the_total_line(self):
        a, b = self.two_files()
        expected = f" 2  3 16 {a}\n 1  3 14 {b}\n"
        for args in (("--no-total", a, b), (a, "--no-total", b), (a, b, "--no-total")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_no_total_with_lines_words_or_chars_only(self):
        # 5 + 7 = 12 lines, but 12 is not printed: the width is 1 digit.
        a = self.write("a.txt", b"x\n" * 5)
        b = self.write("b.txt", b"one two\nthree\n" + b"y\n" * 5)
        for flag, expected in (
            ("--lines-only", f"5 {a}\n7 {b}\n"),
            ("--words-only", f"5 {a}\n8 {b}\n"),
            ("--chars-only", f"10 {a}\n24 {b}\n"),
        ):
            with self.subTest(flag=flag):
                code, out, err = self.run_cli(flag, "--no-total", a, b)
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_no_total_with_csv_and_tsv_keeps_the_header(self):
        a, b = self.two_files()
        for flag, expected in (
            ("--csv", f"file,lines,words,characters\n{a},2,3,16\n{b},1,3,14\n"),
            ("--tsv", f"file\tlines\twords\tcharacters\n{a}\t2\t3\t16\n{b}\t1\t3\t14\n"),
        ):
            with self.subTest(flag=flag):
                code, out, err = self.run_cli(flag, a, b, "--no-total")
                self.assertEqual((code, out, err), (0, expected, ""))

    def test_no_total_with_top_and_bytes(self):
        # The top words are still of all files. The characters and bytes
        # totals (10: 2 digits) are not printed: the width is 1 digit.
        a = self.write("a.txt", b"b a b\n")  # 1 3 6 6
        b = self.write("b.txt", b"B c\n")  # 1 2 4 4
        code, out, err = self.run_cli("--top", "2", "--bytes", "--no-total", a, b)
        self.assertEqual(
            (code, out, err),
            (0, f"1 3 6 6 {a}\n1 2 4 4 {b}\ntop 2 words:\n  b: 3\n  a: 1\n", ""),
        )

    def test_no_total_with_missing_files(self):
        a, b = self.two_files()
        missing, message = self.missing()
        code, out, err = self.run_cli("--no-total", a, missing, b)
        self.assertEqual((code, out, err), (2, f" 2  3 16 {a}\n 1  3 14 {b}\n", message))
        # No file can be read: nothing at all on stdout, not an empty line.
        missing2, message2 = self.missing("m2.txt")
        for args in (("--no-total",), ("--lines-only", "--no-total")):
            with self.subTest(args=args):
                code, out, err = self.run_cli(*args, missing, missing2)
                self.assertEqual((code, out, err), (2, "", message + message2))

    @unittest.skipUnless(os.name == "posix", "needs byte file names")
    def test_file_name_that_is_not_utf8_is_printed_as_its_bytes(self):
        name = os.path.join(os.fsencode(self.tmp), b"\xff.txt")
        try:
            with open(name, "wb") as stream:
                stream.write(b"x\n")
        except OSError as exc:  # e.g. macOS APFS refuses names that are not UTF-8
            self.skipTest(f"file system refuses a non-UTF-8 name: {exc}")
        a, _ = self.two_files()
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), name, a],
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(
            (proc.returncode, proc.stdout, proc.stderr),
            (0, b" 1  1  2 " + name + b"\n 2  3 16 " + os.fsencode(a) + b"\n 3  4 18 total\n", b""),
        )


class Utf8OutputTests(unittest.TestCase):
    def test_stdout_writes_a_non_utf8_file_name_as_its_original_bytes(self):
        raw = io.BytesIO()
        streams = {
            "stdout": io.TextIOWrapper(raw, encoding="latin-1"),
            "stderr": io.TextIOWrapper(io.BytesIO(), encoding="latin-1"),
        }
        with mock.patch.multiple(sys, **streams):
            wordcount.use_utf8_output()
            print(os.fsdecode(b"\xff.txt"), "日本")
            sys.stdout.flush()
        self.assertEqual(raw.getvalue(), b"\xff.txt \xe6\x97\xa5\xe6\x9c\xac\n")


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

    def run_with_early_reader_exit(self, *extra_files):
        """Run --top 50000 on a big file; the reader closes the pipe at once."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "many.txt"
            # About 600 KB of output: more than a pipe buffer holds.
            path.write_text(" ".join(f"w{i}" for i in range(50000)) + "\n")
            proc = subprocess.Popen(
                [sys.executable, str(SCRIPT), "--top", "50000", str(path), *extra_files],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            proc.stdout.close()  # the reader quits before reading anything
            err = proc.stderr.read()
            proc.stderr.close()
            return proc.wait(timeout=30), err.decode("utf-8")

    def test_broken_pipe_exits_1_without_traceback(self):
        self.assertEqual(self.run_with_early_reader_exit(), (1, ""))

    def test_broken_pipe_after_a_missing_file_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "missing.txt")
            self.assertEqual(
                self.run_with_early_reader_exit(missing),
                (2, f"wordcount: error: cannot read {missing!r}: No such file or directory\n"),
            )


if __name__ == "__main__":
    unittest.main()

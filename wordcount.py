#!/usr/bin/env python3
"""Print the line, word and character counts of text files or standard input.

Counting follows `wc`:
- lines: number of newline characters ("\\n"),
- words: runs of non-whitespace characters,
- characters: Unicode code points of the UTF-8 decoded text
  (like `wc -m` in a UTF-8 locale; "\\r\\n" counts as 2).

--top N lists the N most frequent words. For this list only, words are
lowercased and Unicode punctuation and invisible format characters
(such as a byte order mark) are stripped from both ends ("The," and
"the" are the same word); tokens with no letter or digit (such as
"--" or "|") are left out; ties are in alphabetical order.
--min-length N leaves out of this list the words shorter than N
characters, counted after that normalization ("It," has 2). The short
words are left out first, so --top still lists up to its full number
of words. --min-length does not change the counts, and it cannot be
used without --top.
--max-length N leaves out of this list the words longer than N
characters, counted the same way. Like --min-length, the words are
left out first, it does not change the counts, and it cannot be used
without --top. It cannot be smaller than --min-length.
--exclude WORDS leaves out of this list the words of WORDS, a
comma-separated list ("the,a,and"). Each word is normalized the same
way, so "The" or "the," leaves out "the"; spaces around a word are
ignored. Each word needs a letter or digit ("a,,b" is an error). The
option can be repeated, and the lists add up. Like --min-length, the
words are left out first, it does not change the counts, and it cannot
be used without --top.

With two or more files, like `wc`, each file gets one line
"lines words characters name", then a line "... total"; the numbers
are right-aligned to the width of the largest total. --json prints one
object {"files": [{"file": name, "lines": ...}, ...], "total": {...}}.
--top lists the top words of all files together, after the total. A
file that cannot be read gets an error message, and the other files
are still counted; the total is the sum of the files that were read.

--no-total leaves out the total line with two or more files: in the
text output, in the --lines-only, --words-only and --chars-only output,
and the "total" line of --csv and --tsv (the header line stays). The
numbers are then right-aligned to the width of the largest number
printed. The --top list, of all the files together, still follows the
last file line. With no line left to print (no file could be read),
nothing is printed, not even an empty line. With one input there is
no total line, and --no-total changes nothing. It cannot be used with
--json, --longest or --unique.

--bytes also prints the size in bytes: the raw bytes read, like `wc -c`
(a multi-byte character, a byte order mark and the "\\r" of "\\r\\n" all
count). It is a line "bytes: N" after the characters, a key "bytes"
after "characters" in --json, and with two or more files a 4th column
(like `wc -mc`). The input must still be UTF-8.

--lines-only prints only the number of lines, as a bare number (like
`wc -l < file`). With two or more files it prints, like `wc -l`, one
line "lines name" per file, then "lines total". It cannot be used with
--json, --top or --bytes.

--words-only prints only the number of words, as a bare number (like
`wc -w < file`). With two or more files it prints, like `wc -w`, one
line "words name" per file, then "words total". It cannot be used with
--json, --top, --bytes, --csv, --tsv or --lines-only.

--chars-only prints only the number of characters, as a bare number
(like `wc -m < file`). With two or more files it prints, like `wc -m`,
one line "characters name" per file, then "characters total". It cannot
be used with --json, --top, --bytes, --csv, --tsv, --lines-only or
--words-only.

--csv prints the counts as CSV: a header line "lines,words,characters"
(with --bytes, ",bytes" is added), then one line of numbers. With two
or more files the header starts with "file", then there is one line per
file and a line "total", like the text output. A file name with a comma,
a double quote or a line break is put in double quotes, and each double
quote in it is doubled (the CSV way). It cannot be used with --json,
--top or --lines-only.

--tsv prints the counts as tab-separated values, laid out like --csv: a
header line "lines\\twords\\tcharacters" (with --bytes, "\\tbytes" is
added), then one line of numbers; with two or more files, a "file"
column, one line per file and a line "total". A file name with a tab, a
double quote or a line break is put in double quotes, and each double
quote in it is doubled; other names, also with commas, are not quoted.
It cannot be used with --json, --top, --csv or --lines-only.

--longest prints only the longest word, as a bare word on one line. A
word is normalized like the --top words ("WONDERFUL!" is "wonderful"),
tokens with no letter or digit are left out, and the length is the
number of characters after that. On a tie, the word that comes first in
the input wins. With no word in the input, nothing is printed. With two
or more files, it prints one word for all the files together, like the
--top list. It cannot be used with --json, --top, --bytes, --csv,
--tsv, --lines-only, --words-only or --chars-only.

--unique prints only the number of different words, as a bare number.
Words are normalized like the --top words ("The", "the" and "THE," are
one word), and tokens with no letter or digit are left out. With no word
in the input, it prints 0. With two or more files, it prints one number
for all the files together, like the --top list. It cannot be used with
--json, --top, --bytes, --csv, --tsv, --lines-only, --words-only,
--chars-only or --longest.

Output is always UTF-8, the same encoding as the input, whatever the
locale or PYTHONIOENCODING says. In the text output, a file name that
is not UTF-8 is printed as its original bytes; --json escapes each
such byte as \\udcXX (Python's surrogateescape).

Exit status: 0 on success; 1 when the input cannot be read or is not
UTF-8, or the output cannot be written; 2 for a usage error or a file
that does not exist. With several files, 2 wins over 1.
"""

import argparse
import csv
import heapq
import io
import json
import os
import sys
import unicodedata
from collections import Counter

__version__ = "1.0"
PROG = "wordcount"
FIELDS = ("lines", "words", "characters")
FIELDS_WITH_BYTES = FIELDS + ("bytes",)
EXIT_ERROR = 1
EXIT_USAGE = 2  # also what argparse uses for a bad command line


def _strippable(ch):
    """True for punctuation (P*) and invisible format characters (Cf, e.g. a BOM)."""
    category = unicodedata.category(ch)
    return category.startswith("P") or category == "Cf"


def normalize(token):
    """Lowercase a token; strip punctuation and format characters from both ends."""
    start, end = 0, len(token)
    while start < end and _strippable(token[start]):
        start += 1
    while end > start and _strippable(token[end - 1]):
        end -= 1
    return token[start:end].lower()


def top_words(frequencies, n, min_length=1, exclude=frozenset(), max_length=None):
    """Return the n most frequent words as [{"word": w, "count": c}, ...].

    Words shorter than min_length characters, words longer than max_length
    characters (when it is not None), and the words in exclude (normalized
    words, see normalize), are left out before the n are selected. Higher
    counts come first; equal counts are in alphabetical order.
    """
    kept = (
        (word, number)
        for word, number in frequencies.items()
        if len(word) >= min_length
        and (max_length is None or len(word) <= max_length)
        and word not in exclude
    )
    ranked = heapq.nsmallest(n, kept, key=lambda item: (-item[1], item[0]))
    return [{"word": word, "count": number} for word, number in ranked]


def longest_word(frequencies):
    """Return the longest word of frequencies (see tally), or None if it is empty.

    Length is in characters. On a tie, the word counted first wins: a
    Counter keeps the order in which its words were first seen.
    """
    return max(frequencies, key=len, default=None)


def tally(stream, collect_words=False, with_bytes=False):
    """Count lines, words and characters in a binary stream of UTF-8 text.

    Return (counts, frequencies): counts is {"lines", "words", "characters"},
    plus "bytes" (the raw bytes read) when with_bytes is true. frequencies
    is a Counter of the normalized words (see normalize) when collect_words
    is true, else it is empty. Tokens with no letter or digit count as
    words but are not in frequencies.

    The stream is read one line at a time: memory grows with the longest
    line and, with collect_words, with the number of distinct words, but
    not with the number of lines. A UTF-8 sequence never contains the byte
    b"\\n", so each line decodes on its own, and no word spans two lines.
    Raises UnicodeDecodeError when the input is not valid UTF-8.
    """
    lines = words = characters = size = 0
    frequencies = Counter()
    for raw in stream:
        text = raw.decode("utf-8")
        tokens = text.split()
        lines += text.count("\n")
        words += len(tokens)
        characters += len(text)
        size += len(raw)
        if collect_words:
            frequencies.update(
                word for word in map(normalize, tokens) if any(ch.isalnum() for ch in word)
            )
    counts = {"lines": lines, "words": words, "characters": characters}
    if with_bytes:
        counts["bytes"] = size
    return counts, frequencies


def count(
    stream, top=0, min_length=1, with_bytes=False, exclude=frozenset(), max_length=None
):
    """Count lines, words and characters in a binary stream of UTF-8 text.

    With with_bytes, the result also has "bytes" (see tally). When top > 0,
    it also has "top": the `top` most frequent words of min_length to
    max_length characters that are not in exclude (see top_words). See
    tally for the rules and memory use.
    Raises UnicodeDecodeError when the input is not valid UTF-8.
    """
    result, frequencies = tally(stream, collect_words=top > 0, with_bytes=with_bytes)
    if top:
        result["top"] = top_words(frequencies, top, min_length, exclude, max_length)
    return result


def top_lines(result, top):
    """Return the "top N words:" lines when the result has "top", else []."""
    if "top" not in result:
        return []
    return [f"top {top} words:"] + [
        f"  {item['word']}: {item['count']}" for item in result["top"]
    ]


def format_text(result, top=0, fields=FIELDS):
    """Return the `fields` of the result as "key: value" lines, then the top words."""
    return "\n".join([f"{key}: {result[key]}" for key in fields] + top_lines(result, top))


def format_table(rows, total, top=0, fields=FIELDS, with_total=True):
    """Return one line per file and a total line, like `wc`.

    rows is a list of (name, counts). Each line is the counts of `fields`
    (default "lines words characters"; FIELDS_WITH_BYTES adds "bytes"),
    then the name; the numbers are right-aligned to the width of the
    largest number printed, so the columns line up. That is the largest
    total, unless with_total is false: then there is no total line (and
    no line at all when rows is empty). The top words in total, if
    present, follow.
    """
    printed = list(rows)
    if with_total:
        printed.append(("total", total))
    width = len(str(max((counts[key] for _, counts in printed for key in fields), default=0)))

    def line(counts, name):
        return " ".join(f"{counts[key]:>{width}}" for key in fields) + f" {name}"

    out = [line(counts, name) for name, counts in printed]
    return "\n".join(out + top_lines(total, top))


def format_csv(total, fields=FIELDS, rows=None, delimiter=",", with_total=True):
    """Return the counts of `fields` as CSV lines, starting with a header line.

    Without rows (one input), there is one line: the total. rows is a list
    of (name, counts) for two or more files: then the header starts with
    "file", and there is one line per file, then a line "total" unless
    with_total is false. Names are quoted when they need it (the
    delimiter, a double quote or a line break). delimiter "\\t" gives
    tab-separated values (--tsv).
    """
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
    if rows is None:
        writer.writerow(fields)
        writer.writerow([total[key] for key in fields])
    else:
        writer.writerow(("file",) + tuple(fields))
        for name, counts in rows + ([("total", total)] if with_total else []):
            writer.writerow([name] + [counts[key] for key in fields])
    return out.getvalue()[:-1]  # print adds the last "\n"


def positive_int(value):
    """argparse type: an integer of 1 or more."""
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return number


def word_list(value):
    """argparse type: comma-separated words, as a frozenset of normalized words.

    Spaces around a word are ignored. Each word must be one token that
    still has a letter or digit once normalized, like the --top words.
    """
    words = set()
    for item in value.split(","):
        tokens = item.split()
        word = normalize(tokens[0]) if len(tokens) == 1 else ""
        if not any(ch.isalnum() for ch in word):
            raise argparse.ArgumentTypeError(
                f"must be a comma-separated list of words, got {value!r}"
            )
        words.add(word)
    return frozenset(words)


def build_parser():
    # Raw: argparse would rewrap the examples into one paragraph, so the
    # description and epilog are wrapped by hand (under 80 columns).
    parser = argparse.ArgumentParser(
        prog=PROG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Print the line, word and character counts of text files or, when no\n"
        "file is given, of standard input. With two or more files, print one\n"
        "line per file (lines words characters name) and a total line.",
        epilog="examples:\n"
        "  wordcount notes.txt                 count one file\n"
        "  cat notes.txt | wordcount           count standard input\n"
        "  wordcount *.txt --json              one JSON object for several files\n"
        "  wordcount --top 5 notes.txt         also list the 5 most frequent words\n"
        "\n"
        "exit status: 0 on success; 1 when the input cannot be read or is not\n"
        "UTF-8, or the output cannot be written; 2 for a usage error or a file\n"
        "that does not exist (with several files, 2 wins over 1)",
    )
    parser.add_argument(
        "files",
        nargs="*",
        metavar="FILE",
        help="path of a UTF-8 text file (default: standard input)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the result as a JSON object"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="print the result as CSV, after a header line (not with --json,"
        " --top or --lines-only)",
    )
    parser.add_argument(
        "--tsv",
        action="store_true",
        help="print the result as tab-separated values, after a header line"
        " (not with --json, --top, --csv or --lines-only)",
    )
    parser.add_argument(
        "--lines-only",
        action="store_true",
        help="print only the number of lines (not with --json, --top or --bytes)",
    )
    parser.add_argument(
        "--words-only",
        action="store_true",
        help="print only the number of words (not with --json, --top, --bytes,"
        " --csv, --tsv or --lines-only)",
    )
    parser.add_argument(
        "--chars-only",
        action="store_true",
        help="print only the number of characters (not with --json, --top,"
        " --bytes, --csv, --tsv, --lines-only or --words-only)",
    )
    parser.add_argument(
        "--longest",
        action="store_true",
        help="print only the longest word, lowercased like the --top words (not"
        " with --json, --top, --bytes, --csv, --tsv, --lines-only, --words-only"
        " or --chars-only)",
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help="print only the number of different words, case-insensitive like"
        " the --top words (not with --json, --top, --bytes, --csv, --tsv,"
        " --lines-only, --words-only, --chars-only or --longest)",
    )
    parser.add_argument(
        "--no-total",
        action="store_true",
        help="with two or more files, leave out the total line (not with --json,"
        " --longest or --unique)",
    )
    parser.add_argument(
        "--bytes",
        action="store_true",
        help="also print the size in bytes (like wc -c)",
    )
    parser.add_argument(
        "--top",
        type=positive_int,
        default=0,
        metavar="N",
        help="also list the N most frequent words (case-insensitive)",
    )
    parser.add_argument(
        "--min-length",
        type=positive_int,
        metavar="N",
        help="with --top, leave out words shorter than N characters",
    )
    parser.add_argument(
        "--max-length",
        type=positive_int,
        metavar="N",
        help="with --top, leave out words longer than N characters",
    )
    parser.add_argument(
        "--exclude",
        type=word_list,
        action="append",
        metavar="WORDS",
        help="with --top, leave out these words (comma-separated, case-insensitive;"
        " can be repeated)",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def use_utf8_output():
    """Write stdout and stderr as UTF-8, also on a non-UTF-8 locale (e.g. Latin-1).

    On stdout, a file name that is not valid UTF-8 (Python keeps its bytes
    as surrogates) is written back as its original bytes, like `wc` does.
    """
    for stream, errors in ((sys.stdout, "surrogateescape"), (sys.stderr, "strict")):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors=errors)


def fail(message, code=EXIT_ERROR):
    """Print "wordcount: error: <message>" to stderr if it is open; return code."""
    if sys.stderr is not None:  # print(file=None) would write to stdout instead
        print(f"{PROG}: error: {message}", file=sys.stderr)
    return code


def tally_source(path, collect_words, with_bytes=False):
    """Tally the file at path, or standard input when path is None.

    Return ((counts, frequencies), 0) on success (see tally). On an error,
    print the message and return (None, exit status).
    """
    source = "standard input" if path is None else repr(path)
    try:
        if path is None:
            # A stream closed by the shell (`<&-`) is None in Python.
            if sys.stdin is None:
                return None, fail("cannot read standard input: it is closed")
            return tally(sys.stdin.buffer, collect_words, with_bytes), 0
        with open(path, "rb") as stream:
            return tally(stream, collect_words, with_bytes), 0
    except OSError as exc:
        # A file that does not exist is a mistake on the command line.
        code = EXIT_USAGE if isinstance(exc, FileNotFoundError) else EXIT_ERROR
        return None, fail(f"cannot read {source}: {exc.strerror or exc}", code)
    except UnicodeDecodeError:
        return None, fail(f"{source} is not valid UTF-8 text")


def main(argv=None):
    use_utf8_output()
    parser = build_parser()
    # Intermixed: options can come between file names (`a.txt --json b.txt`).
    args = parser.parse_intermixed_args(argv)
    if args.lines_only:
        # argparse has no "A excludes B and C, but B and C go together".
        for flag, used in (("--json", args.json), ("--top", args.top), ("--bytes", args.bytes)):
            if used:
                parser.error(f"argument --lines-only: not allowed with argument {flag}")
    if args.words_only:
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--bytes", args.bytes),
            ("--csv", args.csv),
            ("--tsv", args.tsv),
            ("--lines-only", args.lines_only),
        ):
            if used:
                parser.error(f"argument --words-only: not allowed with argument {flag}")
    if args.chars_only:
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--bytes", args.bytes),
            ("--csv", args.csv),
            ("--tsv", args.tsv),
            ("--lines-only", args.lines_only),
            ("--words-only", args.words_only),
        ):
            if used:
                parser.error(f"argument --chars-only: not allowed with argument {flag}")
    if args.longest:
        # It prints one word: no room for counts or another output format.
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--bytes", args.bytes),
            ("--csv", args.csv),
            ("--tsv", args.tsv),
            ("--lines-only", args.lines_only),
            ("--words-only", args.words_only),
            ("--chars-only", args.chars_only),
        ):
            if used:
                parser.error(f"argument --longest: not allowed with argument {flag}")
    if args.unique:
        # It prints one number: no room for counts or another output format.
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--bytes", args.bytes),
            ("--csv", args.csv),
            ("--tsv", args.tsv),
            ("--lines-only", args.lines_only),
            ("--words-only", args.words_only),
            ("--chars-only", args.chars_only),
            ("--longest", args.longest),
        ):
            if used:
                parser.error(f"argument --unique: not allowed with argument {flag}")
    if args.csv:
        # A CSV line has one value per column: no room for the --top list.
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--lines-only", args.lines_only),
        ):
            if used:
                parser.error(f"argument --csv: not allowed with argument {flag}")
    if args.tsv:
        # Like --csv: one value per column, no room for the --top list.
        for flag, used in (
            ("--json", args.json),
            ("--top", args.top),
            ("--csv", args.csv),
            ("--lines-only", args.lines_only),
        ):
            if used:
                parser.error(f"argument --tsv: not allowed with argument {flag}")
    if args.no_total:
        # These have no total line to leave out: the flag would do nothing.
        for flag, used in (
            ("--json", args.json),
            ("--longest", args.longest),
            ("--unique", args.unique),
        ):
            if used:
                parser.error(f"argument --no-total: not allowed with argument {flag}")
    if args.min_length is not None and not args.top:
        # It changes only the --top list: without --top it would do nothing.
        parser.error("argument --min-length: requires argument --top")
    if args.max_length is not None and not args.top:
        parser.error("argument --max-length: requires argument --top")
    min_length = args.min_length or 1
    if args.max_length is not None and args.max_length < min_length:
        # No word could be both: the list would always be empty.
        parser.error(
            f"argument --max-length: must be at least --min-length ({min_length}),"
            f" got {args.max_length}"
        )
    if args.exclude is not None and not args.top:
        parser.error("argument --exclude: requires argument --top")
    exclude = frozenset().union(*args.exclude or ())
    # A stream closed by the shell (`>&-`) is None in Python.
    if sys.stdout is None:
        return fail("cannot write standard output: it is closed")
    paths = args.files or [None]  # None is standard input
    fields = FIELDS_WITH_BYTES if args.bytes else FIELDS
    with_total = not args.no_total  # only used with two or more files
    rows, status = [], 0
    total, frequencies = dict.fromkeys(fields, 0), Counter()
    collect_words = args.top > 0 or args.longest or args.unique
    for path in paths:
        tallied, code = tally_source(path, collect_words, with_bytes=args.bytes)
        if tallied is None:
            # Like `wc`, go on with the other files. The highest status
            # wins: 2 (no such file) over 1 (any other error).
            status = max(status, code)
            continue
        counts, words = tallied
        rows.append((path, counts))
        for key in fields:
            total[key] += counts[key]
        frequencies.update(words)
    if args.top:
        total["top"] = top_words(frequencies, args.top, min_length, exclude, args.max_length)
    if len(paths) == 1:
        # One input: print its result (the total) or nothing on an error.
        if status:
            return status
        if args.longest:
            output = longest_word(frequencies)
        elif args.unique:
            output = str(len(frequencies))
        elif args.lines_only:
            output = str(total["lines"])
        elif args.words_only:
            output = str(total["words"])
        elif args.chars_only:
            output = str(total["characters"])
        elif args.json:
            output = json.dumps(total)
        elif args.csv:
            output = format_csv(total, fields)
        elif args.tsv:
            output = format_csv(total, fields, delimiter="\t")
        else:
            output = format_text(total, args.top, fields)
    elif args.longest:
        # One word for all the files together, like the --top list.
        output = longest_word(frequencies)
    elif args.unique:
        # One number for all the files together, like the --top list.
        output = str(len(frequencies))
    elif args.lines_only:
        output = format_table(rows, total, fields=("lines",), with_total=with_total)
    elif args.words_only:
        output = format_table(rows, total, fields=("words",), with_total=with_total)
    elif args.chars_only:
        output = format_table(rows, total, fields=("characters",), with_total=with_total)
    elif args.json:
        files = [{"file": name, **counts} for name, counts in rows]
        output = json.dumps({"files": files, "total": total})
    elif args.csv:
        output = format_csv(total, fields, rows, with_total=with_total)
    elif args.tsv:
        output = format_csv(total, fields, rows, delimiter="\t", with_total=with_total)
    else:
        output = format_table(rows, total, args.top, fields, with_total=with_total)
    if not output:
        # --longest and no word in the input (None), or --no-total and no
        # file could be read (""): print nothing, not even an empty line.
        return status
    try:
        print(output)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader closed the pipe early (e.g. `| head -1`). As in the
        # Python docs (signal module, "Note on SIGPIPE"): point stdout at
        # devnull so the flush at exit does not fail again, and exit 1
        # (or 2 if a file did not exist).
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return max(status, EXIT_ERROR)
    return status


if __name__ == "__main__":
    sys.exit(main())

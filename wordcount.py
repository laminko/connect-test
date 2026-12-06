#!/usr/bin/env python3
"""Print the line, word and character counts of a text file or standard input.

Counting follows `wc`:
- lines: number of newline characters ("\\n"),
- words: runs of non-whitespace characters,
- characters: Unicode code points of the UTF-8 decoded text
  (like `wc -m` in a UTF-8 locale; "\\r\\n" counts as 2).
"""

import argparse
import json
import sys

PROG = "wordcount"
FIELDS = ("lines", "words", "characters")


def count(stream):
    """Count lines, words and characters in a binary stream of UTF-8 text.

    The stream is read one line at a time, so memory use does not grow
    with the file size. A UTF-8 sequence never contains the byte b"\\n",
    so each line decodes on its own, and no word spans two lines.
    Raises UnicodeDecodeError when the input is not valid UTF-8.
    """
    lines = words = characters = 0
    for raw in stream:
        text = raw.decode("utf-8")
        lines += text.count("\n")
        words += len(text.split())
        characters += len(text)
    return {"lines": lines, "words": words, "characters": characters}


def format_text(result):
    """Return the result as "key: value" lines."""
    return "\n".join(f"{key}: {result[key]}" for key in FIELDS)


def build_parser():
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Print the line, word and character counts of a text file"
        " or, when no file is given, of standard input.",
    )
    parser.add_argument(
        "file", nargs="?", help="path of a UTF-8 text file (default: standard input)"
    )
    parser.add_argument(
        "--json", action="store_true", help="print the result as a JSON object"
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    source = "standard input" if args.file is None else repr(args.file)
    try:
        if args.file is None:
            result = count(sys.stdin.buffer)
        else:
            with open(args.file, "rb") as stream:
                result = count(stream)
    except OSError as exc:
        reason = exc.strerror or exc
        print(f"{PROG}: error: cannot read {source}: {reason}", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        print(f"{PROG}: error: {source} is not valid UTF-8 text", file=sys.stderr)
        return 1
    print(json.dumps(result) if args.json else format_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

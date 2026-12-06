PYTHON ?= python3

.PHONY: test count smoke lint clean help

# Run every unit test in test_wordcount.py.
test:
	$(PYTHON) -m unittest -v test_wordcount

# Print how many unit tests test_wordcount.py contains, without running them.
count:
	@$(PYTHON) -c "import unittest; print(unittest.defaultTestLoader.loadTestsFromName('test_wordcount').countTestCases())"

# Run wordcount.py on its own source file as a quick end-to-end check.
smoke:
	$(PYTHON) wordcount.py wordcount.py

# Byte-compile both Python files to catch syntax errors.
lint:
	$(PYTHON) -m py_compile wordcount.py test_wordcount.py

# Remove every __pycache__ directory below this directory.
clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

# List each target with the comment line above it.
help:
	@awk 'FNR == 1 { desc = "" }; \
	/^# / { if (desc == "") desc = substr($$0, 3); next }; \
	/^[A-Za-z0-9_-]+:/ && !/^[A-Za-z0-9_-]+:=/ { \
		n++; name[n] = substr($$0, 1, index($$0, ":") - 1); text[n] = desc; \
		if (length(name[n]) > w) w = length(name[n]) }; \
	{ desc = "" }; \
	END { print "Targets:"; for (i = 1; i <= n; i++) \
		if (text[i] == "") print "  " name[i]; \
		else printf "  %-" w "s  %s\n", name[i], text[i] }' \
	$(MAKEFILE_LIST)

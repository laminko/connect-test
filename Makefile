PYTHON ?= python3

.PHONY: test smoke lint clean

# Run every unit test in test_wordcount.py.
test:
	$(PYTHON) -m unittest -v test_wordcount

# Run wordcount.py on its own source file as a quick end-to-end check.
smoke:
	$(PYTHON) wordcount.py wordcount.py

# Byte-compile both Python files to catch syntax errors.
lint:
	$(PYTHON) -m py_compile wordcount.py test_wordcount.py

# Remove every __pycache__ directory below this directory.
clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

PYTHON ?= python3

.PHONY: test clean

# Run every unit test in test_wordcount.py.
test:
	$(PYTHON) -m unittest -v test_wordcount

# Remove every __pycache__ directory below this directory.
clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

PYTHON ?= python3

.PHONY: test

# Run every unit test in test_wordcount.py.
test:
	$(PYTHON) -m unittest -v test_wordcount

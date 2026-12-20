.PHONY: lint standards test check

lint:
	.venv/bin/ruff check .

standards:
	@if [ -f ../norma/tools/norma_cli.py ]; then python3 ../norma/tools/norma_cli.py audit --target .; fi

test:
	.venv/bin/python -m pytest tests/ -q

check: lint standards test

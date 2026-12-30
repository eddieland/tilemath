# AGENTS.md

Instructions for any agent working in this repository.

tilemath is a typed drop-in replacement for [mercantile](https://github.com/mapbox/mercantile), published on PyPI.

## Commands

```sh
make install                            # uv sync, with every extra and dev tool
make fmt                                # rewrite files with ruff
make lint                               # check only: ruff, pyrefly (strict), codespell
make test                               # every test
uv run pytest tests/test_transforms.py  # one file; add -k <name> for one test, -s to see its output
uv build                                # the wheel and sdist, versioned from the latest `v*` tag
```

Always use `uv` to run code and manage dependencies (`uv sync`, `uv run`, `uv add`); never `pip` or `python` directly.

Plain `make` only prints the targets.

## How to work

- Work on a branch and open a pull request; never push to `main`. One concern per pull request, kept small.
- Pull requests are squash-merged, so the title (or a single commit's subject) becomes the commit on `main`: give both
  the same words, ones a person can read, with a conventional commit prefix.
- Before you open one, run `make fmt`, `make lint` and `make test`: no lint warning, no type error, no failing test. Say
  in it what changed, how you checked it and what you could not check.
- Open it as a draft. A fresh reviewer (an agent that did not write it) reads the diff, and its findings are settled,
  before it merges. Leave merging to Eddie unless he says otherwise.
- Record in the repository what a future session needs (a decision, a trap, a measurement): nothing else is kept.
- Ask the user before you turn off a lint or type checker rule for the whole project in `pyproject.toml`.
- Never create, move or delete a `v*` tag, and never publish a release: a published GitHub release uploads to PyPI.

## Traps

- `src/tilemath/mercantile/` promises to be 100% API compatible with mercantile: its names, arguments, results and
  errors. mercantile itself is a dev dependency, so compare with it before you change what a function returns or
  accepts.
- `tests/mercantile/test_upstream.py` holds mercantile's own tests, adapted to this repository: a failure there means
  tilemath no longer matches. `tests/mercantile/test_fuzzing.py` compares the two libraries on generated input.
- Only `tilemath.transforms` imports numpy, which is the `numpy` extra. The rest runs without it: keep it so.
- `typings/` holds hand-written stubs for mercantile and supermercado, which have no types. They serve the tests, and
  are not in the wheel.
- Python 3.10 is supported, so import `Self` and `override` from `typing_extensions` (a runtime dependency), not
  `typing`. CI also runs on macOS and Windows.

## Conventions the linter does not check

- Absolute imports only (`from tilemath.mercantile import Tile`), and `from __future__ import annotations` in every file
  with types.
- Never change or drop an existing comment, docstring or log statement unless it is directly part of the fix, or the
  user asked for a cleanup.
- A comment says why, never what the code already shows or what you just changed. No numbered steps, no decorated
  headings, no emojis or special characters such as ① or –.
- A docstring gives context and pitfalls, not what the names and types say. List arguments and return values only when
  they are not obvious.
- All tests are in `tests/`, in a path that follows the module's: never in a source file or below
  `if __name__ == "__main__":`. Every parametrized case has an explicit id that says what it tests.
- Plain `assert x == 5`, with no message or comment that repeats it.

# AGENTS.md

Guidance for AI coding agents that work in this repository.

## Language style

Write all English in ASD-STE100 (Simplified Technical English). This rule applies to docstrings, comments, commit messages, documentation, and log or error messages. Follow these STE rules:

- Use the active voice.
- Use simple verb tenses (past, present, future).
- Write short sentences. Use a maximum of 20 words in an instruction. Use a maximum of 25 words in a description.
- Give only one instruction in each sentence.
- Use one approved word for each meaning. Do not use a different word for the same thing.
- Use a noun with an article ("the file", "a level") where possible.
- Do not use slang or idioms.

Use these terms and spellings in the prose. Identifiers, output-file formats and quoted file text are exempt.

- British spellings: ionisation, photoionisation, normalise, behaviour.
- Two words: "cross section", "data set".
- "level id": the zero-based number of a level in memory.
- "file index": the number of a level in a source file.

## What this project is

artisatomic converts published atomic data (for example CMFGEN, Kurucz, JPLT, DREAM, Floers+25, ADAS, MONS) into the ARTIS atomic database format. The output files are adata.txt, compositiondata.txt, transitiondata.txt, and phixsdata_v2.txt. The command `makeartisatomicfiles` starts the conversion.

An ion handlers file in the JSON format selects the ions and their data sources. The option `-ionhandlersfile` names that file. With no such option, the program reads `artisatomicionhandlers.json` in the working directory, if it exists. With no file, the program uses the built-in ion selection. To change that selection, edit `artisatomic/ionhandlers.py`. The options `-minionstage` (default 1), `-maxionstage` (default 5) and `-maxatomicnumber` (no limit) limit the built-in ion selection. The program stops if one of those options comes with an ion handlers file, because that file selects the ions itself.

The command-line scripts (`makeartisatomicfiles`, `makeartisrecombratefile`, `makeartischargetransferfile`, and `makeartisgammaspecfiles`) are the only callers of the package, and this repository holds all of them. Change a function signature or a module layout when you must.

## Setup

The project requires Python 3.13 or later and [uv](https://docs.astral.sh/uv/) 0.13.12 or later:

```sh
uv sync --frozen
```

This installs the package in editable mode with the `dev` dependency group. It installs no optional
extra. `pyproject.toml` explains the extras `chianti` and `hdf5`. On Python 3.15, uv builds h5py from
source. With Python 3.14, uv installs a wheel: `uv sync --frozen --python 3.14 --extra hdf5`.

Some readers require large external data sets. The `atomic-data-*` directories contain download scripts (for example `atomic-data-hillier/setup_cmfgen_data.sh`) but not the data itself. Run the applicable script before you run tests that read that data.

The Kurucz, ADAS, MONS and Floers+25 tests read committed samples. The full test suite therefore needs the CMFGEN download, the JPLT download (`atomic-data-tanaka-jplt/setup_jplt_data.sh`) and the extracted Floers+25 sample (`tar -xJf testdata.tar.xz` in `atomic-data-floers25`). Without the JPLT download, the two tests of the full Gd II and Nd II files skip. The charge transfer source files in `atomic-data-chargetransfer` are small and tracked.

## Commands

Run all commands through uv so they use the locked environment:

- Tests: `ARTISATOMIC_TESTMODE=1 uv run -m pytest`. The tests need the data sets from the Setup section.
- Tests, with those that need h5py: `ARTISATOMIC_TESTMODE=1 uv run --isolated --python 3.14 --extra hdf5 -m pytest`. Put "hdf5_to_parquet" in the name of each test that needs h5py, because CI selects these tests by that name.
- Lint and autofix: `uv run ruff check --fix .`
- Format: `uv run ruff format .`
- Type checks: `uv run pyrefly check`, `uv run ty check`
- Pre-commit hooks: `uv run prek install` once, then hooks run on each commit
- Documentation: `uv run --isolated --python 3.14 --group docs sphinx-build -W --keep-going -b html docs docs/_build/html`

CI (`.github/workflows/test.yml`) runs the lint check, the format check, both type checks, the prek hooks, the tests, the output checksums, and the documentation build. Run them locally before you push.

## Output checksums

The output files must stay byte-identical unless the change intends a different output. Each directory in `tests/` (except `chargetransfer`) holds an ion handlers file and the MD5 checksums of the four output files. [tests/README.md](https://github.com/artis-mcrt/artisatomic/blob/main/tests/README.md) gives the recipe to regenerate a set and explains which ions each set covers. Two rules from it matter for every run:

- Set `ARTISATOMIC_TESTMODE=1`. It redirects the Kurucz, ADAS, MONS and Floers+25 readers to their committed samples.
- Give the ion handlers file of the set with `-ionhandlersfile`. Do not copy it to the repository root. A copy left there overrides the ion selection of every later run that has no such option, with no warning.

When a change alters the output on purpose, verify the new values, then regenerate every set that the change touches.

## Code layout

- `artisatomic/base.py` holds shared helpers and constants. It imports nothing from the package, which prevents circular imports. Submodules import from `artisatomic.base`, not from `artisatomic`.
- `clear_files()` in `output.py` writes the file comments. They explain each field to a reader who has only that file. Update them when a writer changes a field. Put a value that is the same for all ions there, and not in the comment block of each ion. Do not put a version there, because the checksums would change with each commit.
- Write only numbers in compositiondata.txt for compatibility with older ARTIS releases.
- A reader logs through `log_comment()`, `log_source()` and `log_detail()`, and takes a NIST ionisation energy through `nist_ionization_energy_ev()`. The docstrings of these functions and of `Handler` give the rules. Use `log_and_print()` only for a line that has no information for a user of the output files. A function that gives cross sections records their source only when it gives a table.
- A comment line must not depend on the machine. Give the path of a file in a data folder of the repository through `path_in_data_folder()`, which starts the path with the repository name of that folder. Use `path_for_log()` with `relative_to` for a data folder outside the repository.
- `artisatomic/iondata.py` reads one ion and holds the result in an `IonData` record. Its `handlers` registry maps each handler name to the reader, the level-name parser, the return shape, and the optional collision-strength and photoionisation readers. Add a data source with an entry there. An entry whose `description` is a function also gives `source_summary`, which `--listhandlers` prints.
- `artisatomic/levelnames.py` parses the parts of a level name that more than one reader needs, for example the parity of a configuration.
- Give each new option a form with one dash and a form with two dashes. Report a bad option with `ValueError` in `check_arguments()` of `cli.py`.
- `docs/` holds the Sphinx documentation, which readthedocs.org builds from `.readthedocs.yaml`. All pages use MyST Markdown. Do not add a reStructuredText page. Sphinx reads no docstring, so the docs have no module reference. `.github/workflows/linkcheck.yml` checks the links of the docs each week.
- `docs/index.md` includes README.md, and `docs/tests.md` includes tests/README.md. `docs/development.md` includes this file from the section "Setup" to the end. Write each link in those sections as an absolute address. `docs/datasources.md` holds a table of the handlers. Update it when you add a handler.

## Code style

- Ruff enforces the style: line length 120, `select = ["ALL"]` with the exceptions listed in `pyproject.toml`, single-line isort imports (`from x import y`, one name for each line).
- Do not add a `Returns:` or `Raises:` docstring section that repeats the summary line. Say it once in prose.
- Many float equality comparisons in this code are deliberate (divide-by-zero guards, exact values from data files). Do not "fix" them.
- Physics-style variable names (for example `A`, `lowerlevel`, `energy_ev`) are permitted; several ruff naming rules are disabled for this reason.
- Write a code comment only to state a constraint that the code cannot show.

## Version control

- Commit messages: write a short imperative summary line in STE.
- `uv.lock` is managed by the uv pre-commit hooks. Change dependencies in `pyproject.toml` and let `uv lock` update the lockfile.

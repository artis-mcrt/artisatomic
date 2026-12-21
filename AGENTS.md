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

The tool has no configuration interface for the ion selection. To change ions or data sources, edit the Python code or supply an ion handlers file in the JSON format. The option `-ionhandlersfile` names that file. With no such option, the program reads `artisatomicionhandlers.json` in the working directory, if it exists. The options `-minionstage` (default 1), `-maxionstage` (default 5) and `-maxatomicnumber` (no limit) also limit the built-in ion selection. The program stops if one of those options comes with an ion handlers file, because that file selects the ions itself.

The command-line scripts (`makeartisatomicfiles`, `makeartisrecombratefile`, `makeartischargetransferfile`, and `makeartisgammaspecfiles`) are the only callers of the package, and this repository holds all of them. Change a function signature or a module layout when you must.

## Setup

The project requires Python 3.13 or later. Use [uv](https://docs.astral.sh/uv/) 0.13.12 or later.

```sh
uv sync --frozen
```

This installs the package in editable mode with the `dev` dependency group. It installs no optional
extra. The command `uv sync --frozen --extra chianti` adds ChiantiPy, matplotlib and scipy, which
`makeartisrecombratefile` needs for an ion with no Nahar file and no CHIANTI `.trparams` file.
The extra `hdf5` adds h5py, which only
`artisatomic/hdf5_to_parquet.py` and its tests need. h5py has no wheel for Python 3.15, so on
Python 3.15 uv builds h5py from source, which needs an HDF5 library. With Python 3.14, uv installs
a wheel: `uv sync --frozen --python 3.14 --extra hdf5`. The type checkers pass without the
extra, because `makerecombratefile.py` imports ChiantiPy through `importlib.import_module()`.

Some readers require large external data sets. The `atomic-data-*` directories contain download scripts (for example `atomic-data-hillier/setup_cmfgen_data.sh`) but not the data itself. Run the applicable script before you run tests that read that data.

The Kurucz, ADAS, MONS and Floers+25 tests read committed samples. The full test suite therefore needs the CMFGEN download, the JPLT download (`atomic-data-tanaka-jplt/setup_jplt_data.sh`) and the extracted Floers+25 sample (`tar -xJf testdata.tar.xz` in `atomic-data-floers25`). Without the JPLT download, the two tests of the full Gd II and Nd II files skip. The charge transfer source files in `atomic-data-chargetransfer` are small and tracked.

## Commands

Run all commands through uv so they use the locked environment:

- Default tests: `ARTISATOMIC_TESTMODE=1 uv run -m pytest`. These tests need the data sets from the Setup section. Without `h5py`, pytest skips the tests that need it.
- All tests: `ARTISATOMIC_TESTMODE=1 uv run --isolated --python 3.14 --extra hdf5 -m pytest`. These tests need the same data sets.
- Lint and autofix: `uv run ruff check --fix .`
- Format: `uv run ruff format .`
- Type checks: `uv run pyrefly check`, `uv run ty check`
- Pre-commit hooks: `prek install` once, then hooks run on each commit
- Documentation: `uv run --python 3.14 --group docs sphinx-build -W --keep-going -b html docs docs/_build/html`

CI (`.github/workflows/test.yml`) runs the lint check, the format check, both type checks, the prek hooks, the tests, the output checksums, and the documentation build. Run them locally before you push.

## Output checksums

The output files must stay byte-identical unless the change intends a different output. Each directory in `tests/` (except `chargetransfer`) holds an ion handlers file and the MD5 checksums of the four output files. [tests/README.md](https://github.com/artis-mcrt/artisatomic/blob/main/tests/README.md) gives the recipe to regenerate a set and explains which ions each set covers. Two rules from it matter for every run:

- Set `ARTISATOMIC_TESTMODE=1`. It redirects the Kurucz, ADAS, MONS and Floers+25 readers to their committed samples.
- Give the ion handlers file of the set with `-ionhandlersfile`. Do not copy it to the repository root. A copy left there silently overrides the ion selection of every later run that has no such option.

When a change alters the output on purpose, verify the new values, then regenerate every set that the change touches.

## Code layout

- `artisatomic/__init__.py` re-exports nothing. The package has no public API. Import each name from the submodule that defines it, in the source and in the tests. Python binds a submodule to its package when something imports it, so `from artisatomic import readadasdata` needs no line in `__init__.py`.
- `artisatomic/base.py` holds shared helpers and constants. It imports nothing from the package, which prevents circular imports. Submodules import from `artisatomic.base`, not from `artisatomic`.
- `artisatomic/read*.py` modules each read one atomic data source. `artisatomic/ionhandlers.py` selects a handler for each ion.
- `artisatomic/hdf5_to_parquet.py` converts an HDF5 file to Parquet files. The DREAM and AOIFE readers read those Parquet files, so the package needs no HDF5 library. The script declares its own dependencies, and `uv run` installs h5py for it. The extra `hdf5` gives h5py to the project environment also. h5py 3.16 has no wheel for Python 3.15. Until a release has one, run the script with `uv run --python 3.14` on a computer with no HDF5 library. The script records the SHA-256 hash of the HDF5 file in each Parquet file. The readers stop if the HDF5 file has a different hash. The tests that need h5py have "hdf5_to_parquet" in their names. CI runs them with Python 3.14.
- `artisatomic/output.py` writes the ARTIS output files. `artisatomic/phixs.py` processes photoionisation cross sections.
- `clear_files()` in `output.py` writes the file comment at the top of adata.txt, transitiondata.txt and phixsdata_v2.txt. The file comment must explain each field of the file to a reader who has only that file. It also says where each number starts (level numbers and ion stages start at 1). Update it when a writer changes a field. A value that is the same for all ions belongs there, and not in the comment block of each ion.
- The file comment gives the creation time in UTC. `creation_time_utc()` in `base.py` gives a time of zero in the test mode, so the checksums stay the same. Without the test mode it obeys `SOURCE_DATE_EPOCH`. Do not put a version into the file comment, because the checksums would change with each commit.
- `write_comment_block()` in `output.py` writes the `#` comment block of an ion. Put each block directly before the header of an ion in adata.txt and transitiondata.txt. In phixsdata_v2.txt, put the block directly before the first table of the ion. Write only numbers in compositiondata.txt for compatibility with older ARTIS releases.
- Each comment block needs exactly one line that starts with `source:`, and `write_comment_block()` stops the run if it finds none or two. `base.comment_lines()` turns text into `#` lines in ASCII. The writer of chargetransfer.txt uses it also.
- The run writes one log file for all ions, `artisatomiclog.txt`, and the record `artisatomicionhandlers_used.json`. Both are in the output folder, beside adata.txt. The record has a different name from the input file `artisatomicionhandlers.json`, so a run never takes the record of an earlier run as its ion selection. `log_path()` in `base.py` gives the path of the log file. The run empties it at its start, and each pass of each ion appends to it.
- `main()` in `cli.py` checks the options and the ion selection before it creates a log. It reports errors from these checks in the terminal. It writes the files into a work folder and moves them into the output folder after a successful run. If a reader fails, it saves the log as `artisatomiclog_failed.txt` and keeps the previous output.
- A reader calls `log_comment()` from `base.py` for a summary line that belongs in a comment block. `log_source()` records a `source:` line, with a label in the log file that says what the source is for. A line that can occur for many levels or transitions of one ion goes through `log_detail()`. The log file then gets each line, and the comment block gets the first line of each kind with the count. A line goes through `log_and_print()` only if it has no information for a user of the output files. A reader also calls `log_and_print()` for a line that only repeats a number of the data header line of the ion. Examples are the count of levels, the count of transitions, and the ionisation energy.
- A comment line must not depend on the machine. Give the path of a file in a data folder of the repository through `path_in_data_folder()`, which starts the path with the repository name of that folder. Use `path_for_log()` with `relative_to` for a data folder outside the repository.
- A reader that takes its ionisation energy from the NIST table records `nist_ionization_energy_comment`, because the `source:` line names a different data set.
- Each reader module holds a `description`: the name of its data source, with the full reference where the repository holds one. `read_ion_data()` records it as the `source:` line of adata.txt and transitiondata.txt.
- A function that gives cross sections records the `source:` line of phixsdata_v2.txt itself, and only when it gives a table. The source can be different for each ion of a handler.
- `artisatomic/iondata.py` reads one ion and holds the result in an `IonData` record. Its `handlers` registry maps each handler name to the reader, the level-name parser, the return shape, and the optional collision-strength and photoionisation readers. Add a data source with an entry there. An entry whose `description` is a function also gives `source_summary`, which `--listhandlers` prints.
- `artisatomic/levelnames.py` parses the parts of a level name that more than one reader needs, for example the parity of a configuration.
- `artisatomic/cli.py` contains the `makeartisatomicfiles` entry point. `check_arguments()` there raises `ValueError` for a bad option, and `main()` reports it through `parser.error()`, with no traceback. Give each new option a form with one dash and a form with two dashes. `artisatomic/makerecombratefile.py` contains the `makeartisrecombratefile` entry point. `artisatomic/makechargetransferfile.py` contains the `makeartischargetransferfile` entry point. `artisatomic/download_gammaspec_betaminus_alpha.py` contains the `makeartisgammaspecfiles` entry point.
- `docs/` holds the Sphinx documentation, which readthedocs.org builds from `.readthedocs.yaml`. All pages use MyST Markdown. Do not add a reStructuredText page. Sphinx reads no docstring, so the docs have no module reference. `.github/workflows/linkcheck.yml` checks the links of the docs each week.
- `docs/index.md` includes README.md, and `docs/tests.md` includes tests/README.md. `docs/development.md` includes this file from the section "Setup" to the end. Write each link in those sections as an absolute address. `docs/datasources.md` holds a table of the handlers. Update it when you add a handler.
- `tests/` contains test configurations and reference checksums for the data sources that CI covers. The modules `artisatomic/test_*.py` contain the test functions.
- The pytest settings in `pyproject.toml` fail the run if a test gives a warning (`max_warnings = "0"`). Do not use `filterwarnings = ["error"]` for this. polars gives some deprecations from its Rust core, and that filter hides them.

## Code style

- Ruff enforces the style: line length 120, `select = ["ALL"]` with the exceptions listed in `pyproject.toml`, single-line isort imports (`from x import y`, one name for each line).
- Do not add a `Returns:` or `Raises:` docstring section that repeats the summary line. Say it once in prose.
- Many float equality comparisons in this code are deliberate (divide-by-zero guards, exact values from data files). Do not "fix" them.
- Physics-style variable names (for example `A`, `lowerlevel`, `energy_ev`) are permitted; several ruff naming rules are disabled for this reason.
- Write a code comment only to state a constraint that the code cannot show.

## Version control

- Commit messages: write a short imperative summary line in STE.
- `uv.lock` is managed by the uv pre-commit hooks. Change dependencies in `pyproject.toml` and let `uv lock` update the lockfile.

# artisatomic
[![Build and test](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml/badge.svg)](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml)
[![Documentation](https://readthedocs.org/projects/artisatomic/badge/?version=latest)](https://artisatomic.readthedocs.io)

>The Python package converts atomic data from several sources (for example CMFGEN, Kurucz, JPLT, ADAS) into the ARTIS format.

The documentation on <https://artisatomic.readthedocs.io> has these pages:

- [Ion selection](https://artisatomic.readthedocs.io/en/latest/ionselection.html): how to select the ions and the handler of each ion.
- [Data sources](https://artisatomic.readthedocs.io/en/latest/datasources.html): the data set of each handler and how to get it.
- [Output files](https://artisatomic.readthedocs.io/en/latest/outputfiles.html): the files of a run and their comments.
- [Commands](https://artisatomic.readthedocs.io/en/latest/commands.html): the help text of each command.
- [Output checksum test sets](https://artisatomic.readthedocs.io/en/latest/tests.html): how to check the output files against the reference checksums.
- [Development](https://artisatomic.readthedocs.io/en/latest/development.html): the tests, the checks and the code layout.

## Installation
The package needs Python 3.13 or later. The data folders are in the repository, and the program looks for them beside the package folder. Thus the package must run from a clone. The two install commands below keep the package in the clone. Clone the repository:
```sh
git clone https://github.com/artis-mcrt/artisatomic.git
cd artisatomic
```

To install the locked versions into a project environment, use [uv](https://docs.astral.sh/uv/) 0.13.12 or later:
```sh
uv sync --frozen
source .venv/bin/activate
```

Or to install into the current environment with pip:
```sh
python3 -m pip install -e .
```

## Quick start

### Ca III with the data in the repository

Use this example to check the installation. The `adas` handler reads a Ca III file that Git tracks.
The built-in ion selection takes Ca III from the CMFGEN data set, which also gives photoionisation cross sections.
Run these commands from the repository root.

```sh
printf '%s\n' '[[20, [[3, "adas"]]]]' > ca_iii.json
makeartisatomicfiles --ionhandlersfile ca_iii.json --output-folder artis_files_ca_iii
```

Three warnings are normal: two about the selection rules, and one about transitions with zero frequency.

In `artis_files_ca_iii`, `adata.txt` contains 86 levels and `transitiondata.txt` contains 3,164 transitions.
The ADAS file gives a transition probability (A) for 1,340 of them. The other 1,824 have only a collision strength, so the program sets A = 0.
This selection has no Ca IV target, so `phixsdata_v2.txt` contains no photoionisation tables.

### Several ion stages with CMFGEN

This example produces photoionisation tables for ions with a target in the next stage.
It needs the CMFGEN data set. The download is 363 MiB, and the data set uses 2.6 GiB.
For the tools that the download script needs, see [Data sources](https://artisatomic.readthedocs.io/en/latest/datasources.html).

```sh
atomic-data-hillier/setup_cmfgen_data.sh
makeartisatomicfiles -ionhandlersfile tests/cmfgen_lowz/artisatomicionhandlers.json
```

The ion handlers file selects ions of six elements. Copy `adata.txt`, `compositiondata.txt`, `transitiondata.txt` and
`phixsdata_v2.txt` from `artis_files` to the folder of an ARTIS model.
The page [Output files](https://artisatomic.readthedocs.io/en/latest/outputfiles.html) describes each output file.

## Usage
An ion handlers file selects the ions and the handler that reads each ion. Without it, the program uses the built-in ion selection.
The page [Ion selection](https://artisatomic.readthedocs.io/en/latest/ionselection.html) gives the format of the file and the rules.

These commands give information and write no output file:

| command | result |
|---|---|
| `makeartisatomicfiles --help` | each option with its default value |
| `makeartisatomicfiles --listhandlers` | each handler with its data source |
| `makeartisatomicfiles --listions` | the ion selection, in the format of an ion handlers file |
| `makeartisatomicfiles --version` | the version of the package |

Each option has a form with one dash and a form with two dashes, for example `-maxionstage` and `--maxionstage`. In the form with two dashes, `-output_folder` and `-nlevels_hydrogenic_for_unknown_phixs` use hyphens: `--output-folder` and `--nlevels-hydrogenic-for-unknown-phixs`.

### Other commands
The package installs three more commands:

- `makeartisrecombratefile` writes recombrates.txt from the Nahar files and the CHIANTI database. Run it after `makeartisatomicfiles`.
- `makeartischargetransferfile` writes chargetransfer.txt into `artis_files/data` in the repository.
- `makeartisgammaspecfiles` downloads the NuDat3 decay tables and writes gamma spectra into `artis_files/data` in the repository.

The page [Commands](https://artisatomic.readthedocs.io/en/latest/commands.html) gives the details of each command.
Its section [Tab completion](https://artisatomic.readthedocs.io/en/latest/commands.html#tab-completion) explains how to complete the options of all four commands in bash and zsh.

## Support
The project has no resources for support. An issue or a question can stay with no reply. The documentation, the help text of each command and the log file of a run are the sources of information.

## Development
Install the development tools:
```sh
uv sync --frozen
```

Then install the pre-commit hooks one time:
```sh
prek install
```

With pip, the command is `python3 -m pip install --group dev -e .`. The page [Development](https://artisatomic.readthedocs.io/en/latest/development.html) gives the commands for the tests and the checks.

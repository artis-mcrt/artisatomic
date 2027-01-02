# artisatomic
[![Build and test](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml/badge.svg)](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml)
[![Documentation](https://readthedocs.org/projects/artisatomic/badge/?version=latest)](https://artisatomic.readthedocs.io)

>This Python package converts atomic data from several sources (for example CMFGEN, Kurucz, JPLT, ADAS) into the ARTIS format.

The documentation is on <https://artisatomic.readthedocs.io>:

- [Ion selection](https://artisatomic.readthedocs.io/en/latest/ionselection.html): how to select the ions and the handler of each ion.
- [Data sources](https://artisatomic.readthedocs.io/en/latest/datasources.html): the data set of each handler and how to get it.
- [Output files](https://artisatomic.readthedocs.io/en/latest/outputfiles.html): the files of a run.
- [Commands](https://artisatomic.readthedocs.io/en/latest/commands.html): the options of each command. Three more commands write recombination rates, charge transfer rates and gamma spectra.

## Installation
The package needs Python 3.13 or later. It reads the data folders of the repository, so it must run from a clone:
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

Use this example to check the installation. Run these commands from the repository root.

```sh
printf '%s\n' '[[20, [[3, "adas"]]]]' > ca_iii.json
makeartisatomicfiles -ionhandlersfile ca_iii.json -output_folder artis_files_ca_iii
```

The program gives three warnings, and they are normal.
In `artis_files_ca_iii`, `adata.txt` contains 86 levels and `transitiondata.txt` contains 3,164 transitions.

### Several ion stages with CMFGEN

This example also gives photoionisation cross sections. The CMFGEN data set is a download of 363 MiB, and its setup needs 5 GiB of free space.

```sh
atomic-data-hillier/setup_cmfgen_data.sh
makeartisatomicfiles -ionhandlersfile tests/cmfgen_lowz/artisatomicionhandlers.json
```

Copy `adata.txt`, `compositiondata.txt`, `transitiondata.txt` and `phixsdata_v2.txt` from `artis_files` to the folder of an ARTIS model.

## Support
The project has no resources for support, so an issue or a question can stay with no reply.

## Development
[AGENTS.md](https://github.com/artis-mcrt/artisatomic/blob/main/AGENTS.md) is the guide for a contributor. It gives the commands for the tests and the checks.

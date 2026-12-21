# artisatomic
[![Build and test](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml/badge.svg)](https://github.com/artis-mcrt/artisatomic/actions/workflows/test.yml)
[![Documentation](https://readthedocs.org/projects/artisatomic/badge/?version=latest)](https://artisatomic.readthedocs.io)

>The Python package converts atomic data from several sources (for example CMFGEN, Kurucz, JPLT, ADAS) into the ARTIS format.

The documentation is at <https://artisatomic.readthedocs.io>. It has these pages:

- [Ion selection](https://artisatomic.readthedocs.io/en/latest/ionselection.html): how to select the ions and the handler of each ion.
- [Data sources](https://artisatomic.readthedocs.io/en/latest/datasources.html): the data set of each handler and how to get it.
- [Output files](https://artisatomic.readthedocs.io/en/latest/outputfiles.html): the files of a run and their comments.
- [Commands](https://artisatomic.readthedocs.io/en/latest/commands.html): the help text of each command.
- [Development](https://artisatomic.readthedocs.io/en/latest/development.html): the tests, the checks and the code layout.

## Installation
The package needs Python 3.13 or later. The data folders are in the repository, and the program looks for them beside the package folder. Thus the package must run from a clone. The two install commands below keep the package in the clone. Clone the repository:
```sh
git clone https://github.com/artis-mcrt/artisatomic.git
cd artisatomic
```

To use a [uv](https://docs.astral.sh/uv/) project virtual environment with locked dependency versions run:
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

Run these commands from the repository root. The `adas` handler reads the Ca III data that Git tracks.

```sh
printf '%s\n' '[[20, [[3, "adas"]]]]' > ca_iii.json
makeartisatomicfiles --ionhandlersfile ca_iii.json --output-folder artis_files_ca_iii
```

In `artis_files_ca_iii`, `adata.txt` contains 86 levels and `transitiondata.txt` contains 3,164 transitions.
This selection has no Ca IV target, so `phixsdata_v2.txt` contains no photoionisation tables.

### Several ion stages with CMFGEN

This example produces photoionisation tables for ions with a target in the next stage.
It needs the CMFGEN data set. The download is 363 MiB, and the data set uses 1.8 GiB.
For the tools that the download script needs, see [Data sources](https://artisatomic.readthedocs.io/en/latest/datasources.html).

```sh
(cd atomic-data-hillier && . ./setup_cmfgen_data.sh)
makeartisatomicfiles -ionhandlersfile tests/cmfgen_lowz/artisatomicionhandlers.json
```

The ion handlers file selects ions of six elements. The run writes the following files to `artis_files`.

- `adata.txt` contains the levels.
- `compositiondata.txt` lists the elements and their ion stages.
- `transitiondata.txt` contains the transitions.
- `phixsdata_v2.txt` contains the photoionisation tables.

Copy these four files to the folder of an ARTIS model.
The output folder also contains the log `artisatomiclog.txt` and the selection record `artisatomicionhandlers_used.json`.

## Usage
`makeartisatomicfiles` writes the four output files. An ion handlers file selects the ions and the handler that reads each ion. This example selects O I–III and Ca III:

```json
[
    [8, [[1, "cmfgen"], [2, "cmfgen"], [3, "cmfgen"]]],
    [20, [[3, "adas"]]]
]
```

The example needs only the CMFGEN data set. The `adas` handler reads Ca III from a file that Git tracks.

Give the file with `-ionhandlersfile`. With no such option, the program reads `artisatomicionhandlers.json` in the working directory, if that file exists. With no file, the program uses the built-in ion selection. The built-in ion selection needs the CMFGEN data set, the Floers+25 data set and the Kurucz line lists. The options `-minionstage` (default 1), `-maxionstage` (default 5) and `-maxatomicnumber` (no limit) limit the built-in ion selection. The page [Ion selection](https://artisatomic.readthedocs.io/en/latest/ionselection.html) gives the rules.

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

- `makeartisrecombratefile` writes recombrates.txt into the output folder, from the Nahar recombination rate files. It reads compositiondata.txt in the output folder. Run `makeartisatomicfiles` before this command. The repository does not hold the Nahar files. The command looks for them in the folder `atomic-data-nahar` in the repository root.

  An ion with no Nahar file takes the CHIANTI rates if its atomic number is 30 or less. The command reads the CHIANTI file of total recombination rates (`.trparams`) of the ion, if the CHIANTI database has one. Each other ion takes the sum of the radiative and the dielectronic rate of ChiantiPy. The ChiantiPy rates need the `chianti` extra (`uv sync --frozen --extra chianti`). The environment variable `XUVTOP` gives the folder of the CHIANTI database. For each ion in recombrates.txt, the command prints the source in the terminal.

  recombrates.txt has no rates for an ion with an atomic number above 30 and no Nahar file, and ARTIS uses its own rates for it. The same applies to an ion for which CHIANTI has no radiative recombination parameters and no `.trparams` file. For such an ion, the command gives a warning that names the ion.
- `makeartischargetransferfile` writes chargetransfer.txt, the charge transfer rate file. The default output folder is `artis_files/data` in the repository, and not in the working directory.
- `makeartisgammaspecfiles` downloads the NuDat3 decay tables and writes a gamma spectrum for each nuclide that has gamma lines. It needs a network connection and has no option. It writes the files into `artis_files/data` in the repository.

The page [Commands](https://artisatomic.readthedocs.io/en/latest/commands.html) gives the details of each command.

### Tab completion
`makeartisatomicfiles`, `makeartisrecombratefile` and `makeartischargetransferfile` use
[argcomplete](https://kislyuk.github.io/argcomplete/). The gamma command has no tab completion for its options.

To complete the options of `makeartisatomicfiles` in bash or zsh, activate the Python environment of the package.
Then run this command.

```sh
eval "$(register-python-argcomplete makeartisatomicfiles)"
```

For each other command, replace `makeartisatomicfiles` with `makeartisrecombratefile` or `makeartischargetransferfile`.
To use tab completion in each new shell, add the applicable lines to the startup file of the shell.
The startup file must activate the Python environment before these lines.
That environment holds `register-python-argcomplete`.

In zsh, the command needs the zsh completion system.
If zsh gives the error `command not found: compdef`, run `autoload -Uz compinit && compinit` before the command.
In the startup file, put that line before the lines for tab completion.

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

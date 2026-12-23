# Data sources

A handler reads the data of one ion from one data source. The repository holds a data folder for each data source, except FAC and Lisbon. Two more data folders have no handler: `atomic-data-chargetransfer` holds the source files of `makeartischargetransferfile`. `atomic-data-storey` holds Co II collision strengths for a comparison, and no code reads them. Each data folder holds a README file. Some data folders also hold a download script. Most data folders do not hold the data itself.

`makeartisatomicfiles --listhandlers` prints each handler with its data source, and with the reference where the repository holds one.

## Handlers

The column "built-in" says if the built-in ion selection uses the handler. An ion handlers file can name each handler.

| handler | data source | data folder | built-in |
|---|---|---|---|
| `adas` | files in the ADAS adf04 format | `atomic-data-adas` | yes |
| `boyle` | the AOIFE helium data set | `atomic-data-helium-boyle` | no |
| `cmfgen` | the CMFGEN atomic data compilation of Hillier | `atomic-data-hillier` | yes |
| `cmfgen_qubphixs` | CMFGEN levels of Co II with the QUB cross sections | `atomic-data-hillier` and `atomic-data-adas` | no |
| `dream` | the DREAM database | `atomic-data-dream` | no |
| `fac` | FAC and cFAC output, an early version of the calibrated Floers+25 data. U II and U III come from the convergence study of Nd and U. | the folder that `ARTISATOMIC_FAC_PATH` names, and the folder `Paper_Nd_U` beside it | no |
| `floers25calib` | the Floers+25 data set, calibrated | `atomic-data-floers25` | yes |
| `floers25calibwithforbidden` | a later version of the Floers+25 data set, which is not public | `atomic-data-floers25` | yes, if the private folder exists |
| `floers25uncalib` | the Floers+25 data set, uncalibrated. The handler reads the later version that is not public first, if the private folder exists. | `atomic-data-floers25` | yes, for an ion with no calibrated file |
| `gsnist` | the ground level of an ion, from the NIST Atomic Spectra Database | `atomic-data-groundstatesonlynist` | no |
| `kurucz` | the Kurucz gfall line lists | `atomic-data-kurucz` | yes |
| `lisbon` | the Lisbon Atomic Group data set of Nd II–III and U II–III | `atomic-data-lisbon`, or the folder that `ARTISATOMIC_LISBON_PATH` names | no |
| `mons` | the University of Mons data set of the lanthanides V–VII | `atomic-data-mons` | no |
| `tanakajplt` | the Japan-Lithuania opacity database for kilonovae | `atomic-data-tanaka-jplt` | yes |

The `handlers` registry in `artisatomic/iondata.py` gives the reader of each handler.

## Get the data

Run each command in the data folder of the handler, unless the step names a different folder.

| handler | step | size |
|---|---|---|
| `adas` | Git tracks the Ca III file and the Sr I file. Git also tracks a Co sample in the folder `co_tyndall_test_sample`. The reader uses that sample only in the test mode. The repository does not hold the full Co data set (the folder `co_tyndall`) or the Fe files. ARTIS members get them from the shared drive of the collaboration. | |
| `boyle` | The repository does not hold the data set, and no public link to it is known. `README.txt` of the folder gives the paper of its authors. Save the data set as `aoife.hdf5`. Then run `uv run --python 3.14 artisatomic/hdf5_to_parquet.py atomic-data-helium-boyle/aoife.hdf5` in the repository root. | |
| `cmfgen` | `. ./setup_cmfgen_data.sh` | 363 MiB download, 2.6 GiB after the extraction |
| `cmfgen_qubphixs` | Do the step of `cmfgen`. Then get the full Co data set of `atomic-data-adas`, as the row of `adas` says. | |
| `dream` | Make the HDF5 file as `README.md` of the folder says. Then run `uv run --python 3.14 artisatomic/hdf5_to_parquet.py` on that file in the repository root. | |
| `fac` | Set `ARTISATOMIC_FAC_PATH` to the folder that holds the folder `OptimizedFAC_lanthanides_calibrated`. U II and U III also need the folder `Paper_Nd_U` beside the folder that `ARTISATOMIC_FAC_PATH` names. The repository does not hold the data. | |
| `floers25calib`, `floers25uncalib` | `./setup_floers25_data.sh` | 1.6 GiB download. The setup needs about 8 GiB of free space, and the result uses 1.1 GiB. The script also keeps the downloaded files. |
| `floers25calibwithforbidden` | The data is not public. `README.txt` of the folder says where the folder `OutputFiles_withforbidden` must be. | |
| `gsnist` | No step. Git tracks `groundstates.dat`. | |
| `kurucz` | Download the zztar files with the `curl` and `tar` commands in `README.txt` of the folder. The built-in ion selection also needs Sr III and Zr III. Download `gf3802.lines` and `gf4002.lines` into `extendedatoms`, as `README.txt` says. | 84 MiB download, and 26 MiB for the two files of `extendedatoms` |
| `lisbon` | Put the two files of each ion into `atomic-data-lisbon`. For Nd II, the paths in that folder are `Nd/NdII/NdII_Levels.csv` and `Nd/NdII/NdII_Transitions.csv`. As an alternative, set `ARTISATOMIC_LISBON_PATH` to a different folder with the same layout. The repository does not hold the data. | |
| `mons` | `./setup_mons_data.sh` | 20.2 GiB download |
| `tanakajplt` | `. ./setup_jplt_data.sh` | 1.4 GiB download, 0.7 GiB after the extraction |

Each download script starts with `#!/usr/bin/env zsh`. On a computer with no zsh, run `setup_floers25_data.sh`, `setup_mons_data.sh` and `setup_chargetransfer_data.sh` with bash. For example: `bash setup_floers25_data.sh`. A command that starts with `. ` runs in the current shell, so it needs no zsh.

Each download script calls these tools. Install them before you run the script.

| script | tools |
|---|---|
| `setup_cmfgen_data.sh` | `curl`, `md5sum`, `tar` with `xz`, `iconv`, `zstd`, `find`, `tr`, `cmp` |
| `setup_floers25_data.sh` | `curl`, `unzip`, `zstd`, `find` |
| `setup_mons_data.sh` | `curl`, `unzip` |
| `setup_jplt_data.sh` | `curl`, `md5sum`, `tar` with `gzip`, `zstd`, `find` |
| `setup_chargetransfer_data.sh` in `atomic-data-chargetransfer` | `curl`, `head`, `tr` |

`artisatomic/hdf5_to_parquet.py` starts with a `uv run --script` line, so [uv](https://docs.astral.sh/uv/) installs its dependencies. The page [Commands](commands.md) shows its help text.

The README file of each data folder gives the origin of the data set and the layout of the files.

## Photoionisation cross sections

A photoionisation table connects an initial level to one or more levels of the next ion stage.
The highest selected stage of each element has no target stage in the selection, so it gets no photoionisation table.

For each lower stage, the program uses the cross section tables that the handler supplies.
If the handler has no cross section data for an ion, the program can estimate hydrogenic cross sections for the lowest levels.
If it has data for even one level, the other levels get no estimate.

The estimate needs the principal quantum number of each level. Some handlers, such as `mons`, cannot determine this number.
The estimate also needs the hydrogen tables from CMFGEN, even for a different handler.
If the CMFGEN data set is missing, the error message names the download script.

Set `--nlevels-hydrogenic-for-unknown-phixs 0` to disable the estimate. The program still writes the tables from the data source.
The option `--nophixs` skips all cross sections and omits `phixsdata_v2.txt`.

### Photoionisation targets

Each initial level with data has one cross section table, and each of its targets gets a fraction of that table.
The table has the shape of the sum of the reduced tables of the targets. A reduced table is a source table on the output grid.
The Co III data of `adas` has a cross section only for the ground quartet. Each higher level gets a table of zeros.
The program removes each target with a fraction of 2% or less, but never a target with the largest fraction.
It then calculates the table and the fractions again from the targets that remain.

The CMFGEN reader and the Co II data of `cmfgen_qubphixs` have different rules:

| | CMFGEN reader | Co II data of `cmfgen_qubphixs` |
|---|---|---|
| source of the fractions | the sum of the values in each reduced table | the recombination integral of each reduced table, divided by the integral of their sum at the same threshold |
| cut at 2% | one time | again until it removes no target |
| recombination rate of a target that remains | can change if the reduced tables have different shapes | stays the same at `-optimaltemperature`, for the threshold of the source |
| target that matches no level of the next ion stage | becomes the ground level | gets no cross section |

A CMFGEN target can be a term. After the cut, its levels share its fraction in proportion to their statistical weights, so a level can get less than 2%.

## Environment variables

| variable | effect |
|---|---|
| `ARTISATOMIC_FAC_PATH` | The folder that holds the folder `OptimizedFAC_lanthanides_calibrated`. The folder `Paper_Nd_U` of U II and U III is beside this folder. The default is a shared drive folder of the collaboration. |
| `ARTISATOMIC_LISBON_PATH` | The folder that holds the Lisbon data. The default is `atomic-data-lisbon` in the repository. Git does not track that folder. |
| `ARTISATOMIC_TESTMODE` | The value `1` starts the test mode. The Kurucz, ADAS, MONS and Floers+25 readers then read the samples in the repository. Git tracks the Floers+25 sample only as `atomic-data-floers25/testdata.tar.xz`. Extract that archive first. The file comments get a creation time of 1970-01-01T00:00:00Z. |
| `SOURCE_DATE_EPOCH` | The creation time of the file comments, in seconds since 1970. The test mode comes before this variable. |

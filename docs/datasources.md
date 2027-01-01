# Data sources

A handler reads the data of one ion from one data source. `makeartisatomicfiles --listhandlers` prints the data source of each handler.
Run each command in the data folder of the handler, unless the step names a different folder.

| handler | data source | data folder | how to get the data |
|---|---|---|---|
| `adas` | files in the ADAS adf04 format | `atomic-data-adas` | Git tracks the files of Ca III and Sr I. ARTIS members get the Co and Fe files from the shared drive of the collaboration. |
| `boyle` | the AOIFE helium data set | `atomic-data-helium-boyle` | No public link is known. `README.txt` of the folder explains the conversion of the file. |
| `cmfgen` | the CMFGEN atomic data compilation of Hillier | `atomic-data-hillier` | `./setup_cmfgen_data.sh` (363 MiB download, 5 GiB of free space for the setup) |
| `cmfgen_qubphixs` | CMFGEN levels of Co II with the QUB cross sections | `atomic-data-hillier` and `atomic-data-adas` | Do the step of `cmfgen`, and get the Co files of `adas`. |
| `dream` | the DREAM database | `atomic-data-dream` | `README.md` of the folder gives the steps. |
| `fac` | FAC and cFAC output, an early version of the calibrated Floers+25 data | the folder that `ARTISATOMIC_FAC_PATH` names | Not public. The default folder is on the shared drive "Atomic Data Group". The folder must hold `OptimizedFAC_lanthanides_calibrated`. For U II and U III, put the folder `Paper_Nd_U` beside the folder that `ARTISATOMIC_FAC_PATH` names. |
| `floers25calib`, `floers25uncalib` | the Floers+25 data set, calibrated or uncalibrated | `atomic-data-floers25` | `./setup_floers25_data.sh` (1.6 GiB download, 8 GiB of free space for the setup) |
| `floers25calibwithforbidden` | a later version of the Floers+25 data set | `atomic-data-floers25` | Not public. `floers25uncalib` also reads this version if it exists. |
| `gsnist` | the ground level of an ion, from the NIST Atomic Spectra Database | `atomic-data-groundstatesonlynist` | Git tracks the data. |
| `kurucz` | the Kurucz gfall line lists | `atomic-data-kurucz` | Run the `curl` and `tar` commands in `README.txt` of the folder (84 MiB download). The built-in ion selection also needs `gf3802.lines` and `gf4002.lines` in `extendedatoms` (26 MiB). `README.txt` gives their address. |
| `lisbon` | the Lisbon Atomic Group data set of Nd II–III and U II–III | `atomic-data-lisbon`, or the folder that `ARTISATOMIC_LISBON_PATH` names | Not in the repository. The paths for Nd II are `Nd/NdII/NdII_Levels.csv` and `Nd/NdII/NdII_Transitions.csv`. |
| `mons` | the University of Mons data set of the lanthanides V–VII | `atomic-data-mons` | `./setup_mons_data.sh` (20.2 GiB download) |
| `tanakajplt` | the Japan-Lithuania opacity database for kilonovae | `atomic-data-tanaka-jplt` | `./setup_jplt_data.sh` (1.4 GiB download, 6 GiB of free space for the setup) |

The download scripts run in bash. Install `curl`, `md5sum`, `unzip`, `xz` and `zstd` before you run them.

## Photoionisation cross sections

The highest selected stage of each element gets no photoionisation table, because the selection has no target stage for it.

If the handler has no cross section data for a lower stage, the program estimates hydrogenic cross sections for the lowest levels.
The estimate needs the CMFGEN data set, even for a different handler. To disable it, set `-nlevels_hydrogenic_for_unknown_phixs 0`.

These handlers support no estimate, so their ions get no photoionisation table:

- `boyle`
- `dream`
- `gsnist`
- `lisbon`
- `mons`

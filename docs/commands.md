# Commands

The package installs four console scripts. This page gives the help text of each script.

## makeartisatomicfiles

`makeartisatomicfiles` writes adata.txt, compositiondata.txt, phixsdata_v2.txt and transitiondata.txt.
The command `python -m artisatomic` starts the same program.

```{program-output} makeartisatomicfiles --help
```

### Photoionisation interpolation

Set `-phixsinterpolation` to the cross section mode of the ARTIS run:

- `linear` is the default. Use it if `PHIXS_CLASSIC_NO_INTERPOLATION` is false in ARTIS.
  ARTIS then joins the points of a table with straight lines.
- `classic`: use it if `PHIXS_CLASSIC_NO_INTERPOLATION` is true in ARTIS.
  ARTIS then holds each value constant up to the next point.

The file comment of phixsdata_v2.txt records the mode. ARTIS does not read the mode from that comment.

The reduction preserves the recombination integral of each source table at `-optimaltemperature`.
ARTIS integrates from the threshold to the last point of a table, and the reduction uses the same range.
In linear mode, each value is an average of the source with the weight of the linear basis function of its point.
In classic mode, each value is an average of the source over the interval from its point to the next point.
The last classic value is for the interval above the last point. ARTIS takes no cross section above the last point, so it does not use that value.

A coarse grid still changes the shape of the cross section and the rates at other temperatures.
The combination of routes with different shapes can also change the rate of a target.
If those errors are important, decrease `-phixsnuincrement` and increase `-nphixspoints` together.
More points with the same step only extend the frequency range of a table.

## makeartisrecombratefile

`makeartisrecombratefile` writes recombrates.txt into the output folder of `makeartisatomicfiles`.

```{program-output} makeartisrecombratefile --help
```

The repository does not hold the Nahar files. The command looks for them in the folder
`atomic-data-nahar` in the repository root. The name of a file starts with the element symbol in lower case
and the ion stage of the ion after the recombination. Then come `.rrc`, optional characters, and `.txt`.
For example, `fe2.rrc.txt` holds the rates of the recombination to Fe II. The command skips a name
that holds a space or a bracket. If two names remain for one ion, the command uses the first name in
sorted order and gives a warning.

An ion with no Nahar file and an atomic number of 30 or less takes its rates from the CHIANTI
database. The CHIANTI database is a different download. The environment variable `XUVTOP` gives the
folder of the database to the command and to ChiantiPy. For each ion in recombrates.txt, the
command prints the source in the terminal. It also prints the count of the ions from each source.

CHIANTI has a file of total recombination rates (`.trparams`) for some ions. The name of the file
is the ion before the recombination. For example, `fe_3.trparams` holds the rates of the
recombination from Fe III to Fe II. The command reads that file, and does not use ChiantiPy for the
ion. It interpolates the table onto 81 temperatures from 10 K to 1e9 K, with a step of 0.1 in
log10(T). The interpolation is linear in log(T) and log(rate), and the command does not extrapolate
a table.

The command prints the comment lines of each `.trparams` file that it reads. It stops for a file
with a bad table, and the recombrates.txt of the earlier run stays. A table that covers only a part
of the grid gives a block with fewer rows, and the command gives a warning. ARTIS needs a row at
its temperature `RECOMBCALIBRATION_T_ELEC`, or a row on each side of it, and stops if the block has
neither. The command also stops if a table covers no temperature of the grid.

Each other ion takes the sum of the radiative and the dielectronic rate of ChiantiPy, if CHIANTI
has radiative recombination parameters for it. The command gives a warning that names each ion
with no such parameters, and recombrates.txt has no rates for that ion. The command also gives a
warning for an ion with no dielectronic recombination parameters, if the ion is not a bare
nucleus. The rate of that ion is the radiative rate only.

The CHIANTI routine `recomb_rate.pro` also uses a `.trparams` file in place of that sum. ChiantiPy
0.16.1 does not read the file. For those ions the sum comes from older fits. Between 1e3 K and
1e5 K, the ratio of the sum to the total rate is from 0.15 to 5.1.

For the CHIANTI recombination data, see Dere, K. P., Landi, E., Young, P. R., Del Zanna, G., Landini, M., Mason, H. E., 2009,
“CHIANTI – an atomic database for emission lines. IX. Ionization rates, recombination rates, ionization equilibria for the elements hydrogen through zinc and updated atomic data”,
Astronomy & Astrophysics, 498, 915–929, doi:10.1051/0004-6361/200911712 ([abstract in the NASA Astrophysics Data System](https://ui.adsabs.harvard.edu/abs/2009A%26A...498..915D/abstract)).

CHIANTI 10.1 and CHIANTI 11.0.2 have a `.trparams` file for seven ions. Each file holds the result
of a unified calculation of the radiative and the dielectronic recombination:

| File | Recombination | Reference |
| --- | --- | --- |
| `fe_2.trparams` | Fe II to Fe I | Nahar, S. N., Bautista, M. A., Pradhan, A. K., 1997, “Electron-Ion Recombination of Neutral Iron”, The Astrophysical Journal, 479, 497–503, [10.1086/303874](https://doi.org/10.1086/303874) |
| `fe_3.trparams` | Fe III to Fe II | Nahar, S. N., 1997, “Electron-ion recombination of Fe II”, Physical Review A, 55, 1980–1987, [10.1103/PhysRevA.55.1980](https://doi.org/10.1103/PhysRevA.55.1980) |
| `fe_4.trparams` | Fe IV to Fe III | Nahar, S. N., 1996, “Total electron-ion recombination of Fe III”, Physical Review A, 53, 2417–2424, [10.1103/PhysRevA.53.2417](https://doi.org/10.1103/PhysRevA.53.2417) |
| `fe_5.trparams` | Fe V to Fe IV | Nahar, S. N., Bautista, M. A., Pradhan, A. K., 1998, “Electron-ion recombination of Fe IV”, Physical Review A, 58, 4593–4602, [10.1103/PhysRevA.58.4593](https://doi.org/10.1103/PhysRevA.58.4593) |
| `fe_6.trparams` | Fe VI to Fe V | Nahar, S. N., Bautista, M. A., 1999, “Electron-Ion Recombination of Fe V”, The Astrophysical Journal Supplement Series, 120, 327–334, [10.1086/313185](https://doi.org/10.1086/313185) |
| `ni_3.trparams` | Ni III to Ni II | Nahar, S. N., Bautista, M. A., 2001, “Electron-Ion Recombination Rate Coefficients and Photoionization Cross Sections for Astrophysically Abundant Elements. VI. Ni II”, The Astrophysical Journal Supplement Series, 137, 201–207, [10.1086/322540](https://doi.org/10.1086/322540) |
| `s_3.trparams` | S III to S II | See the original result and the erratum below. |

**Original result for S III to S II.** Nahar, S. N., 1995, “Electron-Ion Recombination Rate Coefficients for Si I, Si II, S II, S III, C II, and C-like Ions C I, N II, O III, F IV, Ne V, Na VI, Mg VII, Al VIII, Si IX, and S XI”,
The Astrophysical Journal Supplement Series, 101, 423–434, doi:10.1086/192248 ([PDF file in the NASA Astrophysics Data System](https://articles.adsabs.harvard.edu/pdf/1995ApJS..101..423N)).

**Erratum for S III to S II.** Nahar, S. N., 1996, “Electron-Ion Recombination Rate Coefficients for Si I, Si II, S II, S III, C II, and C-like Ions C I, N II, O III, F IV, Ne V, Na VI, Mg VII, Al VIII, Si IX, and S XI: Erratum”,
The Astrophysical Journal Supplement Series, 106, 213–214, doi:10.1086/192336 ([PDF file in the NASA Astrophysics Data System](https://articles.adsabs.harvard.edu/pdf/1996ApJS..106..213N)).
The erratum corrects the original result. The file `s_3.trparams` names the erratum as its source.

## makeartischargetransferfile

`makeartischargetransferfile` writes chargetransfer.txt. The default output folder is
`artis_files/data` in the repository, and not in the working directory. Git tracks the source files
in `atomic-data-chargetransfer`, so the command needs no download.

```{program-output} makeartischargetransferfile --help
```

## makeartisgammaspecfiles

`makeartisgammaspecfiles` downloads the NuDat3 decay tables and writes a gamma spectrum for each nuclide that has gamma lines.
The command needs a network connection. It reads the nuclides from `betaminusdecays.txt` and
`alphadecays.txt`, and it writes a gamma file only for a nuclide of those two files. The default folder
of the two files is the data folder of artistools. Those files can be older than the files of ARTIS.
Give the `data` folder of an ARTIS checkout with `-decaydatafolder` to use the nuclides of ARTIS.
The command writes each file `gamma_<nuclide>.txt` into `artis_files/data` in the repository, and no
option changes that folder.

ARTIS takes the gamma energy of a nuclide from the sum of the lines of its gamma file. At its end, the
command names each nuclide whose sum differs by more than 10 % from the gamma energy of the decay file.
A difference can be correct: the decay file can include the energy of X-ray lines, which the gamma file
does not hold. The command therefore does not stop.

```{program-output} makeartisgammaspecfiles --help
```

## hdf5_to_parquet.py

`artisatomic/hdf5_to_parquet.py` is a script and not a console script. It converts an HDF5 file to
Parquet files for the DREAM and AOIFE readers. The docstring at the top of the script explains the
layouts that it reads.

```{program-output} python -m artisatomic.hdf5_to_parquet --help
```

## Tab completion

`makeartisatomicfiles`, `makeartisrecombratefile` and `makeartischargetransferfile` use
[argcomplete](https://kislyuk.github.io/argcomplete/). To complete the options of a command in bash
or zsh, run this line:

```sh
eval "$(register-python-argcomplete makeartisatomicfiles)"
```

To use the completion in each new shell, add the line to the startup file of the shell.

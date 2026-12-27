# Commands

## makeartisatomicfiles

```{program-output} makeartisatomicfiles --help
```

### Photoionisation interpolation

Set `-phixsinterpolation` to the cross section mode of the ARTIS run:

- `linear` (default): `PHIXS_CLASSIC_NO_INTERPOLATION` is false in ARTIS, and ARTIS joins the points of a table with straight lines.
- `classic`: `PHIXS_CLASSIC_NO_INTERPOLATION` is true in ARTIS, and ARTIS holds each value constant up to the next point.

The last point of an output table is at `1 + (nphixspoints - 1) * phixsnuincrement` times the threshold frequency.
If the source table ends before that point, the program continues the cross section as the inverse cube of the frequency.

The reduction preserves the recombination integral of each source table only at `-optimaltemperature`.
A coarse grid changes the shape of the cross section and the rates at other temperatures.
To decrease these errors, decrease `-phixsnuincrement` and increase `-nphixspoints` together.
For example, `-nphixspoints 199 -phixsnuincrement 0.015` halves the default step and keeps the last point.

## makeartisrecombratefile

Run `makeartisrecombratefile` again after you change the ion selection. `makeartisatomicfiles` does not change or remove an earlier recombrates.txt.

```{program-output} makeartisrecombratefile --help
:nostderr:
```

The repository does not hold the Nahar files. Put them into the folder `atomic-data-nahar` in the repository root.
The name of a file gives the ion after the recombination. For example, `fe2.rrc.txt` holds the rates of the recombination to Fe II.

The reference for the CHIANTI recombination data is Dere, K. P., Landi, E., Young, P. R., Del Zanna, G., Landini, M.,
Mason, H. E., 2009, Astronomy & Astrophysics, 498, 915-929, doi:10.1051/0004-6361/200911712
([abstract](https://ui.adsabs.harvard.edu/abs/2009A%26A...498..915D)).

## makeartischargetransferfile

```{program-output} makeartischargetransferfile --help
```

## makeartisgammaspecfiles

The command writes the files `gamma_<nuclide>.txt` into `artis_files/data` in the repository.
It uses the gamma lines of the ground level with an intensity of at least `5e-5` per decay.
It removes the old file of a nuclide with no such line.
A failed run can leave new and old files together, so check the exit status.

```{program-output} makeartisgammaspecfiles --help
:nostderr:
```

## Tab completion

To complete the options of the commands in bash or zsh, activate the Python environment of the package and run this line:

```sh
eval "$(register-python-argcomplete makeartisatomicfiles makeartisrecombratefile makeartischargetransferfile makeartisgammaspecfiles)"
```

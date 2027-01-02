# Commands

## makeartisatomicfiles

```{program-output} makeartisatomicfiles --help
```

### Photoionisation tables

The last point of an output table is at `1 + (nphixspoints - 1) * phixsnuincrement` times the threshold frequency.
If the source table ends before that point, the program continues the cross section as the inverse cube of the frequency.

A coarse grid changes the shape of the cross section and can change the recombination rates.
To decrease these changes, decrease `-phixsnuincrement` and increase `-nphixspoints` together.
For example, `-nphixspoints 199 -phixsnuincrement 0.015` halves the default step and keeps the last point.

## makeartisrecombratefile

Run `makeartisrecombratefile` again after you change the ion selection. `makeartisatomicfiles` does not change or remove an earlier recombrates.txt.

```{program-output} makeartisrecombratefile --help
:nostderr:
```

The repository does not hold the Nahar files. Download the `.rrc` files of your ions from [NORAD-Atomic-Data](https://norad.astronomy.osu.edu/).
Put them into the folder `atomic-data-nahar` in the repository root.
The name of a file gives the ion after the recombination. For example, `fe2.rrc-ls.txt` holds the rates of the recombination to Fe II.

The program cannot read all files of NORAD-Atomic-Data. If it stops at a Nahar file, remove that file. Then run the program again.

The files of the [CHIANTI database](https://www.chiantidatabase.org/chianti_download.html) give the references of their rates.
The program prints the reference of each `.trparams` file that it uses.
The paper on the recombination rates of CHIANTI is Dere, K. P., Landi, E., Young, P. R., Del Zanna, G., Landini, M.,
Mason, H. E., 2009, Astronomy & Astrophysics, 498, 915-929, doi:10.1051/0004-6361/200911712
([abstract](https://ui.adsabs.harvard.edu/abs/2009A%26A...498..915D)).

## makeartischargetransferfile

```{program-output} makeartischargetransferfile --help
```

## makeartisgammaspecfiles

The command writes the files `gamma_<nuclide>.txt` into `artis_files/data` in the repository.
It uses the gamma lines of the ground level with an intensity of at least `5e-5` per decay.
It removes the old file of a nuclide with no such line.
If NuDat gives no usable table for a nuclide, the old file stays and the command continues.
At its end, the command names these nuclides and gives the exit status 1.
A different error stops the command, and the old files of the remaining nuclides stay.

```{program-output} makeartisgammaspecfiles --help
:nostderr:
```

## Tab completion

To complete the options of the commands in bash or zsh, activate the Python environment of the package and run this line:

```sh
eval "$(register-python-argcomplete makeartisatomicfiles makeartisrecombratefile makeartischargetransferfile makeartisgammaspecfiles)"
```

If zsh gives the error `command not found: compdef`, run `autoload -U compinit; compinit`. Then run the `eval` line again.

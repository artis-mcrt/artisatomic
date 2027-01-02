# Ion selection

An ion handlers file selects the ions and the handler that reads each ion. The program looks for the file in this order:

1. the file that the option `-ionhandlersfile` names;
2. `artisatomicionhandlers.json` in the working directory;
3. no file, which gives the built-in ion selection.

## The ion handlers file

The file is a JSON list with one entry for each element. An entry is the atomic number and a list of `[ion stage, handler]` pairs. Ion stage 1 is the neutral atom. This example selects O I–III and Ca III:

```json
[
    [8, [[1, "cmfgen"], [2, "cmfgen"], [3, "cmfgen"]]],
    [20, [[3, "adas"]]]
]
```

The ion stages of an element must have no gap. The page [Data sources](datasources.md) gives the handler names.

## The built-in ion selection

With no ion handlers file, the program selects each ion for which one of these handlers finds data. The first handler that offers an ion reads that ion.

1. `adas`: each ion with a file `<atomic number>_<ion stage>.adf04` in `atomic-data-adas`, except Ca III.
2. `kurucz`: Sr I–III, Y I–II and Zr I–III.
3. `cmfgen`: each ion of the CMFGEN data set that the reader knows.
4. `floers25calibwithforbidden`, `floers25calib` and `floers25uncalib`: each ion with a Floers+25 file.
5. `tanakajplt`: each ion with a file in `atomic-data-tanaka-jplt/data_v2.1`.

The options `-minionstage` (default 1), `-maxionstage` (default 5) and `-maxatomicnumber` (no limit) then remove ions from the selection.
If the selection holds Sr IV and Sr VI, the program stops, because no handler in this list offers Sr V.
For a `-maxionstage` above 5, also give `-maxatomicnumber 37`.

The run stops if the CMFGEN data set or a necessary Kurucz file is missing.
This selection always needs the Floers+25 data set, also with `--listions` or `-maxatomicnumber 30`.
The program gives no warning if the data set of `tanakajplt` is missing, or if the Floers+25 folder `OutputFiles` is empty.
It then leaves out each ion that no other handler offers.

## Edit the selection

`--listions` prints the selection in the format of an ion handlers file. Use the output as a start for your own file:

```sh
makeartisatomicfiles --listions -maxatomicnumber 30 > my_ions.json
makeartisatomicfiles -ionhandlersfile my_ions.json
```

## Repeat a run

A successful run writes its ion selection to `artisatomicionhandlers_used.json` in the output folder. Give that file to a later run:

```sh
makeartisatomicfiles -ionhandlersfile artis_files/artisatomicionhandlers_used.json -output_folder artis_files_repeat
```

Give the other options of the run again, for example `-nphixspoints`, but not `-minionstage`, `-maxionstage` or `-maxatomicnumber`.
To get the same results, also use the same version of artisatomic and the same input data.

# Output checksum test sets

The test workflow runs each atomic data set with its own ion handlers file. It checks the four output files against
`checksums.txt`. Each MD5 checksum covers one complete file, including its comments.

Run this example from the repository root:

```bash
testset=mons
ARTISATOMIC_TESTMODE=1 uv run -m artisatomic \
    --ionhandlersfile "tests/$testset/artisatomicionhandlers.json" \
    --output-folder "tests/$testset/output" &&
(cd "tests/$testset/output" && md5sum --strict -c ../checksums.txt)
```

If a checksum differs, compare the new file with the original file.
For a change to comments only, compare both files after you remove the `#` lines with `grep -v '^#'`.
The data rows must match. For an intended change to a data row, verify the new values.
Update the reference checksums only after you verify the changes for that set.

```bash
(cd "tests/$testset/output" && md5sum adata.txt compositiondata.txt phixsdata_v2.txt transitiondata.txt > ../checksums.txt)
```

`ARTISATOMIC_TESTMODE=1` selects the samples that Git tracks and a fixed creation time. Each set except `mons` needs the
CMFGEN data set. The `jplt` set also needs the JPLT download. For the `floers25` set, extract `testdata.tar.xz` in
`atomic-data-floers25` first.

Do not copy the file of a set to the repository root. It would override the built-in ion selection of later runs.

## What each set is for

Each set reaches code that no other set reaches, so do not remove an ion from a set to save time.

| set | ions | why these |
|---|---|---|
| `adas` | Ca III, Co II–IV, Sr I | Co II uses `cmfgen_qubphixs`, with the sample that `atomic-data-adas/make_co_test_sample.py` cut. The Ca III file is the only one with Eissner notation. Ca III and Sr I have transitions with a collision strength and no A-value. |
| `cmfgen` | O I–IV, Fe I–V, Co II–IV, Ni II–V | O I and O III have collision data for terms and levels for each J, so they test the redistribution of the collision strengths. |
| `cmfgen_lowz` | H I–II, He I–III, C I–IV, N I–III, F II–III, P IV–V | N I and F II have more than two photoionisation files. H I and He II have no `Format date` line. H II and He III are bare nuclei. |
| `floers25` | La III, Yb II–III | La III is uncalibrated and Yb is calibrated, and the reader opens different files for each. Yb II is not the top ion, so its level names reach the hydrogenic estimate. |
| `jplt` | Se I–V, Nb I–IV | Se II and Se III use the LS-term format of the level names, and the other ions use the older format. Se V is the only ion of the `gsnist` handler. |
| `kurucz` | O II, Sr I–II, Y I–II | O II has lines between two levels of the same parity. Sr II comes from `extendedatoms`, and its labels give no parity. |
| `mons` | Ce V–VI | The MONS reader, with the sample that `atomic-data-mons/make_test_sample.py` cut. |

## Adding a set

1. Write the ion handlers file `tests/<name>/artisatomicionhandlers.json`.
2. Run the example above with `testset=<name>`. The checksum command fails, because `checksums.txt` does not exist yet.
3. Verify the values in the four output files. Then write `checksums.txt` with the second `md5sum` command above.
4. Add `<name>` to the `testname` matrix of the [test workflow](https://github.com/artis-mcrt/artisatomic/blob/main/.github/workflows/test.yml).
   Without this entry, the workflow does not run the set, and no test fails.
5. If the set needs data other than CMFGEN, add a step to the workflow or change the `if` condition of a step.
6. Add a row to the table above.

## The charge transfer set

`chargetransfer/` is not a matrix entry. Regenerate its checksum with:

```bash
uv run makeartischargetransferfile -output_folder tests/chargetransfer/output &&
(cd tests/chargetransfer/output && md5sum chargetransfer.txt > ../checksums.txt)
```

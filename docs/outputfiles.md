# Output files

`makeartisatomicfiles` writes these files into the output folder (`-output_folder`, default `artis_files`):

| file | content |
|---|---|
| `adata.txt` | the levels of each ion |
| `compositiondata.txt` | the elements and the range of ion stages of each element |
| `transitiondata.txt` | the transitions of each ion, with the collision strengths |
| `phixsdata_v2.txt` | the photoionisation cross sections |
| `artisatomiclog.txt` | the log of the run |
| `artisatomicionhandlers_used.json` | the ions and the handlers of the run, to [repeat the run](ionselection.md#repeat-a-run) |

ARTIS reads the first four files.

If a reader fails, the output folder keeps the files of the previous successful run. The log of the failed run is `artisatomiclog_failed.txt`.

```{warning}
A successful run removes the logs of an earlier release from the folder `atomic_data_logs` in the output folder.
```

## Comments in the output files

The file comment of `adata.txt`, `transitiondata.txt` and `phixsdata_v2.txt` explains each field.
The comment block before the data of an ion gives the data source with its reference, the choices of the program and the warnings.

ARTIS v2023.10 and later and artistools v2026.9.22 and later skip these comments.

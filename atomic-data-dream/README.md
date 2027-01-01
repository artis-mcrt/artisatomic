DREAM, the Database on Rare Earths At Mons university: <https://agif.umons.ac.be/databases/dream.html>.
Paper: Quinet, P., Palmeri, P. (2020), Atoms, 8, 18, doi:10.3390/atoms8020018.

Download [`DREAM_atomic_data_20241106-1325.h5`](https://github.com/afloers/DREAM_atomic_data/raw/main/DREAM_atomic_data_20241106-1325.h5)
into this folder. Then convert it to Parquet from the root of the repository:

```sh
uv run --python 3.14 artisatomic/hdf5_to_parquet.py atomic-data-dream/DREAM_atomic_data_20241106-1325.h5
```

The script writes `DREAM_atomic_data_20241106-1325/atomic_data.parquet`, and `readdreamdata.py` reads
that file. Run the script again after you replace the HDF5 file.

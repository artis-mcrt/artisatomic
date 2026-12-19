#!/usr/bin/env python3
"""Write a sample of the cross section files of Co II from QUB, for the tests/adas checksum test.

Each full file 1.gz to 8.gz in co_tyndall holds 200000 rows and 41 columns. The columns are the
photon energy and one cross section for each of the 40 target states of photo_input. The full
files are too large for the repository.

This script cuts a sample from them. It keeps each row whose index is a multiple of ROW_STEP, and
the last row. It also keeps the first row of each target column with a cross section above zero.
That row is the threshold of the target channel. The order of the rows does not change. The script
also copies photo_input.

Run it from the atomic-data-adas directory, with the full files present:

    uv run python make_co_test_sample.py

Regenerate tests/adas/checksums.txt afterwards, as tests/README.md describes.
"""

import gzip
from pathlib import Path

ROW_STEP = 2000
LEVEL_FILES = range(1, 9)


def write_gzip(path: Path, text: str) -> None:
    """Write the text as a gzip file. A second run gives the same bytes."""
    # mtime=0 and no file name in the header
    with path.open("wb") as fout, gzip.GzipFile(filename="", mode="wb", fileobj=fout, mtime=0) as fgz:
        fgz.write(text.encode("utf-8"))


def main() -> None:
    """Write the sample of each cross section file, and photo_input, into co_tyndall_test_sample/."""
    basepath = Path(__file__).parent.resolve()
    sourcepath = basepath / "co_tyndall"
    outputpath = basepath / "co_tyndall_test_sample"
    for levelnumber in LEVEL_FILES:
        with gzip.open(sourcepath / f"{levelnumber}.gz", "rt", encoding="utf-8") as fin:
            lines = fin.read().splitlines()
        keep = set(range(0, len(lines), ROW_STEP)) | {len(lines) - 1}
        ncolumns = len(lines[0].split())
        opened = [False] * ncolumns
        for index, line in enumerate(lines):
            for column, field in enumerate(line.split()[1:], start=1):
                if not opened[column] and float(field) > 0.0:
                    opened[column] = True
                    keep.add(index)
            if all(opened[1:]):
                break
        write_gzip(outputpath / f"{levelnumber}.gz", "\n".join(lines[index] for index in sorted(keep)) + "\n")
        print(f"{levelnumber}.gz: {len(keep)} of {len(lines)} rows, {ncolumns} columns")
    write_gzip(outputpath / "photo_input.gz", (sourcepath / "photo_input").read_text(encoding="utf-8"))
    print("photo_input.gz")


if __name__ == "__main__":
    main()

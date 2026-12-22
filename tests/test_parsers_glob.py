from pathlib import Path
import shutil

import pandas as pd

from wheely_radiant.parsers import (
    _can_use_directory_glob,
    read_radiant_features,
)


def _write_single_radiant_parquet(path: Path, idx: int) -> None:
    df = pd.DataFrame(
        {
            "IsDecoy": [False],
            "Charge": [2],
            "Mass": [1000.0 + idx],
            "PeptideStringWithMods": [f"PEPTIDEK{idx}"],
            "ProteinGroup": ["P1"],
            "ScanNumber": [idx],
            "ScanTime": [100.0 + idx],
            "ClassifierScore": [0.99],
        }
    )
    df.to_parquet(path, index=False)


def test_flat_directory_exact_match_and_file_uri(
    spark_session, tmp_path: Path
):
    f1 = tmp_path / "a.radiantDIA"
    f2 = tmp_path / "b.radiantDIA"
    f1.write_text("x")
    f2.write_text("x")
    (tmp_path / "notes.txt").write_text("ignore")

    res = _can_use_directory_glob(spark_session, [str(f1), str(f2)])
    assert res is not None
    assert res.endswith(tmp_path.as_posix())

    res_uri = _can_use_directory_glob(
        spark_session, [f1.as_uri(), f2.as_uri()]
    )
    assert res_uri == res


def test_duplicate_requested_paths_disable_glob(spark_session, tmp_path: Path):
    f1 = tmp_path / "a.radiantDIA"
    f1.write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1), str(f1)]) is None


def test_backslash_escape_in_filename_disables_glob(
    spark_session, tmp_path: Path
):
    if "\\" not in Path("a\\b").name:
        return
    f1 = tmp_path / "a\\b.radiantDIA"
    f1.write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1)]) is None


def test_extra_unrequested_file_disables_glob(spark_session, tmp_path: Path):
    f1 = tmp_path / "a.radiantDIA"
    f2 = tmp_path / "b.radiantDIA"
    f1.write_text("x")
    f2.write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1)]) is None


def test_nested_subdirectory_disables_glob(spark_session, tmp_path: Path):
    f1 = tmp_path / "a.radiantDIA"
    f1.write_text("x")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "extra.radiantDIA").write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1)]) is None


def test_radiant_directory_entry_disables_glob(spark_session, tmp_path: Path):
    pdir = tmp_path / "a.radiantDIA"
    pdir.mkdir()
    (pdir / "part-00000.parquet").write_text("x")
    assert _can_use_directory_glob(spark_session, [str(pdir)]) is None


def test_different_parent_dirs_disable_glob(spark_session, tmp_path: Path):
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "a.radiantDIA"
    f2 = d2 / "b.radiantDIA"
    f1.write_text("x")
    f2.write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1), str(f2)]) is None


def test_glob_metacharacters_disable_glob(spark_session, tmp_path: Path):
    f1 = tmp_path / "a[1].radiantDIA"
    f2 = tmp_path / "a1.radiantDIA"
    f1.write_text("x")
    f2.write_text("x")
    assert _can_use_directory_glob(spark_session, [str(f1), str(f2)]) is None


def test_parquet_read_explicit_500_vs_glob_501(spark_session, tmp_path: Path):
    from unittest.mock import patch
    from pyspark.sql import DataFrameReader

    tmpl = tmp_path / "tmpl.parquet"
    _write_single_radiant_parquet(tmpl, 0)
    paths_500 = []
    for i in range(500):
        p = tmp_path / f"f_{i:04d}.radiantDIA"
        shutil.copyfile(tmpl, p)
        paths_500.append(str(p))

    seen_calls = []
    orig_parquet = DataFrameReader.parquet

    def _spy_parquet(self, *paths):
        seen_calls.append(paths)
        return orig_parquet(self, *paths)

    with patch.object(DataFrameReader, "parquet", _spy_parquet):
        # Test 500 files BEFORE creating file 501 to catch off-by-one cutoffs.
        ds_500 = read_radiant_features(
            paths_500,
            spark=spark_session,
            scoring="nn",
            assume_immutable_dir=True,
        )
        assert ds_500.data.count() == 500
        assert len(seen_calls[-1]) == 500

        # Now add the 501st file.
        p_501 = tmp_path / "f_0500.radiantDIA"
        shutil.copyfile(tmpl, p_501)
        paths_501 = [*paths_500, str(p_501)]

        # Opt-out must still pass explicit paths.
        ds_501_explicit = read_radiant_features(
            paths_501,
            spark=spark_session,
            scoring="nn",
            assume_immutable_dir=False,
        )
        assert len(seen_calls[-1]) == 501

        # Opt-in with exact 501-file flat dir must pass 1 directory path.
        ds_501_glob = read_radiant_features(
            paths_501,
            spark=spark_session,
            scoring="nn",
            assume_immutable_dir=True,
        )
        assert len(seen_calls[-1]) == 1

    explicit_rows = sorted(
        (r["filename"], r["ScanNumber"], r["Mass"])
        for r in ds_501_explicit.data.select(
            "filename", "ScanNumber", "Mass"
        ).collect()
    )
    glob_rows = sorted(
        (r["filename"], r["ScanNumber"], r["Mass"])
        for r in ds_501_glob.data.select(
            "filename", "ScanNumber", "Mass"
        ).collect()
    )
    assert glob_rows == explicit_rows
    assert len(glob_rows) == 501

    # Add a 502nd matching file on disk while requesting only 501 paths:
    # opt-in must fall back to the 501 explicit paths and omit file 502.
    p_502 = tmp_path / "f_0501.radiantDIA"
    _write_single_radiant_parquet(p_502, 501)
    with patch.object(DataFrameReader, "parquet", _spy_parquet):
        ds_501_excess = read_radiant_features(
            paths_501,
            spark=spark_session,
            scoring="nn",
            assume_immutable_dir=True,
        )
        assert len(seen_calls[-1]) == 501
        excess_rows = sorted(
            (r["filename"], r["ScanNumber"], r["Mass"])
            for r in ds_501_excess.data.select(
                "filename", "ScanNumber", "Mass"
            ).collect()
        )
    assert excess_rows == explicit_rows
    assert all("f_0501.radiantDIA" not in fn for fn, _, _ in excess_rows)

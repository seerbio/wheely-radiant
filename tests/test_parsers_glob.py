from pathlib import Path

from wheely_radiant.parsers import _can_use_directory_glob


def test_flat_directory_exact_match_and_file_uri(spark_session, tmp_path: Path):
    f1 = tmp_path / "a.radiantDIA"
    f2 = tmp_path / "b.radiantDIA"
    f1.write_text("x")
    f2.write_text("x")
    (tmp_path / "notes.txt").write_text("ignore")

    res = _can_use_directory_glob(spark_session, [str(f1), str(f2)])
    assert res is not None
    assert res.endswith(str(tmp_path))

    res_uri = _can_use_directory_glob(spark_session, [f1.as_uri(), f2.as_uri()])
    assert res_uri == res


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

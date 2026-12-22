import logging
import tempfile
import unittest
from pathlib import Path

from pyspark.sql import SparkSession

from wheely_radiant.parsers import _can_use_directory_glob


class TestWheelyRadiant50GlobGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("test-wr-50")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        logging.getLogger("py4j").setLevel(logging.WARN)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_flat_directory_exact_match_and_file_uri(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f1 = d / "a.radiantDIA"
            f2 = d / "b.radiantDIA"
            f1.write_text("x")
            f2.write_text("x")
            (d / "notes.txt").write_text("ignore")

            res = _can_use_directory_glob(self.spark, [str(f1), str(f2)])
            self.assertIsNotNone(res)
            self.assertTrue(res.endswith(str(d)))

            res_uri = _can_use_directory_glob(
                self.spark, [f1.as_uri(), f2.as_uri()]
            )
            self.assertEqual(res_uri, res)

    def test_extra_unrequested_file_disables_glob(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f1 = d / "a.radiantDIA"
            f2 = d / "b.radiantDIA"
            f1.write_text("x")
            f2.write_text("x")
            self.assertIsNone(_can_use_directory_glob(self.spark, [str(f1)]))

    def test_nested_subdirectory_disables_glob(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f1 = d / "a.radiantDIA"
            f1.write_text("x")
            sub = d / "nested"
            sub.mkdir()
            (sub / "extra.radiantDIA").write_text("x")
            self.assertIsNone(_can_use_directory_glob(self.spark, [str(f1)]))

    def test_radiant_directory_entry_disables_glob(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pdir = d / "a.radiantDIA"
            pdir.mkdir()
            (pdir / "part-00000.parquet").write_text("x")
            self.assertIsNone(_can_use_directory_glob(self.spark, [str(pdir)]))

    def test_different_parent_dirs_disable_glob(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "d1"
            d2 = Path(td) / "d2"
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / "a.radiantDIA"
            f2 = d2 / "b.radiantDIA"
            f1.write_text("x")
            f2.write_text("x")
            self.assertIsNone(
                _can_use_directory_glob(self.spark, [str(f1), str(f2)])
            )


if __name__ == "__main__":
    unittest.main()

"""
`parsers`: module for results parsing functions
"""

import logging as _logging
from pathlib import Path as _Path
import struct as _struct
from typing import (
    Callable as _Callable,
    Dict as _Dict,
    Iterable as _Iterable,
    List as _List,
    Optional as _Optional,
    Tuple as _Tuple,
    Union as _Union,
    cast as _cast,
)

import pandas as _pd
from pyspark.sql import (
    Column as _Column,
    SparkSession as _SparkSession,
)
import pyspark.sql.functions as _fns
from pyspark.sql.functions import (
    col as _col,
    lit as _lit,
)
from wheely.mammoth import PsmDataset as _PsmDataset
from wheely.mammoth.semantics import (
    NORMALIZED_RT_IN_SECONDS as _NORMALIZED_RT_IN_SECONDS,
    RT_IN_SECONDS as _RT_IN_SECONDS,
    RT_START_IN_SECONDS as _RT_START_IN_SECONDS,
    RT_STOP_IN_SECONDS as _RT_STOP_IN_SECONDS,
    SCAN_NUMBER as _SCAN_NUMBER,
    THEORETICAL_MONO_MASS as _THEORETICAL_MONO_MASS,
    THEORETICAL_PRECURSOR_MZ as _THEORETICAL_PRECURSOR_MZ,
)
from wheely.mammoth.utils import listify as _listify
from wheely.mammoth.spectra import SpectraDataset as _SpectraDataset
from wheely.mammoth.spectra.utils import (
    lists_to_peaklist as _lists_to_peaklist,
)

from .dataset import (
    RadiantDataset as _RadiantDataset,
    RadiantIonMobilityDataset as _RadiantIonMobilityDataset,
    RadiantIonMobilitySpectraDataset as _RadiantIonMobilitySpectraDataset,
    RadiantSpectraDataset as _RadiantSpectraDataset,
)
from .scoring import get_scheme as _get_scoring_scheme

_logger = _logging.getLogger(__name__)


_GLOB_CHARS = frozenset("*?[]{}")


def _norm_hadoop_uri(hp) -> _Tuple[str, str, str]:
    u = hp.toUri()
    return (u.getScheme() or "", u.getAuthority() or "", u.getPath() or "")


def _can_use_directory_glob(
    spark: _SparkSession,
    file_paths: _List[str],
) -> _Optional[str]:
    """
    Return the parent directory URI if Spark's Hadoop filesystem confirms that
    ``file_paths`` is a duplicate-free list matching the flat set of
    ``*.radiantDIA`` files in a single directory with no subdirectories and no
    glob metacharacters or backslash escapes. Otherwise return ``None``.
    """
    if not file_paths:
        return None
    try:
        jvm = spark.sparkContext._jvm
        # Use the reading SparkSession's Hadoop configuration so session-level
        # overrides (e.g. fs.defaultFS) match spark.read.parquet(...).
        hconf = spark._jsparkSession.sessionState().newHadoopConf()
        hpath_cls = jvm.org.apache.hadoop.fs.Path

        seen_paths = set()
        parent_key = None
        parent_hp = None
        for fp in file_paths:
            if any(ch in fp for ch in _GLOB_CHARS):
                return None
            hp = hpath_cls(fp)
            if not hp.getName().endswith(".radiantDIA"):
                return None
            parent = hp.getParent()
            if parent is None:
                return None
            fs = hp.getFileSystem(hconf)
            q_hp = fs.makeQualified(hp)
            q_parent = fs.makeQualified(parent)
            q_hp_key = _norm_hadoop_uri(q_hp)
            q_parent_key = _norm_hadoop_uri(q_parent)
            if "\\" in q_hp_key[2] or any(
                ch in q_hp_key[2] for ch in _GLOB_CHARS
            ):
                return None
            if q_hp_key in seen_paths:
                # Duplicate explicit file roots can repeat rows in flat reads.
                return None
            seen_paths.add(q_hp_key)
            if parent_key is None:
                parent_key = q_parent_key
                parent_hp = q_parent
            elif q_parent_key != parent_key:
                # Return early once a second parent directory is observed.
                return None

        if parent_hp is None:
            return None

        parent_fs = parent_hp.getFileSystem(hconf)
        statuses = parent_fs.listStatus(parent_hp)

        found_files = set()
        for st in statuses:
            # Spark's pathGlobFilter applies recursively across subdirectories
            # and skips Parquet part files inside `.radiantDIA` directories.
            if st.isDirectory():
                return None
            st_path = st.getPath()
            if st_path.getName().endswith(".radiantDIA"):
                found_files.add(_norm_hadoop_uri(st_path))

        if found_files == seen_paths:
            return (
                f"{parent_key[0]}://{parent_key[1]}{parent_key[2]}"
                if parent_key[0]
                else parent_key[2]
            )
    except Exception:
        _logger.debug(
            "Falling back to explicit Parquet path list; directory glob check failed",
            exc_info=True,
        )
    return None


def read_radiant_features(
    location,
    spark: _Optional[_SparkSession] = None,
    *_,
    scoring: _Optional[
        _Union[
            str,
            _Iterable[str],
            _Dict[str, _Column],
            _Callable[[], _Union[str, _Iterable[str], _Dict[str, _Column]]],
        ]
    ] = None,
    read_spectra: bool = False,
    use_irt: bool = True,
    use_iim: _Optional[bool] = None,
    assume_immutable_dir: bool = False,
) -> _PsmDataset:
    """
    Read scored PSMs from `.radiantDIA` files.

    Parameters
    ----------
    location : str or iterable of str
        Paths or URIs specifying a collection of PSMs in `.radiantDIA` format.
    spark : :py:class:`pyspark.sql.SparkSession` (optional)
        If `None`, creates a default session.
    scoring : str, list of str, dict of ``{name: pyspark.sql.Column}``, or ``callable`` specifying the
              ``score_columns`` of the returned dataset. See also ``radiant_scores_default()`` and
              ``radiant_scores_svm()`` which return collections compatible with this parameter. If a
              ``str``, it will be treated as the name of a registered scoring scheme (see
              :py:mod:`wheely_radiant.scoring`), or if no such scheme exists, the name of a single column.
              An error will occur if no matches are found in the scheme registry or in the specified
              files. If a callable, it must accept a set of column names as positional arguments and
              return a suitable value.
    read_spectra : bool
        If ``True``, include spectral information in the returned dataset and return a
        :py:class:`wheely.mammoth.spectra.SpectraDataset`.
    use_irt : bool
        If ``True``, the returned dataset will use empirical IRT values for the retention time column, ensuring that RTs
        across multiple files are well-aligned to a consistent RT space. Otherwise, the measured retention time in each
        file will be used directly.
    use_iim : bool, optional
        If ``True``, require and use ``IIMEmpirical`` for ion mobility. If
        ``False``, require and use ``IonMobilityFound``. If ``None``, use
        ``IIMEmpirical`` when present and otherwise omit ion mobility.
    assume_immutable_dir : bool, optional
        Defaults to ``False``. When ``True`` and more than 500 unique
        ``.radiantDIA`` file paths form the exact set of all ``.radiantDIA``
        files in a single flat directory with no subdirectories or glob
        characters/escapes, uses a single ``pathGlobFilter`` directory scan;
        if any ``.radiantDIA`` file in that directory is omitted from the
        requested list, falls back to explicit paths. Callers must ensure
        directory contents remain unchanged between validation and Spark's
        file listing; otherwise newly added files may be read unexpectedly.

    Returns
    -------
    PsmDataset
        A :py:class:`wheely.mammoth.dataset.PsmDataset` object containing the parsed PSMs.
    """
    if _:
        raise TypeError("Unexpected positional arguments!")

    if not spark:
        spark = _SparkSession.builder.getOrCreate()

    file_paths = [str(p) for p in _listify(location)]

    if assume_immutable_dir and len(file_paths) > 500:
        glob_dir = _can_use_directory_glob(spark, file_paths)
        if glob_dir is not None:
            psms_df = spark.read.option(
                "pathGlobFilter", "*.radiantDIA"
            ).parquet(glob_dir)
        else:
            psms_df = spark.read.parquet(*file_paths)
    else:
        psms_df = spark.read.parquet(*file_paths)

    _logger.debug("Read dataframe with columns: %s", psms_df.columns)

    addl_cols = {
        "filename": _fns.input_file_name(),
        "target": ~_col(
            "IsDecoy" if "IsDecoy" in psms_df.columns else "isDecoy"
        ).astype("boolean"),
    }

    if read_spectra:
        addl_cols["peaklist"] = parse_peaklist(psms_df.columns)

    charge_col: str = "charge"
    if charge_col not in psms_df.columns:
        if "Charge" in psms_df.columns:
            charge_col = "Charge"
        else:
            raise ValueError("Charge or charge column not found")

    psms_df = psms_df.withColumn(charge_col, _col(charge_col).cast("integer"))

    addl_cols["mz"] = (
        _col("Mass") + _fns.lit(1.007276) * _col(charge_col)
    ) / _col(charge_col)

    psms_df = psms_df.withColumns(addl_cols)

    if scoring is None:
        scoring = "default"

    if isinstance(scoring, str):
        # Check if this is a defined scoring scheme
        try:
            scoring = _get_scoring_scheme(scoring)
        except KeyError:
            scoring = [scoring]

    if callable(scoring):
        scoring = scoring(*psms_df.columns)

    _logger.debug("Got scoring scheme: %s", scoring)

    if isinstance(scoring, _Dict):
        psms_df = psms_df.withColumns(scoring)

        scoring = scoring.keys()
    else:
        # Ensure we have an iterable, not a single string
        scoring = _listify(scoring)

    _logger.debug("Proceeding with score_columns: %s", scoring)

    assert all(
        s in psms_df.columns for s in scoring
    ), f"Missing scoring columns! Could not find: {list(set(scoring) - set(psms_df.columns))} in {list(psms_df.columns)}"

    if "TotalIntensityLog" in scoring:
        scoring = [
            c if c != "TotalIntensityLog" else "__TotalIntensityLog"
            for c in scoring
        ]
        psms_df = psms_df.withColumn(
            "__TotalIntensityLog", _col("TotalIntensityLog")
        )

    # Drop any vector-typed columns (really, binary blobs). Any access to these columns can be
    # performed by passing appropriate `pyspark.sql.Column`s (in a dict) to the `scoring` parameter.
    # For now, we simply recognize these columns by their name suffix. # TODO: check schema instead
    psms_df = psms_df.drop(
        *(c for c in psms_df.columns if c not in scoring and c.endswith("Vec"))
    )

    col_semantics, semantics = _get_col_semantics(
        psms_df.columns,
        charge_col=charge_col,
        use_irt=use_irt,
        use_iim=use_iim,
    )

    semantics = dict(
        semantics or {},
        mz=_THEORETICAL_PRECURSOR_MZ,
    )

    _logger.debug("Using column semantics: %s", col_semantics)
    _logger.debug("Additional semantic tags: %s", semantics)

    if read_spectra:
        dataset_type = (
            _RadiantIonMobilitySpectraDataset
            if "ion_mobility_column" in col_semantics
            else _RadiantSpectraDataset
        )
        return dataset_type(
            psms_df,
            target_column="target",
            score_columns=scoring,
            **col_semantics,
            protein_delim=";",
            semantics=semantics,
        )
    else:
        dataset_type = (
            _RadiantIonMobilityDataset
            if "ion_mobility_column" in col_semantics
            else _RadiantDataset
        )
        return dataset_type(
            psms_df,
            target_column="target",
            score_columns=scoring,
            **col_semantics,
            protein_delim=";",
            semantics=semantics,
        )


def parse_peaklist(columns, n_peaks=12):
    if "mzSearchedVec" in columns:
        # _to_float_array = _fns.udf(lambda b: _struct.unpack("<" + "f" * int(len(b) / 4), b), returnType="Array<float>")
        _to_double_array = _fns.udf(
            lambda b: _struct.unpack("<" + "d" * int(len(b) / 8), b),
            returnType="Array<double>",
        )

        result = _lists_to_peaklist(
            _to_double_array("mzSearchedVec"),
            _to_double_array("intensityFoundMaxVec"),
        )
    else:
        result = _lists_to_peaklist(
            _fns.array(*[f"MzSearched{i + 1}" for i in range(n_peaks)]).alias(
                "MzSearchedVec"
            ),
            _fns.array(
                *[f"IntensityFoundMax{i + 1}" for i in range(n_peaks)]
            ).alias("IntensityFoundMaxVec"),
        )

    return _fns.filter(result, _is_valid_peak)


def _is_valid_peak(pk_col: _Column) -> _Column:
    return (pk_col.getItem(0) > 0) & (pk_col.getItem(1) > 0)


def _get_col_semantics(columns, charge_col=None, use_irt=True, use_iim=None):
    if "discriminateScore" not in columns:
        col_semantics = dict(
            spectrum_columns=[
                "filename",
                "PeptideStringWithMods",
                "Charge",
                "ScanNumber",
            ],
            charge_column=charge_col or "Charge",
            rt_column=(
                "IRTEmpirical"
                if "IRTEmpirical" in columns and use_irt
                else "ScanTime"
            ),
            peptide_column="PeptideStringWithMods",
            protein_column="ProteinGroup",
        )
        semantics = {
            "ScanNumber": _SCAN_NUMBER,
            "ScanTime": _RT_IN_SECONDS,
            "ScanTimeStart": _RT_START_IN_SECONDS,
            "ScanTimeEnd": _RT_STOP_IN_SECONDS,
            "IRTEmpirical": _NORMALIZED_RT_IN_SECONDS,
            "Mass": _THEORETICAL_MONO_MASS,
        }

        ion_mobility_column = _get_ion_mobility_column(columns, use_iim)
        if ion_mobility_column is not None:
            col_semantics["ion_mobility_column"] = ion_mobility_column

        return col_semantics, semantics
    else:
        # Support legacy files with deprecated column names
        col_semantics = dict(
            spectrum_columns=[
                "filename",
                "peptideStringWithMods",
                "charge",
                "scanNumber",
            ],
            charge_column=charge_col or "charge",
            rt_column="scanTime",
            peptide_column="peptideStringWithMods",
            protein_column="proteinGroup",
        )
        ion_mobility_column = _get_ion_mobility_column(columns, use_iim)
        if ion_mobility_column is not None:
            col_semantics["ion_mobility_column"] = ion_mobility_column
        return col_semantics, None


def _get_ion_mobility_column(columns, use_iim=None):
    if use_iim is None:
        return "IIMEmpirical" if "IIMEmpirical" in columns else None

    requested = "IIMEmpirical" if use_iim else "IonMobilityFound"
    if requested in columns:
        return requested
    raise ValueError(
        f"Requested ion mobility column {requested!r} was not found in "
        f"Radiant results columns: {list(columns)}"
    )


def read_radiant_spectra(
    psms: _PsmDataset,
    use_irt: bool = True,
    use_iim: _Optional[bool] = None,
    **kwargs,
) -> _SpectraDataset:
    # Try to short-circuit by reannotating known columns
    if any(c in psms.data.columns for c in ["mzFoundMeanVec", "MzFoundMean1"]):
        col_semantics, semantics = _get_col_semantics(
            psms.data.columns, use_irt=use_irt, use_iim=use_iim
        )

        _logger.debug("Using column semantics: %s", col_semantics)
        _logger.debug("Additional semantic tags: %s", semantics)

        dataset_type = (
            _RadiantIonMobilitySpectraDataset
            if "ion_mobility_column" in col_semantics
            else _RadiantSpectraDataset
        )
        pass_thru_dset = dataset_type(
            psms.data.withColumn(
                "peaklist", parse_peaklist(psms.data.columns)
            ),
            target_column=psms.target_column,
            score_columns=psms.score_columns,
            protein_delim=psms.protein_delim,
            **col_semantics,
            semantics=semantics,
        )
        if all(
            c in pass_thru_dset.data.columns for c in pass_thru_dset.columns
        ):
            _logger.info("Using pass-through spectra from Radiant")
            pass_thru_dset._is_passthrough = True
            return pass_thru_dset

    assert (
        "filename" in psms.data.columns
    ), "Did not find `filename` column for reading Radiant spectra!"

    location = (
        psms.data.select(_col("filename").alias("__location"))
        .dropDuplicates()
        .toPandas()["__location"]
        .values
    )

    _logger.info(
        f"Reading Radiant spectra from {len(location)} location(s): {location[:3]}{'…' if len(location) > 3 else ''}"
    )

    return _cast(
        _SpectraDataset,
        read_radiant_features(
            location,
            spark=psms.data.sparkSession,
            read_spectra=True,
            use_irt=use_irt,
            use_iim=use_iim,
            **kwargs,
        ),
    )

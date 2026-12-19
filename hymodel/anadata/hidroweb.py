# ImportCSV - Reader for HidroWeb CSV exports

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .standardize import (
    HIDROWEB_MISSING,
    detect_sep,
    find_column,
    find_header_row,
    normalize_columns,
    to_datetime,
    to_float,
    try_read_csv,
)

__all__ = ["ImportCSV", "read_csv_hidroweb"]


class ImportCSV:
    """Read a HidroWeb CSV export into a standardized pandas Series.

    The output is a ``pandas.Series`` with a daily ``DatetimeIndex``,
    float values, and ``NaN`` where the source had missing values.
    No interpolation or gap filling is performed: that is left to the
    caller, because it is a hydrological decision, not a reading one.

    Parameters
    ----------
    kind : {'vazao', 'cota', 'chuva'}, default 'vazao'
        Which variable to extract from the CSV.
    station : str or int, optional
        Station code to keep. If the CSV contains more than one station
        and ``station`` is None, a ``ValueError`` is raised.
    sep : str, optional
        Column separator. If None, it is detected automatically.
    decimal : str, optional
        Decimal separator. If None, it is detected automatically.
    encoding : str, optional
        File encoding. If None, tries 'utf-8' then 'latin-1'.
    missing_values : list, optional
        Values to interpret as missing. Defaults to HIDROWEB_MISSING.
    dayfirst : bool, default True
        Interpret dates as dd/mm/yyyy.
    name : str, optional
        Name of the returned Series. Defaults to the kind name.
    """

    def __init__(
        self,
        kind: str = "vazao",
        station: Optional[str] = None,
        sep: Optional[str] = None,
        decimal: Optional[str] = None,
        encoding: Optional[str] = None,
        missing_values: Optional[list] = None,
        dayfirst: bool = True,
        name: Optional[str] = None,
        consistency: Optional[int] = None,
    ):
        kind = kind.lower()
        if kind not in ("vazao", "cota", "chuva"):
            raise ValueError(
                f"kind='{kind}' is not supported. "
                "Choose 'vazao', 'cota' or 'chuva'."
            )

        self.kind = kind
        self.station = str(station) if station is not None else None
        self.sep = sep
        self.decimal = decimal
        self.encoding = encoding
        self.missing_values = (
            missing_values if missing_values is not None
            else HIDROWEB_MISSING
        )
        self.dayfirst = dayfirst
        self.name = name or kind.capitalize()
        self.consistency = consistency  # None = best available per day

    def _decimal_for(self, series) -> str:
        """User's decimal if given; otherwise ',' only if values use it."""
        if self.decimal:
            return self.decimal
        sample = series.astype(str).head(2000)
        return "," if sample.str.contains(",", regex=False).any() else "."

    # ------------------------------------------------------------------
    # Public API
    def read(self, path) -> pd.Series:
        """Read the CSV at ``path`` and return a standardized Series."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # 1. Detect separator if not given
        sep = self.sep
        if sep is None:
            # Detection needs an encoding; try utf-8 first, fall back
            enc_for_detect = self.encoding or "utf-8"
            try:
                sep = detect_sep(path, encoding=enc_for_detect)
            except UnicodeDecodeError:
                sep = detect_sep(path, encoding="latin-1")

        # 1b. Skip the free-text preamble of HidroWeb exports
        try:
            skip = find_header_row(path, encoding=self.encoding or "utf-8")
        except UnicodeDecodeError:
            skip = find_header_row(path, encoding="latin-1")

        # 2. Read the CSV
        df, used_encoding, used_sep, used_decimal = try_read_csv(
            path,
            sep=sep,
            decimal=self.decimal,
            encoding=self.encoding,
            dtype=str,          # read as text, convert later
            keep_default_na=False,
            skiprows=skip,
        )

        if df.empty:
            raise ValueError(f"CSV at {path} is empty.")

        # 3. Normalize column names and locate the ones we need
        df = normalize_columns(df)

        date_col = find_column(df, "data")
        day_cols = [c for c in df.columns
                    if re.fullmatch(rf"{self.kind}\d{{2}}", c)]
        value_col = None if day_cols else find_column(df, self.kind)
        station_col = None
        try:
            station_col = find_column(df, "estacao")
        except KeyError:
            # No station column: assume single-station file
            pass

        # 4. Handle multiple stations
        if station_col is not None:
            unique_stations = df[station_col].dropna().unique()
            if len(unique_stations) > 1:
                if self.station is None:
                    raise ValueError(
                        f"The CSV contains {len(unique_stations)} stations "
                        f"({list(unique_stations)[:5]}...). "
                        "Pass station=<code> to select one, or filter "
                        "the DataFrame yourself before calling read()."
                    )
                df = df[df[station_col].astype(str) == self.station]
                if df.empty:
                    raise ValueError(
                        f"Station '{self.station}' not found in the CSV."
                    )

        # 4b. Wide format (one row per month, columns Vazao01..Vazao31)
        if day_cols:
            return self._read_wide(df, date_col, day_cols, path)

        # 5. Convert date and value columns
        dates = to_datetime(df[date_col], dayfirst=self.dayfirst)
        values = to_float(df[value_col], missing_values=self.missing_values,
                          decimal=self._decimal_for(df[value_col]))

        # 6. Build the Series, drop rows without a valid date
        mask = dates.notna()
        series = pd.Series(
            values[mask].values,
            index=pd.DatetimeIndex(dates[mask].values),
            name=self.name,
        )
        series = series.sort_index()

        # 7. Drop duplicated dates (keep first, warn if any)
        if series.index.has_duplicates:
            n_dup = int(series.index.duplicated().sum())
            import warnings
            warnings.warn(
                f"{n_dup} duplicated date(s) found in {path.name}; "
                "keeping the first occurrence of each date."
            )
            series = series[~series.index.duplicated(keep="first")]

        return series

    # ------------------------------------------------------------------
    def _read_wide(self, df, date_col, day_cols, path) -> pd.Series:
        """Melt the HidroWeb monthly layout into a daily Series."""
        import warnings

        if "nivelconsistencia" in df.columns:
            lvl = pd.to_numeric(df["nivelconsistencia"], errors="coerce")
            if self.consistency is not None:
                df = df[lvl == self.consistency]
                lvl = lvl[df.index]
                if df.empty:
                    raise ValueError(
                        f"No rows with NivelConsistencia={self.consistency}."
                    )
        else:
            lvl = pd.Series(0, index=df.index)

        month_start = to_datetime(df[date_col], dayfirst=self.dayfirst)
        month_start = month_start.dt.to_period("M").dt.to_timestamp()

        parts = []
        for col in day_cols:
            day = int(col[-2:])
            dates = month_start + pd.to_timedelta(day - 1, unit="D")
            valid = month_start.notna() & (dates.dt.month == month_start.dt.month)
            vals = to_float(df[col], missing_values=self.missing_values,
                            decimal=self._decimal_for(df[col]))
            part = pd.DataFrame({"date": dates[valid], "v": vals[valid],
                                 "lvl": lvl[valid]})
            parts.append(part)
        long = pd.concat(parts, ignore_index=True).dropna(subset=["v"])
        if long.empty:
            raise ValueError(
                f"No valid numeric values found in {path.name}. "
                "Check the 'decimal' argument (HidroWeb usually uses ',') "
                "and the 'kind' of variable requested."
            )

        # best consistency level wins when the same day appears twice
        long = long.sort_values(["date", "lvl"], ascending=[True, False])
        n_dup = int(long["date"].duplicated().sum())
        if n_dup and self.consistency is not None:
            warnings.warn(f"{n_dup} duplicated date(s) in {path.name}; "
                          "keeping the first occurrence.")
        long = long.drop_duplicates("date", keep="first")

        series = pd.Series(long["v"].values,
                           index=pd.DatetimeIndex(long["date"].values),
                           name=self.name).sort_index()
        # full daily calendar so gaps are explicit NaN, not missing rows
        full = pd.date_range(series.index.min(), series.index.max(), freq="D")
        return series.reindex(full).rename(self.name)


# ----------------------------------------------------------------------
# Convenience function
def read_csv_hidroweb(
    path,
    kind: str = "vazao",
    station: Optional[str] = None,
    **kwargs,
) -> pd.Series:
    """Read a HidroWeb CSV and return a standardized daily Series.

    Shortcut for ``ImportCSV(...).read(path)``. See ``ImportCSV`` for
    the full list of options.
    """
    return ImportCSV(kind=kind, station=station, **kwargs).read(path)
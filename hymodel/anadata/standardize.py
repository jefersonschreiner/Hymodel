# Standardization helpers for external hydrological data sources

import re
import unicodedata

import numpy as np
import pandas as pd

# Default list of values that mean "missing" in HidroWeb CSVs
# Important: 0 is NOT in this list. Zero flow is a valid measurement
HIDROWEB_MISSING = [
    -999, -9999, -999.0, -9999.0,
    "", " ", "NaN", "nan", "null", "NULL",
]

# Column-name aliases, normalized (lowercase, no accents, no spaces)
COLUMN_ALIASES = {
    "data":  ["data", "date", "dt"],
    "vazao": ["vazao", "vazaom3s", "q", "vazaom3s", "vazaom3s"],
    "cota":  ["cota", "nivel", "h", "cotam"],
    "chuva": ["chuva", "precipitacao", "p", "chuvamm"],
    "estacao": ["estacao", "codigo", "estacaocodigo"],
}

def normalize_name(name: str) -> str:
    """Lowercase, strip accents and non-alphanumeric chars."""
    name = str(name).strip().lower()
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = re.sub(r"[^a-z0-9]", "", name)
    return name

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with normalized column names"""
    df = df.copy()
    df.columns = [normalize_name(c) for c in df.columns]
    return df

def find_column(df: pd.DataFrame, kind: str) -> str:
    """Find the column in df that matches the given kind.

    kind: 'data', 'vazao', 'cota', 'chuva', 'estacao'.
    Raises KeyError if no match is found.
    """

    if kind not in COLUMN_ALIASES:
        raise KeyError(f"Unknown column kind: '{kind}'.")

    normalized_cols = {normalize_name(c): c for c in df.columns}
    for alias in COLUMN_ALIASES[kind]:
        if alias in normalized_cols:
            return normalized_cols[alias]

    raise KeyError(
        f"Could not find a column for kind='{kind}'. "
        f"Available columns: {list(df.columns)}"
    )

def try_read_csv(path, sep=None, decimal=None, encoding=None, **kwargs):
    """Try to read a CSV, falling back to latin-1 if utf-8 fails.

    Returns (df, used_encoding, used_sep, used_decimal).
    """
    encodings = [encoding] if encoding else ["utf-8", "latin-1"]
    last_err = None

    for enc in encodings:
        try:
            df = pd.read_csv(
                path, sep=sep, decimal=decimal or ".",
                encoding=enc, **kwargs
            )
            return df, enc, sep, decimal
        except UnicodeDecodeError as e:
            last_err = e
            continue
        except Exception as e:
            # Non-encoding error: no point trying other encodings
            raise

    raise UnicodeDecodeError(
        "utf-8", b"", 0, 1,
        f"Could not decode {path} with utf-8 or latin-1. "
        f"Last error: {last_err}"
    )

def detect_sep(path, encoding="utf-8", sample_size=4096) -> str:
    """Guess the separator by counting candidates in a sample."""
    with open(path, "r", encoding=encoding, errors="replace") as f:
        sample = f.read(sample_size)

    candidates = {";": sample.count(";"),
                  ",": sample.count(","),
                  "\t": sample.count("\t")}
    best = max(candidates, key=candidates.get)
    if candidates[best] == 0:
        return ","
    return best

def to_float(series: pd.Series, missing_values=None,
             decimal: str = ",") -> pd.Series:
    """Convert a column to float, mapping missing-value codes to NaN."""
    if missing_values is None:
        missing_values = HIDROWEB_MISSING

    s = series.copy()
    # Replace string missing values
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.strip()
        for mv in missing_values:
            if isinstance(mv, str):
                s = s.replace(mv, np.nan)
        if decimal != ".":
            # "1.234,56" -> thousands "." dropped, decimal "," -> "."
            s = s.str.replace(".", "", regex=False) if s.str.contains(
                r"\.\d{3},", regex=True).any() else s
            s = s.str.replace(decimal, ".", regex=False)

    s = pd.to_numeric(s, errors="coerce")
    # Replace numeric missing values
    for mv in missing_values:
        if isinstance(mv, (int, float)) and not isinstance(mv, bool):
            s = s.replace(mv, np.nan)

    return s.astype(float)

def to_datetime(series: pd.Series, dayfirst: bool = True) -> pd.Series:
    """Convert a column to datetime, assuming dd/mm/yyyy by default."""
    return pd.to_datetime(series, dayfirst=dayfirst, errors="coerce")

def find_header_row(path, encoding="utf-8", max_lines=200) -> int:
    """Return the 0-based line index of the real header row.

    HidroWeb exports start with a block of free-text lines (agency name,
    legends, query restrictions). The header is the first line that has
    several separators and contains a 'Data' column.
    """
    with open(path, "r", encoding=encoding, errors="replace") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            parts = re.split(r"[;,\t]", line)
            names = [normalize_name(x) for x in parts]
            if len(parts) >= 3 and "data" in names:
                return i
    return 0

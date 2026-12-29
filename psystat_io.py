"""
psystat_io.py - data and file functions of PsyStat that do not need the user interface.

    parse_number(text)                      -> int / float / None for one typed or pasted cell
    parse_clipboard(text)                   -> rows of cells copied from Excel / Google Sheets
    assign_block(df, row, col, block)       -> (new DataFrame, columns that stopped being numeric)
    recode_labels(text)                     -> {code: label} from a "1=Low, 2=High" string
    read_spss(path)                         -> SPSS data as numeric codes, plus its labels and measurement levels
    save_project(path, project) / load_project(path)
"""
import csv
import io
import json
import math
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "."}


# ─────────────────────────────────────────────────────────────────────────────
# Cells
# ─────────────────────────────────────────────────────────────────────────────
def is_missing(value):
    """True for None, NaN, pd.NA and NaT."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_number(raw):
    """int / float for a numeric string, else None. Accepts a decimal comma ('1,5') and scientific notation."""
    s = str(raw).strip().replace(" ", "")
    if "_" in s:                                 # Python would read '1_000' as 1000
        return None
    if s.count(",") == 1 and "." not in s and len(s.split(",")[1]) != 3:
        s = s.replace(",", ".")                  # '1,5' -> 1.5   ('1,000' is left alone: ambiguous)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_cell(raw):
    """A pasted cell: NaN for a missing-value marker, a number where possible, otherwise the stripped text."""
    s = str(raw).strip()
    if s.lower() in MISSING_TOKENS:
        return np.nan
    num = parse_number(s)
    return s if num is None else num


def cell_text(value):
    """Text shown for a stored value: '' when missing, whole numbers without '.0'."""
    if is_missing(value):
        return ""
    if isinstance(value, (float, np.floating)) and float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


def parse_clipboard(text):
    """Rows of cells from tab-separated clipboard text. Empty leading cells and rows keep their place, and cells that
    Excel wrote in quotation marks because they contain a tab or a line break stay in one piece."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.endswith("\n"):
        text = text[:-1]                         # Excel ends the block with one line break
    quoting = csv.QUOTE_NONE if text.count('"') % 2 else csv.QUOTE_MINIMAL     # a stray " must not swallow the rest
    return [row or [""] for row in csv.reader(io.StringIO(text), delimiter="\t", quoting=quoting)]


def assign_block(df, row, col, block):
    """Write a rectangular block of parsed values at (row, col). The block must fit inside df.

    Whole columns are rebuilt, so the write cannot stop half-way on a type error. A numeric column that receives text
    becomes a text column; its name is returned so that the caller can tell the user."""
    out = df.copy()
    became_text = []
    for j in range(max((len(r) for r in block), default=0)):
        c = col + j
        old = df.iloc[:, c]
        was_numeric = pd.api.types.is_numeric_dtype(old) and bool(old.notna().any())
        values = list(old.astype(object))
        for i, cells in enumerate(block):
            if j < len(cells):
                values[row + i] = cells[j]
        present = [v for v in values if not is_missing(v)]
        if any(isinstance(v, str) for v in present):
            if was_numeric:
                became_text.append(str(df.columns[c]))
            new = pd.Series([np.nan if is_missing(v) else cell_text(v) for v in values], index=df.index, dtype=object)
        elif all(isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) for v in present):
            new = pd.to_numeric(pd.Series([np.nan if is_missing(v) else v for v in values], index=df.index, dtype=object))
        else:
            new = pd.Series(values, index=df.index, dtype=object)
        out.isetitem(c, new)
    return out, became_text


# ─────────────────────────────────────────────────────────────────────────────
# Value labels and SPSS files
# ─────────────────────────────────────────────────────────────────────────────
def recode_labels(text):
    """{'1': 'Low', '2': 'High'} from the Variable Info text '1=Low, 2=High'. A comma inside a label is kept."""
    out, last = {}, None
    for part in str(text or "").split(","):
        if "=" in part:
            code, label = part.split("=", 1)
            last = cell_text(parse_cell(code)) or code.strip()
            out[last] = label.strip()
        elif last is not None and part.strip():
            out[last] += "," + part
    return out


def read_spss(path):
    """Read a .sav file as SPSS shows it: numeric codes stay numeric (a labelled Likert item can be analysed), and the
    variable labels, value labels and measurement levels are returned separately.

    Returns (DataFrame, var_labels, var_value_labels, var_scales). User-defined missing values become missing."""
    import pyreadstat
    df, meta = pyreadstat.read_sav(str(path))
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_float_dtype(s) and len(s) and s.notna().all() and np.isfinite(s).all() \
                and (s == s.round()).all() and (s.abs() < 2 ** 53).all():
            df[c] = s.astype("int64")            # SPSS stores every number as a double; show 1, not 1.0
    labels = {c: (meta.column_names_to_labels.get(c) or "") for c in df.columns}
    values = {c: ", ".join(f"{cell_text(k)}={v}" for k, v in (meta.variable_value_labels.get(c) or {}).items())
              for c in df.columns}
    measure = getattr(meta, "variable_measure", None) or {}
    scales = {}
    for c in df.columns:
        level = str(measure.get(c, "")).lower()
        if level in ("nominal", "ordinal"):
            scales[c] = level.capitalize()
        elif not pd.api.types.is_numeric_dtype(df[c]):
            scales[c] = "Nominal"
        else:
            scales[c] = "Interval"
    return df, labels, values, scales


# ─────────────────────────────────────────────────────────────────────────────
# Project files (.psystat)
# ─────────────────────────────────────────────────────────────────────────────
# A ZIP archive with one JSON document. JSON is used instead of pickle on purpose: opening a project that somebody else
# sent can never run code.
PROJECT_FORMAT = 1


def _plain(v):
    if is_missing(v):
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return {"float": str(v)}
    if isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _column_to_json(s):
    if isinstance(s.dtype, pd.CategoricalDtype):
        return {"dtype": "category", "categories": [_plain(v) for v in s.cat.categories], "ordered": bool(s.cat.ordered),
                "values": [int(k) for k in s.cat.codes]}
    if pd.api.types.is_datetime64_any_dtype(s):
        return {"dtype": "datetime", "values": [None if is_missing(v) else v.isoformat() for v in s]}
    return {"dtype": str(s.dtype), "values": [_plain(v) for v in s.astype(object)]}


def _column_from_json(col):
    kind, values = col["dtype"], col["values"]
    if kind == "category":
        return pd.Series(pd.Categorical.from_codes(values, categories=col["categories"], ordered=col["ordered"]))
    if kind == "datetime":
        return pd.Series(pd.to_datetime(values, format="ISO8601"))
    values = [np.nan if v is None else (float(v["float"]) if isinstance(v, dict) else v) for v in values]
    s = pd.Series(values, dtype=object)
    try:
        return s.astype(kind)
    except (TypeError, ValueError):
        return s


def save_project(path, project):
    """Write a project: {'df', 'var_labels', 'var_value_labels', 'var_scales', 'results', ...}. Entries other than 'df' must
    be JSON-compatible. The file is written next to its destination and then moved, so a failed save (full disk, lost
    network drive) never destroys the previous version."""
    df = project["df"]
    doc = {k: v for k, v in project.items() if k != "df"}
    doc["format"] = PROJECT_FORMAT
    doc["n_rows"] = len(df)
    doc["columns"] = [dict(_column_to_json(df.iloc[:, j]), name=str(c)) for j, c in enumerate(df.columns)]
    fd, tmp = tempfile.mkstemp(prefix=".psystat_", dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project.json", json.dumps(doc, ensure_ascii=False, allow_nan=False))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_project(path):
    """Read a project written by save_project. Raises ValueError with a readable message for any other file."""
    try:
        with zipfile.ZipFile(path) as zf:
            doc = json.loads(zf.read("project.json").decode("utf-8"))
        version = int(doc["format"])
    except (zipfile.BadZipFile, KeyError, TypeError, ValueError) as exc:
        raise ValueError("This is not a PsyStat project, or the file is damaged.") from exc
    if version > PROJECT_FORMAT:
        raise ValueError("This project was saved by a newer version of PsyStat. Please update PsyStat to open it.")
    columns = doc.pop("columns")
    df = pd.DataFrame({j: _column_from_json(c) for j, c in enumerate(columns)}, index=range(int(doc.pop("n_rows"))))
    df.columns = [c["name"] for c in columns]
    doc["df"] = df
    return doc

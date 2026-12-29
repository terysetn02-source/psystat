"""Small helpers used by several analyses."""
import re

import numpy as np
import pandas as pd

from psystat_lib.engines.efa import _EFAResult
from psystat_lib import files as pio


def _is_text_col(series):
    """True for text columns. pandas >= 3 stores text as the 'str' dtype instead of 'object', so comparisons
    such as dtype == 'object' no longer recognise it; this helper works with both."""
    try:
        return (not pd.api.types.is_numeric_dtype(series)) and (not pd.api.types.is_datetime64_any_dtype(series)) \
            and (not pd.api.types.is_timedelta64_dtype(series))
    except Exception:
        return False


def calc_cronbach_alpha(df):
    k = df.shape[1]
    if k < 2: return np.nan
    var_items = df.var(ddof=1).sum()
    var_total = df.sum(axis=1).var(ddof=1)
    if var_total == 0 or pd.isna(var_total): return np.nan
    return (k / (k - 1)) * (1 - var_items / var_total)


def calc_mcdonalds_omega(df):
    """
    McDonald's Omega (total), computed from a single-factor model fit to the items.
    omega = (sum of standardized loadings)^2 / [(sum of loadings)^2 + sum of (1 - loadings^2)]
    This is the standard formula (McDonald, 1999; Hayes & Coutts, 2020), using a
    single common factor extracted from the item covariance matrix. Unlike alpha,
    omega does not assume tau-equivalence (equal loadings), so it tends to be a
    less biased reliability estimate when item loadings differ.
    Returns (omega, loadings_series) or (np.nan, None) if it cannot be estimated.
    """
    k = df.shape[1]
    if k < 3:
        return np.nan, None
    try:
        clean = df.dropna()
        if clean.shape[0] < k + 2:
            # Too few complete cases for factor extraction; return a reason string
            # so callers can display it rather than showing a blank/NaN to the user.
            return np.nan, f"Insufficient complete cases (N={clean.shape[0]}, need ≥ {k+2})"
        # Drop zero-variance columns — FactorAnalyzer raises LinAlgError on these
        zero_var = clean.columns[clean.std(ddof=1) <= 0].tolist()
        clean = clean.loc[:, clean.std(ddof=1) > 0]
        if clean.shape[1] < 3:
            reason = (f"Items {zero_var} have zero variance" if zero_var
                      else f"Only {clean.shape[1]} usable items (need ≥ 3) after removing zero-variance columns")
            return np.nan, reason
        # Check for perfect multicollinearity (det ≈ 0 → singular matrix → LinAlgError)
        try:
            _corr = clean.corr().values
            _det = float(np.linalg.det(_corr))
        except Exception:
            _det = 1.0   # can't check; proceed and let FactorAnalyzer raise if needed
        if abs(_det) < 1e-10:
            return np.nan, "Items are perfectly collinear (correlation matrix is singular); ω cannot be estimated"
        fa = _EFAResult(np.corrcoef(clean.to_numpy(dtype=float), rowvar=False), 1, fm='minres', rotate='none')
        loadings = fa.loadings_[:, 0]
        loadings = pd.Series(loadings, index=clean.columns)
        sum_load = loadings.sum()
        sum_err  = (1 - loadings**2).sum()
        denom    = (sum_load**2) + sum_err
        if denom <= 0:
            return np.nan, "Degenerate factor solution (all loadings near zero)"
        omega = (sum_load**2) / denom
        return float(omega), loadings
    except np.linalg.LinAlgError as _la:
        return np.nan, f"Linear algebra error during factor extraction: {_la}"
    except Exception as _e:
        return np.nan, f"ω estimation failed: {type(_e).__name__}: {_e}"


def _sorted_levels(values):
    try:
        return sorted(pd.unique(values))
    except TypeError:
        return sorted(pd.unique(values), key=lambda v: str(v))


def _q(name):
    """Quote a column name for use inside a patsy/statsmodels formula, so names with dots, spaces, hyphens, accents or a
    leading digit (e.g. 'Sepal.Length', 'Self-esteem', 'Age (years)') work."""
    return 'Q("' + str(name).replace('\\', '\\\\').replace('"', '\\"') + '")'


def _clean_term(label):
    """Turn a patsy term label such as 'C(Q("grp"), Sum):Q("age")' into a readable one: 'grp x age'."""
    t = str(label)
    t = re.sub(r'C\(Q\("((?:[^"\\]|\\.)*)"\)(?:, ?Sum)?\)', r'\1', t)
    t = re.sub(r'Q\("((?:[^"\\]|\\.)*)"\)', r'\1', t)
    t = re.sub(r'C\(([^,)]+)(?:, ?Sum)?\)', r'\1', t)
    return t.replace(':', ' \u00d7 ')


def _chart_name(fig):
    """Spoken name of a chart: its titles."""
    titles = [t for t in [fig.get_suptitle()] + [ax.get_title() for ax in fig.axes] if t]
    return "Chart: " + "; ".join(titles) if titles else "Chart"


def _score_answers(answers, key):
    """1 where an answer equals the key, else 0. Numbers match by value (1 = 1.0); text ignores case and outer spaces."""
    number = pio.parse_number(key)
    if number is not None and pd.api.types.is_numeric_dtype(answers):
        return (answers.astype(float) == number).astype(int)
    return (answers.map(pio.cell_text).str.strip().str.casefold() == key.casefold()).astype(int)


def _assert_variation(data, cols, min_n=3, what="the analysis"):
    """Raise a ValueError with a clear, actionable message when the analysis data cannot support the requested model:
    no complete cases, too few cases, or a numeric variable with no variation (all values identical)."""
    cols = [c for c in cols if c in data.columns]
    n = len(data)
    if n == 0:
        raise ValueError("No complete cases: every row has a missing value on at least one of the selected variables.")
    if n < min_n:
        raise ValueError(f"{what[:1].upper() + what[1:]} needs at least {min_n} complete cases; only {n} are available.")
    const = [c for c in cols if pd.api.types.is_numeric_dtype(data[c]) and data[c].nunique(dropna=True) < 2]
    if const:
        raise ValueError(f"The variable(s) {', '.join(map(str, const))} have no variation (every analysed value is identical), "
                         f"so {what} cannot be estimated. Remove them from the selection.")

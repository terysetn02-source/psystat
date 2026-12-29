"""Design matrices for models with numeric and categorical predictors, and the contrasts for Type III tests."""
import re

import numpy as np
import pandas as pd


def build_design(data, predictors, categorical=(), interactions=0):
    """Return (X, column names, {term: contrast matrix}).

    Categories enter as indicators against their first level. interactions: highest order (0 or 1 = none, 2 = all pairs, ...).
    The contrasts test each term as with sum-to-zero coding (Type III): main effects are averaged over the other factor."""
    import patsy
    predictors = list(predictors)
    if not predictors:
        return np.ones((len(data), 1)), ["Intercept"], {}
    alias, frame, levels = {}, {}, {}
    for k, name in enumerate(predictors):
        a = f"_v{k}_"
        alias[a] = str(name)
        if name in categorical:
            col = data[name]
            cats = list(col.cat.categories) if isinstance(col.dtype, pd.CategoricalDtype) else sorted(col.unique(), key=lambda v: (isinstance(v, str), v))
            if len(cats) < 2:
                raise ValueError(f"'{name}' has only one category in the analysed data, so it cannot be a predictor.")
            levels[a] = [str(int(c)) if isinstance(c, (float, np.floating)) and float(c).is_integer() else str(c) for c in cats]
            frame[a] = pd.Categorical([cats.index(v) for v in col], categories=range(len(cats)))
        else:
            frame[a] = data[name].to_numpy(float)
    frame = pd.DataFrame(frame)

    def formula(coding):
        parts = [f"C({a}, {coding})" if a in levels else a for a in alias]
        joined = " + ".join(parts)
        return f"({joined})**{min(interactions, len(parts))}" if interactions > 1 and len(parts) > 1 else joined
    X, S = patsy.dmatrix(formula("Treatment"), frame), patsy.dmatrix(formula("Sum"), frame)

    def label(text):
        def one(m):
            a, lev = m.group(1), m.group(2)
            return alias[a] + (f" [{levels[a][int(lev)]}]" if lev else "")
        return " × ".join(re.sub(r"^(?:C\()?(_v\d+_)(?:, \w+\))?(?:\[T\.(\d+)\])?$", one, part) for part in text.split(":"))
    names = [label(c) for c in X.design_info.column_names]
    X, sum_info, S = np.asarray(X, float), S.design_info, np.asarray(S, float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("The predictors are linearly dependent: one repeats the information in the others, or a combination of categories "
                         "has no cases. Remove a predictor or the interactions.")
    back = np.linalg.pinv(np.linalg.lstsq(X, S, rcond=None)[0])
    terms = {label(t): back[sl] for t, sl in sum_info.term_name_slices.items() if t != "Intercept"}
    return X, names, terms

import io
import sys
import os
import re

# Built-in resource loader — resolves paths to bundled docs and datasets
# whether running from source or as a frozen PyInstaller / Nuitka bundle.
try:
    from resources import resource_path
except ImportError:
    def resource_path(relative_path: str) -> str:
        """Fallback: resolve relative to this file's directory."""
        base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, relative_path.replace("/", os.sep))

import pandas as pd
import numpy as np
import scipy.stats as stats

import psystat_io as pio
import psystat_report as report

APP_VERSION = "2.0.0"


def _is_text_col(series):
    """True for text columns. pandas >= 3 stores text as the 'str' dtype instead of 'object', so comparisons
    such as dtype == 'object' no longer recognise it; this helper works with both."""
    try:
        return (not pd.api.types.is_numeric_dtype(series)) and (not pd.api.types.is_datetime64_any_dtype(series)) \
            and (not pd.api.types.is_timedelta64_dtype(series))
    except Exception:
        return False
# statsmodels submodules deferred — loaded on first analysis run (saves ~1.5s startup)
sm = None; smf = None
ExponentialSmoothing = None
het_breuschpagan = None; variance_inflation_factor = None; durbin_watson = None
AnovaRM = None; MANOVA = None  # loaded lazily
# pingouin deferred — loaded only when Bayesian analysis is run (~0.6s saving)
PINGOUIN_AVAILABLE = None  # None = unchecked

def _get_pingouin():
    """Return pingouin module, loading it on first call.

    Implemented via the _lazy() cache so the module is only imported once
    and the result is shared across all callers.
    """
    global PINGOUIN_AVAILABLE
    mod = _lazy('pingouin')
    PINGOUIN_AVAILABLE = mod is not None
    return mod

import importlib.util as _ilu
try:
    PRINCE_AVAILABLE = _ilu.find_spec("prince") is not None
except Exception:
    PRINCE_AVAILABLE = False
prince = None  # prince lazy-loaded on first CATPCA use
pairwise_tukeyhsd = None  # lazy
multipletests = None      # lazy
# OrderedModel and all statsmodels submodules loaded lazily on first use
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import *

_UI_FONT_FAMILIES = ["Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"]
_MONO_FONT_FAMILIES = ["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"]


def _ui_font(size=10, weight=None):
    """Cross-platform UI font: Segoe UI on Windows, the system font on macOS, DejaVu Sans on Linux."""
    f = QFont()
    f.setFamilies(_UI_FONT_FAMILIES)
    f.setPointSize(size)
    if weight is not None:
        f.setWeight(weight)
    return f


def _mono_font(size=12):
    """Cross-platform monospace font (Consolas / Menlo / DejaVu Sans Mono)."""
    f = QFont()
    f.setFamilies(_MONO_FONT_FAMILIES)
    f.setPointSize(size)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f


import warnings
from datetime import datetime

# --- CRITICAL FIX: Sklearn Incompatibility Patch ---
# Defined as a callable so it can be applied at first use rather than at startup.

# ══════════════════════════════════════════════════════════════════════════════
# PERFORMANCE: Lazy import registry — heavy libraries loaded on first use only.
# Startup time drops from ~10s to ~1.5s by deferring statsmodels, semopy,
# pingouin, and pymc until the user first runs an analysis that needs them.
# ══════════════════════════════════════════════════════════════════════════════
_lazy_cache = {}

def _lazy(module_name, attr=None, pkg=None):
    """Import module_name on first call, cache and return it (or its attr).

    NOTE: This generic loader is defined for future consolidation of the
    per-module _lazy_load_*() functions below. It is intentionally NOT used
    yet for statsmodels because that loader must assign ~10 separate globals
    in one atomic step (all succeed or all stay None), which this helper
    cannot express cleanly. It IS used as the implementation of _get_pingouin
    as of this revision, and is the target pattern for future refactoring.
    """
    key = module_name
    if key not in _lazy_cache:
        import importlib
        try:
            _lazy_cache[key] = importlib.import_module(pkg or module_name)
        except ImportError:
            _lazy_cache[key] = None
    mod = _lazy_cache[key]
    if attr and mod is not None:
        return getattr(mod, attr, None)
    return mod


warnings.filterwarnings('ignore')
_sklearn_patched = False
_patched_check_array = None   # module-level so _lazy_load_fa can reference it

def _apply_sklearn_patch():
    """Apply the sklearn check_array compatibility shim (sklearn 1.6+ renamed
    force_all_finite → ensure_all_finite).  Safe to call multiple times.
    Stores the patched function at module level so it can be injected into
    any library that imported check_array before the patch ran.

    Approach: introspect the live signature so the shim works regardless of
    which sklearn version is installed, rather than hardcoding version numbers.
    If sklearn is absent, changes its API in a future version, or removes
    check_array entirely, this exits silently — factor_analyzer will either
    work natively or raise its own error at call time.
    NOTE: If factor_analyzer ≥ 0.13 is installed it handles compatibility
    itself and this patch becomes a harmless no-op.
    """
    global _sklearn_patched, _patched_check_array
    if _sklearn_patched:
        return
    try:
        import sklearn.utils.validation as skval
        import inspect

        # Guard: if sklearn removed check_array entirely in a future version,
        # AttributeError is now caught (previously only ImportError was caught).
        _original_check_array = getattr(skval, 'check_array', None)
        if _original_check_array is None:
            _sklearn_patched = True   # nothing to patch; mark done
            return

        _check_array_sig = inspect.signature(_original_check_array)
        _has_ensure = 'ensure_all_finite' in _check_array_sig.parameters
        _has_force  = 'force_all_finite'  in _check_array_sig.parameters

        # If both or neither parameter exist (future API change), skip patching
        if _has_ensure == _has_force:
            _sklearn_patched = True
            return

        def _compat_check_array(*args, **kwargs):
            if 'force_all_finite' in kwargs and _has_ensure:
                kwargs['ensure_all_finite'] = kwargs.pop('force_all_finite')
            elif 'ensure_all_finite' in kwargs and _has_force:
                kwargs['force_all_finite'] = kwargs.pop('ensure_all_finite')
            return _original_check_array(*args, **kwargs)

        try:
            skval.check_array = _compat_check_array
        except (AttributeError, TypeError):
            # Module may be read-only in some frozen environments; harmless to skip
            pass
        _patched_check_array = _compat_check_array   # store at module level
        _sklearn_patched = True
    except Exception:
        # Broad catch: ImportError, AttributeError, RuntimeError from frozen builds, etc.
        _sklearn_patched = True  # mark done so we don't retry on every analysis call

# --- Scientific Dependencies: availability flags only (heavy libs loaded lazily) ---
# Probe each library with a minimal import to set the flag without executing the
# full module-level initialisation cost.  The actual classes/functions are imported
# on first use inside each run_* method, guarded by a wait cursor.

def _probe(name):
    """True if the package can be found (without importing it)."""
    try:
        return _ilu.find_spec(name) is not None
    except Exception:
        return False


FA_AVAILABLE = _probe("factor_analyzer")
SEM_AVAILABLE = _probe("semopy")
NX_AVAILABLE = _probe("networkx")
SKLEARN_AVAILABLE = _probe("sklearn")

# Module-level placeholders — populated on first use by _lazy_load_* helpers below.
FactorAnalyzer = None
calculate_kmo = None
calculate_bartlett_sphericity = None
Model = None
ModelMeans = None
calc_stats = None
nx = None
KMeans = None
AgglomerativeClustering = None
GaussianMixture = None
PCA = None
Ridge = None
Lasso = None
OrdinalEncoder = None
StandardScaler = None

def _lazy_load_fa():
    """Load factor_analyzer on first use and apply the sklearn patch."""
    global FactorAnalyzer, calculate_kmo, calculate_bartlett_sphericity
    if FactorAnalyzer is not None:
        return True
    try:
        _apply_sklearn_patch()
        from factor_analyzer import FactorAnalyzer as _FA
        from factor_analyzer.factor_analyzer import (
            calculate_kmo as _kmo,
            calculate_bartlett_sphericity as _bart,
        )
        import factor_analyzer.factor_analyzer as _fafa
        import factor_analyzer.utils as _fautils
        # Inject the patched check_array into every factor_analyzer submodule
        # that imported it at load time (module-level 'from sklearn... import check_array'
        # creates a local reference that is NOT affected by patching skval after the fact).
        if _patched_check_array is not None:
            import factor_analyzer.factor_analyzer as _fafa
            import factor_analyzer.utils as _fautils
            for _mod in [_fafa, _fautils]:
                if hasattr(_mod, 'check_array'):
                    _mod.check_array = _patched_check_array
            # Also patch any other fa submodules that might use check_array
            try:
                import factor_analyzer.rotator as _farot
                if hasattr(_farot, 'check_array'):
                    _farot.check_array = _patched_check_array
            except ImportError:
                pass
        FactorAnalyzer = _FA
        calculate_kmo = _kmo
        calculate_bartlett_sphericity = _bart
        return True
    except Exception:
        return False

def _lazy_load_sem():
    """Load semopy on first use."""
    global Model, ModelMeans, calc_stats
    if Model is not None:
        return True
    try:
        from semopy import Model as _M, ModelMeans as _MM, calc_stats as _cs
        Model = _M; ModelMeans = _MM; calc_stats = _cs
        return True
    except Exception:
        return False

def _lazy_load_nx():
    """Load networkx on first use."""
    global nx
    if nx is not None:
        return True
    try:
        import networkx as _nx
        nx = _nx
        return True
    except Exception:
        return False

def _lazy_load_power():
    """Deferred import of statsmodels power analysis classes.

    Called by run_power() on first use. Importing statsmodels.stats.power at
    module level triggers the full statsmodels initialisation (~8-10 s) which
    defeats the lazy-loader strategy. These classes are only needed when the
    user opens the Power Analysis module, so we defer them here.
    """
    global TTestIndPower, TTestPower, FTestAnovaPower, NormalIndPower, GofChisquarePower
    if TTestIndPower is not None:
        return True   # already loaded
    try:
        from statsmodels.stats.power import (
            TTestIndPower   as _TIP,
            TTestPower      as _TP,
            FTestAnovaPower as _FAP,
            NormalIndPower  as _NIP,
            GofChisquarePower as _GCP,
        )
        TTestIndPower    = _TIP
        TTestPower       = _TP
        FTestAnovaPower  = _FAP
        NormalIndPower   = _NIP
        GofChisquarePower = _GCP
        return True
    except ImportError:
        return False


def _lazy_load_statsmodels():
    """Load statsmodels submodules on first use — saves ~1.5s at startup."""
    global sm, smf, ExponentialSmoothing, het_breuschpagan, variance_inflation_factor
    global durbin_watson, AnovaRM, MANOVA, pairwise_tukeyhsd, multipletests
    if sm is not None:
        return True
    try:
        import statsmodels.api as _sm
        import statsmodels.formula.api as _smf
        from statsmodels.tsa.holtwinters import ExponentialSmoothing as _ES
        from statsmodels.stats.diagnostic import het_breuschpagan as _hbp
        from statsmodels.stats.outliers_influence import variance_inflation_factor as _vif
        from statsmodels.stats.stattools import durbin_watson as _dw
        from statsmodels.stats.anova import AnovaRM as _ARM
        from statsmodels.multivariate.manova import MANOVA as _MANOVA
        from statsmodels.stats.multicomp import pairwise_tukeyhsd as _pth
        from statsmodels.stats.multitest import multipletests as _mpt
        sm = _sm; smf = _smf; ExponentialSmoothing = _ES
        het_breuschpagan = _hbp; variance_inflation_factor = _vif; durbin_watson = _dw
        AnovaRM = _ARM; MANOVA = _MANOVA; pairwise_tukeyhsd = _pth; multipletests = _mpt
        return True
    except Exception as e:
        return False

def _lazy_load_prince():
    """Load prince on first CATPCA use."""
    global prince
    if prince is not None:
        return True
    try:
        import prince as _pr
        prince = _pr
        return True
    except Exception:
        return False

def _lazy_load_sklearn():
    """Load sklearn on first use and apply the compatibility patch."""
    global KMeans, AgglomerativeClustering, GaussianMixture, PCA, Ridge, Lasso, OrdinalEncoder, StandardScaler
    if KMeans is not None:
        return True
    try:
        _apply_sklearn_patch()
        from sklearn.cluster import KMeans as _KM, AgglomerativeClustering as _AC
        from sklearn.mixture import GaussianMixture as _GM
        from sklearn.decomposition import PCA as _PCA
        from sklearn.linear_model import Ridge as _R, Lasso as _L
        from sklearn.preprocessing import OrdinalEncoder as _OE, StandardScaler as _SS
        KMeans = _KM; AgglomerativeClustering = _AC; GaussianMixture = _GM
        PCA = _PCA; Ridge = _R; Lasso = _L; OrdinalEncoder = _OE; StandardScaler = _SS
        return True
    except Exception:
        return False

try:
    import matplotlib
    matplotlib.use('QtAgg')
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Power analysis classes — declared as None at module level and imported
# lazily inside _lazy_load_power() which is called by run_power() on first use.
# Previously this was a module-level import that silently defeated the entire
# lazy-loading system: importing statsmodels.stats.power at startup triggers
# the full statsmodels initialisation (~10 s), erasing the 1.5 s startup time
# the _lazy_load_statsmodels() mechanism was designed to achieve.
TTestIndPower = TTestPower = FTestAnovaPower = NormalIndPower = GofChisquarePower = None

# PsyStat app icon embedded as base64 PNG -- a statistics-themed emblem (normal
# distribution curve with a centre line) rendered on a dark professional background.
# Embedded directly so the app has no external icon-file dependency.
PSYSTAT_ICON_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAIJElEQVR4nOVbS28b1xX+OENSEmck"
    "e0RJlEhRIllZLwtSRLNVqjhKbMOJE6dJACVAgKCtUXfToj+haLtol+2uKLoIAqRdFEW6qDdG0KSO"
    "WztGHDmR5FiKLCl6i6QoipT5fs10EZPi6A4pcV4ukA8QIH733sMz39x77sy5h4augWcEfItBPWkH"
    "njS+9QIYn8SXUpQJPT0X4XB4IQg8/P5pLC7+Czyf090Xg94xwGKx4oUXfocOqw1W40KJXwyZce36"
    "b5FK7enpjr4C0LQZr776RzQ3e9Bh/AxvNL5Rans/9j7mQi24du0XyOfTermkbwzw+X6K5mZPxXaO"
    "c8Pnu6qjRzoK0NTUicHB14/sNzDwGpqaHNo79Bi6CTA6+kNQFC0mhcd/5Q5RNEZHf6SXW/oIYLFY"
    "4fGcI/hCIY9CIU/wHs85NDQ06+GaPgL09l4i7n5sPwRBKDz+E08DiqLR23tJD9f0EMCAvr7LBLu5"
    "fr/0P18oEO39/a8AMGjpGAAdBLDZToNlbSIuk0kiFFwtfRYEHrmseOtjWRtsttNau6e9AG73cwS3"
    "sToDgS+/6wKC/sVjjVUbGgtggMs1QbCb618SXCjwNcG5XBMwGLR1UVPrNttpMEyLiEsl97G3u0n0"
    "fbS/g2QiKuIYpkXzZaCpAN3dZwlua2MOxOZfantAcE7n99V2SwRNBejs/C7Bba2TF1nE9sY8wTmd"
    "31PVp8PQTACGaQPHuURcNpNEOLxRccxeeBPZTFLEcZwbLNumhYsANBSgs9NHcDuBZUCo/PIpCDyC"
    "gSWCdzqfVtW3cmgmgMNBTv+gn7y4wwhsPyS4zs4xVXySgiYCGAw0HA4vwUvdXaKPfwmCwIs4u30U"
    "NG1Wzb9yaCJAW9sAzGZWxEUjAaRTsSPHZjNJ7IW3RJzRWIf29hFVfSxCEwGkor/Uk14lBCWWgVa7"
    "gSYCOBxSAfDo6V9EQEIsqZiiBlQXoL7+JFpb+0VcPpdBOLR+bBvRPT/S6biIO3nSicbGDlV8LIfq"
    "AjgcZwguFFwBz5OvvJUhYEdix5BaWkqhugBK1//BGFIALZaBygIYJNd/4Bj7/2EEA9LbIUWZZHsn"
    "BVUFsFp70NDAAQBcLgouF4V4LIxkIlKzrWwmicjedskOAJhMDbDZhtR0WV0BpKd/7Xe/2li1t0OV"
    "BSCdk7P+q41VOxCqJoDZzKCtbVDE8TyPUHBFts1IeAv5vPjAlOPcYJhW2TYPQzUB7PYzROo7EY+g"
    "UJB/4isIPOKxMMGrOQtUE+CwU9GogIV5+dO/iK/mFhCNil+h1dwONRXgi6lPFdv9/O4dCQG8MBjo"
    "CiNqgyoCcJyLWJfJRBSxRyHFttPpOKIRv4gzm1nYbIMVRtQGVQSQyticPLGP8WfJh6JaMf6sD81c"
    "guAdDnW2Q1UEkMr+5rJRMIxFsW2GsSCf2yd4p1OdOKBYAIulBW1tAyIun89KRm+5SCaiyOXER2dW"
    "6ylVTpAVC9DdPU5wO4Fl8Dwv0VseBEGQPDnq6lJ+ZqCCAOT0394k8/tKIZUk8XieV2xXkQB1dU3o"
    "6BDn6ni+AP/WQoUR8rG9MU/kFNrbR1Bfzymyq6hO0ON5HhQlNrG7s4ZcNoXZ6TlFjhVRtJPNJhEK"
    "rsDW0VNqoygabvcE5uf/Kdu+ohnQ03OR4IqFD8HALoKBXSXmCTvlRRVFKF0GsgVobLQTLz+FQr7q"
    "2Z9SbG/Mgz9UU9TePqyoqky2AL29LxJcYGuhtF1dvDSBi5fI2oBaUW4nl0tL5gj6+l6WbV+WADRt"
    "kqz7WV+dke3IcbGyfI/gTp16kYhFx4UsAdzu50qpryLSqZjkVqU2gv5FpJLiJ8OGBk52OY0MAQwY"
    "GnqTYL9e+uxQ3Y82EAQeq8ufE/zw8FuQU1VWswDd3c/Aau0RcXwhj5WlqZq/XC5WlqeIYNjc7EFX"
    "V+3H6DUJYDBQ8Hp/TPAba7PIHDrJ0RLpVAxrK9ME7/NdrbmoqqbIMTj4OlHtzfMFfPXgJtH3k1vq"
    "zIhKdh7O34LL44WBOrhgjnOjv/8HNT0YHVsulm2H13uF4NdXZ5CIk3n/RDyJRDxJ8LWikp1EfA9r"
    "q9ME7/NdrekM8VgC0LQJFy78GmYzI+JzuTTmZj+SHMOwFjCsCvmAKnYezHyIXC4j4sxmBufO/RI0"
    "XXcs+0cKQFEmXLjwG7S09BJtc7MfVSx6GD/rw/hZFTJCVexk0nHM379B8K2t/Th//leg6aOP0aoK"
    "wLI2XL78B8mUV2hnFcuLd4/8Aq2x9PAOdoJSuYKn8dJLvwfLtlcdLykAx7kxNvYzTE6+SzzvA99E"
    "4bu3/1614ks3CAKm7vxDcibabKcxOfkOxsZ+Do5zSw4v7QI0bcLw8Fvo63uFKG8tRzabwic3/6rr"
    "tncU0qkYbt/8CybO/wQmc72ozWisx9DQJIaGJhGPB7GwcB2zs38r/USvNANGRt6G13ul6sVn0gnc"
    "vvEekab+f8B+JIBbH79HVJaUg2VtOHPmCp566u0SVxJAqrKjHOHQOv79wZ8Q2duq2u9JIhLexI0P"
    "/ozd0FrVfnb7QQlfaQlEIquS6z2ZeITFuXvYXF0AwKLOyBJ9pPCfD795ba0z2iXbTcY8ykOQydgi"
    "2fcoO4fBZ4FPP74Op6sf3xkYBcOeIPpEIgcHtiUBpqbeQX39CXR0jCKTiSHgn8Pm+hS2t2eI3/So"
    "gVg6AkHIl32eRiRZ/c7Vgsjcf3F/3gC7fQSdXT7YHcMwmSwIBGZw7967pX66/3S2CMZcwKmWg1z/"
    "4m49Ell1zvtqwf8AcanXGmHv0dwAAAAASUVORK5CYII="
)

def _make_psystat_qicon():
    """Decodes the embedded base64 PNG icon and returns a QIcon for the main window."""
    try:
        import base64
        raw = base64.b64decode(PSYSTAT_ICON_B64)
        pix = QPixmap()
        pix.loadFromData(raw)
        return QIcon(pix)
    except Exception:
        return QIcon()

def format_nav_label(label):
    """
    Smart two-line formatter for nav bar button labels.
    Each label is split into at most two balanced lines so the text fits
    comfortably inside the nav button without cropping or overflow.
    Hard-coded overrides are used wherever an automatic split would look odd.
    """
    overrides = {
        "Data Management":                   "Data\nManagement",
        "Data Visualization":                "Data\nVisualization",
        "Descriptives & Crosstabs":          "Descriptives\n& Crosstabs",
        "Item Analysis & CVI":               "Item Analysis\n& CVI",
        "Correlation":                       "Correlation",
        "Compare Means":                     "Compare\nMeans",
        "Analysis of Variance":              "Analysis of\nVariance",
        "Regression":                        "Regression",
        "Mediation Analysis":                "Mediation\nAnalysis",
        "Categorical PCA (CATPCA)":          "Categorical\nPCA (CATPCA)",
        "Cluster & Profile Analysis (LCA)":  "Cluster & Profile\nAnalysis (LCA)",
        "Forecasting (Time Series)":         "Forecasting\n(Time Series)",
        "Exploratory (EFA)":                 "Exploratory\n(EFA)",
        "Confirmatory (CFA)":                "Confirmatory\n(CFA)",
        "SEM (Graph & Syntax)":              "SEM\n(Graph & Syntax)",
        "Network Analysis":                  "Network\nAnalysis",
        "Power Analysis":                    "Power\nAnalysis",
    }
    if label in overrides:
        return overrides[label]
    # Fallback: split near the midpoint on a word boundary
    if len(label) <= 12:
        return label
    words = label.split()
    mid_char = len(label) // 2
    best_split, best_dist, pos = 1, float('inf'), 0
    for i, w in enumerate(words[:-1]):
        pos += len(w) + 1
        dist = abs(pos - mid_char)
        if dist < best_dist:
            best_dist = dist
            best_split = i + 1
    return ' '.join(words[:best_split]) + '\n' + ' '.join(words[best_split:])


def generate_nav_icon(kind, dark=False, size_px=48, dpi=100):
    """
    Renders a tiny matplotlib thumbnail that visually hints at what an analysis
    module does (e.g. a bell curve for Descriptives, a scatter cloud for
    Correlation), returned as a QPixmap. Used by the top navigation bar instead
    of plain text labels. Rendered once at startup and cached by the caller --
    these are not meant to be regenerated on every click.
    Returns None if matplotlib isn't available, so callers can fall back to a
    text-only button.
    """
    if not MATPLOTLIB_AVAILABLE:
        return None
    import io
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    accent = '#6FCF97' if dark else '#334155'
    accent2 = '#A7F3C5' if dark else '#EFF3F8'
    accent3 = '#FBBF24' if dark else '#F59E0B'
    fig = Figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    ax = fig.add_subplot(111)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    rng = np.random.default_rng(7)

    try:
        if kind == "Data Management":
            # Small spreadsheet grid
            for i in range(4):
                ax.axhline(i / 3, color=accent, linewidth=0.8, alpha=0.6)
                ax.axvline(i / 3, color=accent, linewidth=0.8, alpha=0.6)
        elif kind == "Data Visualization":
            x = np.linspace(0, 1, 30)
            ax.plot(x, 0.5 + 0.3 * np.sin(x * 6), color=accent, linewidth=1.8)
            ax.fill_between(x, 0, 0.5 + 0.3 * np.sin(x * 6), color=accent, alpha=0.15)
        elif "Descriptives" in kind:
            x = np.linspace(-3, 3, 100)
            y = np.exp(-x**2 / 2)
            ax.plot(x, y, color=accent, linewidth=1.8)
            ax.fill_between(x, 0, y, color=accent, alpha=0.2)
        elif "Item Analysis" in kind:
            vals = [0.8, 0.6, 0.9, 0.7]
            ax.bar(range(4), vals, color=accent, width=0.6)
            ax.axhline(0.7, color=accent3, linewidth=1, linestyle='--')
        elif kind == "Correlation":
            x = rng.normal(0, 1, 25)
            y = 0.7 * x + rng.normal(0, 0.5, 25)
            ax.scatter(x, y, color=accent, s=10, alpha=0.7)
            ax.plot([-2, 2], [-1.4, 1.4], color=accent3, linewidth=1.2)
        elif "Compare Means" in kind:
            ax.bar([0, 1], [0.4, 0.7], color=[accent, accent2], width=0.5)
            ax.plot([0, 1], [0.55, 0.85], color=accent3, linewidth=1)
        elif "Analysis of Variance" in kind:
            ax.bar([0, 1, 2], [0.4, 0.75, 0.55], color=[accent, accent2, accent3], width=0.6)
        elif kind == "Regression":
            x = rng.normal(0, 1, 25)
            y = 0.6 * x + rng.normal(0, 0.4, 25)
            ax.scatter(x, y, color=accent, s=8, alpha=0.6)
            ax.plot([-2, 2], [-1.2, 1.2], color=accent3, linewidth=1.5)
        elif "Mediation" in kind:
            pts = {'X': (0.05, 0.1), 'M': (0.5, 0.85), 'Y': (0.95, 0.1)}
            for (x1, y1), (x2, y2) in [(pts['X'], pts['M']), (pts['M'], pts['Y']), (pts['X'], pts['Y'])]:
                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            for name, (x, y) in pts.items():
                ax.scatter([x], [y], color=accent3, s=60, zorder=5)
        elif "CATPCA" in kind:
            theta = np.linspace(0, 2 * np.pi, 8)
            ax.scatter(np.cos(theta) * 0.4 + 0.5, np.sin(theta) * 0.4 + 0.5, color=accent, s=15)
            ax.annotate('', xy=(0.9, 0.5), xytext=(0.1, 0.5), arrowprops=dict(arrowstyle='->', color=accent3, lw=1.2))
        elif "Cluster" in kind or "LCA" in kind:
            c1 = rng.normal([0.3, 0.3], 0.08, (8, 2))
            c2 = rng.normal([0.7, 0.7], 0.08, (8, 2))
            ax.scatter(c1[:, 0], c1[:, 1], color=accent, s=12)
            ax.scatter(c2[:, 0], c2[:, 1], color=accent2, s=12)
        elif "Forecasting" in kind:
            x = np.linspace(0, 1, 20)
            y = 0.3 + 0.3 * x + 0.05 * np.sin(x * 20)
            ax.plot(x, y, color=accent, linewidth=1.5)
            xf = np.linspace(1, 1.3, 8)
            yf = 0.3 + 0.3 * xf
            ax.plot(xf, yf, color=accent3, linewidth=1.5, linestyle='--')
        elif "EFA" in kind:
            ax.bar(range(5), [0.9, 0.6, 0.35, 0.2, 0.1], color=accent, width=0.6)
        elif "CFA" in kind:
            pts = {'F': (0.5, 0.85), 'i1': (0.15, 0.1), 'i2': (0.5, 0.1), 'i3': (0.85, 0.1)}
            for k2 in ('i1', 'i2', 'i3'):
                ax.annotate('', xy=pts[k2], xytext=pts['F'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.1))
            ax.scatter(*pts['F'], color=accent3, s=70, zorder=5)
            for k2 in ('i1', 'i2', 'i3'):
                ax.scatter(*pts[k2], color=accent2, s=35, zorder=5, marker='s')
        elif "SEM" in kind:
            pts = {'A': (0.1, 0.7), 'B': (0.5, 0.7), 'C': (0.9, 0.3)}
            ax.annotate('', xy=pts['B'], xytext=pts['A'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            ax.annotate('', xy=pts['C'], xytext=pts['B'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            for _, (x, y) in pts.items():
                ax.scatter([x], [y], color=accent3, s=50, zorder=5)
        elif "Network" in kind:
            theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            xs, ys = np.cos(theta) * 0.35 + 0.5, np.sin(theta) * 0.35 + 0.5
            for i in range(6):
                for j in range(i + 1, 6):
                    if rng.random() > 0.55:
                        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=accent, linewidth=0.7, alpha=0.6)
            ax.scatter(xs, ys, color=accent3, s=30, zorder=5)
        elif "Power" in kind:
            x = np.linspace(0, 1, 40)
            y = 1 / (1 + np.exp(-12 * (x - 0.5)))
            ax.plot(x, y, color=accent, linewidth=1.8)
            ax.axhline(0.8, color=accent3, linewidth=1, linestyle='--')
        else:
            ax.scatter([0.5], [0.5], color=accent, s=40)

        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        fig.tight_layout(pad=0.15)

        canvas = FigureCanvasAgg(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', transparent=True, dpi=dpi)
        buf.seek(0)
        pixmap = QPixmap()
        pixmap.loadFromData(buf.read())
        return pixmap
    except Exception:
        return None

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

class VarSelectDialog(QDialog):
    def __init__(self, available_vars, selected_vars, title="Select Variables", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(550, 450)
        
        layout = QHBoxLayout(self)
        
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("Available Variables:"))
        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search...")
        self.search_bar.textChanged.connect(self.filter_available)
        left_layout.addWidget(self.search_bar)
        
        self.list_avail = QListWidget()
        self.list_avail.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        left_layout.addWidget(self.list_avail)
        layout.addLayout(left_layout)
        
        mid_layout = QVBoxLayout()
        mid_layout.addStretch()
        self.btn_add = QPushButton("►")
        self.btn_remove = QPushButton("◄")
        self.btn_add.clicked.connect(self.add_vars)
        self.btn_remove.clicked.connect(self.remove_vars)
        mid_layout.addWidget(self.btn_add)
        mid_layout.addWidget(self.btn_remove)
        mid_layout.addStretch()
        layout.addLayout(mid_layout)
        
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Selected Variables:"))
        self.list_selected = QListWidget()
        self.list_selected.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        right_layout.addWidget(self.list_selected)
        
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        right_layout.addWidget(btn_box)
        layout.addLayout(right_layout)
        
        self.all_avail = [v for v in available_vars if v not in selected_vars]
        self.list_avail.addItems(self.all_avail)
        self.list_selected.addItems(selected_vars)
        
    def filter_available(self, text):
        self.list_avail.clear()
        if text:
            filtered = [v for v in self.all_avail if text.lower() in v.lower()]
            self.list_avail.addItems(filtered)
        else:
            self.list_avail.addItems(self.all_avail)
            
    def add_vars(self):
        items = self.list_avail.selectedItems()
        for item in items:
            text = item.text()
            self.list_selected.addItem(text)
            self.all_avail.remove(text)
            self.list_avail.takeItem(self.list_avail.row(item))
            
    def remove_vars(self):
        items = self.list_selected.selectedItems()
        for item in items:
            text = item.text()
            self.all_avail.append(text)
            self.list_selected.takeItem(self.list_selected.row(item))
        self.filter_available(self.search_bar.text())
        
    def get_selected(self):
        return [self.list_selected.item(i).text() for i in range(self.list_selected.count())]

# Use a set (not a list) so window.discard(win) is O(1) and never raises
# if a window is closed more than once (e.g. via both menu and OS close button).
GLOBAL_WINDOWS = set()

# ==========================================
# TOP NAVIGATION BAR (replaces the old left sidebar)
# ==========================================
class NavTopButton(QPushButton):
    """
    A single item in the two-row top navigation bar: a real button (keyboard focus, Space/Enter, screen-reader name
    and state) whose icon and two-line text are child labels, because Qt lets a button's own icon collapse when the
    bar is made small:
        - QLabel(icon pixmap) on top  — 32×32px, reliable fixed size
        - QLabel(text) on bottom      — 28px tall to comfortably hold 2 text lines
    The icon is now smaller (32 vs 44px) and the font larger (12 vs 10px) so
    labels are readable without being cramped.
    """

    def __init__(self, index, label, icon_pixmap=None, parent=None):
        super().__init__(parent)
        self.nav_index = index
        self.setCheckable(True)
        self.setAccessibleName(label)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        # Minimum height is kept very small (1 px) so the QSplitter can drag
        # the nav panel all the way up without being blocked by a hard floor.
        # The preferred/natural height stays ~86 px (icon 34 + label 38 + padding),
        # but Qt only enforces the *minimum*, so users can freely collapse the bar.
        self.setMinimumSize(60, 1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setObjectName("NavTopButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(label)              # full label always visible on hover

        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(3)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.icon_label = QLabel()
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Use a minimum height rather than fixed so the icon can shrink when the
        # splitter is dragged up (fixed height would block further collapse).
        self.icon_label.setMinimumHeight(1)
        self.icon_label.setMaximumHeight(34)
        self.icon_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        if icon_pixmap is not None and not icon_pixmap.isNull():
            scaled = icon_pixmap.scaled(34, 34,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.icon_label.setPixmap(scaled)
        v.addWidget(self.icon_label)

        # Smart two-line label using the module-level format_nav_label()
        formatted = format_nav_label(label)
        self.text_label = QLabel(formatted)
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.text_label.setWordWrap(True)
        # Minimum height of 1 (not 38) so the label can compress when user
        # drags the splitter handle all the way to the top.
        self.text_label.setMinimumHeight(1)
        self.text_label.setStyleSheet(
            "font-size: 13px; font-weight: 500; background: transparent; "
            "line-height: 1.4; padding: 0px 2px;"
        )
        v.addWidget(self.text_label)
        for lbl in (self.icon_label, self.text_label):
            lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def sizeHint(self):
        return self.layout().sizeHint()          # QPushButton would only measure its own (empty) text

    def minimumSizeHint(self):
        return QSize(60, 1)

# ==========================================
# JASP-STYLE DRAG & DROP VARIABLE WIDGETS
# ==========================================
VAR_MIME = "application/x-psystat-variable"

class VariableBank(QListWidget):
    """
    Universal 'Available Variables' source list, placed at the top of each tab's
    control column. Items can be dragged out onto any drop-enabled QListWidget
    (upgraded via enable_drag_drop_target) or QComboBox (via enable_drag_drop_combo)
    elsewhere in the same tab. The bank always lists every column in the dataset
    (or numeric-only columns, depending on the tab) -- it does not remove an item
    once it has been "used" downstream, since multiple analyses can reuse the same
    variable simultaneously (e.g. a variable can be both a covariate and a plotted
    axis at once).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setObjectName("VarBank")

    def startDrag(self, supportedActions):
        items = self.selectedItems()
        if not items:
            return
        names = [i.text() for i in items if i.flags() & Qt.ItemFlag.ItemIsEnabled]
        if not names:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(VAR_MIME, ",".join(names).encode("utf-8"))
        mime.setText(",".join(names))
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)



# ==========================================
# INTERACTIVE SEM GRAPHICS MODULE
# ==========================================
class SEMNode(QGraphicsItem):
    def __init__(self, name, is_latent=False):
        super().__init__()
        self.name = name
        self.is_latent = is_latent
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.edges = []
        self.width = 110
        self.height = 65 if not is_latent else 85

    def boundingRect(self):
        return QRectF(-self.width/2, -self.height/2, self.width, self.height)

    def paint(self, painter, option, widget):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        scene = self.scene()
        is_temp = False
        if scene and hasattr(scene, 'views') and scene.views():
            is_temp = getattr(scene.views()[0], 'temp_node', None) == self

        if is_temp: pen = QPen(QColor("#F59E0B"), 4)
        elif self.isSelected(): pen = QPen(QColor("#DC2626"), 3)
        else: pen = QPen(QColor("#2B6CB0") if self.is_latent else QColor("#4A5568"), 2)
            
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor("#EBF8FF") if self.is_latent else QColor("#FFFFFF")))

        if self.is_latent: painter.drawEllipse(self.boundingRect())
        else: painter.drawRoundedRect(self.boundingRect(), 5, 5)

        painter.setPen(QPen(Qt.GlobalColor.black))
        painter.setFont(_ui_font(11, QFont.Weight.Bold))
        painter.drawText(self.boundingRect(), Qt.AlignmentFlag.AlignCenter, self.name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            for edge in self.edges:
                edge.update_position()
        return super().itemChange(change, value)

class SEMEdge(QGraphicsItem):
    """Directed path (→) or covariance/correlation arc (↔) between two SEM nodes.

    is_covariance=True renders a dashed curved double-headed arrow and generates
    a ~~ line in the Lavaan/semopy syntax. is_covariance=False (default) renders
    a solid directed arrow and generates =~ (measurement) or ~ (structural) lines.
    """
    def __init__(self, source, dest, is_covariance=False):
        super().__init__()
        self.source = source
        self.dest = dest
        self.is_covariance = is_covariance   # True → ~~ (covariance/variance arc)
        self.source.edges.append(self)
        self.dest.edges.append(self)
        self.setZValue(-1)
        self.arrowSize = 12
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)

    def update_position(self):
        self.prepareGeometryChange()

    def boundingRect(self):
        return QRectF(self.source.pos(), self.dest.pos()).normalized().adjusted(-15, -15, 15, 15)

    def paint(self, painter, option, widget):
        if not self.source or not self.dest: return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = QLineF(self.source.pos(), self.dest.pos())
        if line.length() == 0: return

        is_sel = self.isSelected()
        pen_color = QColor("#DC2626") if is_sel else (QColor("#0D9488") if self.is_covariance else QColor("#4A5568"))
        pen_width = 3 if is_sel else 2
        pen_style = Qt.PenStyle.DashLine if self.is_covariance else Qt.PenStyle.SolidLine
        painter.setPen(QPen(pen_color, pen_width, pen_style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

        if self.is_covariance and self.source != self.dest:
            # Curved arc for covariance: draw a quadratic bezier offset perpendicular
            # to the straight line so it is visually distinct from structural paths.
            mid = QPointF((line.x1() + line.x2()) / 2, (line.y1() + line.y2()) / 2)
            perp_angle = np.arctan2(-line.dy(), line.dx()) + np.pi / 2
            curve_offset = min(line.length() * 0.35, 80)
            ctrl = QPointF(mid.x() + curve_offset * np.cos(perp_angle),
                           mid.y() - curve_offset * np.sin(perp_angle))
            path = QPainterPath(line.p1())
            path.quadTo(ctrl, line.p2())
            painter.drawPath(path)
            # Draw arrowheads at BOTH ends for the double-headed covariance arc
            for end_pt, toward in [(line.p1(), ctrl), (line.p2(), ctrl)]:
                dx = end_pt.x() - toward.x(); dy = end_pt.y() - toward.y()
                ang = np.arctan2(-dy, dx)
                off = 40 if (self.source.is_latent if end_pt == line.p1() else self.dest.is_latent) else 30
                tip = QPointF(end_pt.x() - off * np.cos(ang), end_pt.y() + off * np.sin(ang))
                a1 = tip + QPointF(np.sin(ang - np.pi/3)*self.arrowSize, np.cos(ang - np.pi/3)*self.arrowSize)
                a2 = tip + QPointF(np.sin(ang - np.pi + np.pi/3)*self.arrowSize, np.cos(ang - np.pi + np.pi/3)*self.arrowSize)
                painter.setBrush(pen_color)
                painter.drawPolygon(QPolygonF([tip, a1, a2]))
        else:
            # Straight directed arrow for measurement / structural paths
            painter.drawLine(line)
            angle = np.arctan2(-line.dy(), line.dx())
            dest_p = line.p2()
            offset = 45 if self.dest.is_latent else 35
            dest_p = QPointF(dest_p.x() - offset * np.cos(angle), dest_p.y() + offset * np.sin(angle))
            arrowP1 = dest_p + QPointF(np.sin(angle - np.pi/3)*self.arrowSize, np.cos(angle - np.pi/3)*self.arrowSize)
            arrowP2 = dest_p + QPointF(np.sin(angle - np.pi + np.pi/3)*self.arrowSize, np.cos(angle - np.pi + np.pi/3)*self.arrowSize)
            painter.setBrush(pen_color)
            painter.drawPolygon(QPolygonF([dest_p, arrowP1, arrowP2]))

class SEMCanvas(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(0, 0, 1000, 800)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.mode = "Select"   # "Select" | "Path" | "Covariance"
        self.temp_node = None
        self.nodes = []
        self.edges = []

    def mousePressEvent(self, event):
        pos = self.mapToScene(event.pos())
        item = self.scene.itemAt(pos, self.transform())
        
        if self.mode in ("Path", "Covariance"):
            node = None
            if isinstance(item, SEMNode):
                node = item
            elif item is not None:
                parent = item.parentItem()
                while parent:
                    if isinstance(parent, SEMNode):
                        node = parent
                        break
                    parent = parent.parentItem()

            if node:
                if not self.temp_node:
                    self.temp_node = node
                    self.scene.update()
                else:
                    if self.temp_node != node or self.mode == "Covariance":
                        # Covariance: allow self-loops (variance terms A ~~ A)
                        _is_cov = (self.mode == "Covariance")
                        edge = SEMEdge(self.temp_node, node, is_covariance=_is_cov)
                        self.scene.addItem(edge)
                        self.edges.append(edge)
                        edge.update_position()
                    self.temp_node = None
                    self.scene.update()
        else:
            super().mousePressEvent(event)

    def add_node(self, name, is_latent, pos=None):
        node = SEMNode(name, is_latent)
        if pos:
            node.setPos(pos)
        else:
            offset = (len(self.nodes) % 10) * 30
            node.setPos(150 + offset, 150 + offset)
        self.scene.addItem(node)
        self.nodes.append(node)
        return node

    def delete_selected(self):
        for item in self.scene.selectedItems():
            if isinstance(item, SEMNode):
                for edge in list(item.edges):
                    if edge in self.scene.items():
                        self.scene.removeItem(edge)
                        if edge in self.edges: self.edges.remove(edge)
                        if edge.source == item and edge in edge.dest.edges: edge.dest.edges.remove(edge)
                        elif edge.dest == item and edge in edge.source.edges: edge.source.edges.remove(edge)
                self.scene.removeItem(item)
                if item in self.nodes: self.nodes.remove(item)
            elif isinstance(item, SEMEdge):
                if item in item.source.edges: item.source.edges.remove(item)
                if item in item.dest.edges: item.dest.edges.remove(item)
                self.scene.removeItem(item)
                if item in self.edges: self.edges.remove(item)

    def generate_syntax(self):
        """Translate canvas edges into Lavaan/semopy syntax.

        Edge types:
          latent → observed   →  latent =~ observed   (measurement)
          any    → any        →  outcome ~ predictor  (structural)
          any   ↔↔ any        →  A ~~ B               (covariance / correlated error)
          self  ↔↔ self       →  A ~~ A               (explicit variance)

        Previously only measurement and structural lines were emitted; covariance
        edges drawn via the Covariance tool were silently ignored, causing the
        generated syntax to be wrong whenever the user tried to specify correlated
        errors or exogenous variable covariances.
        """
        measurement = {}
        structural  = {}
        covariances = []    # list of (A, B) tuples; A ~~ B

        for edge in self.edges:
            s = edge.source
            d = edge.dest
            if getattr(edge, 'is_covariance', False):
                # Both directions are equivalent in ~~ so always store canonical order
                pair = tuple(sorted([s.name, d.name])) if s.name != d.name else (s.name, d.name)
                if pair not in covariances:
                    covariances.append(pair)
            elif s.is_latent and not d.is_latent:
                if s.name not in measurement: measurement[s.name] = []
                measurement[s.name].append(d.name)
            else:
                if d.name not in structural: structural[d.name] = []
                structural[d.name].append(s.name)

        res = []
        if measurement:
            res.append("# Measurement Model")
            for k, v in measurement.items():
                res.append(f"{k} =~ " + " + ".join(v))
        if structural:
            if res: res.append("")
            res.append("# Structural Model")
            for k, v in structural.items():
                res.append(f"{k} ~ " + " + ".join(v))
        if covariances:
            if res: res.append("")
            res.append("# Covariances / Correlated Errors")
            for a, b in covariances:
                res.append(f"{a} ~~ {b}")

        return "\n".join(res)

    def load_example(self):
        self.scene.clear()
        self.nodes.clear()
        self.edges.clear()
        self.temp_node = None
        
        d = self.add_node("Depression", True, QPointF(250, 150))
        a = self.add_node("Anxiety", True, QPointF(550, 150))
        
        i1 = self.add_node("item1", False, QPointF(150, 350))
        i2 = self.add_node("item2", False, QPointF(350, 350))
        
        e1 = SEMEdge(d, i1); self.scene.addItem(e1); self.edges.append(e1)
        e2 = SEMEdge(d, i2); self.scene.addItem(e2); self.edges.append(e2)
        e3 = SEMEdge(d, a); self.scene.addItem(e3); self.edges.append(e3)
        
        for edge in [e1, e2, e3]: edge.update_position()

# (resource_path is defined once at the top of the file; the former cwd-based
#  duplicate here overrode it and broke bundled-file lookup when launched
#  from a different working directory.)

# ==========================================
# MAIN APPLICATION
# ==========================================

class AnalysisWorker(QThread):
    """
    Generic off-main-thread worker for heavy statistical computations.

    Usage:
        worker = AnalysisWorker(fn, *args, **kwargs)
        worker.result_ready.connect(on_result)   # receives the return value of fn
        worker.error_raised.connect(on_error)    # receives the Exception on failure
        worker.start()

    The callable `fn` runs in a background thread.  All UI updates MUST happen
    in the connected slots (which execute on the main thread), never inside `fn`.
    Inputs (args/kwargs) must be plain Python/numpy/pandas values — never pass
    live Qt widget references into fn, because Qt objects are not thread-safe.

    Why QThread over QRunnable: QThread emits finished() which lets callers
    call deleteLater() for clean cleanup, and direct signal connections work
    without needing a QObject wrapper around QRunnable.
    """
    result_ready = pyqtSignal(object)   # emits fn's return value
    error_raised  = pyqtSignal(object)   # emits the Exception on failure

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn     = fn
        self._args   = args
        self._kwargs = kwargs

    def run(self):
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.result_ready.emit(result)
        except Exception as exc:
            self.error_raised.emit(exc)


def _make_err_tab(exc):
    """Styled error QTextEdit panel — replaces bare str(e) error tabs."""
    import traceback as _tb
    _detail = _tb.format_exc().strip()
    _html = (
        "<div style='background:#FDF4F4;border-left:2px solid #B85450;"
        "padding:14px 18px;margin:10px;border-radius:6px;'>"
        "<h3 style='color:#991B1B;margin:0 0 8px 0;'>⚠ Analysis Error</h3>"
        f"<p style='color:#7F1D1D;font-size:13px;'><b>{type(exc).__name__}:</b> {exc}</p>"
        "<p style='color:#6B7280;font-size:12px;margin:6px 0 0 0;'>"
        "Possible causes: selected variables are not numeric, too few complete cases, "
        "or variable assignments do not match what this analysis expects.<br>"
        "<details><summary style='cursor:pointer;'>Technical detail</summary>"
        f"<pre style='font-size:10.5px;white-space:pre-wrap;margin-top:4px;'>{_detail}</pre>"
        "</details></p></div>"
    )
    _tv = QTextEdit()
    _tv.setReadOnly(True)
    _tv.setHtml(_html)
    return _tv



# ==========================================
# EXTENDED NETWORK ANALYSIS HELPERS
# Agent A: Centrality Charts
# Agent B: Bridge Analysis
# ==========================================


# ── Network plot helpers: community detection, colours, text contrast ──────────
_SNA_POS_COLOR = '#2E9E5B'   # positive partial correlation (green, solid)
_SNA_NEG_COLOR = '#D64541'   # negative partial correlation (red, dashed)
_SNA_COMMUNITY_PALETTE = [   # light/medium tones so dark label text is always readable
    '#8FB8E8', '#F8B96B', '#C9A3D9', '#8FD6CF', '#F2DE7A', '#D2AE92',
    '#9CC4FF', '#FFB6EA', '#B4A7E0', '#D3D3D3', '#7FDCE6', '#E0A87C',
]

def _sna_community_color(idx):
    """Distinct colour per community (palette avoids the edge green/red)."""
    n = len(_SNA_COMMUNITY_PALETTE)
    if idx < n:
        return _SNA_COMMUNITY_PALETTE[idx]
    try:
        import matplotlib
        from matplotlib.colors import to_hex
        return to_hex(matplotlib.colormaps['tab20'](idx % 20))
    except Exception:
        return _SNA_COMMUNITY_PALETTE[idx % n]

def _sna_rel_luminance(hex_color):
    """WCAG relative luminance of a #RRGGBB colour."""
    h = hex_color.lstrip('#')
    chans = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        chans.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]

def _sna_text_color(hex_color):
    """Black or white - whichever has the higher WCAG contrast on this colour."""
    try:
        L = _sna_rel_luminance(hex_color)
        return '#000000' if (L + 0.05) / 0.05 >= 1.05 / (L + 0.05) else '#FFFFFF'
    except Exception:
        return '#000000'


def _sna_detect_communities(G, order):
    """Return (membership {node: idx}, communities [[nodes]], modularity).

    Uses greedy modularity on |weight| (modularity needs non-negative weights).
    A graph with no edges is one group, not N singleton 'communities'.
    """
    import networkx as _nx
    nodes = list(G.nodes())
    if not nodes:
        return {}, [], 0.0
    rank = {n: i for i, n in enumerate(order)}
    if G.number_of_edges() == 0:
        return {n: 0 for n in nodes}, [nodes], 0.0
    H = _nx.Graph()
    H.add_nodes_from(nodes)
    for u, v, d in G.edges(data=True):
        w = abs(float(d.get('weight', 1.0)))
        if np.isfinite(w) and w > 0:
            H.add_edge(u, v, weight=w)
    try:
        comms = [sorted(c, key=lambda n: rank.get(n, 0))
                 for c in _nx.algorithms.community.greedy_modularity_communities(H, weight='weight')]
        comms.sort(key=lambda c: rank.get(c[0], 0))
        q = float(_nx.algorithms.community.modularity(H, comms, weight='weight'))
    except Exception:
        comms, q = [nodes], 0.0
    member = {}
    for i, c in enumerate(comms):
        for n in c:
            member[n] = i
    return member, comms, q




# ══════════════════════════════════════════════════════════════════════════════
# NETWORK ESTIMATION  (Epskamp & Fried, 2018; Epskamp, Borsboom & Fried, 2018)
#   0  EBICglasso  (graphical lasso + extended BIC model selection)
#   1  Partial correlations, edges kept if significant (Bonferroni / Holm / BH-FDR / none)
#   2  Partial correlations, unregularised (|weight| threshold only)
#   3  Zero-order correlation network (|weight| threshold only)
# Correlation input: Pearson, Spearman, or Nonparanormal (rank-based normal scores).
# ══════════════════════════════════════════════════════════════════════════════
_SNA_METHOD_NAMES = [
    "EBICglasso (recommended)",
    "Partial correlations - significant edges",
    "Partial correlations - unregularised",
    "Correlation network (zero-order)",
]
_SNA_METHOD_TIPS = [
    "EBICglasso: regularised partial correlations (graphical lasso, extended-BIC model selection). Recommended default.",
    "Unregularised partial correlations; an edge is kept only if its (multiple-testing adjusted) p-value is below alpha.",
    "Unregularised partial correlations; edges are filtered only by the minimum |edge weight| threshold.",
    "Zero-order correlation network; edges are filtered only by the minimum |edge weight| threshold.",
]
_SNA_CORR_NAMES = ["Pearson", "Spearman (rank-based)", "Nonparanormal (normal scores)"]
_SNA_ADJ_NAMES = ["Bonferroni", "Holm", "Benjamini-Hochberg (FDR)", "None (uncorrected)"]


def _sna_corr_matrix(X, corr_type):
    """Correlation matrix of an (n x p) array. 0 Pearson, 1 Spearman, 2 Nonparanormal.

    Spearman = Pearson on average ranks. Nonparanormal = Pearson on normal scores of the
    ranks (Gaussian copula / van der Waerden transform; Liu, Lafferty & Wasserman, 2009),
    a common choice for skewed or ordinal (e.g. Likert) data.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if corr_type in (1, 2):
        X = stats.rankdata(X, axis=0)
        if corr_type == 2:
            X = stats.norm.ppf(X / (n + 1.0))
    with np.errstate(all='ignore'):
        R = np.corrcoef(X, rowvar=False)
    return np.atleast_2d(R)


def _sna_adjust_p(p, how):
    """Multiple-testing adjustment. 0 Bonferroni, 1 Holm, 2 Benjamini-Hochberg, 3 none."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0 or how == 3:
        return p
    if how == 0:
        return np.minimum(p * m, 1.0)
    order = np.argsort(p)
    ps = p[order]
    if how == 1:
        adj_sorted = np.maximum.accumulate((m - np.arange(m)) * ps)
    else:
        adj_sorted = np.minimum.accumulate((ps * m / (np.arange(m) + 1.0))[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj


def _sna_ebic_glasso(R, n, gamma=0.5, nlambda=100, ratio=0.01, lambdas=None):
    """EBICglasso as in qgraph::EBICglasso (Foygel & Drton, 2010).

    Fits the graphical lasso over a log-spaced lambda path (lambda_max = largest absolute
    off-diagonal correlation; lambda_min = ratio * lambda_max) and keeps the model with the
    lowest extended BIC:  EBIC = -2 L + E log(n) + 4 gamma E log(p).
    Returns (partial-correlation matrix with zero diagonal, info dict).
    """
    import warnings as _w
    from sklearn.covariance import graphical_lasso
    R = np.asarray(R, dtype=float)
    p = R.shape[0]
    iu = np.triu_indices(p, 1)
    if lambdas is None:
        lmax = float(np.abs(R[iu]).max()) if len(iu[0]) else 0.0
        if lmax <= 1e-12:
            return np.zeros((p, p)), {'lambda': 0.0, 'ebic': float('nan'), 'n_edges': 0}
        lambdas = np.exp(np.linspace(np.log(lmax), np.log(lmax * ratio), nlambda))
    best = None
    for lam in lambdas:
        try:
            with _w.catch_warnings():
                _w.simplefilter('ignore')
                _, Theta = graphical_lasso(R, alpha=float(lam), max_iter=100, tol=1e-4, enet_tol=1e-4)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue
        sign, logdet = np.linalg.slogdet(Theta)
        if sign <= 0 or not np.isfinite(logdet):
            continue
        E = int(np.sum(np.abs(Theta[iu]) > 1e-10))
        loglik = n / 2.0 * (logdet - np.trace(R @ Theta))
        ebic = -2.0 * loglik + E * np.log(n) + 4.0 * gamma * E * np.log(p)
        if best is None or ebic < best[0]:
            best = (ebic, float(lam), Theta, E)
    if best is None:
        raise RuntimeError("EBICglasso could not be fitted (the graphical lasso did not converge). "
                           "Check for duplicated or perfectly collinear variables.")
    ebic, lam, Theta, E = best
    d = np.sqrt(np.abs(np.diag(Theta)))
    W = -Theta / np.outer(d, d)
    W[np.abs(Theta) <= 1e-10] = 0.0
    np.fill_diagonal(W, 0.0)
    W = (W + W.T) / 2.0
    return W, {'lambda': lam, 'ebic': float(ebic), 'n_edges': E}


def _sna_estimate(X, method, corr_type, gamma=0.5, alpha=0.05, adjust=0, nlambda=100, lambdas=None):
    """Estimate a network. Returns (weight matrix with zero diagonal, info dict)."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    R = _sna_corr_matrix(X, corr_type)
    if not np.all(np.isfinite(R)):
        raise ValueError("Non-finite correlations (a variable has zero variance).")
    info = {'R': R, 'n': n}
    if method == 0:
        W, i2 = _sna_ebic_glasso(R, n, gamma, nlambda=nlambda, lambdas=lambdas)
        info.update(i2)
        return W, info
    if method == 3:
        W = R.copy()
        np.fill_diagonal(W, 0.0)
        return W, info
    if float(np.linalg.eigvalsh(R).min()) < 1e-8:
        raise np.linalg.LinAlgError("Correlation matrix is singular.")
    P = np.linalg.inv(R)
    d = np.sqrt(np.abs(np.diag(P)))
    pc = -P / np.outer(d, d)
    np.fill_diagonal(pc, 0.0)
    if method == 2:
        return pc, info
    df = n - p
    if df < 1:
        raise ValueError("Significance testing of partial correlations needs more observations than variables.")
    iu = np.triu_indices(p, 1)
    r = np.clip(pc[iu], -0.999999, 0.999999)
    t = r * np.sqrt(df / (1.0 - r ** 2))
    pv = 2.0 * stats.t.sf(np.abs(t), df)
    padj = _sna_adjust_p(pv, adjust)
    W = np.zeros((p, p))
    W[iu] = np.where(padj < alpha, pc[iu], 0.0)
    W = W + W.T
    return W, info


def _sna_centrality_arrays(W):
    """Strength, Closeness, Betweenness for a weight matrix (path length = 1/|weight|, as in qgraph)."""
    import networkx as _nx
    p = W.shape[0]
    G = _nx.Graph()
    G.add_nodes_from(range(p))
    for i, j in zip(*np.nonzero(np.triu(W, 1))):
        G.add_edge(int(i), int(j), weight=float(W[i, j]), dist=1.0 / abs(float(W[i, j])))
    clo = _nx.closeness_centrality(G, distance='dist')
    bet = _nx.betweenness_centrality(G, weight='dist')
    return {
        'Strength': np.abs(W).sum(axis=1),
        'Closeness': np.array([clo[i] for i in range(p)]),
        'Betweenness': np.array([bet[i] for i in range(p)]),
    }


def _sna_bootstrap(X, method, corr_type, gamma, alpha, adjust, threshold, base_lambda, base_W,
                   nboot=100, progress_cb=None, seed=12345):
    """Epskamp, Borsboom & Fried (2018): nonparametric bootstrap (edge-weight accuracy) and
    case-dropping bootstrap (centrality stability, CS-coefficient).

    For EBICglasso each resample is fitted on a narrow lambda window around the lambda chosen
    for the original sample (a speed-up; the full path is used for the main network).
    Returns None if cancelled via progress_cb.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    iu = np.triu_indices(p, 1)
    props = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    lam_win = None
    if method == 0 and base_lambda and base_lambda > 0:
        lam_win = np.geomspace(base_lambda * 2.5, base_lambda / 4.0, 12)

    def fit(Xs):
        try:
            W, _ = _sna_estimate(Xs, method, corr_type, gamma, alpha, adjust, lambdas=lam_win)
        except Exception:
            return None
        if threshold > 0:
            W = np.where(np.abs(W) >= threshold, W, 0.0)
        return W

    total = nboot * (1 + len(props))
    done = 0
    edge_boot, n_failed = [], 0
    for _ in range(nboot):
        W = fit(X[rng.integers(0, n, n)])
        if W is None:
            n_failed += 1
        else:
            edge_boot.append(W[iu])
        done += 1
        if progress_cb and not progress_cb(done, total):
            return None

    base_c = _sna_centrality_arrays(base_W)
    corr = {c: {pr: [] for pr in props} for c in base_c}
    for pr in props:
        m = int(min(n, max(round(n * (1 - pr)), p + 2)))
        for _ in range(nboot):
            W = fit(X[rng.choice(n, size=m, replace=False)])
            if W is None:
                n_failed += 1
            else:
                ca = _sna_centrality_arrays(W)
                for c in base_c:
                    a, b = base_c[c], ca[c]
                    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                        r = 0.0                      # undefined correlation counts as failure (conservative)
                    else:
                        r = float(np.corrcoef(a, b)[0, 1])
                    corr[c][pr].append(r)
            done += 1
            if progress_cb and not progress_cb(done, total):
                return None

    cs = {}
    for c in base_c:
        ok = [pr for pr in props if len(corr[c][pr]) and np.mean(np.array(corr[c][pr]) >= 0.7) >= 0.95]
        cs[c] = max(ok) if ok else 0.0
    return {'edge_boot': np.array(edge_boot), 'iu': iu, 'props': props, 'corr': corr, 'cs': cs,
            'n_failed': n_failed, 'nboot': nboot}


def _sna_boot_figure(res, variables, W_main, is_dark):
    """Left: bootstrapped 95% intervals of edge weights. Right: centrality stability curves."""
    from matplotlib.figure import Figure
    txt = 'white' if is_dark else '#1E293B'
    bg = '#1F2937' if is_dark else 'white'
    axbg = '#374151' if is_dark else '#F8FAFC'
    iu = res['iu']
    w_all = W_main[iu]
    present = np.nonzero(w_all)[0]
    present = present[np.argsort(-np.abs(w_all[present]))][:30]
    fig = Figure(figsize=(13, max(5.5, 0.28 * len(present) + 2.5)))
    fig.patch.set_facecolor(bg)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_facecolor(axbg)
    eb = res['edge_boot']
    if len(present) and len(eb):
        ys = np.arange(len(present))[::-1]
        for y, k in zip(ys, present):
            lo, hi = np.percentile(eb[:, k], [2.5, 97.5])
            ax1.hlines(y, lo, hi, color='#4A7CA8' if not is_dark else '#93C5FD', linewidth=2.2)
            ax1.plot(w_all[k], y, 'o', color='#1D4ED8' if not is_dark else '#FBBF24', markersize=5, zorder=3)
        ax1.set_yticks(ys)
        ax1.set_yticklabels([f"{variables[iu[0][k]]} \u2013 {variables[iu[1][k]]}" for k in present], fontsize=7.5)
        ax1.axvline(0, color='grey', alpha=0.6, linewidth=0.9)
    else:
        ax1.text(0.5, 0.5, "No edges to display", ha='center', va='center', color=txt, transform=ax1.transAxes)
    ax1.set_title(f"Bootstrapped 95% intervals of edge weights\n(top {len(present)} edges, {len(eb)} resamples)",
                  color=txt, fontsize=10, fontweight='bold')
    ax1.set_xlabel("Edge weight", color=txt)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_facecolor(axbg)
    cols = {'Strength': '#2E75B6', 'Closeness': '#E69F00', 'Betweenness': '#9B59B6'}
    props = res['props']
    for c, series in res['corr'].items():
        mean, lo, hi = [], [], []
        for pr in props:
            a = np.array(series[pr]) if len(series[pr]) else np.array([0.0])
            mean.append(a.mean())
            lo.append(np.percentile(a, 2.5))
            hi.append(np.percentile(a, 97.5))
        ax2.plot(props, mean, '-o', color=cols.get(c, '#888888'), markersize=4, linewidth=1.8,
                 label=f"{c} (CS = {res['cs'][c]:.2f})")
        ax2.fill_between(props, lo, hi, color=cols.get(c, '#888888'), alpha=0.18)
    ax2.axhline(0.7, color='grey', linestyle='--', linewidth=1)
    ax2.set_ylim(-0.1, 1.02)
    ax2.set_title("Centrality stability (case-dropping bootstrap)", color=txt, fontsize=10, fontweight='bold')
    ax2.set_xlabel("Proportion of cases dropped", color=txt)
    ax2.set_ylabel("Mean correlation with original centrality", color=txt)
    leg = ax2.legend(fontsize=8, loc='lower left', facecolor=bg, edgecolor='#4B5563' if is_dark else '#CBD5E1')
    for t in leg.get_texts():
        t.set_color(txt)
    for ax in (ax1, ax2):
        ax.tick_params(colors=txt, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor('#4B5563' if is_dark else '#CBD5E1')
    fig.tight_layout()
    return fig


def _sna_boot_summary_html(res, variables, W_main, method_idx):
    """HTML body: CS-coefficients and edge-weight intervals."""
    esc = __import__('html').escape
    iu = res['iu']
    eb = res['edge_boot']
    out = "<h2>Bootstrap Accuracy &amp; Stability</h2>"
    out += (f"<p><b>Resamples:</b> {res['nboot']} per analysis | <b>Failed fits (skipped):</b> {res['n_failed']}</p>")
    out += "<h3>Centrality Stability (CS-coefficient)</h3><table class='apa'><tr><th>Centrality</th><th>CS-coefficient</th><th>Evaluation</th></tr>"
    for c, v in res['cs'].items():
        ev = "Good (\u2265 0.50)" if v >= 0.5 else ("Acceptable (\u2265 0.25)" if v >= 0.25 else "Unstable - do not interpret")
        out += f"<tr><td style='text-align:left;'>{c}</td><td>{v:.2f}</td><td>{ev}</td></tr>"
    out += ("</table><div class='interpret'><i>Note.</i> The CS-coefficient is the maximum proportion of cases that can be "
            "dropped while, with 95% certainty, the correlation between the original and subset centrality indices stays "
            "\u2265 0.70 (proportions tested in steps of 0.1). It should be above 0.25 and preferably above 0.50 "
            "(Epskamp, Borsboom &amp; Fried, 2018). An undefined correlation (e.g. an empty network) counts as a failure.</div>")
    w_all = W_main[iu]
    present = np.nonzero(w_all)[0]
    present = present[np.argsort(-np.abs(w_all[present]))]
    if len(present) and len(eb):
        out += "<h3>Edge-Weight Accuracy</h3><table class='apa'><tr><th>Edge</th><th>Weight</th><th>95% CI lower</th><th>95% CI upper</th><th>Inclusion (%)</th></tr>"
        for k in present:
            lo, hi = np.percentile(eb[:, k], [2.5, 97.5])
            incl = 100.0 * float(np.mean(eb[:, k] != 0))
            out += (f"<tr><td style='text-align:left;'>{esc(str(variables[iu[0][k]]))} \u2013 {esc(str(variables[iu[1][k]]))}</td>"
                    f"<td>{w_all[k]:.3f}</td><td>{lo:.3f}</td><td>{hi:.3f}</td><td>{incl:.0f}</td></tr>")
        out += "</table>"
        if method_idx in (0, 1):
            out += ("<div class='interpret'><i>Note.</i> Intervals are percentile bootstrap intervals. For regularised or "
                    "thresholded estimates they describe the <b>accuracy</b> of edge weights and should <b>not</b> be read as "
                    "significance tests (a zero inside the interval does not mean the edge is absent). "
                    "<b>Inclusion</b> is the percentage of resamples in which the edge was retained. "
                    "For EBICglasso each resample was fitted on a restricted &lambda; window around the original solution.</div>")
        else:
            out += ("<div class='interpret'><i>Note.</i> Percentile bootstrap intervals of the edge weights. "
                    "Narrow intervals indicate accurate estimates.</div>")
    return out




# ══════════════════════════════════════════════════════════════════════════════
# CFA: raw-metric standardisation (model-implied, lavaan-style) and MLR
#      (Huber-White sandwich SE + Satorra-Bentler scaled chi-square and fit indices)
# Both work from the parameter table returned by semopy (RAM representation):
#   y = A y + e,  Cov(e) = O   =>   Sigma_all = (I - A)^-1 O (I - A)^-T
# ══════════════════════════════════════════════════════════════════════════════
def _cfa_ram_setup(ins, observed):
    """Rebuild the RAM matrices A (paths/loadings) and O (variances/covariances) from semopy's table."""
    names = list(observed)
    for _, r in ins.iterrows():
        if r['op'] in ('~', '~~'):
            for v in (r['lval'], r['rval']):
                if v not in names:
                    names.append(v)
    idx = {v: i for i, v in enumerate(names)}
    V = len(names)
    A = np.zeros((V, V))
    O = np.zeros((V, V))
    se = pd.to_numeric(ins['Std. Err'], errors='coerce').to_numpy(dtype=float)
    specs = []                      # (row position, 'A'|'O', i, j, is_free)
    for k in range(len(ins)):
        r = ins.iloc[k]
        i, j = idx.get(r['lval']), idx.get(r['rval'])
        if r['op'] == '~':
            A[i, j] = float(r['Estimate'])
            specs.append((k, 'A', i, j, bool(np.isfinite(se[k]))))
        elif r['op'] == '~~':
            O[i, j] = O[j, i] = float(r['Estimate'])
            specs.append((k, 'O', i, j, bool(np.isfinite(se[k]))))
    return names, idx, A, O, specs


def _cfa_sigma_all(A, O):
    M = np.linalg.inv(np.eye(A.shape[0]) - A)
    S = M @ O @ M.T
    return (S + S.T) / 2.0


# ══════════════════════════════════════════════════════════════════════════════
# LAVAAN-EQUIVALENT ML / MLR / FIML ENGINE
#   Own estimation layer for CFA (semopy is used only to parse the model syntax and for start values).
#   Mirrors lavaan 0.6-x:  ML, MLR (Huber-White sandwich + Yuan-Bentler "Mplus variant" scaled test),
#   FIML for incomplete data, observed information (Hessian), robust CFI / TLI / RMSEA (incl. the
#   FIML-corrected versions of Zhang & Savalei), SRMR, log-likelihood, AIC, BIC and sample-size adjusted BIC.
# ══════════════════════════════════════════════════════════════════════════════
_SEM_LOG2PI = float(np.log(2.0 * np.pi))
_SEM_DUP_CACHE = {}


def _sem_pairs(p):
    """Lower-triangle index pairs (i >= j), column-major (the vech order used everywhere below)."""
    return [(i, j) for j in range(p) for i in range(j, p)]


def _sem_dup(k):
    """Duplication matrix D (k^2 x k(k+1)/2): vec(S) = D vech(S) for symmetric S."""
    if k in _SEM_DUP_CACHE:
        return _SEM_DUP_CACHE[k]
    pr = _sem_pairs(k)
    D = np.zeros((k * k, len(pr)))
    for c, (i, j) in enumerate(pr):
        D[i + j * k, c] = 1.0
        D[j + i * k, c] = 1.0
    _SEM_DUP_CACHE[k] = D
    return D


def _sem_num_jac(fun, x, rel=1e-6):
    """Central-difference Jacobian of a vector function."""
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(fun(x))
    J = np.zeros((f0.size, x.size))
    for c in range(x.size):
        h = rel * max(1.0, abs(x[c]))
        xp, xm = x.copy(), x.copy()
        xp[c] += h
        xm[c] -= h
        J[:, c] = (np.atleast_1d(fun(xp)) - np.atleast_1d(fun(xm))) / (2.0 * h)
    return J



def _sem_augment_exo(ins, observed, X):
    """lavaan fixed.x = FALSE: observed exogenous variables (regression predictors that are never outcomes or indicators) get FREE
    variances and covariances.  semopy omits these from its parameter table (it fixes them to the sample values), so they are added
    here with the sample values as start values.  Returns the augmented table (a copy)."""
    ins = ins.copy().reset_index(drop=True)
    reg = ins[ins['op'] == '~']
    outcomes = set(reg['lval'])
    preds = set(reg['rval'])
    obs = list(observed)
    exo = [v for v in obs if v in preds and v not in outcomes]
    if not exo:
        return ins
    Xd = pd.DataFrame(np.asarray(X, dtype=float), columns=obs)
    have = set()
    for _, r in ins[ins['op'] == '~~'].iterrows():
        have.add((r['lval'], r['rval']))
        have.add((r['rval'], r['lval']))
    rows = []
    for i, a in enumerate(exo):
        if (a, a) not in have:
            rows.append({'lval': a, 'op': '~~', 'rval': a, 'Estimate': float(Xd[a].var(ddof=0)), 'Std. Err': 1.0, 'z-value': np.nan, 'p-value': np.nan})
        for b in exo[i + 1:]:
            if (a, b) not in have:
                cov = float(Xd[[a, b]].dropna().cov(ddof=0).iloc[0, 1])
                rows.append({'lval': a, 'op': '~~', 'rval': b, 'Estimate': cov, 'Std. Err': 1.0, 'z-value': np.nan, 'p-value': np.nan})
    if rows:
        ins = pd.concat([ins, pd.DataFrame(rows)], ignore_index=True)
    return ins

def _sem_spec(ins, observed, latent_means=False):
    """Model structure from semopy's parameter table: RAM matrices + list of free parameters.

    A parameter is free when semopy reports a finite standard error for it (fixed values show '-')."""
    names, idx, A0, O0, specs = _cfa_ram_setup(ins, observed)
    free = [(typ, i, j) for (_k, typ, i, j, fr) in specs if fr]
    free_rows = [k for (k, _typ, _i, _j, fr) in specs if fr]
    obs_idx = [idx[v] for v in observed]
    # free intercepts: the observed variables (CFA) or, for growth models, the latent variables (observed intercepts fixed at 0)
    alpha_idx = [i for i, nm in enumerate(names) if nm not in set(observed)] if latent_means else list(obs_idx)
    return {'names': names, 'idx': idx, 'A0': A0, 'O0': O0, 'free': free, 'free_rows': free_rows,
            'obs_idx': obs_idx, 'observed': list(observed), 'alpha_idx': alpha_idx}


def _sem_baseline_spec(observed):
    """Independence model: p free variances (+ p free intercepts added by the engine), no covariances."""
    p = len(observed)
    names = list(observed)
    return {'names': names, 'idx': {v: i for i, v in enumerate(names)}, 'A0': np.zeros((p, p)),
            'O0': np.zeros((p, p)), 'free': [('O', i, i) for i in range(p)], 'free_rows': list(range(p)),
            'obs_idx': list(range(p)), 'observed': names, 'alpha_idx': list(range(p))}


class _MLSEM:
    """Multivariate-normal (FIML) likelihood of a RAM model, with analytic gradient and Jacobian."""

    def __init__(self, spec, X, meanstructure=True):
        self.spec = spec
        X = np.asarray(X, dtype=float)
        self.X = X
        self.n, self.p = X.shape
        miss = np.isnan(X)
        self.complete = not miss.any()
        self.ms = bool(meanstructure) or not self.complete      # incomplete data always needs the mean structure
        groups = {}
        for r in range(self.n):
            groups.setdefault(tuple(np.flatnonzero(~miss[r])), []).append(r)
        self.patterns = []
        for key, rows in groups.items():
            o = np.array(key, dtype=int)
            if o.size == 0:
                continue
            rows = np.array(rows, dtype=int)
            Xo = X[np.ix_(rows, o)]
            m = Xo.mean(axis=0)
            Z = Xo - m
            self.patterns.append({'o': o, 'rows': rows, 'n': len(rows), 'm': m, 'S': Z.T @ Z / len(rows), 'Xo': Xo})
        self.pairs = _sem_pairs(self.p)
        self.pstar = len(self.pairs)
        self.pidx = {pr: k for k, pr in enumerate(self.pairs)}
        self.ns = len(spec['free'])
        self.na = len(spec['alpha_idx']) if self.ms else 0
        self.q = self.ns + self.na
        self.d = (self.p if self.ms else 0) + self.pstar            # dimension of the saturated (h1) parameter space
        self._ii = np.array([a for a, _ in self.pairs])
        self._jj = np.array([b for _, b in self.pairs])
        self.xbar = np.nanmean(X, axis=0)

    # ── model-implied moments ───────────────────────────────────────────────────
    def _AOM(self, th):
        sp = self.spec
        A, O = sp['A0'].copy(), sp['O0'].copy()
        for val, (typ, i, j) in zip(th[:self.ns], sp['free']):
            if typ == 'A':
                A[i, j] = val
            else:
                O[i, j] = O[j, i] = val
        M = np.linalg.inv(np.eye(A.shape[0]) - A)
        return A, O, M

    def moments(self, th):
        sp = self.spec
        A, O, M = self._AOM(th)
        Sf = M @ O @ M.T
        oi = sp['obs_idx']
        Sig = Sf[np.ix_(oi, oi)]
        Sig = (Sig + Sig.T) / 2.0
        mu = None
        if self.ms:
            alpha = np.zeros(A.shape[0])
            alpha[sp['alpha_idx']] = th[self.ns:]
            mu = (M @ alpha)[oi]
        return mu, Sig

    def delta(self, th):
        """Jacobian of the h1-space moment vector [mu ; vech(Sigma)] (mu only with a mean structure)."""
        sp = self.spec
        A, O, M = self._AOM(th)
        oi = sp['obs_idx']
        nall = A.shape[0]
        alpha = np.zeros(nall)
        if self.ms:
            alpha[sp['alpha_idx']] = th[self.ns:]
        muf = M @ alpha
        off = self.p if self.ms else 0
        Dm = np.zeros((self.d, self.q))
        MO = M @ O
        for c, (typ, i, j) in enumerate(sp['free']):
            if typ == 'A':
                D = np.outer(M[:, i], M[j, :])
                dS = D @ MO.T
                dS = dS + dS.T
                if self.ms:
                    Dm[:self.p, c] = (M[:, i] * muf[j])[oi]
            else:
                if i == j:
                    dS = np.outer(M[:, i], M[:, i])
                else:
                    dS = np.outer(M[:, i], M[:, j]) + np.outer(M[:, j], M[:, i])
            dSo = dS[np.ix_(oi, oi)]
            Dm[off:, c] = dSo[self._ii, self._jj]
        if self.ms:
            for r, ai in enumerate(sp['alpha_idx']):
                Dm[:self.p, self.ns + r] = M[oi, ai]
        return Dm

    # ── likelihood pieces in the saturated (h1) parameter space ────────────────
    def _chol_inv(self, S):
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return None, None
        Li = np.linalg.inv(L)
        return Li.T @ Li, 2.0 * np.log(np.diag(L)).sum()

    def loglik_moments(self, mu, Sig):
        ll = 0.0
        for g in self.patterns:
            o = g['o']
            Sinv, ld = self._chol_inv(Sig[np.ix_(o, o)])
            if Sinv is None:
                return -np.inf
            mo = g['m'] if mu is None else mu[o]
            dd = g['m'] - mo
            W = g['S'] + np.outer(dd, dd)
            ll += -0.5 * g['n'] * (o.size * _SEM_LOG2PI + ld + np.sum(Sinv * W))
        return float(ll)

    def grad_h1(self, mu, Sig):
        """Gradient of the TOTAL log-likelihood w.r.t. [mu ; vech(Sigma)] (unconstrained, off-diagonals weighted 2)."""
        gm = np.zeros(self.p)
        G = np.zeros((self.p, self.p))
        for g in self.patterns:
            o = g['o']
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            if Sinv is None:
                return None
            mo = g['m'] if mu is None else mu[o]
            dd = g['m'] - mo
            W = g['S'] + np.outer(dd, dd)
            gm[o] += g['n'] * (Sinv @ dd)
            G[np.ix_(o, o)] += 0.5 * g['n'] * (Sinv @ W @ Sinv - Sinv)
        gs = G[self._ii, self._jj] * np.where(self._ii == self._jj, 1.0, 2.0)
        return np.concatenate([gm, gs]) if self.ms else gs

    def loglik(self, th):
        mu, Sig = self.moments(th)
        return self.loglik_moments(mu, Sig)

    def grad(self, th):
        mu, Sig = self.moments(th)
        g1 = self.grad_h1(mu, Sig)
        if g1 is None:
            return np.full(self.q, np.nan)
        return self.delta(th).T @ g1

    # ── saturated model ────────────────────────────────────────────────────────
    def saturated(self):
        """ML estimates of the unrestricted mean vector and covariance matrix (EM + Newton polish for incomplete data)."""
        p, N = self.p, self.n
        if self.complete:
            Z = self.X - self.xbar
            return self.xbar.copy(), Z.T @ Z / N
        mu = self.xbar.copy()
        var = np.nanvar(self.X, axis=0)
        Sig = np.diag(np.where(var > 0, var, 1.0))
        ll_old = -np.inf
        for _ in range(20000):
            T1 = np.zeros(p)
            T2 = np.zeros((p, p))
            for g in self.patterns:
                o = g['o']
                m = np.setdiff1d(np.arange(p), o)
                Xh = np.zeros((g['n'], p))
                Xh[:, o] = g['Xo']
                C = np.zeros((p, p))
                if m.size:
                    Soo = Sig[np.ix_(o, o)]
                    Smo = Sig[np.ix_(m, o)]
                    Bm = Smo @ np.linalg.inv(Soo)
                    Xh[:, m] = mu[m] + (g['Xo'] - mu[o]) @ Bm.T
                    C[np.ix_(m, m)] = Sig[np.ix_(m, m)] - Bm @ Smo.T
                T1 += Xh.sum(axis=0)
                T2 += Xh.T @ Xh + g['n'] * C
            mu = T1 / N
            Sig = T2 / N - np.outer(mu, mu)
            Sig = (Sig + Sig.T) / 2.0
            ll = self.loglik_moments(mu, Sig)
            if abs(ll - ll_old) < 1e-12:
                break
            ll_old = ll
        # Newton polish on the saturated parameters (makes the H1 solution as exact as lavaan's)
        pr = self.pairs

        def unpack(eta):
            m_ = eta[:p]
            S_ = np.zeros((p, p))
            S_[self._ii, self._jj] = eta[p:]
            S_[self._jj, self._ii] = eta[p:]
            return m_, S_

        eta = np.concatenate([mu, Sig[self._ii, self._jj]])
        saved = self.ms
        self.ms = True
        try:
            gfun = lambda e: self.grad_h1(*unpack(e))
            for _ in range(8):
                gr = gfun(eta)
                if gr is None or np.max(np.abs(gr)) / N < 1e-11:
                    break
                H = -_sem_num_jac(gfun, eta)
                H = (H + H.T) / 2.0
                try:
                    step = np.linalg.solve(H, gr)
                except np.linalg.LinAlgError:
                    break
                ll0 = self.loglik_moments(*unpack(eta))
                t, ok = 1.0, False
                while t > 1e-4:
                    e2 = eta + t * step
                    ll1 = self.loglik_moments(*unpack(e2))
                    if np.isfinite(ll1) and ll1 >= ll0 - 1e-12:
                        ok = True
                        break
                    t /= 2.0
                if not ok:
                    break
                eta = e2
        finally:
            self.ms = saved
        mu, Sig = unpack(eta)
        return mu, Sig

    # ── information matrices and casewise scores ───────────────────────────────
    def scores_h1(self, mu, Sig):
        """Casewise scores (n x d) of the log-likelihood w.r.t. the saturated parameters at (mu, Sig)."""
        S = np.zeros((self.n, self.d))
        off = self.p if self.ms else 0
        mu_use = self.xbar if mu is None else mu
        for g in self.patterns:
            o, rows = g['o'], g['rows']
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            U = (g['Xo'] - mu_use[o]) @ Sinv
            if self.ms:
                S[np.ix_(rows, o)] = U
            for ia in range(o.size):
                for ib in range(ia + 1):
                    val = 0.5 * (U[:, ia] * U[:, ib] - Sinv[ia, ib])
                    S[rows, off + self.pidx[(o[ia], o[ib])]] = val * (1.0 if ia == ib else 2.0)
        return S

    def info_h1_expected(self, mu, Sig):
        """Expected information of the saturated model (per observation), pattern-weighted for incomplete data."""
        A1 = np.zeros((self.d, self.d))
        off = self.p if self.ms else 0
        for g in self.patterns:
            o = g['o']
            w = g['n'] / self.n
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            if self.ms:
                A1[np.ix_(o, o)] += w * Sinv
            Dk = _sem_dup(o.size)
            Ic = 0.5 * Dk.T @ np.kron(Sinv, Sinv) @ Dk
            prk = _sem_pairs(o.size)
            gi = np.array([off + self.pidx[(o[a], o[b])] for a, b in prk])
            A1[np.ix_(gi, gi)] += w * Ic
        return A1

    def info_h1_observed(self, mu, Sig):
        """Observed information of the saturated model at (mu, Sig): -(1/N) d(gradient)/d(eta)."""
        p = self.p

        def unpack(eta):
            m_ = eta[:p] if self.ms else None
            S_ = np.zeros((p, p))
            off = p if self.ms else 0
            S_[self._ii, self._jj] = eta[off:]
            S_[self._jj, self._ii] = eta[off:]
            return m_, S_

        eta = np.concatenate([mu, Sig[self._ii, self._jj]]) if self.ms else Sig[self._ii, self._jj]
        H = -_sem_num_jac(lambda e: self.grad_h1(*unpack(e)), eta) / self.n
        return (H + H.T) / 2.0

    def info_obs(self, th):
        """Observed information (Hessian of -loglik / N) at th."""
        H = -_sem_num_jac(self.grad, th) / self.n
        return (H + H.T) / 2.0

    def info_exp(self, th):
        mu, Sig = self.moments(th)
        A1 = self.info_h1_expected(mu, Sig)
        Dm = self.delta(th)
        return Dm.T @ A1 @ Dm

    # ── maximum likelihood estimation ──────────────────────────────────────────
    def fit(self, th0, maxit=60):
        from scipy.optimize import minimize
        N = self.n

        def f(th):
            try:
                v = -self.loglik(th) / N
            except Exception:
                return 1e12
            return v if np.isfinite(v) else 1e12

        def g(th):
            try:
                v = -self.grad(th) / N
            except Exception:
                return np.zeros_like(th)
            return v if np.all(np.isfinite(v)) else np.zeros_like(th)

        th = np.asarray(th0, dtype=float).copy()
        try:
            res = minimize(f, th, jac=g, method='BFGS', options={'gtol': 1e-8, 'maxiter': 3000})
            if np.isfinite(res.fun) and res.fun < f(th):
                th = res.x
        except Exception:
            pass
        for _ in range(maxit):                                   # Newton polish with the observed information
            gr = g(th)
            if np.max(np.abs(gr)) < 1e-10:
                break
            H = _sem_num_jac(g, th)
            H = (H + H.T) / 2.0
            try:
                step = np.linalg.solve(H, gr)
            except np.linalg.LinAlgError:
                break
            f0 = f(th)
            t, ok = 1.0, False
            while t > 1e-5:
                if f(th - t * step) <= f0 + 1e-14:
                    ok = True
                    break
                t /= 2.0
            if not ok:
                break
            th = th - t * step
        return th, float(np.max(np.abs(g(th))))


def _sem_yb_parts(model, th, h1mu, h1Sig, information):
    """Pieces of the Yuan-Bentler (Mplus variant) scaled test and of the sandwich covariance (lavaan algorithm)."""
    N = model.n
    mu, Sig = model.moments(th)
    Dm = model.delta(th)
    E = model.info_obs(th) if information == 'observed' else model.info_exp(th)
    Einv = np.linalg.inv(E)
    S0 = model.scores_h1(mu, Sig)                       # structured scores (model-implied moments)
    B0 = Dm.T @ (S0.T @ S0 / N) @ Dm
    S1 = model.scores_h1(h1mu if model.ms else None, h1Sig)   # unstructured scores (saturated estimates)
    B1 = S1.T @ S1 / N
    # lavaan: h1 information of the same type as the model information (observed -> observed h1 Hessian)
    A1 = model.info_h1_observed(h1mu, h1Sig) if information == 'observed' else model.info_h1_expected(h1mu, h1Sig)
    tr_h1 = float(np.sum(B1 * np.linalg.inv(A1).T))
    tr_h0 = float(np.sum(B0 * Einv.T))
    return {'E': E, 'Einv': Einv, 'B0': B0, 'Delta': Dm, 'trace': tr_h1 - tr_h0, 'tr_h1': tr_h1, 'tr_h0': tr_h0,
            'vcov_sandwich': Einv @ B0 @ Einv / N, 'vcov_model': Einv / N}


def _sem_rmsea_ci(X2, df, N, c_hat=1.0, level=0.90):
    from scipy import stats as _st
    from scipy.optimize import brentq
    if not (np.isfinite(X2) and np.isfinite(df) and df > 0):
        return 0.0, 0.0
    upper_perc, lower_perc = 1 - (1 - level) / 2, (1 - level) / 2
    lo_f = lambda lam: _st.ncx2.cdf(X2, df, lam) - upper_perc
    up_f = lambda lam: _st.ncx2.cdf(X2, df, lam) - lower_perc
    if df < 1 or lo_f(0) < 0:
        lo = 0.0
    else:
        try:
            lo = float(np.sqrt(c_hat * brentq(lo_f, 0, X2) / (N * df)))
        except Exception:
            lo = np.nan
    N_r = max(N, X2 * 4)
    if df < 1 or up_f(N_r) > 0 or up_f(0) < 0:
        up = 0.0
    else:
        try:
            up = float(np.sqrt(c_hat * brentq(up_f, 0, N_r) / (N * df)))
        except Exception:
            up = np.nan
    return lo, up


def _sem_fit_cfi_tli(X2, df, X2n, dfn, c=None, cn=None):
    """lavaan's lav_fit_cfi / lav_fit_tli (with the robust c.hat correction when both c and cn are given and != 1)."""
    use_c = (c is not None and cn is not None and df > 0 and c != 1 and cn != 1)
    if use_c:
        a, b = max(X2 - c * df, 0.0), max(X2 - c * df, X2n - cn * dfn, 0.0)
        t1, t2 = (X2 - c * df) * dfn, (X2n - cn * dfn) * df
    else:
        a, b = max(X2 - df, 0.0), max(X2 - df, X2n - dfn, 0.0)
        t1, t2 = (X2 - df) * dfn, (X2n - dfn) * df
    cfi = 1.0 if (abs(a) < 1e-12 and abs(b) < 1e-12) else 1.0 - a / b
    tli = (1.0 - t1 / t2) if (df > 0 and abs(t2) > 0) else 1.0
    return float(cfi), float(tli)


def _sem_rmsea(X2, df, N, c_hat=1.0):
    return float(np.sqrt(max((X2 / N) / df - c_hat / N, 0.0))) if df > 0 else 0.0


def _sem_sample_moments(X):
    """Sample means / covariances as lavaan reports them: ML covariance for complete data, available-case means and
    pairwise-complete ML covariances for incomplete data."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    mu = np.nanmean(X, axis=0)
    S = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1):
            ok = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            xi = X[ok, i] - X[ok, i].mean()
            xj = X[ok, j] - X[ok, j].mean()
            S[i, j] = S[j, i] = float((xi * xj).sum() / ok.sum())
    return mu, S


def _sem_srmr(h1mu, h1Sig, mu, Sig, meanstructure):
    """lavaan's srmr (Bentler): standardised covariance residuals (and mean residuals with a mean structure)."""
    sd = np.sqrt(np.diag(h1Sig))
    p = len(sd)
    R = (h1Sig - Sig) / np.outer(sd, sd)
    tri = np.tril_indices(p)
    ss_cov = float(np.sum(R[tri] ** 2))
    n_cov = len(tri[0])
    srmr_nomean = float(np.sqrt(ss_cov / n_cov))
    if meanstructure and mu is not None:
        rm = (h1mu - mu) / sd
        return float(np.sqrt((ss_cov + float(np.sum(rm ** 2))) / (n_cov + p))), srmr_nomean
    return srmr_nomean, srmr_nomean


def _sem_run(ins, observed, X, estimator='MLR', fiml=True, meanstructure=None, start=None, free_only_check=True, latent_means=False):
    """Fit the model in ``ins`` (semopy parameter table) to the raw data X (NaN = missing) the way lavaan does.

    estimator: 'ML' | 'MLR'.  fiml=True  -> lavaan missing='fiml' (mean structure, observed information, FIML-corrected
    robust indices).  fiml=False -> lavaan default for complete data (no mean structure; MLR still uses observed info).
    Returns a dict with estimates, SEs, fit measures and the saturated / baseline fits.
    """
    from scipy import stats as _st
    X = np.asarray(X, dtype=float)
    N, p = X.shape
    est = estimator.upper()
    robust = (est == 'MLR')
    ms = bool(fiml) if meanstructure is None else bool(meanstructure)
    ins = _sem_augment_exo(ins, observed, X)
    spec = _sem_spec(ins, observed, latent_means=latent_means)
    model = _MLSEM(spec, X, meanstructure=ms)
    ms = model.ms
    fiml_flag = bool(fiml)
    # start values: semopy's estimates for the structural part, sample means for the intercepts
    th0 = np.array([float(ins.iloc[k]['Estimate']) for k in spec['free_rows']])
    if start is not None and len(start) == len(th0):
        th0 = np.asarray(start, dtype=float)
    if ms:
        if latent_means:
            th0 = np.concatenate([th0, np.zeros(model.na)])
            # start the latent means from the (first) observed means so that the optimiser starts near the solution
            th0[len(th0) - model.na:] = np.array([model.xbar[0]] + [0.0] * (model.na - 1)) if model.na else []
        else:
            th0 = np.concatenate([th0, model.xbar])
    th, gmax = model.fit(th0)
    q = model.q
    ll0 = model.loglik(th)
    h1mu, h1Sig = model.saturated()
    h1_model = model
    ll1 = model.loglik_moments(h1mu if ms else None, h1Sig)
    T = max(2.0 * (ll1 - ll0), 0.0)
    pstar = p * (p + 1) // 2 + (p if ms else 0)
    df = pstar - q

    information = 'observed' if (robust or fiml_flag) else 'expected'
    parts = _sem_yb_parts(model, th, h1mu, h1Sig, information)
    vcov = parts['vcov_sandwich'] if robust else parts['vcov_model']
    se = np.sqrt(np.clip(np.diag(vcov), 0, None))
    c = parts['trace'] / df if (robust and df > 0) else 1.0
    if robust and (not np.isfinite(c) or c <= 0):
        c = np.nan
    T_s = T / c if robust else T

    # ── baseline (independence) model ──────────────────────────────────────────
    bspec = _sem_baseline_spec(observed)
    bmodel = _MLSEM(bspec, X, meanstructure=ms)
    mu_b = np.nanmean(X, axis=0)
    var_b = np.array([np.mean((X[~np.isnan(X[:, j]), j] - mu_b[j]) ** 2) for j in range(p)])
    thb = np.concatenate([var_b, mu_b]) if ms else var_b
    llb = bmodel.loglik(thb)
    Tb = max(2.0 * (ll1 - llb), 0.0)
    dfb = pstar - bmodel.q
    cb = np.nan
    pb = None
    if robust:
        pb = _sem_yb_parts(bmodel, thb, h1mu, h1Sig, information)
        cb = pb['trace'] / dfb
    Tb_s = Tb / cb if robust else Tb

    # ── information criteria ────────────────────────────────────────────────────
    aic = -2.0 * ll0 + 2.0 * q
    bic = -2.0 * ll0 + q * np.log(N)
    sabic = -2.0 * ll0 + q * np.log((N + 2.0) / 24.0)

    mu_hat, Sig_hat = model.moments(th)
    srmr, srmr_nomean = _sem_srmr(h1mu, h1Sig, mu_hat, Sig_hat, ms)

    fit = {'N': N, 'npar': q, 'df': df, 'chisq': T, 'pvalue': float(_st.chi2.sf(T, df)) if df > 0 else np.nan,
           'baseline_chisq': Tb, 'baseline_df': dfb, 'baseline_pvalue': float(_st.chi2.sf(Tb, dfb)),
           'logl': ll0, 'unrestricted_logl': ll1, 'aic': aic, 'bic': bic, 'sabic': sabic,
           'srmr': srmr, 'srmr_nomean': srmr_nomean, 'estimator': est, 'fiml': fiml_flag, 'meanstructure': ms,
           'information': information, 'robust': robust, 'npatterns': len(model.patterns), 'gmax': gmax}
    fit['cfi'], fit['tli'] = _sem_fit_cfi_tli(T, df, Tb, dfb)
    fit['rmsea'] = _sem_rmsea(T, df, N)
    fit['rmsea_ci_lower'], fit['rmsea_ci_upper'] = _sem_rmsea_ci(T, df, N)
    fit['rmsea_pvalue'] = float(1 - _st.ncx2.cdf(T, df, N * df * 0.05 ** 2)) if df > 0 else np.nan
    fit['rmsea_notclose_pvalue'] = float(_st.ncx2.cdf(T, df, N * df * 0.08 ** 2)) if df > 0 else np.nan
    # NFI / GFI / AGFI exactly as lavaan: GFI = 1 - d'Vd / o'Vo with o = sample moments (available-case means and
    # pairwise covariances when data are incomplete), est = model-implied moments, V = structured h1 expected information
    fit['nfi'] = (Tb - T) / Tb if Tb > 0 else np.nan
    try:
        smu, sS = _sem_sample_moments(X)
        o_ = np.concatenate([smu, sS[model._ii, model._jj]]) if ms else sS[model._ii, model._jj]
        e_ = np.concatenate([mu_hat, Sig_hat[model._ii, model._jj]]) if ms else Sig_hat[model._ii, model._jj]
        V_ = model.info_h1_expected(mu_hat, Sig_hat)
        d_ = o_ - e_
        fit['gfi'] = float(1.0 - d_ @ V_ @ d_ / (o_ @ V_ @ o_))
        fit['agfi'] = float(1.0 - (len(o_) / df) * (1.0 - fit['gfi'])) if df > 0 else 1.0
    except Exception:
        fit['gfi'] = fit['agfi'] = np.nan

    if robust:
        fit['scaling_factor'] = c
        fit['chisq_scaled'] = T_s
        fit['pvalue_scaled'] = float(_st.chi2.sf(T_s, df)) if df > 0 else np.nan
        fit['baseline_scaling_factor'] = cb
        fit['baseline_chisq_scaled'] = Tb_s
        fit['baseline_pvalue_scaled'] = float(_st.chi2.sf(Tb_s, dfb))
        fit['cfi_scaled'], fit['tli_scaled'] = _sem_fit_cfi_tli(T_s, df, Tb_s, dfb)
        df2 = parts['trace']
        fit['rmsea_scaled'] = _sem_rmsea(T, df2, N)
        fit['rmsea_ci_lower_scaled'], fit['rmsea_ci_upper_scaled'] = _sem_rmsea_ci(T, df2, N)
        fit['rmsea_pvalue_scaled'] = float(1 - _st.ncx2.cdf(T, df2, N * df2 * 0.05 ** 2)) if df2 > 0 else np.nan
        fit['rmsea_notclose_pvalue_scaled'] = float(_st.ncx2.cdf(T, df2, N * df2 * 0.08 ** 2)) if df2 > 0 else np.nan
        if fiml_flag:
            # lavaan's FIML-corrected robust indices (Zhang & Savalei, 2023; lav_fit_fiml_corrected, version V3)
            Wm = model.info_h1_observed(h1mu, h1Sig)
            Wmi = np.linalg.inv(Wm)
            S1 = model.scores_h1(h1mu, h1Sig)
            Jm = S1.T @ S1 / N
            Gam = Wmi @ Jm @ Wmi

            def _complete_stat(mu_m, Sig_m):
                Sinv = np.linalg.inv(Sig_m)
                d = h1mu - mu_m
                F = (np.linalg.slogdet(Sig_m)[1] - np.linalg.slogdet(h1Sig)[1] + np.trace(h1Sig @ Sinv) - p
                     + float(d @ Sinv @ d))
                return N * F

            Sinv_t = np.linalg.inv(h1Sig)
            Wc = np.zeros((model.d, model.d))
            Wc[:p, :p] = Sinv_t
            Dk = _sem_dup(p)
            Wc[p:, p:] = 0.5 * Dk.T @ np.kron(Sinv_t, Sinv_t) @ Dk

            def _c_hat(Dm_, dfx):
                Ei = np.linalg.inv(Dm_.T @ Wm @ Dm_)
                U = Wm - Wm @ Dm_ @ Ei @ Dm_.T @ Wm
                k = float(np.trace(U @ Wmi @ Wc @ Wmi @ U @ Gam))
                return k / dfx

            XX3 = _complete_stat(mu_hat, Sig_hat)
            c3 = _c_hat(parts['Delta'], df)
            mu_b_hat, Sig_b_hat = bmodel.moments(thb)
            XX3n = _complete_stat(mu_b_hat, Sig_b_hat)
            c3n = _c_hat(bmodel.delta(thb), dfb)
            fit['XX3'], fit['c_hat3'], fit['XX3_null'], fit['c_hat3_null'] = XX3, c3, XX3n, c3n
            fit['cfi_robust'], fit['tli_robust'] = _sem_fit_cfi_tli(XX3, df, XX3n, dfb, c3, c3n)
            fit['rmsea_robust'] = _sem_rmsea(XX3, df, N, c3)
            lo, up = _sem_rmsea_ci(XX3 / c3, df, N, c3)
            fit['rmsea_ci_lower_robust'], fit['rmsea_ci_upper_robust'] = lo, up
            fit['rmsea_pvalue_robust'] = float(1 - _st.ncx2.cdf(XX3 / c3, df, N * df / c3 * 0.05 ** 2))
            fit['rmsea_notclose_pvalue_robust'] = float(_st.ncx2.cdf(XX3 / c3, df, N * df / c3 * 0.08 ** 2))
        else:
            fit['cfi_robust'], fit['tli_robust'] = _sem_fit_cfi_tli(T, df, Tb, dfb, c, cb)
            fit['rmsea_robust'] = _sem_rmsea(T, df, N, c)
            lo, up = _sem_rmsea_ci(T_s, df, N, c)
            fit['rmsea_ci_lower_robust'], fit['rmsea_ci_upper_robust'] = lo, up
            fit['rmsea_pvalue_robust'] = float(1 - _st.ncx2.cdf(T_s, df, N * df / c * 0.05 ** 2))
            fit['rmsea_notclose_pvalue_robust'] = float(_st.ncx2.cdf(T_s, df, N * df / c * 0.08 ** 2))

    # ── parameter table pieces ──────────────────────────────────────────────────
    z = np.where(se > 0, th / np.where(se > 0, se, np.nan), np.nan)
    pv = 2 * _st.norm.sf(np.abs(z))
    return {'ins_aug': ins, 'theta': th, 'se': se, 'z': z, 'p': pv, 'vcov': vcov, 'fit': fit, 'spec': spec, 'model': model,
            'h1mu': h1mu, 'h1Sig': h1Sig, 'mu_hat': mu_hat, 'Sig_hat': Sig_hat, 'ns': model.ns, 'ms': ms,
            'information': information, 'parts': parts}


def _sem_update_table(ins, res, observed):
    """Write the engine's estimates / SE / z / p into a copy of semopy's parameter table (and append intercept rows)."""
    ins2 = res.get('ins_aug', ins).copy().reset_index(drop=True)
    ns = res['ns']
    for c, k in enumerate(res['spec']['free_rows']):
        ins2.at[k, 'Estimate'] = float(res['theta'][c])
        ins2.at[k, 'Std. Err'] = float(res['se'][c])
        ins2.at[k, 'z-value'] = float(res['z'][c]) if np.isfinite(res['z'][c]) else '-'
        ins2.at[k, 'p-value'] = float(res['p'][c]) if np.isfinite(res['p'][c]) else '-'
    if res['ms']:
        rows = []
        for r, ai in enumerate(res['spec']['alpha_idx']):
            v = res['spec']['names'][ai]
            c = ns + r
            rows.append({'lval': v, 'op': '~1', 'rval': '1', 'Estimate': float(res['theta'][c]),
                         'Std. Err': float(res['se'][c]), 'z-value': float(res['z'][c]) if np.isfinite(res['z'][c]) else '-',
                         'p-value': float(res['p'][c]) if np.isfinite(res['p'][c]) else '-'})
        ins2 = pd.concat([ins2, pd.DataFrame(rows)], ignore_index=True)
    return ins2


def _cfa_standardize(ins, observed, latents):
    """Model-implied Std.all and Std.lv for every row of the parameter table (lavaan conventions).

    Std.all: every variable scaled by its model-implied SD.  Std.lv: only latent variables scaled.
    Rows of type '~1' (intercepts) are standardised too: Std.all = intercept / SD(y), Std.lv = intercept.
    Returns two DataFrames with columns lval, op, rval, 'Est. Std'."""
    base_ins = ins[ins['op'].isin(['~', '~~'])].reset_index(drop=True)
    names, idx, A, O, specs = _cfa_ram_setup(base_ins, observed)
    Sig = _cfa_sigma_all(A, O)
    _dg = np.diag(Sig)
    # a non-positive model-implied variance (Heywood case) has no SD: its standardised values are undefined (NA, as lavaan)
    sd = np.where(_dg > 0, np.sqrt(np.abs(_dg)), np.nan)
    sdlv = np.array([sd[i] if names[i] in latents else 1.0 for i in range(len(names))])
    endo = np.any(A != 0, axis=1)
    ins = ins.reset_index(drop=True)
    all_vals = np.full(len(ins), np.nan)
    lv_vals = np.full(len(ins), np.nan)
    pos = {(r['lval'], r['op'], r['rval']): k for k, r in ins.iterrows()}
    for k0, typ, i, j, _free in specs:
        r = base_ins.iloc[k0]
        k = pos[(r['lval'], r['op'], r['rval'])]
        est = float(r['Estimate'])
        if typ == 'A':
            all_vals[k] = est * sd[j] / sd[i]
            lv_vals[k] = est * sdlv[j] / sdlv[i]
        else:
            # lavaan: a covariance between two ENDOGENOUS variables is a residual covariance (Theta / Psi) and is
            # standardised by the residual SDs; covariances of exogenous variables use the total SDs.
            if i != j and endo[i] and endo[j]:
                ri = np.sqrt(O[i, i]) if O[i, i] > 0 else np.nan
                rj = np.sqrt(O[j, j]) if O[j, j] > 0 else np.nan
                all_vals[k] = est / (ri * rj)
                lv_vals[k] = est / (sdlv[i] * sdlv[j])
            else:
                all_vals[k] = est / (sd[i] * sd[j])
                lv_vals[k] = est / (sdlv[i] * sdlv[j])
    for k, r in ins.iterrows():
        if r['op'] == '~1' and r['lval'] in idx:
            i = idx[r['lval']]
            est = float(r['Estimate'])
            all_vals[k] = est / sd[i]
            lv_vals[k] = est / sdlv[i]
    base = ins[['lval', 'op', 'rval']].copy().reset_index(drop=True)
    d_all, d_lv = base.copy(), base.copy()
    d_all['Est. Std'] = all_vals
    d_lv['Est. Std'] = lv_vals
    return d_all, d_lv


# ══════════════════════════════════════════════════════════════════════════════
# PSYCH-EQUIVALENT EXPLORATORY FACTOR ANALYSIS ENGINE
#   Port of R's psych::fa() / psych::principal() together with GPArotation and stats::varimax / promax, so that
#   loadings, communalities, factor correlations and variance accounted for agree with R.
#   Extraction : minres, uls, ml, pa (principal axis), wls, gls, principal (PCA)
#   Rotation   : none, varimax, quartimax, equamax, promax, oblimin, quartimin, geominQ, bentlerQ
# ══════════════════════════════════════════════════════════════════════════════
_EFA_EXTRACTIONS = ['minres', 'ml', 'pa', 'uls', 'wls', 'gls', 'principal']
_EFA_ROTATIONS = ['promax', 'oblimin', 'varimax', 'quartimax', 'equamax', 'quartimin', 'geominQ', 'bentlerQ', 'none']
_EFA_ORTHOGONAL = {'varimax', 'quartimax', 'equamax', 'none'}


def _efa_eigh(M):
    """Eigen-decomposition with eigenvalues in decreasing order (like R's eigen())."""
    w, V = np.linalg.eigh((M + M.T) / 2.0)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


def _efa_smc(R):
    """Squared multiple correlations (psych::smc), bounded to [0, 1]."""
    d = np.diag(np.linalg.pinv(R))
    s = 1.0 - 1.0 / d
    return np.clip(np.where(np.isfinite(s), s, 1.0), 0.0, 1.0)


# ── rotation criteria (GPArotation) ────────────────────────────────────────────
def _vgq_oblimin(L, gam=0.0):
    k = L.shape[1]
    X = (L ** 2) @ (np.ones((k, k)) - np.eye(k))
    if gam != 0:
        p = L.shape[0]
        X = (np.eye(p) - np.full((p, p), gam / p)) @ X
    return L * X, float(np.sum(L ** 2 * X) / 4.0)


def _vgq_quartimax(L):
    return -L ** 3, float(-np.sum((L ** 2) ** 2) / 4.0)


def _vgq_geomin(L, delta=0.01):
    p, k = L.shape
    L2 = L ** 2 + delta
    pro = np.exp(np.log(L2).sum(axis=1) / k)
    return (2.0 / k) * (L / L2) * pro[:, None], float(pro.sum())


def _vgq_bentler(L):
    L2 = L ** 2
    M = L2.T @ L2
    D = np.diag(np.diag(M))
    Gq = -L * (L2 @ (np.linalg.inv(M) - np.linalg.inv(D)))
    return Gq, float(-(np.linalg.slogdet(M)[1] - np.linalg.slogdet(D)[1]) / 4.0)


def _vgq_cf(L, kappa):
    p, k = L.shape
    N = np.ones((k, k)) - np.eye(k)
    M = np.ones((p, p)) - np.eye(p)
    L2 = L ** 2
    f1 = (1 - kappa) * np.sum(L2 * (L2 @ N)) / 4.0
    f2 = kappa * np.sum(L2 * (M @ L2)) / 4.0
    Gq = (1 - kappa) * L * (L2 @ N) + kappa * L * (M @ L2)
    return Gq, float(f1 + f2)


def _gpa_orth(A, vgq, eps=1e-5, maxit=1000):
    """GPForth (Bernaards & Jennrich, 2005), identical to GPArotation::GPForth with normalize = FALSE."""
    k = A.shape[1]
    T = np.eye(k)
    al = 1.0
    L = A @ T
    Gq, f = vgq(L)
    G = A.T @ Gq
    for _ in range(maxit + 1):
        M = T.T @ G
        S = (M + M.T) / 2.0
        Gp = G - T @ S
        s = np.sqrt(np.sum(Gp ** 2))
        if s < eps:
            break
        al *= 2.0
        for _i in range(11):
            X = T - al * Gp
            U, _d, Vt = np.linalg.svd(X)
            Tt = U @ Vt
            L = A @ Tt
            Gqt, ft = vgq(L)
            if ft < (f - 0.5 * s ** 2 * al):
                break
            al /= 2.0
        T = Tt
        f = ft
        G = A.T @ Gqt
    return A @ T, T


def _gpa_obl(A, vgq, eps=1e-5, maxit=1000):
    """GPFoblq, identical to GPArotation::GPFoblq with normalize = FALSE. Returns pattern loadings, Phi, Th."""
    k = A.shape[1]
    T = np.eye(k)
    al = 1.0
    L = A @ np.linalg.inv(T).T
    Gq, f = vgq(L)
    G = -(L.T @ Gq @ np.linalg.inv(T)).T
    for _ in range(maxit + 1):
        Gp = G - T @ np.diag(np.sum(T * G, axis=0))
        s = np.sqrt(np.sum(Gp ** 2))
        if s < eps:
            break
        al *= 2.0
        for _i in range(11):
            X = T - al * Gp
            v = 1.0 / np.sqrt(np.sum(X ** 2, axis=0))
            Tt = X @ np.diag(v)
            L = A @ np.linalg.inv(Tt).T
            Gqt, ft = vgq(L)
            if f - ft > 0.5 * s ** 2 * al:
                break
            al /= 2.0
        T = Tt
        f = ft
        G = -(L.T @ Gqt @ np.linalg.inv(Tt)).T
    return L, T.T @ T, T


def _r_varimax(x, normalize=True, eps=1e-5):
    """stats::varimax"""
    nc = x.shape[1]
    if nc < 2:
        return x, np.eye(1)
    if normalize:
        sc = np.sqrt(np.sum(x ** 2, axis=1))
        x = x / sc[:, None]
    p = x.shape[0]
    TT = np.eye(nc)
    d = 0.0
    for _ in range(1000):
        z = x @ TT
        B = x.T @ (z ** 3 - z @ np.diag(np.sum(z ** 2, axis=0)) / p)
        U, sv, Vt = np.linalg.svd(B)
        TT = U @ Vt
        dpast = d
        d = float(np.sum(sv))
        if d < dpast * (1 + eps):
            break
    z = x @ TT
    if normalize:
        z = z * sc[:, None]
    return z, TT


def _r_promax(x, m=4):
    """Promax as used inside psych::Promax (varimax with normalisation, then the power target)."""
    z0, rot = _r_varimax(x)
    Q = z0 * np.abs(z0) ** (m - 1)
    U = np.linalg.lstsq(z0, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    z = z0 @ U
    U = rot @ U
    ui = np.linalg.inv(U)
    return z, ui @ ui.T


def _efa_rotate(L, rotate, fm):
    """Rotation exactly as psych::fa (and psych::principal for fm == 'principal'). Returns loadings, Phi (or None)."""
    nf = L.shape[1]
    if rotate == 'none' or nf < 2:
        return L, None
    if rotate == 'varimax':
        return _r_varimax(L)[0], None
    if rotate == 'quartimax':
        return _gpa_orth(L, _vgq_quartimax)[0], None
    if rotate == 'equamax':
        kappa = nf / (2.0 * L.shape[0])
        return _gpa_orth(L, lambda M: _vgq_cf(M, kappa))[0], None
    if rotate == 'promax':
        if fm == 'principal':                            # psych::principal -> stats::promax, Phi = cov2cor(U^-1 U^-T)
            z, rot = _r_varimax(L)
            Q = z * np.abs(z) ** 3
            U = np.linalg.lstsq(z, Q, rcond=None)[0]
            d = np.diag(np.linalg.inv(U.T @ U))
            U = U @ np.diag(np.sqrt(d))
            zz = z @ U
            U = rot @ U
            ui = np.linalg.inv(U)
            Ph = ui @ ui.T
            sd = np.sqrt(np.diag(Ph))
            return zz, Ph / np.outer(sd, sd)
        h2 = np.sum(L ** 2, axis=1)                      # psych::fa -> kaiser(Promax): Kaiser-normalised
        z, Ph = _r_promax(L / np.sqrt(h2)[:, None])
        return z * np.sqrt(h2)[:, None], Ph
    crit = {'oblimin': _vgq_oblimin, 'quartimin': lambda M: _vgq_oblimin(M, 0.0),
            'geominQ': _vgq_geomin, 'bentlerQ': _vgq_bentler}
    if rotate in crit:
        Lr, Ph, _T = _gpa_obl(L, crit[rotate])
        return Lr, Ph
    raise ValueError(f"Unknown rotation '{rotate}'")


# ── extraction ────────────────────────────────────────────────────────────────
def _efa_lbfgsb(fun, jac, start, upper):
    """optim(method = 'L-BFGS-B', lower = .005, upper, parscale = .01) as psych calls it."""
    from scipy.optimize import minimize
    ps = 0.01
    res = minimize(lambda y: fun(y * ps), np.asarray(start) / ps, jac=lambda y: jac(y * ps) * ps,
                   method='L-BFGS-B', bounds=[(0.005 / ps, upper / ps)] * len(start),
                   options={'maxcor': 5, 'ftol': 1e7 * np.finfo(float).eps, 'gtol': 0.0, 'maxiter': 100, 'maxfun': 15000})
    return res.x * ps


def _efa_extract(R, nf, fm, min_err=0.001, max_iter=50):
    """Unrotated factor solution as psych::fa computes it. Returns dict(loadings, e_values, values, comm)."""
    p = R.shape[0]
    e_values = _efa_eigh(R)[0]
    smc = _efa_smc(R)
    upper = max(float(smc.max()), 1.0)
    start = np.diag(R) - smc
    if nf > 1 and abs(smc.sum() - nf) < 1e-12:
        start = np.full(nf, 0.5)

    def wls_out(psi):
        S = R.copy()
        S[np.diag_indices(p)] = np.diag(S) - psi
        w, V = _efa_eigh(S)
        return V[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))

    def ml_out(psi):
        sc = 1.0 / np.sqrt(psi)
        w, V = _efa_eigh(R * np.outer(sc, sc))
        return np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))

    if fm == 'pa':
        Rm = R.copy()
        Rm[np.diag_indices(p)] = smc
        comm = float(np.sum(np.diag(Rm)))
        err, i = comm, 1
        while err > min_err:
            w, V = _efa_eigh(Rm)
            L = V[:, :nf] * np.sqrt(w[:nf])
            new = np.sum(L ** 2, axis=1)
            comm1 = float(new.sum())
            Rm[np.diag_indices(p)] = new
            err = abs(comm - comm1)
            comm = comm1
            i += 1
            if i > max_iter:
                err = 0
        return {'loadings': L, 'e_values': e_values, 'values': w, 'comm': new}

    if fm in ('minres', 'uls'):
        def f(psi):
            S = R.copy()
            S[np.diag_indices(p)] = 1.0 - psi
            w, V = _efa_eigh(S)
            w = np.where(w < np.finfo(float).eps, 100 * np.finfo(float).eps, w)
            Lm = V[:, :nf] * np.sqrt(w[:nf])
            res = S - Lm @ Lm.T
            return float(np.sum(res[np.tril_indices(p, -1)] ** 2)) if fm == 'minres' else float(np.sum(res ** 2))

        def g(psi):
            w, V = _efa_eigh(R - np.diag(psi))
            Lm = V[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R)
        psi = _efa_lbfgsb(f, g, np.diag(R) - smc, upper)
        L = wls_out(psi)
    elif fm == 'ml':
        def f(psi):
            sc = 1.0 / np.sqrt(psi)
            e = _efa_eigh(R * np.outer(sc, sc))[0][nf:]
            return -(float(np.sum(np.log(e) - e)) - nf + p)

        def g(psi):
            sc = 1.0 / np.sqrt(psi)
            w, V = _efa_eigh(R * np.outer(sc, sc))
            Lm = np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R) / psi ** 2
        psi = _efa_lbfgsb(f, g, start, upper)
        L = ml_out(psi)
    elif fm in ('wls', 'gls'):
        Sinv = np.linalg.inv(R)
        sdinv = np.diag(1.0 / np.diag(Sinv))

        def f(psi):
            S = R.copy()
            S[np.diag_indices(p)] = 1.0 - psi
            w, V = _efa_eigh(S)
            w = np.where(w < np.finfo(float).eps, 100 * np.finfo(float).eps, w)
            Lm = V[:, :nf] * np.sqrt(w[:nf])
            D = S - Lm @ Lm.T
            if fm == 'wls':
                return float(np.sum(sdinv @ (D ** 2) @ sdinv))
            return float(np.sum((Sinv @ D) ** 2))

        def g(psi):                                             # psych uses FAgr.minres2 for both (mirrored exactly)
            sc = 1.0 / np.sqrt(psi)
            w, V = _efa_eigh(R * np.outer(sc, sc))
            Lm = np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R) / psi ** 2
        psi = _efa_lbfgsb(f, g, smc, upper)
        L = wls_out(psi)
    else:
        raise ValueError(f"Unknown extraction '{fm}'")
    model = L @ L.T
    S = R.copy()
    S[np.diag_indices(p)] = np.diag(model)
    return {'loadings': L, 'e_values': e_values, 'values': _efa_eigh(S)[0], 'comm': 1.0 - psi}


class _EFAResult:
    """psych::fa()-equivalent result with a factor_analyzer-like interface."""

    def __init__(self, R, nf, fm='minres', rotate='oblimin', n_obs=None, items=None):
        R = np.asarray(R, dtype=float)
        p = R.shape[0]
        if nf < 1 or nf > p:
            raise ValueError("Number of factors must be between 1 and the number of items.")
        self.R, self.nf, self.fm, self.rotate, self.n_obs = R, nf, fm, rotate, n_obs
        self.items = items
        if fm == 'principal':
            w, V = _efa_eigh(R)
            self.e_values = w.copy()
            w2 = np.where(w < np.finfo(float).eps, np.finfo(float).eps, w)
            L = (V * np.sqrt(w2))[:, :nf]
            self.values = w.copy()
        else:
            ex = _efa_extract(R, nf, fm)
            L, self.e_values, self.values = ex['loadings'], ex['e_values'], ex['values']
        L = L.reshape(p, nf)
        s = np.sign(L.sum(axis=0))
        s[s == 0] = 1.0
        L = L * s
        L[L == 0] = 1e-15
        self.unrotated_ = L.copy()
        h2 = np.sum(L ** 2, axis=1)                         # = diag(model); invariant to rotation
        Lr, Phi = _efa_rotate(L, rotate, fm)
        sg = np.sign(Lr.sum(axis=0))
        sg[sg == 0] = 1.0
        Lr = Lr * sg
        if Phi is not None:
            Phi = np.diag(sg) @ Phi @ np.diag(sg)
        if nf > 1:
            ev_rot = np.sum(Lr ** 2, axis=0) if Phi is None else np.diag(Phi @ Lr.T @ Lr)
            order = np.argsort(-ev_rot, kind='stable')
            Lr = Lr[:, order]
            if Phi is not None:
                Phi = Phi[np.ix_(order, order)]
        self.loadings_ = Lr
        self.phi_ = Phi
        self.structure_ = Lr if Phi is None else Lr @ Phi
        self._h2 = h2
        self.oblique = Phi is not None

    def get_communalities(self):
        return self._h2

    def get_uniquenesses(self):
        return 1.0 - self._h2

    def get_factor_variance(self):
        """(SS loadings, proportion of total variance, cumulative proportion) as in psych's Vaccounted."""
        L = self.loadings_
        vx = np.diag(self.phi_ @ L.T @ L) if self.phi_ is not None else np.sum(L ** 2, axis=0)
        vtotal = float(np.sum(self._h2 + (1.0 - self._h2)))
        return vx, vx / vtotal, np.cumsum(vx / vtotal)


def _efa_kmo(R):
    """Kaiser-Meyer-Olkin measure (psych::KMO): overall MSA and per-item MSA from the anti-image correlations."""
    Ri = np.linalg.inv(R)
    Q = -Ri / np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    np.fill_diagonal(Q, 0.0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0.0)
    r2c, q2c = np.sum(R0 ** 2, axis=0), np.sum(Q ** 2, axis=0)
    return float(np.sum(R0 ** 2) / (np.sum(R0 ** 2) + np.sum(Q ** 2))), r2c / (r2c + q2c)


def _efa_bartlett(R, n):
    """Bartlett's test of sphericity (psych::cortest.bartlett)."""
    from scipy import stats as _st
    p = R.shape[0]
    chi = -(n - 1 - (2 * p + 5) / 6.0) * np.linalg.slogdet(R)[1]
    df = p * (p - 1) / 2.0
    return float(chi), float(_st.chi2.sf(chi, df))


# ══════════════════════════════════════════════════════════════════════════════
# BAYESIAN REPORTING HELPERS  (APA 7 / van Doorn et al., 2021 reporting guidance)
#   exact posteriors on a grid; Bayes factors; prior specification strings
# ══════════════════════════════════════════════════════════════════════════════
def _bayes_trapz(y, x):
    f = getattr(np, 'trapezoid', None) or np.trapz
    return f(y, x)


def _bayes_grid_summary(x, dens, level=0.95):
    """Posterior summaries from an (unnormalised) density on a grid.
    Returns mean, median, equal-tailed interval, highest-density interval (shortest interval) and P(x > 0)."""
    x = np.asarray(x, dtype=float)
    d = np.asarray(dens, dtype=float)
    o = np.argsort(x)
    x, d = x[o], d[o]
    d = np.where(np.isfinite(d) & (d > 0), d, 0.0)
    area = _bayes_trapz(d, x)
    d = d / area
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])
    cdf = cdf / cdf[-1]
    mean = float(_bayes_trapz(x * d, x))
    median = float(np.interp(0.5, cdf, x))
    a = (1 - level) / 2
    eti = (float(np.interp(a, cdf, x)), float(np.interp(1 - a, cdf, x)))
    j = np.searchsorted(cdf, cdf + level)
    ok = j < len(x)
    idx = np.nonzero(ok)[0]
    widths = x[j[ok]] - x[idx]
    k = int(np.argmin(widths))
    hdi = (float(x[idx[k]]), float(x[j[ok][k]]))
    p_pos = float(1.0 - np.interp(0.0, x, cdf))
    return {'mean': mean, 'median': median, 'eti': eti, 'hdi': hdi, 'p_pos': p_pos}


def _bayes_corr(r, n, kappa=1.0):
    """Exact Bayesian inference for a Pearson correlation (Ly, Verhagen & Wagenmakers, 2016).

    Prior: stretched beta, rho ~ 2*Beta(1/kappa, 1/kappa) - 1 on (-1, 1); kappa = 1 is the uniform prior
    (JASP / pingouin default).  Likelihood: exact sampling density of r given rho.
    Returns BF10, BF01 and posterior summaries of rho (mean, median, 95% equal-tailed and HDI credible intervals).
    """
    from scipy.special import gammaln, hyp2f1, betaln
    r = float(np.clip(r, -0.999999, 0.999999))
    n = int(n)
    s = (1 - r * r) / np.sqrt(max(n, 2))
    g = np.concatenate([np.linspace(-1, 1, 6001),
                        np.linspace(max(-1, r - 10 * s), min(1, r + 10 * s), 6001)])
    rho = np.unique(np.clip(g, -0.999999, 0.999999))

    def loglik(p):
        return (np.log(n - 2) + gammaln(n - 1) - 0.5 * np.log(2 * np.pi) - gammaln(n - 0.5)
                + 0.5 * (n - 1) * np.log1p(-p * p) + 0.5 * (n - 4) * np.log1p(-r * r)
                - (n - 1.5) * np.log1p(-p * r) + np.log(hyp2f1(0.5, 0.5, n - 0.5, (1 + p * r) / 2)))
    a = 1.0 / kappa
    u = (rho + 1) / 2
    logprior = (a - 1) * np.log(u) + (a - 1) * np.log1p(-u) - betaln(a, a) - np.log(2.0)
    ll = loglik(rho)
    ll0 = float(loglik(np.array([0.0]))[0])
    _L = ll + logprior - ll0
    _L = np.where(np.isfinite(_L), _L, -np.inf)
    _M = float(np.max(_L))
    with np.errstate(over='ignore'):
        bf10 = float(np.exp(_M) * _bayes_trapz(np.exp(_L - _M), rho))   # log-scale scaling: no overflow for strong correlations
    post = np.exp(ll + logprior - np.max(ll + logprior))
    out = _bayes_grid_summary(rho, post)
    out.update({'bf10': bf10, 'bf01': 1.0 / bf10 if bf10 > 0 else np.inf, 'kappa': kappa})
    return out


def _nct_logpdf_gh(t, df, nc):
    """Log density of the non-central t distribution, log f(t; df, nc), for a vector of non-centrality parameters.

    Uses f(t) = int_0^inf phi(t*s - nc) * s * f_S(s) ds with S = sqrt(chi2_df / df). The log-integrand is concave in s, its mode
    has a closed form, and the integral is evaluated by 96-node Gauss-Hermite quadrature centred on the mode (log-sum-exp), so it
    never overflows. Accurate to ~1e-8 on the log scale for df >= 20 (checked against scipy where scipy is finite)."""
    from scipy.special import gammaln
    t = float(t); nu = float(df)
    lam = np.atleast_1d(np.asarray(nc, dtype=float))
    A = t * t + nu
    m = (t * lam + np.sqrt(t * t * lam * lam + 4.0 * nu * A)) / (2.0 * A)
    x, wq = np.polynomial.hermite.hermgauss(96)
    sig = 1.0 / np.sqrt(A + nu / m ** 2)
    s = m[:, None] + np.sqrt(2.0) * sig[:, None] * x[None, :]
    with np.errstate(all='ignore'):
        h = (-0.5 * np.log(2 * np.pi) - 0.5 * (t * s - lam[:, None]) ** 2 + np.log(s)
             + (nu / 2 - 1) * np.log(nu * s * s) - nu * s * s / 2 - (nu / 2) * np.log(2.0) - gammaln(nu / 2)
             + np.log(2 * nu * s))
    h = np.where(s > 0, h, -np.inf)
    g = h + x[None, :] ** 2 + np.log(wq)[None, :]
    mx = g.max(axis=1)
    return mx + np.log(np.exp(g - mx[:, None]).sum(axis=1)) + np.log(np.sqrt(2.0) * sig)


def _nct_logpdf(t, df, nc):
    """Overflow-safe non-central t log density. scipy >= 1.15 (Boost) raises OverflowError for large non-centrality parameters,
    so for df >= 20 the stable quadrature above is used throughout; for small df scipy is used and any element it cannot
    evaluate falls back to the quadrature."""
    from scipy import stats as _st
    nc = np.atleast_1d(np.asarray(nc, dtype=float))
    if df >= 20:
        return _nct_logpdf_gh(t, df, nc)
    try:
        with np.errstate(all='ignore'):
            out = np.asarray(_st.nct.logpdf(t, df, nc), dtype=float)
    except Exception:
        out = np.full(nc.shape, np.nan)
    bad = ~np.isfinite(out)
    for i in np.nonzero(bad)[0]:
        try:
            with np.errstate(all='ignore'):
                v = float(_st.nct.logpdf(t, df, nc[i]))
        except Exception:
            v = np.nan
        out[i] = v if np.isfinite(v) else float(_nct_logpdf_gh(t, df, nc[i:i + 1])[0])
    return out


def _bayes_t(t, n_eff, df, r=0.707):
    """Bayesian t-test (Rouder et al., 2009): JZS prior delta ~ Cauchy(0, r).
    t = pooled/paired t statistic; n_eff = n1*n2/(n1+n2) (independent) or n (paired / one sample).
    Returns BF10, BF01 and posterior summaries of the standardised effect size delta."""
    from scipy import stats as _st
    t = float(t)
    d_hat = t / np.sqrt(n_eff)
    se = 1.0 / np.sqrt(n_eff)
    g = np.concatenate([np.linspace(-6, 6, 4001),
                        np.linspace(d_hat - 12 * se, d_hat + 12 * se, 4001)])
    delta = np.unique(g)
    ll = _nct_logpdf(t, df, delta * np.sqrt(n_eff))
    ll0 = float(_st.t.logpdf(t, df))
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    logprior = _st.cauchy.logpdf(delta, scale=r)
    _L = ll + logprior - ll0
    _M = float(np.max(_L))
    with np.errstate(over='ignore'):
        bf10 = float(np.exp(_M) * _bayes_trapz(np.exp(_L - _M), delta))   # log-scale scaling: no overflow for very large t
    post = np.exp(ll + logprior - np.max(ll + logprior))
    out = _bayes_grid_summary(delta, post)
    out.update({'bf10': bf10, 'bf01': 1.0 / bf10 if bf10 > 0 else np.inf, 'r': r})
    return out


def _bayes_fmt_bf(x):
    """Bayes factors: fixed decimals in a readable range, scientific notation otherwise."""
    if x is None or not np.isfinite(x):
        return "> 1e308" if (x is not None and np.isposinf(x)) else "\u2014"
    if x >= 1e5 or x < 0.001:
        return f"{x:.2e}"
    if x >= 1000:
        return f"{x:,.0f}"
    return f"{x:.3f}"


def _bayes_narrative(bf10):
    """Plain-language statement of the evidence, expressed on the favoured hypothesis' scale."""
    if bf10 is not None and np.isposinf(bf10):
        return "The data are overwhelmingly more likely under H\u2081 than under H\u2080 (BF\u2081\u2080 > 1e308)."
    if bf10 is None or not np.isfinite(bf10) or bf10 <= 0:
        return ""
    if bf10 >= 1:
        return f"The data are {_bayes_fmt_bf(bf10)} times more likely under H\u2081 than under H\u2080 (BF\u2081\u2080 = {_bayes_fmt_bf(bf10)})."
    bf01 = 1.0 / bf10
    return (f"The data are {_bayes_fmt_bf(bf01)} times more likely under H\u2080 than under H\u2081 "
            f"(BF\u2080\u2081 = 1 / BF\u2081\u2080 = 1 / {_bayes_fmt_bf(bf10)} = {_bayes_fmt_bf(bf01)}).")



def _sna_addrow(form, label, widget):
    """Add a labelled control as two full-width rows (label above field). Keeps long labels fully visible in
    narrow side panels, independent of the app-wide form-layout adjustments."""
    if label:
        lb = QLabel(label)
        lb.setWordWrap(True)
        lb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        form.addRow(lb)
        widget.setAccessibleName(label.strip(" :"))
    form.addRow(widget)


class _SNAWheelFilter(QObject):
    """Makes the mouse wheel scroll a QScrollArea even when the pointer is over a matplotlib canvas
    (the canvas otherwise swallows wheel events).  Wheel = vertical, Shift+wheel = horizontal,
    Ctrl+wheel = zoom."""

    def __init__(self, scroll_area, zoom_cb, parent=None):
        super().__init__(parent)
        self._sa = scroll_area
        self._zoom = zoom_cb

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel:
            dy, dx = ev.angleDelta().y(), ev.angleDelta().x()
            mods = ev.modifiers()
            if mods & Qt.KeyboardModifier.ControlModifier:
                if dy:
                    self._zoom(1.12 if dy > 0 else 1 / 1.12)
            elif mods & Qt.KeyboardModifier.ShiftModifier:
                bar = self._sa.horizontalScrollBar()
                bar.setValue(bar.value() - int((dy or dx) * 0.9))
            else:
                v, h = self._sa.verticalScrollBar(), self._sa.horizontalScrollBar()
                if dy:
                    v.setValue(v.value() - int(dy * 0.9))
                if dx:
                    h.setValue(h.value() - int(dx * 0.9))
            ev.accept()
            return True
        return False


class _SNASubscaleDialog(QDialog):
    """Assign variables to named subscales / constructs and pick a colour for each."""

    def __init__(self, variables, assignment, colors, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define Subscales / Constructs")
        self.resize(560, 700)
        self._colors = dict(colors or {})
        lay = QVBoxLayout(self)

        lay.addWidget(QLabel("<b>1. Assign variables to subscales.</b> Select one or more rows, type a "
                             "name, then click <b>Assign</b>. You can also type directly in the Subscale column."))
        self.tbl = QTableWidget(len(variables), 2)
        self.tbl.setHorizontalHeaderLabels(["Variable", "Subscale"])
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setColumnWidth(0, 240)
        for r, v in enumerate(variables):
            it = QTableWidgetItem(str(v))
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 0, it)
            self.tbl.setItem(r, 1, QTableWidgetItem((assignment or {}).get(v, "")))
        lay.addWidget(self.tbl, 3)

        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Subscale name, e.g. Anxiety")
        b_assign = QPushButton("Assign to selected")
        b_clear = QPushButton("Clear selected")
        b_assign.clicked.connect(self._assign)
        b_clear.clicked.connect(self._clear_selected)
        self.name_edit.returnPressed.connect(self._assign)
        row.addWidget(self.name_edit, 1)
        row.addWidget(b_assign)
        row.addWidget(b_clear)
        lay.addLayout(row)

        lay.addWidget(QLabel("<b>2. Pick a colour for each subscale.</b> Click a colour button to change it."))
        self.col_tbl = QTableWidget(0, 2)
        self.col_tbl.setHorizontalHeaderLabels(["Subscale", "Colour"])
        self.col_tbl.horizontalHeader().setStretchLastSection(True)
        self.col_tbl.setColumnWidth(0, 240)
        self.col_tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        lay.addWidget(self.col_tbl, 2)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self.tbl.itemChanged.connect(self._on_item_changed)
        self._rebuild_colors()

    def _names(self):
        out = []
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            nm = it.text().strip() if it else ""
            if nm and nm not in out:
                out.append(nm)
        return out

    def _next_color(self):
        used = {c.lower() for c in self._colors.values()}
        for i in range(60):
            c = _sna_community_color(i)
            if c.lower() not in used:
                return c
        return '#CCCCCC'

    def _rebuild_colors(self):
        names = self._names()
        for nm in names:
            if nm not in self._colors:
                self._colors[nm] = self._next_color()
        self.col_tbl.setRowCount(len(names))
        for r, nm in enumerate(names):
            it = QTableWidgetItem(nm)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.col_tbl.setItem(r, 0, it)
            c = self._colors[nm]
            btn = QPushButton(c.upper())
            btn.setStyleSheet(f"background-color:{c}; color:{_sna_text_color(c)}; "
                              f"border:1px solid #6B7280; padding:4px; font-weight:bold;")
            btn.clicked.connect(lambda _=False, n=nm: self._pick(n))
            self.col_tbl.setCellWidget(r, 1, btn)

    def _pick(self, name):
        col = QColorDialog.getColor(QColor(self._colors.get(name, '#CCCCCC')), self, f"Colour for {name}")
        if col.isValid():
            self._colors[name] = col.name()
            self._rebuild_colors()

    def _on_item_changed(self, item):
        if item.column() == 1:
            self._rebuild_colors()

    def _set_selected(self, text):
        rows = sorted({i.row() for i in self.tbl.selectedIndexes()})
        self.tbl.blockSignals(True)
        for r in rows:
            self.tbl.setItem(r, 1, QTableWidgetItem(text))
        self.tbl.blockSignals(False)
        self._rebuild_colors()

    def _assign(self):
        name = self.name_edit.text().strip()
        if name:
            self._set_selected(name)

    def _clear_selected(self):
        self._set_selected("")

    def result_data(self):
        assignment = {}
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            nm = it.text().strip() if it else ""
            if nm:
                assignment[self.tbl.item(r, 0).text()] = nm
        colors = {n: self._colors[n] for n in set(assignment.values()) if n in self._colors}
        return assignment, colors


def _sna_draw_centrality_charts(G, strength, bet, clo, is_dark_mode, make_zoomable_chart):
    """Agent A: Strength / Betweenness / Closeness horizontal bar charts."""
    from matplotlib.figure import Figure

    metrics = [
        ("Strength",    strength),
        ("Betweenness", bet),
        ("Closeness",   clo),
    ]

    fig = Figure(figsize=(12, 5))
    fig.suptitle("Centrality Indices", fontsize=13, fontweight='bold',
                 color='white' if is_dark_mode else '#1E293B')

    if is_dark_mode:
        fig.patch.set_facecolor('#1F2937')
    else:
        fig.patch.set_facecolor('white')

    for idx, (title, data_dict) in enumerate(metrics, 1):
        ax = fig.add_subplot(1, 3, idx)
        ax.set_facecolor('#374151' if is_dark_mode else '#F8FAFC')

        text_col = 'white' if is_dark_mode else '#1E293B'

        # Sort descending (top = highest)
        nodes_sorted = sorted(data_dict.keys(), key=lambda n: data_dict.get(n, 0))
        values = [data_dict.get(n, 0) for n in nodes_sorted]

        bars = ax.barh(nodes_sorted, values,
                       color='#6EA8D8', edgecolor='#4A7CA8', linewidth=0.5, height=0.6)

        ax.axvline(0, color='grey', alpha=0.3, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
        ax.tick_params(colors=text_col, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#4B5563' if is_dark_mode else '#CBD5E1')
        ax.xaxis.label.set_color(text_col)
        ax.yaxis.label.set_color(text_col)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(text_col)
            lbl.set_fontsize(9 if idx == 1 else 8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return make_zoomable_chart(fig)



def _sna_weighted_betweenness(G):
    """Weighted betweenness using distance = 1/|weight| (signed weights would raise)."""
    import networkx as _nx
    D = _nx.Graph()
    D.add_nodes_from(G.nodes())
    for u, v, d in G.edges(data=True):
        D.add_edge(u, v, dist=1.0 / max(abs(d.get('weight', 1.0)), 1e-6))
    return _nx.betweenness_centrality(D, weight='dist', normalized=False)


def _sna_compute_bridge(G, membership=None):
    """
    Agent 4 (fixed): Compute bridge strength and bridge betweenness.
    Falls back gracefully when all nodes land in a single community:
    in that case Bridge Strength = raw weighted degree (so the chart
    always shows meaningful data), and Bridge Betweenness = standard
    betweenness centrality normalised to [0, N-paths].
    """
    import networkx as _nx

    all_nodes = list(G.nodes())
    zero_s = {n: 0.0 for n in all_nodes}
    zero_b = {n: 0.0 for n in all_nodes}

    if G.number_of_nodes() < 2:
        return zero_s, zero_b

    # Raw weighted strength (always computed — used as fallback)
    raw_strength = {}
    for node in all_nodes:
        raw_strength[node] = sum(
            abs(G[node][nb].get('weight', 1.0)) for nb in G[node]
        )

    if G.number_of_edges() == 0:
        return raw_strength, zero_b

    # Use the SAME grouping as the network plot (user subscales, or communities detected on |weight|).
    # (Detection on signed weights fails silently and collapsed everything into one community.)
    try:
        if membership:
            _names = list(dict.fromkeys(membership.get(n) for n in all_nodes))
            communities = [[n for n in all_nodes if membership.get(n) == g] for g in _names]
        else:
            _m, communities, _q = _sna_detect_communities(G, all_nodes)
    except Exception:
        communities = []

    single_community = len(communities) < 2

    if single_community:
        # No inter-community edges — show weighted degree and standard betweenness
        # so the chart is informative rather than blank.
        try:
            bet_raw = _sna_weighted_betweenness(G)
        except Exception:
            bet_raw = zero_b
        return raw_strength, bet_raw

    # Map node -> community index
    node_comm = {}
    for ci, comm in enumerate(communities):
        for node in comm:
            node_comm[node] = ci

    # Bridge Strength: |weight| of edges that cross community boundaries
    bridge_strength = {n: 0.0 for n in all_nodes}
    for u, v, edata in G.edges(data=True):
        if node_comm.get(u, -1) != node_comm.get(v, -2):
            w = abs(edata.get('weight', 1.0))
            bridge_strength[u] = bridge_strength.get(u, 0.0) + w
            bridge_strength[v] = bridge_strength.get(v, 0.0) + w

    # If bridge_strength is all zeros (edges exist but no cross-community ones
    # despite >1 community), fall back to raw strength so chart is not blank.
    if all(v == 0.0 for v in bridge_strength.values()):
        bridge_strength = raw_strength

    # Bridge Betweenness: shortest inter-community paths passing through v
    bridge_bet = {n: 0.0 for n in all_nodes}
    nodes_list = all_nodes
    for i, s in enumerate(nodes_list):
        for t in nodes_list[i + 1:]:
            if node_comm.get(s, -1) == node_comm.get(t, -2):
                continue
            try:
                path = _nx.shortest_path(G, s, t)
                for interior in path[1:-1]:
                    bridge_bet[interior] = bridge_bet.get(interior, 0.0) + 1.0
            except Exception:
                pass

    # If bridge_bet is all zeros fall back to standard betweenness
    if all(v == 0.0 for v in bridge_bet.values()):
        try:
            bridge_bet = _sna_weighted_betweenness(G)
        except Exception:
            pass

    return bridge_strength, bridge_bet


def _sna_draw_bridge_charts(G, bridge_strength, bridge_bet, is_dark_mode, make_zoomable_chart):
    """Agent 4 (fixed): Bridge Strength and Bridge Betweenness horizontal bar charts."""
    from matplotlib.figure import Figure

    panels = [
        ("Bridge Strength",    bridge_strength,  '#E8A87C', '#C4855A'),
        ("Bridge Betweenness", bridge_bet,        '#7EC8C8', '#4A9B9B'),
    ]

    n_nodes = G.number_of_nodes()
    fig_h   = max(4.5, n_nodes * 0.45 + 1.5)  # scale height to number of nodes
    fig = Figure(figsize=(12, fig_h))
    fig.suptitle("Bridge Analysis", fontsize=13, fontweight='bold',
                 color='white' if is_dark_mode else '#1E293B', y=0.98)

    fig.patch.set_facecolor('#1F2937' if is_dark_mode else 'white')
    text_col = 'white' if is_dark_mode else '#1E293B'
    ax_bg    = '#374151' if is_dark_mode else '#F8FAFC'
    sp_col   = '#4B5563' if is_dark_mode else '#CBD5E1'

    for idx, (title, data_dict, bar_col, edge_col) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 2, idx)
        ax.set_facecolor(ax_bg)
        for sp in ax.spines.values():
            sp.set_edgecolor(sp_col)

        if not data_dict:
            ax.text(0.5, 0.5, "No data", ha='center', va='center',
                    color=text_col, transform=ax.transAxes, fontsize=11)
            ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
            continue

        # Sort descending (highest at top)
        nodes_sorted = sorted(data_dict.keys(),
                              key=lambda n: data_dict.get(n, 0.0), reverse=True)
        values = [data_dict.get(n, 0.0) for n in nodes_sorted]

        # Draw bars bottom-to-top so highest stays at top visually with barh
        nodes_plot  = list(reversed(nodes_sorted))
        values_plot = list(reversed(values))

        bars = ax.barh(nodes_plot, values_plot,
                       color=bar_col, edgecolor=edge_col,
                       linewidth=0.6, height=0.6, alpha=0.88)

        # Value labels on bars
        x_max = max(abs(v) for v in values_plot) if values_plot else 1
        for bar, val in zip(bars, values_plot):
            label = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
            x_pos = bar.get_width() + x_max * 0.015
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                    label, va='center', ha='left',
                    color=text_col, fontsize=7.5)

        ax.axvline(0, color='grey', alpha=0.35, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
        ax.tick_params(colors=text_col, labelsize=8.5)
        ax.set_xlim(left=0, right=x_max * 1.22)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(text_col)
            lbl.set_fontsize(9)

    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2, w_pad=2.0)
    return make_zoomable_chart(fig)



def _lilliefors_norm(x):
    """Lilliefors (Kolmogorov-Smirnov) normality test; D and p identical to R's nortest::lillie.test
    (Dallal & Wilkinson, 1986 approximation, which Monte-Carlo checks show is accurate to ~0.005 for n >= 5)."""
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))])
    n = len(x)
    if n < 5:
        raise ValueError("sample size must be greater than 4")
    p = stats.norm.cdf((x - x.mean()) / x.std(ddof=1))
    i = np.arange(1, n + 1)
    K = float(max(np.max(i / n - p), np.max(p - (i - 1) / n)))
    if n <= 100:
        Kd, nd = K, n
    else:
        Kd, nd = K * (n / 100.0) ** 0.49, 100
    pv = np.exp(-7.01256 * Kd ** 2 * (nd + 2.78019) + 2.99587 * Kd * np.sqrt(nd + 2.78019) - 0.122119
                + 0.974598 / np.sqrt(nd) + 1.67997 / nd)
    if pv > 0.1:
        KK = (np.sqrt(n) - 0.01 + 0.85 / np.sqrt(n)) * K
        if KK <= 0.302:
            pv = 1.0
        elif KK <= 0.5:
            pv = 2.76773 - 19.828315 * KK + 80.709644 * KK ** 2 - 138.55152 * KK ** 3 + 81.218052 * KK ** 4
        elif KK <= 0.9:
            pv = -4.901232 + 40.662806 * KK - 97.490286 * KK ** 2 + 94.029866 * KK ** 3 - 32.355711 * KK ** 4
        elif KK <= 1.31:
            pv = 6.198765 - 19.558097 * KK + 23.186922 * KK ** 2 - 12.234627 * KK ** 3 + 2.423045 * KK ** 4
        else:
            pv = 0.0
    return K, float(pv)



def _r_wilcox_two_sample(x, y):
    """Mann-Whitney U test as R's wilcox.test(x, y): exact p when both n < 50 and there are no ties,
    otherwise the normal approximation with tie and continuity corrections. Returns (U, p)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ties = len(np.unique(np.concatenate([x, y]))) < len(x) + len(y)
    exact = (len(x) < 50 and len(y) < 50 and not ties)
    try:
        r = stats.mannwhitneyu(x, y, alternative='two-sided', method='exact' if exact else 'asymptotic', use_continuity=True)
    except TypeError:
        r = stats.mannwhitneyu(x, y, alternative='two-sided', use_continuity=True)
    return float(r.statistic), float(r.pvalue)


def _r_wilcox_paired(x, y):
    """Wilcoxon signed-rank test as R's wilcox.test(x, y, paired = TRUE): zero differences dropped, exact p when n < 50
    and there are no ties/zeros, otherwise the normal approximation WITH continuity correction. Returns (V, p)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    nz = d[d != 0]
    ties = len(np.unique(np.abs(nz))) < len(nz)
    exact = (len(nz) < 50 and len(nz) == len(d) and not ties)
    try:
        r = stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox', correction=True,
                           method='exact' if exact else 'approx')
    except TypeError:
        r = stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox', correction=True,
                           mode='exact' if exact else 'approx')
    # R reports V = sum of the ranks of the POSITIVE differences (scipy returns the smaller of the two rank sums)
    nzd = d[d != 0]
    V = float(stats.rankdata(np.abs(nzd))[nzd > 0].sum()) if len(nzd) else 0.0
    return V, float(r.pvalue)


def _signed_rank_rb(x, y):
    """Matched-pairs rank-biserial correlation (Kerby, 2014): (T+ - T-) / (T+ + T-), zero differences dropped."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = stats.rankdata(np.abs(d))
    tp, tm = rk[d > 0].sum(), rk[d < 0].sum()
    return float((tp - tm) / (tp + tm))


def _d_ci_nct(d, n_eff_ncp_factor, df, level=0.95):
    """Confidence interval for a standardised mean difference by inverting the non-central t distribution
    (as R's effectsize::cohens_d / hedges_g). ncp = d * n_eff_ncp_factor, t = ncp."""
    from scipy.optimize import brentq
    t = d * n_eff_ncp_factor
    a = (1 - level) / 2
    f_lo = lambda nc: stats.nct.cdf(t, df, nc) - (1 - a)
    f_hi = lambda nc: stats.nct.cdf(t, df, nc) - a
    for span in (6.0, 10.0, 20.0):
        try:
            lo = brentq(f_lo, t - span, t + span)
            hi = brentq(f_hi, t - span, t + span)
            break
        except Exception:
            lo = hi = np.nan
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.nan, np.nan
    return lo / n_eff_ncp_factor, hi / n_eff_ncp_factor



def _welch_anova(groups):
    """Welch's heteroscedastic one-way ANOVA, identical to R's oneway.test(var.equal = FALSE). Returns F, df1, df2, p."""
    g = [np.asarray(x, dtype=float) for x in groups]
    k = len(g)
    n = np.array([len(x) for x in g], dtype=float)
    m = np.array([x.mean() for x in g])
    v = np.array([x.var(ddof=1) for x in g])
    wgt = n / v
    sw = wgt.sum()
    mw = (wgt * m).sum() / sw
    tmp = (((1 - wgt / sw) ** 2) / (n - 1)).sum() / (k ** 2 - 1)
    F = (wgt * (m - mw) ** 2).sum() / ((k - 1) * (1 + 2 * (k - 2) * tmp))
    df2 = 1.0 / (3 * tmp)
    return float(F), k - 1, float(df2), float(stats.f.sf(F, k - 1, df2))


def _sorted_levels(values):
    try:
        return sorted(pd.unique(values))
    except TypeError:
        return sorted(pd.unique(values), key=lambda v: str(v))


def _tukey_hsd(y, groups, level=0.95):
    """Tukey HSD for all pairs of a one-way layout, identical to R's TukeyHSD(aov(y ~ g)) (Tukey-Kramer for unequal n).
    Full precision (statsmodels' summary table is rounded to 4 decimals). diff = mean(group2) - mean(group1)."""
    import itertools
    y = np.asarray(y, dtype=float); g = np.asarray(groups)
    lev = _sorted_levels(g)
    k = len(lev); N = len(y)
    means = {l: y[g == l].mean() for l in lev}
    ns = {l: int((g == l).sum()) for l in lev}
    dfe = N - k
    mse = sum(((y[g == l] - means[l]) ** 2).sum() for l in lev) / dfe
    qcrit = stats.studentized_range.ppf(level, k, dfe)
    out = []
    for a, b in itertools.combinations(lev, 2):
        diff = means[b] - means[a]
        se = np.sqrt(mse / 2.0 * (1.0 / ns[a] + 1.0 / ns[b]))
        q = abs(diff) / se
        p = float(stats.studentized_range.sf(q, k, dfe))
        out.append({'group1': a, 'group2': b, 'diff': float(diff), 'se': float(se * np.sqrt(2)), 't': float(diff / (se * np.sqrt(2))),
                    'p': min(p, 1.0), 'lo': float(diff - qcrit * se), 'hi': float(diff + qcrit * se), 'df': dfe})
    return out


def _games_howell(y, groups, level=0.95):
    """Games-Howell pairwise comparisons (unequal variances): Welch SE and Welch-Satterthwaite df per pair, p-values and CIs from
    the studentized range distribution (as rstatix::games_howell_test / PMCMRplus). diff = mean(group2) - mean(group1).
    Hedges' g uses the pooled SD of the two groups."""
    import itertools
    y = np.asarray(y, dtype=float); g = np.asarray(groups)
    lev = _sorted_levels(g)
    k = len(lev)
    out = []
    for a, b in itertools.combinations(lev, 2):
        xa, xb = y[g == a], y[g == b]
        na, nb = len(xa), len(xb)
        va, vb = xa.var(ddof=1) / na, xb.var(ddof=1) / nb
        diff = xb.mean() - xa.mean()
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        t = diff / se
        p = float(stats.studentized_range.sf(abs(t) * np.sqrt(2), k, df))
        qc = stats.studentized_range.ppf(level, k, df) / np.sqrt(2)
        sp = np.sqrt(((na - 1) * xa.var(ddof=1) + (nb - 1) * xb.var(ddof=1)) / (na + nb - 2))
        gH = (diff / sp) * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan
        out.append({'group1': a, 'group2': b, 'diff': float(diff), 'se': float(se), 't': float(t), 'df': float(df),
                    'p': min(p, 1.0), 'lo': float(diff - qc * se), 'hi': float(diff + qc * se), 'hedges_g': float(gH)})
    return out


def _emm_means(model, data, factor, factors, covs, level=0.95):
    """Estimated marginal (adjusted) means of `factor` as R's emmeans(model, ~factor): covariates at their means, other factors
    averaged with equal weights. Returns list of dicts (level, emmean, se, lo, hi)."""
    import itertools
    from patsy import dmatrix
    rhs = model.model.formula.split('~', 1)[1]
    lv = {f: _sorted_levels(data[f]) for f in factors}
    others = [f for f in factors if f != factor]
    cm = {c: float(data[c].mean()) for c in covs}
    cols_needed = list(factors) + list(covs)
    V = np.asarray(model.cov_params()); beta = np.asarray(model.params)
    tc = stats.t.ppf(0.5 + level / 2, model.df_resid)
    out = []
    for l in lv[factor]:
        rows = []
        for combo in itertools.product(*[lv[o] for o in others]):
            r = {factor: l}; r.update(dict(zip(others, combo))); r.update(cm); rows.append(r)
        newdf = pd.DataFrame(rows)
        stacked = pd.concat([data[cols_needed], newdf[cols_needed]], ignore_index=True)
        X = np.asarray(dmatrix(rhs, stacked, return_type='dataframe'))[len(data):]
        L = X.mean(axis=0)
        est = float(L @ beta); se = float(np.sqrt(L @ V @ L))
        out.append({'level': l, 'emmean': est, 'se': se, 'lo': est - tc * se, 'hi': est + tc * se})
    return out


def _emm_pairwise_tukey(model, data, factor, factors, covs):
    """Model-based pairwise comparisons of the marginal (adjusted) means of `factor`, Tukey-adjusted, equivalent to
    R's emmeans(model, ~factor) |> pairs(): covariates held at their means, other factors averaged with equal weights,
    model MSE and residual df. Returns a list of dicts with group1, group2, diff (group2 - group1), se, t, p, lo, hi."""
    import itertools
    from patsy import dmatrix
    rhs = model.model.formula.split('~', 1)[1]
    lv = {f: sorted(data[f].unique()) for f in factors}
    others = [f for f in factors if f != factor]
    cm = {c: float(data[c].mean()) for c in covs}
    L = {}
    cols_needed = list(factors) + list(covs)
    for l in lv[factor]:
        rows = []
        for combo in itertools.product(*[lv[o] for o in others]):
            r = {factor: l}
            r.update(dict(zip(others, combo)))
            r.update(cm)
            rows.append(r)
        newdf = pd.DataFrame(rows)
        stacked = pd.concat([data[cols_needed], newdf[cols_needed]], ignore_index=True)
        X = np.asarray(dmatrix(rhs, stacked, return_type='dataframe'))[len(data):]
        L[l] = X.mean(axis=0)
    V = np.asarray(model.cov_params())
    beta = np.asarray(model.params)
    k, dfr = len(lv[factor]), float(model.df_resid)
    qcrit = stats.studentized_range.ppf(0.95, k, dfr)
    out = []
    for a, b in itertools.combinations(lv[factor], 2):
        c = L[b] - L[a]
        diff = float(c @ beta)
        se = float(np.sqrt(c @ V @ c))
        t = diff / se
        p = float(stats.studentized_range.sf(abs(t) * np.sqrt(2), k, dfr))
        out.append({'group1': a, 'group2': b, 'diff': diff, 'se': se, 't': t, 'p': p,
                    'lo': diff - qcrit / np.sqrt(2) * se, 'hi': diff + qcrit / np.sqrt(2) * se})
    return out



def _glmnet_std(X, y):
    """Centre y and standardise the columns of X with the population SD (ddof = 0), as glmnet does."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    mx, sx = X.mean(axis=0), X.std(axis=0, ddof=0)
    sx = np.where(sx > 0, sx, 1.0)
    return (X - mx) / sx, y - y.mean(), mx, sx, y.mean()


def _glmnet_beta(Xs, yc, lam, alpha, beta0=None, tol=1e-12, maxit=100000):
    """Coefficients (standardised scale) minimising 1/(2n)||y - Xb||^2 + lam*(alpha*||b||_1 + (1-alpha)/2*||b||^2),
    i.e. glmnet's gaussian objective (alpha = 1 lasso, alpha = 0 ridge)."""
    n, p = Xs.shape
    sy = float(yc.std(ddof=0)) or 1.0
    l2 = lam * (1 - alpha) / sy          # glmnet standardises y internally, which rescales the L2 part of the penalty by 1/sd(y)
    if alpha == 0:
        return np.linalg.solve(Xs.T @ Xs / n + l2 * np.eye(p), Xs.T @ yc / n)
    b = np.zeros(p) if beta0 is None else beta0.copy()
    r = yc - Xs @ b
    for _ in range(maxit):
        dmax = 0.0
        for j in range(p):
            rho = Xs[:, j] @ r / n + b[j]
            bj = np.sign(rho) * max(abs(rho) - lam * alpha, 0.0) / (1.0 + l2)
            if bj != b[j]:
                r -= Xs[:, j] * (bj - b[j])
                dmax = max(dmax, abs(bj - b[j]))
                b[j] = bj
        if dmax < tol:
            break
    return b


def _glmnet_cv(X, y, alpha, nfolds=10, nlam=100, seed=12345):
    """cv.glmnet-equivalent: lambda grid (log-spaced from lambda_max down by 1e-4 for n > p), k-fold CV on the mean
    squared error, returns lambda.min and lambda.1se together with the grid and CV curves."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    n, p = X.shape
    Xs, yc, mx, sx, my = _glmnet_std(X, y)
    amax = max(alpha, 1e-3)
    lam_max = np.max(np.abs(Xs.T @ yc / n)) / amax
    lams = np.exp(np.linspace(np.log(lam_max), np.log(lam_max * (1e-4 if n > p else 1e-2)), nlam))
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(n) % nfolds)
    err = np.zeros((nfolds, nlam))
    for k in range(nfolds):
        tr, te = fold != k, fold == k
        Xt, yt, mt, st, ymt = _glmnet_std(X[tr], y[tr])
        Xte = (X[te] - mt) / st
        b = None
        for li, lam in enumerate(lams):
            b = _glmnet_beta(Xt, yt, lam, alpha, beta0=b)
            pred = Xte @ b + ymt
            err[k, li] = np.mean((y[te] - pred) ** 2)
    cvm = err.mean(axis=0)
    cvse = err.std(axis=0, ddof=1) / np.sqrt(nfolds)
    imin = int(np.argmin(cvm))
    ok = np.where(cvm <= cvm[imin] + cvse[imin])[0]
    i1se = int(ok[0])                                   # largest lambda within 1 SE of the minimum
    return {'lams': lams, 'cvm': cvm, 'cvse': cvse, 'lam_min': float(lams[imin]), 'lam_1se': float(lams[i1se]),
            'imin': imin, 'i1se': i1se}



def _jzs_bf_lm(R2, n, p, r=0.35355339059327373):
    """Exact JZS Bayes factor (BF10) of a linear model with p predictors versus the intercept-only model
    (Liang et al., 2008: Zellner-Siow mixture of g-priors, g ~ InvGamma(1/2, n r^2 / 2)); equals
    BayesFactor::lmBF(rscaleCont = r). Default r = sqrt(2)/4 (BayesFactor 'medium')."""
    from scipy import integrate, special
    if p <= 0:
        return 1.0
    a = n * r ** 2 / 2.0

    def f(lg):
        g = np.exp(lg)
        lb = 0.5 * (n - 1 - p) * np.log1p(g) - 0.5 * (n - 1) * np.log1p((1 - R2) * g)
        lp = 0.5 * np.log(a) - special.gammaln(0.5) - 1.5 * lg - a / g
        return np.exp(lb + lp + lg)
    return float(integrate.quad(f, -40, 40, limit=500)[0])


def _jzs_bf_anova(groups, y, r=0.5):
    """Exact JZS Bayes factor for a one-way fixed-effects ANOVA (Rouder, Morey, Speckman & Province, 2012);
    equals BayesFactor::anovaBF(rscaleFixed = r), default r = 1/2 ('medium')."""
    from scipy import integrate, special
    y = np.asarray(y, dtype=float)
    lev = sorted(set(groups))
    X = np.column_stack([(np.asarray(groups) == l).astype(float) for l in lev])
    X = X - X.mean(axis=0)
    yc = y - y.mean()
    n = len(y)
    d, V = np.linalg.eigh(X.T @ X)
    d = np.clip(d, 0, None)
    w = (V.T @ (X.T @ yc)) ** 2
    yy = float(yc @ yc)

    def f(lg):
        g = np.exp(lg)
        lb = -0.5 * np.sum(np.log1p(g * d)) + 0.5 * (n - 1) * (np.log(yy) - np.log(yy - np.sum(g * w / (1 + g * d))))
        lp = 0.5 * np.log(r ** 2 / 2) - special.gammaln(0.5) - 1.5 * lg - r ** 2 / (2 * g)
        return np.exp(lb + lp + lg)
    return float(integrate.quad(f, -40, 40, limit=500, points=[-5, 0, 5])[0])



def _pava_increasing(y, w):
    """Weighted pool-adjacent-violators: least-squares monotone (non-decreasing) fit of y with weights w."""
    y = [float(v) for v in y]; w = [float(v) for v in w]
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw; cnt[-2] += cnt[-1]
            vals.pop(); wts.pop(); cnt.pop()
    out = []
    for v, c in zip(vals, cnt):
        out.extend([v] * c)
    return np.array(out)


def _catpca(data, levels, k, maxit=2000, tol=1e-10):
    """Categorical PCA by optimal scaling (PRINCALS; Gifi, 1990; Meulman, Van der Kooij & Heiser, 2004).

    data   : DataFrame (complete cases), levels: dict column -> 'Numeric' | 'Ordinal' | 'Nominal'
    Each variable is replaced by a standardised quantification (numeric: the standardised data themselves; ordinal: monotone in the
    category order; nominal: free) so that the first k principal components of the quantified variables explain as much variance as
    possible.  With all variables numeric this is ordinary PCA of the correlation matrix.
    Returns dict(eigenvalues, loadings (m x k), quant (list), cats (list), freqs (list), scores (n x k), Q (n x m), iterations)."""
    cols = list(data.columns)
    n, m = data.shape
    codes, cats, Gz = [], [], []
    for c in cols:
        col = data[c]
        try:
            uniq = sorted(col.unique())
        except TypeError:
            uniq = sorted(col.unique(), key=lambda x: str(x))
        idx = {u: i for i, u in enumerate(uniq)}
        codes.append(np.array([idx[v] for v in col]))
        cats.append(uniq)
    def standardise(v):
        v = v - v.mean()
        sd = np.sqrt(np.mean(v ** 2))
        return v / sd if sd > 0 else v
    Q = np.zeros((n, m))
    numeric_vals = {}
    for j, c in enumerate(cols):
        if levels[c] == 'Numeric':
            numeric_vals[j] = standardise(data[c].to_numpy(dtype=float))
            Q[:, j] = numeric_vals[j]
        else:
            Q[:, j] = standardise(codes[j].astype(float))      # start from the rank scores
    quant = [None] * m
    loss_old = np.inf
    it = 0
    for it in range(1, maxit + 1):
        U, S, Vt = np.linalg.svd(Q / np.sqrt(n), full_matrices=False)
        X = U[:, :k] * np.sqrt(n)                              # object scores, X'X = n I
        A = Q.T @ X / n                                        # component loadings
        loss = float(np.sum((Q - X @ A.T) ** 2) / (n * m))
        for j, c in enumerate(cols):
            if levels[c] == 'Numeric':
                continue
            t = X @ A[j]
            ncat = len(cats[j])
            cnt = np.bincount(codes[j], minlength=ncat).astype(float)
            ym = np.bincount(codes[j], weights=t, minlength=ncat) / np.maximum(cnt, 1)
            if levels[c] == 'Ordinal':
                ym = _pava_increasing(ym, cnt)
            q = ym[codes[j]]
            if np.sqrt(np.mean((q - q.mean()) ** 2)) < 1e-12:   # degenerate (all categories pooled): keep rank scores
                q = codes[j].astype(float)
            Q[:, j] = standardise(q)
        if abs(loss_old - loss) < tol:
            break
        loss_old = loss
    R = Q.T @ Q / n
    w, V = np.linalg.eigh(R)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    L = V[:, :k] * np.sqrt(np.clip(w[:k], 0, None))
    sg = np.sign(L.sum(axis=0)); sg[sg == 0] = 1.0
    L = L * sg
    scores = (Q @ V[:, :k]) * sg / np.sqrt(np.clip(w[:k], 1e-12, None))
    qs, fr = [], []
    for j, c in enumerate(cols):
        ncat = len(cats[j])
        cnt = np.bincount(codes[j], minlength=ncat)
        qv = np.array([Q[codes[j] == ci, j].mean() if cnt[ci] > 0 else np.nan for ci in range(ncat)])
        qs.append(qv); fr.append(cnt)
    return {'eigenvalues': w, 'loadings': L, 'quant': qs, 'cats': cats, 'freqs': fr, 'scores': scores, 'Q': Q, 'iterations': it}



# ══════════════════════════════════════════════════════════════════════════════
# LATENT PROFILE ANALYSIS ENGINE (Gaussian finite mixtures; mclust covariance structures)
#   EII spherical, equal volume      VII spherical, varying volume
#   EEI diagonal,  equal volume/shape VVI diagonal, varying volume/shape
#   EEE ellipsoidal, equal           VVV ellipsoidal, varying (unconstrained)
# ══════════════════════════════════════════════════════════════════════════════
_LPA_MODELS = ['EII', 'VII', 'EEI', 'VVI', 'EEE', 'VVV']
_LPA_MODEL_LABELS = {
    'EII': 'EII - spherical, equal variance',
    'VII': 'VII - spherical, varying variance',
    'EEI': 'EEI - diagonal, equal across classes',
    'VVI': 'VVI - diagonal, varying across classes',
    'EEE': 'EEE - full, equal across classes',
    'VVV': 'VVV - full, varying across classes (unconstrained)',
}


def _lpa_npar(model, k, p):
    cov = {'EII': 1, 'VII': k, 'EEI': p, 'VVI': k * p, 'EEE': p * (p + 1) // 2, 'VVV': k * p * (p + 1) // 2}[model]
    return k * p + (k - 1) + cov


def _lpa_mstep(Z, R, model):
    n, p = Z.shape
    nk = R.sum(axis=0)
    pro = nk / n
    mu = (R.T @ Z) / nk[:, None]
    W = []
    for j in range(R.shape[1]):
        D = Z - mu[j]
        W.append((D * R[:, j][:, None]).T @ D)
    k = len(W)
    if model == 'VVV':
        sig = [W[j] / nk[j] for j in range(k)]
    elif model == 'EEE':
        S = sum(W) / n
        sig = [S for _ in range(k)]
    elif model == 'VII':
        sig = [np.eye(p) * (np.trace(W[j]) / (p * nk[j])) for j in range(k)]
    elif model == 'EII':
        s2 = sum(np.trace(w) for w in W) / (p * n)
        sig = [np.eye(p) * s2 for _ in range(k)]
    elif model == 'VVI':
        sig = [np.diag(np.diag(W[j]) / nk[j]) for j in range(k)]
    elif model == 'EEI':
        d = sum(np.diag(w) for w in W) / n
        sig = [np.diag(d) for _ in range(k)]
    else:
        raise ValueError(model)
    return pro, mu, sig


def _lpa_estep(Z, pro, mu, sig):
    n, p = Z.shape
    k = len(pro)
    logd = np.empty((n, k))
    for j in range(k):
        try:
            L = np.linalg.cholesky(sig[j])
        except np.linalg.LinAlgError:
            return None, -np.inf
        dev = np.linalg.solve(L, (Z - mu[j]).T)
        logd[:, j] = -0.5 * (p * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + np.sum(dev ** 2, axis=0)) + np.log(pro[j])
    m = logd.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logd - m).sum(axis=1))
    return np.exp(logd - lse[:, None]), float(lse.sum())


def _lpa_em(Z, R0, model, tol=1e-10, maxit=5000):
    """EM from a responsibility matrix R0 (as mclust::me: M-step first). Returns dict or None when the fit is singular."""
    R = R0
    ll_old = -np.inf
    for it in range(1, maxit + 1):
        if R.sum(axis=0).min() < 1e-8:
            return None
        pro, mu, sig = _lpa_mstep(Z, R, model)
        R, ll = _lpa_estep(Z, pro, mu, sig)
        if R is None or not np.isfinite(ll):
            return None
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
    return {'pro': pro, 'mu': mu, 'sig': sig, 'resp': R, 'll': ll, 'iter': it, 'converged': it < maxit}


def _lpa_start_partitions(Z, k, n_starts, seed=0):
    from sklearn.cluster import KMeans
    n = Z.shape[0]
    rng = np.random.default_rng(seed)
    starts = []
    try:   # hierarchical (Ward) start, in the spirit of mclust's model-based hierarchical initialisation
        from scipy.cluster.hierarchy import linkage, fcluster
        lab = fcluster(linkage(Z, 'ward'), k, 'maxclust') - 1
        if len(np.unique(lab)) == k:
            starts.append(np.eye(k)[lab])
    except Exception:
        pass
    for s in range(n_starts):
        if s % 2 == 0:
            lab = KMeans(k, n_init=1, init='k-means++', random_state=seed + s).fit_predict(Z)
        else:
            cen = Z[rng.choice(n, k, replace=False)]
            lab = np.argmin(((Z[:, None, :] - cen[None]) ** 2).sum(axis=2), axis=1)
        if len(np.unique(lab)) == k:
            starts.append(np.eye(k)[lab])
    return starts


def _fit_lpa(Z, k, model='VVV', n_starts=40, eig_floor=1e-3, seed=0):
    """Multi-start EM for one (model, k).  Singular or tiny classes (< p + 1 cases, or a covariance eigenvalue below
    `eig_floor` = 0.001 on z-scored data, i.e. < 0.1% of a variable's variance) are rejected because the mixture likelihood is unbounded there.  Returns dict."""
    Z = np.asarray(Z, dtype=float)
    n, p = Z.shape
    sols = []
    for R0 in _lpa_start_partitions(Z, k, n_starts, seed):
        f = _lpa_em(Z, R0, model)
        if f is None:
            continue
        sz = np.bincount(f['resp'].argmax(axis=1), minlength=k)
        me = min(np.linalg.eigvalsh(s).min() for s in f['sig'])
        f['min_class'] = int(sz.min())
        f['min_eig'] = float(me)
        f['valid'] = bool(f['converged'] and sz.min() >= p + 1 and me >= eig_floor)
        sols.append(f)
    if not sols:
        raise ValueError("The mixture model could not be fitted (all starts were singular).")
    valid = [f for f in sols if f['valid']]
    pool = sorted(valid if valid else sols, key=lambda f: -f['ll'])
    best = pool[0]
    best['n_starts'] = len(sols)
    best['n_valid'] = len(valid)
    best['n_replicated'] = int(sum(abs(f['ll'] - best['ll']) < 1e-4 for f in pool))
    best['degenerate_fallback'] = not valid
    best['model'] = model
    best['k'] = k
    npar = _lpa_npar(model, k, p)
    best['npar'] = npar
    best['aic'] = -2 * best['ll'] + 2 * npar
    best['bic'] = -2 * best['ll'] + npar * np.log(n)
    best['abic'] = -2 * best['ll'] + npar * np.log((n + 2) / 24.0)
    R = best['resp']
    best['entropy'] = float(1 - np.sum(-R * np.log(R + 1e-12)) / (n * np.log(k))) if k > 1 else 1.0
    best['labels'] = R.argmax(axis=1)
    return best


def _ets_aan_recursion(y, alpha, beta, l0, b0):
    n = len(y)
    l, b = l0, b0
    e = np.empty(n)
    for i in range(n):
        f = l + b
        e[i] = y[i] - f
        l = f + alpha * e[i]
        b = b + beta * e[i]
    return e, l, b


def _ets_aan_fit(y, lo=1e-4, hi=0.9999):
    """Holt's linear trend as the innovations state-space model ETS(A,A,N) (Hyndman et al., 2008), estimated by exact maximum
    likelihood, i.e. by minimising the sum of squared one-step errors under the 'usual' admissible region used by R's
    forecast::ets (lo <= beta <= alpha <= hi).  For given (alpha, beta) the errors are linear in the initial level and trend, so
    these are profiled out by least squares; (alpha, beta) are found by a fine grid search followed by local refinement from the
    best grid points, which avoids the local optima / premature stops of the generic optimisers."""
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=float)
    n = len(y)

    def profile(ab):
        a, b = float(ab[0]), float(ab[1])
        e0, _, _ = _ets_aan_recursion(y, a, b, 0.0, 0.0)
        g1, _, _ = _ets_aan_recursion(np.zeros(n), a, b, 1.0, 0.0)
        g2, _, _ = _ets_aan_recursion(np.zeros(n), a, b, 0.0, 1.0)
        G = np.column_stack([g1, g2])                       # e = e0 + G [l0, b0]'   (G holds minus the effect of the states)
        st, *_ = np.linalg.lstsq(G, -e0, rcond=None)
        e = e0 + G @ st
        return float(e @ e), st

    def obj(ab):
        a, b = ab
        if a < lo or a > hi or b < lo or b > a:
            return 1e18
        return profile(ab)[0]

    ga = np.unique(np.concatenate([np.linspace(lo, hi, 25), [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]]))
    cands = []
    for a in ga:
        for b in np.unique(np.concatenate([[lo], np.linspace(lo, a, 12), [a]])):
            if lo <= b <= a:
                cands.append((obj((a, b)), a, b))
    cands.sort()
    best = None
    for _s, a, b in cands[:8]:
        res = minimize(obj, [a, b], method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-12, 'maxiter': 4000})
        x = np.clip(res.x, [lo, lo], [hi, hi]); x[1] = min(x[1], x[0])
        v = obj(x)
        if best is None or v < best[0]:
            best = (v, x)
        if _s < best[0]:
            best = (_s, np.array([a, b]))
    sse, st = profile(best[1])
    a, b = float(best[1][0]), float(best[1][1])
    e, lN, bN = _ets_aan_recursion(y, a, b, float(st[0]), float(st[1]))
    ll = -0.5 * n * (np.log(2 * np.pi * sse / n) + 1.0)
    k = 5                                                    # alpha, beta, l0, b0, sigma^2
    return {'alpha': a, 'beta': b, 'l0': float(st[0]), 'b0': float(st[1]), 'sse': float(sse), 'resid': e, 'fitted': y - e,
            'level': lN, 'trend': bN, 'llf': float(ll), 'aic': float(-2 * ll + 2 * k),
            'aicc': float(-2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)), 'bic': float(-2 * ll + k * np.log(n))}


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



def _t_power(ncp, df, alpha=0.05, two_sided=True):
    """Power of a t test with non-centrality ncp and df (as G*Power / pwr::pwr.t.test): P(T > t_crit) [+ P(T < -t_crit)].
    The non-central t tails are evaluated separately; a tail that the special function cannot evaluate (NaN for extreme ncp
    in some scipy versions) is replaced by its limit (an upper tail far beyond the critical value is 1, the opposite tail 0),
    so the power curve is always finite and monotone."""
    ncp = float(abs(ncp)); df = float(df)
    if not (df > 0) or not np.isfinite(ncp):
        return float('nan')
    c = stats.t.ppf(1 - alpha / (2 if two_sided else 1), df)
    with np.errstate(all='ignore'):
        try:
            up = float(stats.nct.sf(c, df, ncp))
        except Exception:
            up = float('nan')
        if not np.isfinite(up):
            up = 1.0 if ncp > c else float(stats.norm.sf(c - ncp))
        lo = 0.0
        if two_sided:
            try:
                lo = float(stats.nct.cdf(-c, df, ncp))
            except Exception:
                lo = float('nan')
            if not np.isfinite(lo):
                lo = 0.0
    return float(min(max(up + lo, 0.0), 1.0))


def _corr_power_exact(rho, n, alpha=0.05, two_sided=True):
    """Exact power of the test of H0: rho = 0 for a bivariate-normal sample of size n (the 'exact' method of G*Power).
    Uses the exact sampling density of r (Hotelling, 1953; Fisher, 1915) and the critical r implied by the t test."""
    from scipy import integrate, special
    n = float(n)
    if n < 4 or abs(rho) >= 1:
        return float('nan')
    dfree = n - 2
    tcrit = stats.t.ppf(1 - alpha / (2 if two_sided else 1), dfree)
    rc = tcrit / np.sqrt(tcrit ** 2 + dfree)
    logc = np.log(n - 2) + special.gammaln(n - 1) - 0.5 * np.log(2 * np.pi) - special.gammaln(n - 0.5)

    def dens(r):
        return np.exp(logc + (n - 1) / 2 * np.log1p(-rho ** 2) + (n - 4) / 2 * np.log1p(-r ** 2)
                      - (n - 1.5) * np.log1p(-rho * r)) * special.hyp2f1(0.5, 0.5, n - 0.5, (1 + rho * r) / 2)
    if rho >= 0:
        p = integrate.quad(dens, rc, 1, limit=200)[0]
        if two_sided:
            p += integrate.quad(dens, -1, -rc, limit=200)[0]
    else:
        p = integrate.quad(dens, -1, -rc, limit=200)[0]
        if two_sided:
            p += integrate.quad(dens, rc, 1, limit=200)[0]
    p = float(min(max(p, 0.0), 1.0))
    # The integral is numerically unstable as |rho| -> 1 (power is then ~1 anyway): fall back to the Fisher-z approximation there
    zr = np.arctanh(min(abs(rho), 0.999999)) * np.sqrt(max(n - 3, 1.0))
    zc = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    pf = float(1 - stats.norm.cdf(zc - zr) + (stats.norm.cdf(-zc - zr) if two_sided else 0.0))
    if abs(rho) >= 0.95 or not np.isfinite(p) or abs(p - pf) > 0.10:
        return min(pf, 1.0)
    return p


class PsyStat(QMainWindow):
    NAV_ITEMS = [
        "Data Management",
        "Data Visualization",
        "Descriptives & Crosstabs",
        "Item Analysis & CVI",
        "Correlation",
        "Compare Means",
        "Analysis of Variance",
        "Regression",
        "Mediation Analysis",
        "Categorical PCA (CATPCA)",
        "Cluster & Profile Analysis (LCA)",
        "Forecasting (Time Series)",
        "Exploratory (EFA)",
        "Confirmatory (CFA)",
        "SEM (Graph & Syntax)",
        "Network Analysis",
        "Power Analysis",
        "Bayesian Analysis",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PsyStat - Statistical Environment")
        self.setWindowIcon(_make_psystat_qicon())
        # Screen-aware sizing — avoids "Unable to set geometry" on high-DPI displays
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1400, int(avail.width() * 0.92))
            h = min(900, int(avail.height() * 0.92))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2,
                      avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1400, 900)
        self.setWindowIcon(_make_psystat_qicon())
        
        # Unique ID so multiple open windows never clobber each other's autosave file.
        # id(self) is unique within a process (two windows in one process share the same
        # PID, so os.getpid() alone is insufficient).
        self._autosave_id = str(id(self))

        self.df = None
        self.history = []
        self.redo_stack = []
        self.project_path = None
        self._dirty = False            # data or labels changed since they were last saved
        self._saved_result_ids = []
        self.MAX_UNDO_HISTORY = 50  # single-cell edits are undoable too; cap full-DataFrame snapshots to bound memory use
        self.decimals = 3
        self.is_dark_mode = False
        self.is_apa_mode  = False   # Dual-mode: False = exploratory, True = APA publication
        
        self.var_labels = {}
        self.var_value_labels = {}
        self.var_scales = {}

        self.setup_menu()
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.nav_items = list(self.NAV_ITEMS)

        # --- Two-row top navigation bar. Each of the 17 module buttons is a
        # NavTopButton: a custom QWidget with a 34px matplotlib icon above a
        # two-line text label. Arranged in two rows of 9 columns (9 + 8 = 17),
        # so the full menu is visible at once on a 1366px+ wide screen without
        # any scrolling. The bar height (~190px) is proportional to the window
        # below -- it takes ~21% of a 900px-tall window, leaving the analysis
        # panels the other 79%. ---
        nav_bar_container = QWidget()
        nav_bar_container.setObjectName("NavBarContainer")
        nav_bar_outer = QVBoxLayout(nav_bar_container)
        nav_bar_outer.setContentsMargins(4, 4, 4, 0)
        nav_bar_outer.setSpacing(0)

        nav_grid_widget = QWidget()
        nav_grid = QGridLayout(nav_grid_widget)
        nav_grid.setContentsMargins(4, 4, 4, 4)
        nav_grid.setHorizontalSpacing(3)
        nav_grid.setVerticalSpacing(3)
        COLS = 9  # 9 + 8 = 17 items across two rows

        self.nav_buttons = []
        for i, item in enumerate(self.nav_items):
            icon_pixmap = generate_nav_icon(item, dark=self.is_dark_mode, size_px=48, dpi=100)
            btn = NavTopButton(i, item, icon_pixmap)
            btn.clicked.connect(lambda _checked, index=i: self.display_tab(index))
            self.nav_buttons.append(btn)
            row, col = divmod(i, COLS)
            nav_grid.addWidget(btn, row, col)

        # Fill remaining cells in the last row so buttons stretch proportionally.
        # CRITICAL: only fill if the last row is INCOMPLETE (nav_items % COLS != 0).
        # When nav_items is an exact multiple of COLS (e.g. 18 % 9 == 0), every
        # cell is already occupied by a real button — adding spacers here would
        # overwrite the entire last row of buttons with invisible QWidget covers,
        # making all of CATPCA through Bayesian unclickable.
        remainder = len(self.nav_items) % COLS
        if remainder != 0:
            last_row = (len(self.nav_items) - 1) // COLS
            for fill_col in range(remainder, COLS):
                spacer = QWidget()
                # No minimum height — lets the nav panel compress freely upward
                nav_grid.addWidget(spacer, last_row, fill_col)

        # All columns share width equally so buttons stretch with the window
        for c in range(COLS):
            nav_grid.setColumnStretch(c, 1)

        nav_bar_outer.addWidget(nav_grid_widget)

        # ── APA Mode toggle button — right-aligned below nav grid ────────────
        apa_bar = QWidget()
        apa_bar_layout = QHBoxLayout(apa_bar)
        apa_bar_layout.setContentsMargins(6, 3, 8, 3)
        apa_bar_layout.setSpacing(8)
        apa_bar_layout.addStretch()

        # Explanatory label
        apa_info = QLabel("Output mode:")
        apa_info.setStyleSheet("font-size:12px; color:#6B7280;")
        apa_bar_layout.addWidget(apa_info)

        # The toggle button
        self.apa_mode_btn = QPushButton("🎨 APA Mode: OFF")
        self.apa_mode_btn.setToolTip(
            "Toggle between Exploratory (colourful) and APA Publication output.\n\n"
            "APA Mode ON:  black & white, bold p-values only, no emoji, journal-ready tables.\n"
            "APA Mode OFF: current colourful exploratory output for analysis."
        )
        self.apa_mode_btn.setFixedHeight(28)
        self.apa_mode_btn.setStyleSheet(
            "QPushButton { background:#F8F7F5; color:#334155; font-weight:600; "
            "border:1.5px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
            "QPushButton:hover { background:#E2E8F0; }"
        )
        self.apa_mode_btn.clicked.connect(self.toggle_apa_mode)
        apa_bar_layout.addWidget(self.apa_mode_btn)

        nav_bar_outer.addWidget(apa_bar)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("NavBarSeparator")
        sep.setFixedHeight(2)
        nav_bar_outer.addWidget(sep)

        # ── Vertical QSplitter lets user drag the nav bar taller or shorter ──
        # The nav bar sits in the top pane; the module content (QStackedWidget)
        # fills the bottom pane. Dragging the handle redistributes space between
        # them, so users can shrink the menu to get a larger results area.
        self._main_vsplitter = QSplitter(Qt.Orientation.Vertical)
        self._main_vsplitter.setHandleWidth(6)
        # Allow the top pane (nav bar) to collapse fully so users can drag it
        # all the way up to hide it, or all the way down to see more nav detail.
        self._main_vsplitter.setChildrenCollapsible(True)

        # Give the nav container a tiny minimum so it doesn't block upward dragging.
        nav_bar_container.setMinimumHeight(1)

        self._main_vsplitter.addWidget(nav_bar_container)   # top pane

        self.tabs = QStackedWidget()
        self._main_vsplitter.addWidget(self.tabs)           # bottom pane

        # Default split: nav bar ~190 px, rest goes to content
        self._main_vsplitter.setSizes([190, 710])
        self._main_vsplitter.setStretchFactor(0, 0)   # nav: doesn't auto-grow
        self._main_vsplitter.setStretchFactor(1, 1)   # content: absorbs all resize

        self.main_layout.addWidget(self._main_vsplitter, stretch=1)

        self.init_data_tab()
        self.init_viz_tab()
        self.init_descriptives_tab()
        self.init_item_analysis_tab()
        self.init_correlation_tab()
        self.init_compare_means_tab()
        self.init_anova_tab()
        self.init_regression_tab()
        self.init_mediation_tab()
        self.init_catpca_tab()
        self.init_lca_tab()
        self.init_forecast_tab()
        self.init_efa_tab()
        self.init_cfa_tab()
        self.init_sem_tab()
        self.init_sna_tab()
        self.init_power_tab()
        self.init_bayes_tab()   # NEW: Bayesian Analysis module

        self.inter_var1.setAccessibleName("First variable to multiply")
        self.inter_var2.setAccessibleName("Second variable to multiply")
        self._name_controls()
        self.apply_modern_theme()
        self.display_tab(0)
        self.data_table.setFocus()

        # --- Crash recovery / autosave ---
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(120_000)  # 2 minutes
        self.autosave_timer.timeout.connect(self.autosave_session)
        self.autosave_timer.start()
        # Defer the recovery check until after the window is shown, so the prompt
        # doesn't appear before the user can see the app exists.
        QTimer.singleShot(300, self.check_for_crash_recovery)

    def get_autosave_base(self):
        """Return a private, writable autosave directory (created if needed).

        Shared-machine safety (university labs):
        * The folder is a SINGLE directory named after the user, directly inside the temp dir. The previous
          layout (temp/psystat_autosave/<user>) kept a shared parent that the first user created; on
          Linux/macOS a second user then could not create their own sub-folder (PermissionError), and crash
          recovery was silently disabled.
        * The user id comes from getpass, then os.getuid(); it is sanitised for use in a path.
        * The folder is created with mode 0700 and is only used if it is writable and owned by the current
          user (so another account cannot pre-create it).
        * If no usable per-user folder exists, a private unique temp directory is used for this session
          (nothing is ever shared; autosave keeps working, only recovery of OLDER sessions is unavailable).
        """
        import tempfile, getpass, re
        ident = None
        try:
            ident = getpass.getuser()
        except Exception:
            ident = None
        if not ident:
            try:
                ident = f"uid{os.getuid()}"          # POSIX; not available on Windows
            except Exception:
                ident = None
        if ident:
            ident = re.sub(r"[^\w.\-]", "_", str(ident))[:64]
            base = os.path.join(tempfile.gettempdir(), f"psystat_autosave_{ident}")
            try:
                os.makedirs(base, mode=0o700, exist_ok=True)
                owned = True
                if hasattr(os, "getuid"):
                    owned = (os.stat(base).st_uid == os.getuid())
                if owned and os.access(base, os.W_OK | os.X_OK):
                    return base
            except Exception:
                pass
        if getattr(self, "_autosave_private_dir", None) is None or not os.path.isdir(self._autosave_private_dir):
            self._autosave_private_dir = tempfile.mkdtemp(prefix="psystat_")
        return self._autosave_private_dir

    def get_autosave_path(self):
        """Return the path stem for this window instance's autosave files.

        FIX (Pickle security): Changed from a single .pkl file to a pair of
        safe, inspectable files — {stem}_data.csv (the DataFrame) and
        {stem}_meta.json (metadata). pickle.load() on an attacker-controlled
        file in a world-readable /tmp folder is an arbitrary-code-execution
        vector; CSV and JSON carry no executable payload.

        Returns the path STEM (no extension); callers append _data.csv / _meta.json.
        """
        return os.path.join(self.get_autosave_base(), f"session_{self._autosave_id}")

    def autosave_session(self):
        """
        Periodically snapshots the current dataset + variable metadata to a temp
        file so an unexpected crash doesn't lose an entire working session. This is
        a lightweight safety net, not a substitute for the user explicitly saving
        their dataset/results -- it only stores the data and labels, not analysis
        results or undo history, to keep autosave fast and unobtrusive.
        """
        if self.df is None:
            return
        try:
            import time, json
            stem = self.get_autosave_path()
            csv_path  = stem + "_data.csv"
            meta_path = stem + "_meta.json"

            # ── DataFrame → CSV (safe: no executable payload) ─────────────────
            # index=False so row indices don't create a spurious extra column
            # on reload. dtype info is not perfectly round-tripped (all columns
            # come back as object/float/int based on content), but that matches
            # what the user gets when they load a CSV normally, so it is safe.
            self.df.to_csv(csv_path, index=False)

            # ── Metadata → JSON (human-readable, not executable) ──────────────
            # JSON cannot serialise all Python objects; coerce all values to str
            # for var_value_labels which may contain mixed-type keys.
            def _safe_json(d):
                """Recursively coerce dict keys/values to JSON-safe types."""
                if isinstance(d, dict):
                    return {str(k): _safe_json(v) for k, v in d.items()}
                if isinstance(d, (list, tuple)):
                    return [_safe_json(x) for x in d]
                if isinstance(d, float) and (d != d):  # NaN
                    return None
                return d

            meta = {
                'var_labels'      : _safe_json(getattr(self, 'var_labels', {})),
                'var_scales'      : _safe_json(getattr(self, 'var_scales', {})),
                'var_value_labels': _safe_json(getattr(self, 'var_value_labels', {})),
                'timestamp'       : time.time(),
                'n_rows'          : len(self.df),
                'n_cols'          : len(self.df.columns),
            }
            with open(meta_path, 'w', encoding='utf-8') as fj:
                json.dump(meta, fj, indent=2)
            self._autosave_warned = False        # succeeded again -> a later failure should be reported again

        except Exception as _autosave_err:
            # Status-bar message every time, plus ONE dialog per failure episode: students rarely notice
            # the status bar, and a silent failure means hours of data entry are unprotected.
            _msg = (f"Autosave failed ({type(_autosave_err).__name__}): your session is not protected. "
                    "Check disk space / temp-folder permissions, and save your data manually (File > Save).")
            try:
                self.statusBar().showMessage("⚠ " + _msg, 15000)
            except Exception:
                pass
            if not getattr(self, '_autosave_warned', False):
                self._autosave_warned = True
                try:
                    QMessageBox.warning(self, "Autosave not working", _msg)
                except Exception:
                    pass

    def check_for_crash_recovery(self):
        """
        On startup, scans the per-user autosave directory for ALL orphaned
        session_*_meta.json files left by prior instances (clean exits delete
        their own files in closeEvent). Pairs each .json with its companion
        _data.csv to load the DataFrame.

        Security: uses CSV + JSON instead of pickle. pickle.load() on an
        attacker-controlled file in /tmp is an arbitrary-code-execution vector;
        CSV and JSON carry no executable payload.

        Per-user isolation: scans only the current user's subdirectory, so
        files from other users on shared machines are never touched.
        """
        import time, glob, json
        base = self.get_autosave_base()   # already user-isolated
        if not os.path.isdir(base):
            return

        # Discover all orphaned meta files for OTHER instances (not our own)
        own_stem = self.get_autosave_path()
        candidate_metas = [
            p for p in glob.glob(os.path.join(base, "session_*_meta.json"))
            if not p.startswith(own_stem)
        ]
        # Also find any legacy .pkl files left by an older PsyStat version and
        # delete them silently — they are no longer loaded (security fix).
        for old_pkl in glob.glob(os.path.join(base, "session_*.pkl")):
            try: os.remove(old_pkl)
            except Exception: pass

        if not candidate_metas:
            return

        best_meta   = None
        best_stem   = None
        best_age_h  = float('inf')

        for meta_path in candidate_metas:
            # Derive the stem: strip "_meta.json"
            stem = meta_path[:-len("_meta.json")]
            csv_path = stem + "_data.csv"
            try:
                with open(meta_path, 'r', encoding='utf-8') as fj:
                    meta = json.load(fj)
                age_hours = (time.time() - meta.get('timestamp', 0)) / 3600
                if age_hours > 24:
                    for p in (meta_path, csv_path):
                        try: os.remove(p)
                        except Exception: pass
                    continue
                if not os.path.isfile(csv_path):
                    # meta without data — clean up orphan
                    try: os.remove(meta_path)
                    except Exception: pass
                    continue
                if age_hours < best_age_h:
                    best_age_h  = age_hours
                    best_meta   = meta
                    best_stem   = stem
            except Exception:
                # Corrupt meta — remove both files immediately
                for p in (meta_path, csv_path):
                    try: os.remove(p)
                    except Exception: pass

        if best_meta is None or best_stem is None:
            return

        _n_rows = best_meta.get('n_rows', '?')
        _n_cols = best_meta.get('n_cols', '?')

        try:
            reply = QMessageBox.question(
                self, "Recover Previous Session?",
                f"It looks like PsyStat closed unexpectedly. A saved session from "
                f"{best_age_h * 60:.0f} minutes ago is available "
                f"({_n_rows} rows, {_n_cols} columns).\n\n"
                f"Would you like to recover it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.df = pd.read_csv(best_stem + "_data.csv")
                self.var_labels       = best_meta.get('var_labels', {})
                self.var_scales       = best_meta.get('var_scales', {})
                self.var_value_labels = best_meta.get('var_value_labels', {})
                self.update_global_dropdowns()
                self.populate_data_tables()
                self._mark_dirty()
        except Exception as _rec_err:
            import sys as _s
            print(f"[PsyStat] Recovery apply failed: {_rec_err}", file=_s.stderr)
        finally:
            # Always delete both files — whether user accepted or declined
            for p in (best_stem + "_meta.json", best_stem + "_data.csv"):
                try: os.remove(p)
                except Exception: pass

    def closeEvent(self, event):
        """Clean shutdown: stop background timers, remove this window from the
        global keep-alive list so Qt can free it, then delete the autosave file
        so the next launch does not offer to recover an intentionally closed session.

        Two bugs fixed here:
        FIX (Memory leak): open_new_window appends every new PsyStat window to
        GLOBAL_WINDOWS but never removes it on close. Without the discard below,
        every closed window stays alive in RAM until the whole process exits.

        FIX (Dangling timer / segfault on exit): autosave_timer is started in
        __init__ and fires every 2 minutes. If it fires while Qt is tearing down
        the window (after closeEvent but before the object is destroyed), it can
        trigger a segfault or a delayed crash dialog. Stopping it here eliminates
        that race.
        """
        if not self._confirm_unsaved():
            event.ignore()
            return

        # Stop the background autosave timer BEFORE any widget teardown.
        try:
            self.autosave_timer.stop()
        except Exception:
            pass

        # Release this window from the global keep-alive list (memory leak fix).
        try:
            GLOBAL_WINDOWS.discard(self) if hasattr(GLOBAL_WINDOWS, 'discard')                 else (GLOBAL_WINDOWS.remove(self) if self in GLOBAL_WINDOWS else None)
        except Exception:
            pass

        # Delete both per-instance autosave files (clean exit marker).
        # These are now a _data.csv + _meta.json pair (no longer a .pkl).
        try:
            stem = self.get_autosave_path()
            for _ext in ("_data.csv", "_meta.json"):
                _p = stem + _ext
                if os.path.exists(_p):
                    os.remove(_p)
        except Exception as _close_err:
            import sys as _sys
            print(f"[PsyStat] Warning: could not delete autosave files on close: {_close_err}",
                  file=_sys.stderr)
        event.accept()

    # ==========================================
    # LAVAAN FORMATTER & HELPERS
    # ==========================================
    def calculate_srmr(self, model, num_df):
        try:
            sigma_res = model.calc_sigma()
            Sigma = np.array(sigma_res[0]) if isinstance(sigma_res, tuple) else np.array(sigma_res)
            
            if hasattr(model, 'mx_cov') and model.mx_cov is not None:
                S = np.array(model.mx_cov)
            else:
                return np.nan, "Sample covariance matrix 'mx_cov' not found in model."
            
            if S.shape != Sigma.shape:
                return np.nan, f"Shape mismatch: Empirical S {S.shape} vs Implied Sigma {Sigma.shape}"
            
            diff = S - Sigma
            std_devs = np.sqrt(np.diag(S))
            std_devs[std_devs == 0] = 1e-9 
            std_matrix = np.outer(std_devs, std_devs)
            std_res = diff / std_matrix
            
            tril_idx = np.tril_indices_from(std_res)
            tril_res = std_res[tril_idx]
            srmr = np.sqrt(np.mean(tril_res ** 2))
            
            return srmr, ""
        except Exception as e:
            return np.nan, f"SRMR Engine Error: {str(e)}"

    def generate_sem_html_report(self, model, stats, ins, std_ins, num_obs, data_df=None, estimator_label=None,
                                 metric_raw=False, robust_info=None, fit_unavailable=False, std_all_df=None, std_lv_df=None,
                                 fit_info=None):
        # ── calc_stats returns a DataFrame with one row (index='Value')
        # and named columns: DoF, chi2, chi2 p-value, CFI, TLI, RMSEA, AIC, BIC …
        # Access via stats[col].values[0] or stats.loc['Value', col]
        def get_val(col_list, default=np.nan):
            for c in col_list:
                if c in stats.columns:
                    try: return float(stats[c].values[0])
                    except: pass
            return default

        chi2   = get_val(['chi2'])
        dof    = get_val(['DoF'])
        pval   = get_val(['chi2 p-value'])
        chi2_b = get_val(['chi2 Baseline'])
        dof_b  = get_val(['DoF Baseline'])
        cfi    = get_val(['CFI'])
        tli    = get_val(['TLI'])
        rmsea  = get_val(['RMSEA'])
        aic    = get_val(['AIC'])
        bic    = get_val(['BIC'])
        loglik = get_val(['LogLik', 'loglik'])
        gfi    = get_val(['GFI'])
        agfi   = get_val(['AGFI'])
        nfi    = get_val(['NFI'])

        # Baseline p-value (not in semopy output — compute from chi2 distribution)
        if pd.isna(get_val(['chi2 Baseline p-value'])) and not pd.isna(chi2_b) and not pd.isna(dof_b) and dof_b > 0:
            try:
                from scipy import stats as _sps
                pval_b = float(_sps.chi2.sf(chi2_b, dof_b))
            except Exception: pval_b = np.nan
        else:
            pval_b = get_val(['chi2 Baseline p-value'])

        # SRMR (not in semopy calc_stats — compute manually)
        srmr = get_val(['SRMR', 'srmr'])
        if not pd.isna(cfi):
            cfi = min(cfi, 1.0)      # CFI is bounded at 1 (lavaan convention)
        if pd.isna(srmr) and not fit_unavailable and fit_info is None:
            _srmr_df = data_df if data_df is not None else self.df.select_dtypes(include=[np.number])
            srmr, _ = self.calculate_srmr(model, _srmr_df.dropna())

        opt_method = getattr(model, 'opt_method', 'NLMINB').upper() if hasattr(model, 'opt_method') else 'ML'

        # ── Fit index benchmarks (Hu & Bentler, 1999; Kline, 2016) ────────────
        def _fit_row(label, val, good_thresh, direction='high', note=''):
            if pd.isna(val): return f"<tr><td style='text-align:left;'>{label}</td><td>—</td><td>—</td></tr>"
            ok   = (val >= good_thresh) if direction == 'high' else (val <= good_thresh)
            warn = (val >= good_thresh * 0.95) if direction == 'high' else (val <= good_thresh * 1.33)
            if ok:   col, icon = '#334155', 'OK'
            elif warn: col, icon = '#C89A4A', '~'
            else:    col, icon = '#B85450', '!'
            return (f"<tr><td style='text-align:left;'><b>{label}</b></td>"
                    f"<td>{self.fmt(val)}</td>"
                    f"<td style='color:{col};font-weight:bold;'>{icon} {note}</td></tr>")

        out = self.get_apa_css() + self.apa_banner()
        # Heywood case check: negative (or zero) variance estimates make the solution inadmissible (lavaan warns likewise)
        try:
            _vrows = ins[(ins['op'] == '~~') & (ins['lval'] == ins['rval'])]
            _neg = [str(r['lval']) for _, r in _vrows.iterrows() if pd.notna(r['Estimate']) and float(r['Estimate']) <= 0]
            if _neg:
                out += ("<div style='background:#FDF4F4;border-left:4px solid #B85450;padding:10px 14px;margin:10px 0;"
                        "font-size:13px;color:#7F1D1D;'><b>⚠ Inadmissible solution (Heywood case):</b> the estimated variance of "
                        f"<b>{', '.join(_neg)}</b> is zero or negative. Standardised estimates involving "
                        f"{'this variable' if len(_neg) == 1 else 'these variables'} are undefined (shown as –), and the solution "
                        "should not be interpreted as is. Common remedies: check the model specification, fix the variance to a small "
                        "positive value or 0 (e.g. a fixed slope in a growth model), or collect more data.</div>")
        except Exception:
            pass
        if fit_info is not None:
            out += self._cfa_fit_html(fit_info, metric_raw, estimator_label, num_obs)
        else:
            out += "<h2>Model Information</h2><table class='apa'><tr><th>Property</th><th>Value</th></tr>"
            _est_lbl = estimator_label or "Maximum Likelihood (ML)"
            out += f"<tr><td>Estimator</td><td>{_est_lbl}{'' if metric_raw else ' on z-scored data'}</td></tr>"
            out += f"<tr><td>Data metric</td><td>{'Raw data - unstandardised estimates in the original scale of the instrument' if metric_raw else 'z-scored data - variables standardised before fitting (Std.lv / Std.all unchanged)'}</td></tr>"
            if robust_info is not None:
                out += "<tr><td>Standard errors</td><td>Robust Huber-White sandwich (MLR)</td></tr>"
                out += (f"<tr><td>Test statistic</td><td>Satorra-Bentler scaled &chi;&sup2; "
                        f"(scaling factor c = {robust_info['c']:.3f}; unscaled &chi;&sup2; = {robust_info['T']:.3f})</td></tr>")
            out += f"<tr><td>Optimization</td><td>{opt_method}</td></tr>"
            out += f"<tr><td>Observations</td><td>{num_obs}</td></tr>"
            out += f"<tr><td>Free Parameters</td><td>{len(ins)}</td></tr>"
            out += "</table>"

            # ── Fit Indices ────────────────────────────────────────────────────────
            out += ("<h2>Model Fit Indices</h2>"
                    "<table class='apa'><tr><th>Index</th><th>Value</th><th>Benchmark (Hu & Bentler, 1999)</th></tr>")
            # χ² — should be NON-significant for good fit
            if fit_unavailable:
                out += ("<tr><td colspan='3' style='text-align:left;color:#B45309;'><b>Global fit indices (&chi;&sup2;, CFI, TLI, RMSEA, SRMR) "
                        "are not reported for FIML estimates in this engine.</b> Re-run with listwise deletion to obtain them.</td></tr>")
            _sfx = " (scaled)" if robust_info is not None else ""
            if not pd.isna(chi2) and not pd.isna(pval):
                chi2_flag = '✅ p &gt; .05 (good fit)' if pval > .05 else '⚠  p &lt; .05 (sensitive to large N)'
                chi2_col  = '#334155' if pval > .05 else '#C89A4A'
                out += (f"<tr><td><b>{'Scaled ' if robust_info is not None else ''}χ²(df = {int(dof) if not pd.isna(dof) else '?'})</b></td>"
                        f"<td>{self.fmt(chi2)}, {self.apa_p(pval)}</td>"
                        f"<td style='color:{chi2_col};'>{chi2_flag}</td></tr>")
            if not fit_unavailable and not pd.isna(chi2_b):
                out += f"<tr><td>Baseline {'scaled ' if robust_info is not None else ''}χ²(df={int(dof_b) if not pd.isna(dof_b) else '?'})</td><td>{self.fmt(chi2_b)}</td><td></td></tr>"
            if not fit_unavailable:
                out += _fit_row('CFI' + _sfx, cfi, 0.95, 'high', '≥ .95 excellent; ≥ .90 acceptable')
            if not fit_unavailable:
                out += _fit_row('TLI' + _sfx, tli, 0.95, 'high', '≥ .95 excellent; ≥ .90 acceptable')
            if not fit_unavailable:
                out += _fit_row('NFI' + _sfx, nfi, 0.95, 'high', '≥ .95 (biased in small samples)')
                out += _fit_row('GFI',   gfi,   0.95, 'high', '≥ .95 (less recommended; normal-theory)')
                out += _fit_row('RMSEA' + _sfx, rmsea, 0.06, 'low',  '≤ .06 excellent; ≤ .08 acceptable')
                out += _fit_row('SRMR',  srmr,  0.08, 'low',  '≤ .08 acceptable; ≤ .05 excellent')
                out += f"<tr><td>AIC</td><td>{self.fmt(aic)}</td><td>Lower = better (for model comparison; normal-theory)</td></tr>"
                out += f"<tr><td>BIC</td><td>{self.fmt(bic)}</td><td>Lower = better; penalises complexity (normal-theory)</td></tr>"
            if not fit_unavailable and not pd.isna(loglik):
                out += f"<tr><td>Log-Likelihood</td><td>{self.fmt(loglik)}</td><td></td></tr>"
            out += ("</table><div style='font-size:12px;color:#6B7280;margin:4px 0 12px 0;'>"
                    + ("<i>Note.</i> The model was fitted to the raw data, so unstandardised estimates are in the original "
                       "scale of the instrument (the first indicator of each factor is fixed to 1). Std.lv and Std.all are computed from "
                       "the model-implied covariances. " if metric_raw else
                       "<i>Note.</i> Estimates are on z-scored (standardised) data, so unstandardised "
                       "estimates equal fully-standardised (Std.all) values (equivalent to lavaan std.all). ")
                    + ("Robust (MLR) results: standard errors are Huber-White sandwich estimates and the scaled &chi;&sup2;, CFI, TLI, NFI and RMSEA "
                       "use the Satorra-Bentler correction (Satorra &amp; Bentler, 1994); this is asymptotically equivalent to the Yuan-Bentler "
                       "statistic used by lavaan / Mplus MLR, but finite-sample values can differ slightly. GFI, AIC, BIC and the log-likelihood remain "
                       "normal-theory. " if robust_info is not None else "")
                    + "χ² is sensitive to N — with N &gt; 200, CFI, RMSEA, and SRMR are the primary "
                    "indices (Hu &amp; Bentler, 1999; Kline, 2016).</div>")
        
        # ── Build standardized estimate lookup ────────────────────────────────
        # Three possible sources, tried in order of accuracy:
        #   1. semopy inspect(std_est=True) → 'Est. Std' column (Std.all)
        #      This is the fully-standardized solution (both LV and observed
        #      variances set to 1), equivalent to lavaan's std.all.
        #   2. semopy inspect(std_est='lv') if available → Std.lv
        #      Standardizes only latent variances; observed metric preserved.
        #   3. Fallback: manually compute both from unstandardized estimates
        #      using model parameter matrices (Sigma, implied covariances).

        # Model-implied Std.lv / Std.all supplied by the caller (lavaan conventions) take priority;
        # otherwise fall back to semopy's native standardisation.
        if std_all_df is not None and std_lv_df is not None:
            ins_all, ins_lv = std_all_df, std_lv_df
            has_stdall = has_stdlv = True
        else:
            try:
                ins_lv = model.inspect(std_est='lv')
                has_stdlv = 'Est. Std' in ins_lv.columns
            except Exception:
                ins_lv = pd.DataFrame()
                has_stdlv = False
            try:
                ins_all = model.inspect(std_est=True)
                has_stdall = 'Est. Std' in ins_all.columns
            except Exception:
                ins_all = pd.DataFrame()
                has_stdall = False

        # semopy writes a factor loading as "indicator ~ factor"; present it as "factor =~ indicator"
        # so that loadings appear under "Latent Variables" instead of "Regressions".
        try:
            _indic = set(model.vars.get('indicator', [])); _lats = set(model.vars.get('latent', []))
        except Exception:
            _indic, _lats = set(), set()
        def _norm_ops(df_):
            if df_ is None or len(df_) == 0 or not _indic:
                return df_
            df_ = df_.copy()
            m_ = (df_['op'] == '~') & df_['lval'].isin(_indic) & df_['rval'].isin(_lats)
            if m_.any():
                lv_, rv_ = df_.loc[m_, 'lval'].copy(), df_.loc[m_, 'rval'].copy()
                df_.loc[m_, 'lval'], df_.loc[m_, 'rval'], df_.loc[m_, 'op'] = rv_, lv_, '=~'
            return df_
        ins = _norm_ops(ins)
        ins_all = _norm_ops(ins_all)
        ins_lv = _norm_ops(ins_lv)

        # If native std_est not available, compute manually from model matrices
        if not has_stdall:
            try:
                # Get implied covariance matrix (Sigma) from the fitted model
                obs_vars = [c for c in num_df.columns if c in ins['rval'].values or c in ins['lval'].values]
                sigma = pd.DataFrame(model.calculate_sigma()[0],
                                     index=obs_vars[:model.calculate_sigma()[0].shape[0]],
                                     columns=obs_vars[:model.calculate_sigma()[0].shape[0]])
                # Build per-row Std.all: β_std = β_unst * (SD_x / SD_y)
                # where SD is taken from the diagonal of Sigma for observed,
                # or from the latent variance estimates for latent variables.
                lv_var = {}
                for _, r in ins[ins['op'] == '~~'].iterrows():
                    if r['lval'] == r['rval']:
                        lv_var[r['lval']] = float(r['Estimate'])

                def _sd(name):
                    if name in sigma.columns:
                        v = sigma.loc[name, name]
                        return float(np.sqrt(v)) if v > 0 else 1.0
                    return float(np.sqrt(lv_var.get(name, 1.0))) if lv_var.get(name, 1.0) > 0 else 1.0

                std_all_map = {}
                std_lv_map  = {}
                for _, r in ins.iterrows():
                    key = (r['lval'], r['op'], r['rval'])
                    b   = float(r['Estimate'])
                    sd_x = _sd(r['rval'])
                    sd_y = _sd(r['lval'])
                    sd_lv_y = float(np.sqrt(lv_var.get(r['lval'], sd_y**2)))
                    std_all_map[key] = b * sd_x / sd_y  if sd_y != 0 else np.nan
                    std_lv_map[key]  = b * sd_x / sd_lv_y if sd_lv_y != 0 else np.nan
                has_stdall = True
                has_stdlv  = True
            except Exception:
                std_all_map = {}
                std_lv_map  = {}

        def _get_std(row, which='all'):
            lval, op, rval = row['lval'], row['op'], row['rval']
            # Native path
            if which == 'all' and has_stdall and not ins_all.empty:
                m = ins_all[(ins_all['lval'] == lval) & (ins_all['op'] == op) & (ins_all['rval'] == rval)]
                if not m.empty: return self.fmt(m['Est. Std'].values[0])
            if which == 'lv' and has_stdlv and not ins_lv.empty:
                m = ins_lv[(ins_lv['lval'] == lval) & (ins_lv['op'] == op) & (ins_lv['rval'] == rval)]
                if not m.empty: return self.fmt(m['Est. Std'].values[0])
            # Fallback computed maps
            key = (lval, op, rval)
            if which == 'all' and key in std_all_map: return self.fmt(std_all_map[key])
            if which == 'lv'  and key in std_lv_map:  return self.fmt(std_lv_map[key])
            # std_ins from z-score fallback (legacy)
            if not std_ins.empty:
                m = std_ins[(std_ins['lval'] == lval) & (std_ins['op'] == op) & (std_ins['rval'] == rval)]
                if not m.empty: return self.fmt(m['Estimate'].values[0])
            return "-"

        show_std = has_stdall or has_stdlv or not std_ins.empty

        out += "<h2>Parameter Estimates</h2>"
        out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                "margin:0 0 10px 0; font-size:12px; color:#1B5E3B;'>"
                "<b>Estimate</b> = unstandardized (raw metric). &nbsp;"
                "<b>Std.lv</b> = standardized for latent variables only (latent SD = 1; observed metric preserved). &nbsp;"
                "<b>Std.all</b> = fully standardized (all SD = 1; comparable to a correlation). &nbsp;"
                "SE, z, and p apply to the unstandardized estimate."
                "</div>")

        def render_param_table(title, op, condition=None):
            subset = ins[ins['op'] == op].copy()
            if condition: subset = subset[condition(subset)]
            if subset.empty: return ""

            html = f"<h3>{title}</h3><table class='apa'>"
            if show_std:
                html += ("<tr>"
                         "<th>LHS</th><th>op</th><th>RHS</th>"
                         "<th>Estimate</th><th>Std.Err</th><th>z-value</th><th>P(&gt;|z|)</th>"
                         "<th style='border-left:2px solid #CBD5E1;'>Std.lv</th>"
                         "<th>Std.all</th>"
                         "</tr>")
            else:
                html += ("<tr><th>LHS</th><th>op</th><th>RHS</th>"
                         "<th>Estimate</th><th>Std.Err</th><th>z-value</th><th>P(&gt;|z|)</th></tr>")

            for _, row in subset.iterrows():
                lval = row['lval']
                rval = row['rval']
                est  = self.fmt(row['Estimate'])
                se   = self.fmt(row.get('Std. Err', np.nan))
                z    = self.fmt(row.get('z-value', np.nan))
                p    = row.get('p-value', np.nan)
                p_str = (f"<span class='sig'>{self.fmt(p, True)}</span>"
                         if not pd.isna(p) and isinstance(p, (int, float)) and p < 0.05
                         else self.fmt(p, True))

                # Highlight large standardized loadings (≥ .50) in Latent Variables table
                is_loading = (op == '=~')

                if show_std:
                    stdlv_raw  = _get_std(row, 'lv')
                    stdall_raw = _get_std(row, 'all')

                    def _hl(val_str):
                        """Bold if numeric and ≥ .50 (conventional salient loading threshold)."""
                        try:
                            if is_loading and abs(float(val_str)) >= 0.50:
                                return f"<b>{val_str}</b>"
                        except (ValueError, TypeError):
                            pass
                        return val_str

                    html += (f"<tr>"
                             f"<td style='text-align:left;'><b>{lval}</b></td>"
                             f"<td>{op}</td>"
                             f"<td style='text-align:left;'>{rval}</td>"
                             f"<td>{est}</td><td>{se}</td><td>{z}</td><td>{p_str}</td>"
                             f"<td style='border-left:2px solid #CBD5E1;'>{_hl(stdlv_raw)}</td>"
                             f"<td>{_hl(stdall_raw)}</td>"
                             f"</tr>")
                else:
                    html += (f"<tr>"
                             f"<td style='text-align:left;'><b>{lval}</b></td>"
                             f"<td>{op}</td>"
                             f"<td style='text-align:left;'>{rval}</td>"
                             f"<td>{est}</td><td>{se}</td><td>{z}</td><td>{p_str}</td>"
                             f"</tr>")

            html += "</table>"
            return html

        out += render_param_table("Latent Variables (Factor Loadings)", "=~")
        out += render_param_table("Regressions", "~")
        out += render_param_table("Covariances", "~~", lambda df: df['lval'] != df['rval'])
        out += render_param_table("Intercepts", "~1")
        out += render_param_table("Variances", "~~", lambda df: df['lval'] == df['rval'])

        return out

    def _cfa_fit_html(self, F, metric_raw, estimator_label, num_obs):
        """lavaan-style model information + fit table (standard | scaled | robust columns)."""
        f = self.fmt
        rob = F.get('robust', False)
        def pv(x):
            return self.apa_p(x) if x is not None and not pd.isna(x) else '—'
        out = "<h2>Model Information</h2><table class='apa'><tr><th>Property</th><th>Value</th></tr>"
        out += f"<tr><td>Estimator</td><td>{estimator_label or 'Maximum Likelihood (ML)'}{'' if metric_raw else ' on z-scored data'}</td></tr>"
        out += ("<tr><td>Data metric</td><td>" + ("Raw data - unstandardised estimates in the original scale of the instrument"
                if metric_raw else "z-scored data - every variable standardised before fitting (Std.lv / Std.all are identical to the raw-data solution)") + "</td></tr>")
        out += f"<tr><td>Standard errors</td><td>{'Robust Huber-White sandwich' if rob else 'Normal-theory (inverse information)'}; {F['information']} information</td></tr>"
        if rob:
            out += (f"<tr><td>Test statistic</td><td>Yuan-Bentler scaled &chi;&sup2; (Mplus variant; scaling factor = {F['scaling_factor']:.3f}; "
                    f"unscaled &chi;&sup2; = {F['chisq']:.3f})</td></tr>")
        out += "<tr><td>Missing data</td><td>" + (f"FIML ({F['npatterns']} missing-data pattern(s))" if F['fiml'] else "Listwise deletion / complete data") + "</td></tr>"
        out += f"<tr><td>Mean structure</td><td>{'Yes (intercepts estimated)' if F['meanstructure'] else 'No (covariance structure only)'}</td></tr>"
        out += "<tr><td>Optimization</td><td>ML (BFGS + Newton polish on the exact likelihood)</td></tr>"
        out += f"<tr><td>Observations</td><td>{int(F['N'])}</td></tr>"
        out += f"<tr><td>Free Parameters</td><td>{int(F['npar'])}</td></tr></table>"

        def band(val, good, direction):
            if pd.isna(val): return '—'
            ok = val >= good if direction == 'high' else val <= good
            warn = val >= good * 0.95 if direction == 'high' else val <= good * 1.33
            col, ic = ('#334155', 'OK') if ok else (('#C89A4A', '~') if warn else ('#B85450', '!'))
            return f"<span style='color:{col};font-weight:bold;'>{ic}</span>"
        cols = ['Standard'] + (['Scaled', 'Robust'] if rob else [])
        out += "<h2>Model Fit Indices</h2><table class='apa'><tr><th>Index</th>" + ''.join(f"<th>{c}</th>" for c in cols) + "<th>Benchmark (Hu &amp; Bentler, 1999)</th></tr>"
        def row(label, vals, bench=''):
            return f"<tr><td style='text-align:left;'><b>{label}</b></td>" + ''.join(f"<td>{v}</td>" for v in vals) + f"<td>{bench}</td></tr>"
        n = len(cols)
        pad = lambda lst: lst + ['—'] * (n - len(lst))
        out += row(f"&chi;&sup2;(df = {int(F['df'])})", pad([f(F['chisq'])] + ([f(F['chisq_scaled'])] if rob else [])))
        out += row("p-value", pad([pv(F['pvalue'])] + ([pv(F['pvalue_scaled'])] if rob else [])),
                   '&#10003; p &gt; .05' if (F['pvalue_scaled'] if rob else F['pvalue']) > .05 else 'p &lt; .05 (sensitive to large N)')
        if rob:
            out += row("Scaling correction factor", pad(['—', f(F['scaling_factor'])]))
        out += row(f"Baseline &chi;&sup2;(df = {int(F['baseline_df'])})", pad([f(F['baseline_chisq'])] + ([f(F['baseline_chisq_scaled'])] if rob else [])))
        prim = 'robust' if rob else None
        def pr(key):
            return F[key + '_robust'] if rob else F[key]
        out += row("CFI", pad([f(F['cfi'])] + ([f(F['cfi_scaled']), f(F['cfi_robust'])] if rob else [])), band(pr('cfi'), .95, 'high') + ' &ge; .95 excellent; &ge; .90 acceptable')
        out += row("TLI", pad([f(F['tli'])] + ([f(F['tli_scaled']), f(F['tli_robust'])] if rob else [])), band(pr('tli'), .95, 'high') + ' &ge; .95 excellent; &ge; .90 acceptable')
        out += row("RMSEA", pad([f(F['rmsea'])] + ([f(F['rmsea_scaled']), f(F['rmsea_robust'])] if rob else [])), band(pr('rmsea'), .06, 'low') + ' &le; .06 excellent; &le; .08 acceptable')
        def ci(lo, up): return f"[{f(lo)}, {f(up)}]"
        out += row("RMSEA 90% CI", pad([ci(F['rmsea_ci_lower'], F['rmsea_ci_upper'])] + ([ci(F['rmsea_ci_lower_scaled'], F['rmsea_ci_upper_scaled']),
                   ci(F['rmsea_ci_lower_robust'], F['rmsea_ci_upper_robust'])] if rob else [])))
        out += row("SRMR", pad([f(F['srmr'])]), band(F['srmr'], .08, 'low') + ' &le; .08 acceptable; &le; .05 excellent')
        out += row("NFI / GFI / AGFI", pad([f"{f(F['nfi'])} / {f(F['gfi'])} / {f(F['agfi'])}"]), 'GFI/AGFI less recommended')
        out += row("Log-likelihood (H0)", pad([f(F['logl'])]))
        out += row("Log-likelihood (H1, unrestricted)", pad([f(F['unrestricted_logl'])]))
        out += row("AIC", pad([f(F['aic'])]), 'Lower = better')
        out += row("BIC", pad([f(F['bic'])]), 'Lower = better')
        out += row("Sample-size adjusted BIC", pad([f(F['sabic'])]), 'Lower = better')
        out += "</table>"
        out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 12px 0;'><i>Note.</i> All values are computed with the same formulas as R's "
                "<code>lavaan</code> (estimator " + ("MLR" if rob else "ML") + (", <code>missing = 'fiml'</code>" if F['fiml'] else "") +
                "). " + ("Robust CFI/TLI/RMSEA follow Brosseau-Liard &amp; Savalei (2014)" + (" with the FIML correction of Zhang &amp; Savalei (2023)" if F['fiml'] else "") + ". " if rob else "") +
                "SRMR is the Bentler version" + (" including the mean residuals (lavaan default with a mean structure)" if F['meanstructure'] else "") +
                ". Log-likelihood, AIC and BIC are normal-theory and count the intercepts as parameters when a mean structure is fitted. "
                "With N &gt; 200, CFI, RMSEA and SRMR are the primary indices (Hu &amp; Bentler, 1999; Kline, 2016).</div>")
        return out

    def generate_standardized_residuals_html(self, model, resid=None):
        out = "<h2>📐 Local Fit: Residual Correlations</h2>"
        out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:10px 14px; "
                "margin:8px 0; font-size:13px; color:#1B5E3B; line-height:1.5;'>"
                "Residual correlations are the differences between the observed and the model-implied correlations, "
                "r<sub>obs</sub> &minus; r<sub>model</sub> (identical to lavaan <code>residuals(fit, type = \"cor\")</code>). "
                "Absolute values above <b>.10</b> indicate pairs of variables whose association the model does not reproduce well "
                "(Kline, 2016; McDonald &amp; Ho, 2002) &mdash; candidates for a cross-loading, a residual covariance or a missing path, "
                "to be added only when theoretically justified. These are <i>not</i> modification indices (score tests); for those use "
                "lavaan <code>modindices(fit, sort = TRUE)</code>. The largest residuals are listed below.</div>")

        try:
            if resid is not None:
                S, Sigma = np.asarray(resid[0]), np.asarray(resid[1])
            else:
                sigma_res = model.calc_sigma()
                Sigma = np.array(sigma_res[0]) if isinstance(sigma_res, tuple) else np.array(sigma_res)
                S = np.array(model.mx_cov)
            # cov2cor(S) - cov2cor(Sigma_hat), as lavaan's "cor" residuals (cor.bollen)
            _ds = np.sqrt(np.clip(np.diag(S), 1e-300, None))
            _dm = np.sqrt(np.clip(np.diag(Sigma), 1e-300, None))
            std_res = S / np.outer(_ds, _ds) - Sigma / np.outer(_dm, _dm)

            var_names = []

            # NOTE: calc_sigma() returns (Sigma, (m, c)) where (m, c) are AUXILIARY
            # MATRICES used internally for gradient computations -- NOT variable names
            # (confirmed against semopy's own source: semopy.com/docs/model.html). The
            # second element of that tuple can never be used as a name list, so that
            # possibility is intentionally not attempted here (a previous version of
            # this code incorrectly tried sigma_res[1], which silently always failed
            # and fell through to the methods below -- harmless, but worth removing).

            # Method 1: Extract from model.vars dict
            if resid is not None:
                var_names = list(resid[2])
            elif hasattr(model, 'vars') and isinstance(model.vars, dict) and 'observed' in model.vars:
                var_names = list(model.vars['observed'])
                
            # Method 2: Check mx_cov columns
            if (not var_names or len(var_names) != len(std_res)) and hasattr(model, 'mx_cov') and hasattr(model.mx_cov, 'columns'):
                var_names = model.mx_cov.columns.tolist()
                
            # Method 3: Check model.observed directly
            if (not var_names or len(var_names) != len(std_res)) and hasattr(model, 'observed'):
                var_names = list(model.observed)
            
            # Method 4: Fallback if all mapping fails
            is_generic = False
            if not var_names or len(var_names) != len(std_res):
                var_names = [f"Item_{i+1}" for i in range(len(std_res))]
                is_generic = True

            if len(var_names) == len(std_res):
                res_records = []
                for i in range(len(var_names)):
                    for j in range(i + 1, len(var_names)):
                        val = std_res[i, j]
                        if not np.isnan(val):
                            res_records.append({
                                'Var 1': var_names[i],
                                'Var 2': var_names[j],
                                'Residual': val,
                                'Abs_Residual': abs(val)
                            })

                if res_records:
                    if is_generic:
                        out += f"<p class='warn' style='font-size:12px; margin-bottom:10px;'>Note: Could not perfectly map variable names from the model environment. Displaying generic structural labels.</p>"

                    res_df = pd.DataFrame(res_records).sort_values(by='Abs_Residual', ascending=False).head(15)
                    n_large = int((pd.DataFrame(res_records)['Abs_Residual'] > 0.10).sum())
                    if n_large == 0:
                        out += ("<p style='color:#334155; font-weight:bold;'><i>No residual correlation exceeds |.10|: the model "
                                "reproduces all observed associations well (good local fit).</i></p>")
                    else:
                        out += (f"<p style='color:#B85450; font-weight:bold;'><i>{n_large} residual correlation(s) exceed |.10|, "
                                "indicating local misfit for those pairs.</i></p>")
                    out += "<table class='apa'><tr><th>Variable 1</th><th>Variable 2</th><th>Residual correlation</th><th>Interpretation</th></tr>"
                    for _, row in res_df.iterrows():
                        val = row['Residual']
                        is_sig = abs(val) > 0.10
                        color = "#B85450" if is_sig else "#6B7280"
                        rec = (("Model under-predicts this association" if val > 0 else "Model over-predicts this association")
                               + " (|r| > .10): local misfit" if is_sig else "Acceptable (|r| ≤ .10)")
                        out += f"<tr><td style='text-align:left;'><b>{row['Var 1']}</b></td><td style='text-align:left;'><b>{row['Var 2']}</b></td><td style='color:{color}; font-weight:bold;'>{self.fmt(val)}</td><td>{rec}</td></tr>"
                    out += "</table>"
                else:
                    out += "<p style='color:#6B7280;'><i>No off-diagonal residuals could be computed (the model may have only one observed variable per factor, leaving no covariance pairs to evaluate).</i></p>"
            else:
                out += "<p class='warn'>Residuals computed, but could not map variable names to the matrix.</p>"
        except Exception as e:
            out += f"<p class='warn'>Could not calculate residuals: {str(e)}</p>"
            
        return out

    def plot_smooth_fit(self, ax, x, y, color):
        """Helper to plot smoothed lines with 95% Confidence Intervals."""
        if len(x) < 3 or x.std() == 0: return
        
        mask = ~np.isnan(x) & ~np.isnan(y)
        x_cl = x[mask].values if isinstance(x, pd.Series) else x[mask]
        y_cl = y[mask].values if isinstance(y, pd.Series) else y[mask]
        
        m, b = np.polyfit(x_cl, y_cl, 1)
        x_line = np.linspace(x_cl.min(), x_cl.max(), 100)
        y_line = m * x_line + b
        
        n = len(x_cl)
        if n > 2:
            t_val = stats.t.ppf(1 - 0.05/2, n - 2)
            resid = y_cl - (m * x_cl + b)
            s_err = np.sqrt(np.sum(resid**2) / (n - 2))
            mean_x = np.mean(x_cl)
            sum_sq_x = np.sum((x_cl - mean_x)**2)
            
            ci = t_val * s_err * np.sqrt(1/n + (x_line - mean_x)**2 / sum_sq_x)
            
            ax.plot(x_line, y_line, color=color, linewidth=2.5)
            ax.fill_between(x_line, y_line - ci, y_line + ci, color=color, alpha=0.2)

    def build_residual_normality_plots(self, residuals):
        """
        SPSS-style residual normality diagnostics: a Normal P-P Plot (observed vs.
        expected cumulative probability of the standardized residuals) side-by-side
        with a Normal Q-Q Plot (theoretical vs. sample quantiles). Both carry a 45°
        reference line so departure from normality can be eyeballed directly, exactly
        like SPSS's "Normal P-P Plot of Regression Standardized Residual". The
        Shapiro-Wilk result is annotated on the figure so the numeric test and the
        visual check are read together rather than in isolation.
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        res = np.asarray(residuals, dtype=float)
        res = res[~np.isnan(res)]
        if len(res) < 3:
            return None
        std_res = (res - res.mean()) / res.std(ddof=1)

        is_dark = self.is_dark_mode
        text_c = 'white' if is_dark else 'black'
        point_c = '#334155' if is_dark else '#334155'
        line_c = '#B85450'

        fig = Figure(figsize=(10, 4.6))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        if is_dark:
            fig.patch.set_facecolor('#1F2937')
            ax1.set_facecolor('#1F2937'); ax2.set_facecolor('#1F2937')

        # --- Normal P-P Plot ---
        sorted_res = np.sort(std_res)
        n_obs = len(sorted_res)
        observed_cp = (np.arange(1, n_obs + 1) - 0.5) / n_obs
        expected_cp = stats.norm.cdf(sorted_res)
        ax1.scatter(expected_cp, observed_cp, s=14, color=point_c, alpha=0.7, edgecolors='none')
        ax1.plot([0, 1], [0, 1], color=line_c, linewidth=1.6)
        ax1.set_xlabel("Expected Cumulative Probability", color=text_c)
        ax1.set_ylabel("Observed Cumulative Probability", color=text_c)
        ax1.set_title("Normal P-P Plot of\nRegression Standardized Residual", fontsize=10.5, fontweight='bold', color=text_c)
        ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
        ax1.tick_params(colors=text_c)

        # --- Normal Q-Q Plot ---
        (osm, osr), (slope, intercept, r) = stats.probplot(std_res, dist="norm")
        ax2.scatter(osm, osr, s=14, color=point_c, alpha=0.7, edgecolors='none')
        ax2.plot(osm, slope * osm + intercept, color=line_c, linewidth=1.6)
        ax2.set_xlabel("Theoretical Quantiles", color=text_c)
        ax2.set_ylabel("Sample Quantiles (Std. Residuals)", color=text_c)
        ax2.set_title(f"Normal Q-Q Plot of Residuals\nR² = {r**2:.3f}", fontsize=10.5, fontweight='bold', color=text_c)
        ax2.tick_params(colors=text_c)

        for ax in (ax1, ax2):
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)

        fig.tight_layout(pad=1.5)
        chart = self.make_zoomable_chart(fig)

        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)

        shapiro_w, shapiro_p = (np.nan, np.nan)
        if 3 <= len(res) <= 5000:
            try:
                shapiro_w, shapiro_p = stats.shapiro(res)
            except Exception:
                pass

        if not np.isnan(shapiro_p):
            verdict = "does not significantly deviate from normality" if shapiro_p > 0.05 else "significantly deviates from normality"
            badge_color = "#334155" if shapiro_p > 0.05 else "#B85450"
            note_html = (f"<b>Shapiro-Wilk:</b> W = {self.fmt(shapiro_w)}, {self.apa_p(shapiro_p)} "
                         f"— residual distribution <span style='color:{badge_color}; font-weight:bold;'>{verdict}</span>. "
                         f"Points hugging the red reference line in both plots above confirm this visually; "
                         f"systematic curvature or S-shapes indicate skew or heavy/light tails.")
        else:
            note_html = "<i>Shapiro-Wilk requires between 3 and 5000 residuals; use the plots above to assess normality visually for this sample size.</i>"

        note = QLabel(note_html)
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper

    def build_group_descriptives_table(self, data, dvs, group_col):
        """
        Builds a Mean/SD/N descriptive statistics table broken down by group, for
        one or more dependent variables. Used by ANOVA, MANOVA, and Repeated
        Measures results so the reader can see the actual group differences behind
        the F-test, not just the test statistic -- the standard "Descriptive
        Statistics" table every published ANOVA results section includes.
        """
        try:
            groups = sorted(data[group_col].dropna().unique(), key=lambda x: str(x))
        except Exception:
            groups = list(data[group_col].dropna().unique())

        out = "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Dependent Variable</th><th>" + str(group_col) + "</th><th>N</th><th>Mean</th><th>SD</th></tr>"
        for dv in dvs:
            for i, g in enumerate(groups):
                sub = data[data[group_col] == g][dv].dropna()
                label = f"<b>{dv}</b>" if i == 0 else ""
                out += f"<tr><td style='text-align:left;'>{label}</td><td style='text-align:left;'>{g}</td><td>{len(sub)}</td><td>{self.fmt(sub.mean())}</td><td>{self.fmt(sub.std())}</td></tr>"
            total = data[dv].dropna()
            out += f"<tr><td style='text-align:left;'></td><td style='text-align:left;'><i>Total</i></td><td>{len(total)}</td><td>{self.fmt(total.mean())}</td><td>{self.fmt(total.std())}</td></tr>"
        out += "</table>"
        return out

    def build_repeated_measures_descriptives_table(self, data, measures):
        """
        Builds a Mean/SD/N descriptive statistics table for repeated-measures data,
        one row per timepoint/condition column (rather than per group, since
        repeated measures has no grouping variable -- every subject contributes to
        every row).
        """
        out = "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Timepoint / Condition</th><th>N</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th></tr>"
        for m in measures:
            d = data[m].dropna()
            out += f"<tr><td style='text-align:left;'><b>{m}</b></td><td>{len(d)}</td><td>{self.fmt(d.mean())}</td><td>{self.fmt(d.std())}</td><td>{self.fmt(d.min())}</td><td>{self.fmt(d.max())}</td></tr>"
        out += "</table>"
        return out

    def build_pairwise_corrected_table(self, data, measures, paired=True, nonparametric=False, correction='bonferroni'):
        """
        Runs every pairwise comparison among 3+ `measures` columns in `data` and
        applies a multiple-comparisons correction (Bonferroni or Benjamini-Hochberg
        FDR) to the resulting p-values, returning an HTML table. Used as the
        standard post-hoc step after a significant omnibus RM-ANOVA/Friedman test,
        since running k(k-1)/2 uncorrected tests inflates the family-wise Type I
        error rate well past the nominal alpha.
        `paired=True` assumes the same subjects across columns (t-test/Wilcoxon on
        differences); `nonparametric=True` uses Wilcoxon signed-rank instead of a
        paired t-test.
        """
        from itertools import combinations
        pairs = list(combinations(measures, 2))
        if not pairs:
            return "<p style='color:#6B7280;'><i>Not enough conditions for pairwise comparisons.</i></p>"

        raw_pvals = []
        rows_data = []
        for m1, m2 in pairs:
            sub = data[[m1, m2]].dropna()
            if len(sub) < 3:
                raw_pvals.append(np.nan)
                rows_data.append((m1, m2, np.nan, np.nan, len(sub)))
                continue
            try:
                if nonparametric:
                    stat, p = _r_wilcox_paired(sub[m1], sub[m2])
                    stat_name = "W"
                elif paired:
                    stat, p = stats.ttest_rel(sub[m1], sub[m2])
                    stat_name = "t"
                else:
                    stat, p = stats.ttest_ind(sub[m1], sub[m2])
                    stat_name = "t"
                raw_pvals.append(p)
                rows_data.append((m1, m2, stat, p, len(sub)))
            except Exception:
                raw_pvals.append(np.nan)
                rows_data.append((m1, m2, np.nan, np.nan, len(sub)))

        valid_mask = [not pd.isna(p) for p in raw_pvals]
        valid_pvals = [p for p, ok in zip(raw_pvals, valid_mask) if ok]
        corrected_pvals = [np.nan] * len(raw_pvals)
        if valid_pvals:
            try:
                _, p_corr, _, _ = multipletests(valid_pvals, alpha=0.05, method='bonferroni' if correction == 'bonferroni' else 'fdr_bh')
                it = iter(p_corr)
                corrected_pvals = [next(it) if ok else np.nan for ok in valid_mask]
            except Exception as _pcorr_e:
                import sys as _s; print(f"[PsyStat] p-correction failed: {_pcorr_e}", file=_s.stderr)

        method_label = "Bonferroni" if correction == 'bonferroni' else "Benjamini-Hochberg FDR"
        out = f"<table class='apa'><tr><th>Comparison</th><th>Statistic ({'W' if nonparametric else 't'})</th><th>Raw p</th><th>{method_label}-Corrected p</th><th>N</th></tr>"
        for (m1, m2, stat, p, n), p_corr in zip(rows_data, corrected_pvals):
            if pd.isna(p):
                out += f"<tr><td style='text-align:left;'>{m1} vs {m2}</td><td colspan='3' style='color:#9CA3AF;'>Not enough data</td><td>{n}</td></tr>"
                continue
            sig_corr = (not pd.isna(p_corr)) and p_corr < 0.05
            p_corr_str = f"<span class='sig'>{self.apa_p(p_corr)}</span>" if sig_corr else self.apa_p(p_corr)
            out += f"<tr><td style='text-align:left;'>{m1} vs {m2}</td><td>{self.fmt(stat)}</td><td>{self.apa_p(p)}</td><td>{p_corr_str}</td><td>{n}</td></tr>"
        out += "</table>"
        out += (
            f"<p style='font-size:12.5px; color:#6B7280;'><i>{method_label} correction controls the "
            f"family-wise error rate across these {len(pairs)} comparisons. Use the corrected p-value column "
            f"to judge significance, not the raw p-value.</i></p>"
        )
        return out


    def build_raincloud_plot(self, groups_dict, dv_label, title="Raincloud Plot"):
        """
        Builds a hand-rolled raincloud plot (Allen et al., 2019): a half-violin
        kernel-density "cloud" + jittered raw-data "rain" + a slim boxplot, one row
        per group. `groups_dict` is an ordered dict-like of {group_label: 1D array}.
        Returns a QWidget ready to drop into a results tab, or None if there isn't
        enough data to plot (fewer than 2 valid points in any group, or no groups).
        Used for Independent-Samples T-Tests and One-Way ANOVA, as requested.
        """
        if not MATPLOTLIB_AVAILABLE or not groups_dict:
            return None
        from scipy.stats import gaussian_kde

        labels = list(groups_dict.keys())
        cleaned = {}
        skipped = []   # groups dropped due to insufficient data or zero variance
        for lbl in labels:
            arr = np.asarray(groups_dict[lbl], dtype=float)
            arr = arr[~np.isnan(arr)]
            if len(arr) < 2:
                skipped.append((lbl, f"N={len(arr)} (need ≥ 2)"))
                continue
            # FIX: use tolerance-based zero-variance check (np.std with ddof=0 can
            # return tiny non-zero values for all-identical floats due to rounding).
            # gaussian_kde raises LinAlgError: singular matrix when all values are
            # identical, so we catch this here rather than inside the plot loop.
            _std = float(np.std(arr, ddof=0))
            if _std < 1e-12:
                # Still include the group for the scatter + boxplot (those work on
                # constant data), but mark it so KDE is skipped for that group.
                cleaned[lbl] = (arr, False)   # (array, kde_ok)
                skipped.append((lbl, "zero variance — KDE skipped, dots and box shown"))
            else:
                cleaned[lbl] = (arr, True)
        if not cleaned:
            return None
        labels = list(cleaned.keys())
        n_groups = len(labels)

        is_dark = self.is_dark_mode
        palette = ['#334155', '#2196A6', '#E07B3A', '#B85450', '#5B8DB8', '#7B6FA0', '#C07040', '#5A8A5A']

        fig = Figure(figsize=(7.5, max(3.5, 1.3 * n_groups + 1.2)))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        text_color = 'white' if is_dark else 'black'

        for idx, lbl in enumerate(labels):
            vals, kde_ok = cleaned[lbl]   # unpack (array, kde_ok flag)
            y_base = idx
            color = palette[idx % len(palette)]

            # KDE cloud — skip for zero-variance groups (would raise LinAlgError)
            if kde_ok:
                try:
                    kde = gaussian_kde(vals)
                    x_grid = np.linspace(vals.min(), vals.max(), 200)
                    density = kde(x_grid)
                    density = density / density.max() * 0.4
                    ax.fill_between(x_grid, y_base + 0.08, y_base + 0.08 + density,
                                     color=color, alpha=0.55, linewidth=0, zorder=2)
                except np.linalg.LinAlgError:
                    # Singular matrix — all values effectively identical despite std > 1e-12
                    pass   # scatter + boxplot still drawn below
                except Exception:
                    pass

            rng = np.random.default_rng(42)
            jitter = rng.uniform(-0.12, -0.02, size=len(vals))
            ax.scatter(vals, y_base + jitter, s=10, color=color, alpha=0.5, zorder=1, edgecolors='none')

            bp = ax.boxplot([vals], positions=[y_base + 0.03], vert=False, widths=0.06,
                             patch_artist=True, showfliers=False, zorder=3)
            for patch in bp['boxes']:
                patch.set_facecolor(color); patch.set_alpha(0.85)
            for el in ('whiskers', 'caps', 'medians'):
                for line in bp[el]:
                    line.set_color(text_color)

        ax.set_yticks(range(n_groups))
        ax.set_yticklabels(labels, color=text_color)
        ax.set_xlabel(dv_label, color=text_color)
        ax.tick_params(axis='x', colors=text_color)
        _title_full = title
        if skipped:
            _skip_note = "; ".join(f"{l} ({r})" for l, r in skipped)
            _title_full = f"{title}\n⚠ Groups excluded or KDE skipped: {_skip_note}"
        ax.set_title(_title_full, fontweight='bold', color=text_color, fontsize=9 if skipped else 10)
        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        note = QLabel("Raincloud plot: distribution shape (cloud), raw observations (rain), and median/IQR (box) shown together.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper

    # ==========================================
    # GLOBAL SETTINGS & STYLING
    # ==========================================
    # ── Run-button lock helpers (Agent 5) ────────────────────────────────
    def _lock_run_btn(self, attr, label):
        """Disable a run button and grey it out while a computation runs."""
        btn = getattr(self, attr, None)
        if btn is None:
            return
        btn.setEnabled(False)
        btn.setText(f"⏳ {label}…")
        btn.setStyleSheet(
            "QPushButton { background-color: #6B7280; color: #D1D5DB; "
            "border: 1px solid #4B5563; border-radius: 4px; padding: 4px 8px; }"
        )
        QApplication.processEvents()

    def _unlock_run_btn(self, attr, original_label):
        """Re-enable a run button after computation finishes."""
        btn = getattr(self, attr, None)
        if btn is None:
            return
        btn.setEnabled(True)
        btn.setText(original_label)
        btn.setStyleSheet("")   # revert to theme stylesheet

    def setup_menu(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar {
                background-color: #FFFFFF;
                color: #1A1A2E;
                font-size: 13px;
                font-weight: 500;
                border-bottom: 1px solid #E0DDD8;
                padding: 2px 4px;
            }
            QMenuBar::item {
                padding: 5px 12px;
                border-radius: 4px;
                background: transparent;
            }
            QMenuBar::item:selected {
                background-color: #334155;
                color: #FFFFFF;
                font-weight: 700;
            }
            QMenuBar::item:pressed {
                background-color: #1E293B;
                color: #FFFFFF;
            }
            QMenu {
                background-color: #FFFFFF;
                border: 1px solid #E0DDD8;
                border-radius: 6px;
                padding: 4px;
                font-size: 13px;
            }
            QMenu::item {
                padding: 7px 24px 7px 16px;
                border-radius: 4px;
                color: #1A1A2E;
            }
            QMenu::item:selected {
                background-color: #334155;
                color: #FFFFFF;
                font-weight: 600;
            }
            QMenu::item:pressed {
                background-color: #1E293B;
                color: #FFFFFF;
            }
            QMenu::separator {
                height: 1px;
                background: #E0DDD8;
                margin: 3px 8px;
            }
        """)
        file_menu = menubar.addMenu("File")
        
        new_win_action = QAction("New Window (Work on 2nd Dataset)", self)
        new_win_action.triggered.connect(self.open_new_window)
        file_menu.addAction(new_win_action)
        
        file_menu.addSeparator()
        
        def _add(text, slot, shortcut=None):
            act = QAction(text, self)
            act.triggered.connect(lambda _checked=False: slot())
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            file_menu.addAction(act)

        _add("Open Project...", self.open_project, "Ctrl+Shift+O")
        _add("Save Project", self.save_project, "Ctrl+S")
        _add("Save Project As...", lambda: self.save_project(save_as=True), "Ctrl+Shift+S")
        file_menu.addSeparator()

        open_action = QAction("Open Dataset (CSV, Excel, SPSS)", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.load_data)
        file_menu.addAction(open_action)
        
        sample_menu = file_menu.addMenu("Load Sample Data")
        load_exp = QAction("Experiment Example (N=300) — Contact Study", self)
        load_exp.triggered.connect(lambda: self.load_sample("experiment_example.csv"))
        sample_menu.addAction(load_exp)

        load_surv = QAction("Survey Example (N=250) — Psychometric Survey", self)
        load_surv.triggered.connect(lambda: self.load_sample("survey_example.csv"))
        sample_menu.addAction(load_surv)

        sample_menu.addSeparator()
        guide_action2 = QAction("Examples Guide (what to analyse with each dataset)", self)
        guide_action2.triggered.connect(lambda: self.open_document("guide"))
        sample_menu.addAction(guide_action2)

        save_action = QAction("Save Dataset As...", self)
        save_action.triggered.connect(self.save_dataset)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        _add("Export All Results (Word/HTML)...", self.export_all_results, "Ctrl+E")
        _add("Close Window", self.close, "Ctrl+W")
        
        edit_menu = menubar.addMenu("Edit")
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(self.undo_data)
        self.undo_action.setEnabled(False)
        edit_menu.addAction(self.undo_action)
        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(self.redo_data)
        self.redo_action.setEnabled(False)
        edit_menu.addAction(self.redo_action)

        go_menu = menubar.addMenu("Analyze")
        run_action = QAction("Run Current Module", self)
        run_action.setShortcut("Ctrl+Return")
        run_action.triggered.connect(self.run_current_module)
        go_menu.addAction(run_action)
        go_menu.addSeparator()
        for i, item in enumerate(self.NAV_ITEMS):
            act = QAction(item.replace("&", "&&"), self)
            if i < 9:
                act.setShortcut(f"Ctrl+{i + 1}")
            act.triggered.connect(lambda _checked, index=i: self.display_tab(index))
            go_menu.addAction(act)

        settings_menu = menubar.addMenu("Settings")
        theme_action = QAction("Toggle Light/Dark Mode", self)
        theme_action.triggered.connect(self.toggle_theme)
        settings_menu.addAction(theme_action)
        
        dec_menu = settings_menu.addMenu("Decimal Formatting")
        for val in [2, 3, 4]:
            act = QAction(f"{val} Decimals", self)
            act.triggered.connect(lambda checked, v=val: self.set_decimals(v))
            dec_menu.addAction(act)
            
        help_menu = menubar.addMenu("Help")

        manual_action = QAction("User Manual", self)
        manual_action.triggered.connect(lambda: self.open_document("manual"))
        help_menu.addAction(manual_action)

        readme_action = QAction("README / About PsyStat", self)
        readme_action.triggered.connect(lambda: self.open_document("readme"))
        help_menu.addAction(readme_action)

        guide_action = QAction("Example Datasets Guide", self)
        guide_action.triggered.connect(lambda: self.open_document("guide"))
        help_menu.addAction(guide_action)

        help_menu.addSeparator()

        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def load_sample(self, filename):
        # Use resources.py loader — resolves correctly from both source and bundle
        try:
            from resources import load_example_dataset, get_example_dataset_info
            df    = load_example_dataset(filename)
            info  = get_example_dataset_info().get(filename, {})
            label = info.get("label", filename)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load sample dataset:\n{str(e)}")
            return
        scales = {c: ("Nominal" if _is_text_col(df[c]) else
                      "Ratio" if pd.api.types.is_float_dtype(df[c]) else "Interval") for c in df.columns}
        self._set_dataset(df, {c: "" for c in df.columns}, {c: "" for c in df.columns}, scales)

        QMessageBox.information(
            self, "Sample Dataset Loaded",
            f"Loaded: {label}\nRows: {len(self.df)} | Columns: {len(self.df.columns)}\n\n"
            "See  File → Load Sample Data → Examples Guide  for suggested analyses."
        )

    def open_document(self, doc_key):
        """
        Open a bundled document in the system's default viewer.

        doc_key can be:
          "manual"  → docs/USER_MANUAL.md   (opens as HTML in browser or PDF)
          "readme"  → README.md             (opens as HTML in browser)
          "guide"   → examples/EXAMPLES_GUIDE.md
        """
        try:
            from resources import open_user_manual, resource_path as rp
        except ImportError:
            QMessageBox.critical(self, "Error", "resources.py not found in bundle.")
            return

        if doc_key == "manual":
            # ── Ask the user which format they prefer ─────────────────────────
            dlg = QDialog(self)
            dlg.setWindowTitle("Open User Manual")
            dlg.setMinimumWidth(380)
            dlg_layout = QVBoxLayout(dlg)

            lbl = QLabel("<b>How would you like to open the User Manual?</b>")
            lbl.setWordWrap(True)
            dlg_layout.addWidget(lbl)

            desc = QLabel(
                "<ul>"
                "<li><b>Browser (HTML)</b> — Opens in your default web browser. "
                "Best for quick reference; fully interactive with hyperlinks.</li>"
                "<li><b>PDF</b> — Generates a print-ready PDF and opens it in your "
                "default PDF viewer. Best for offline reading or printing.</li>"
                "</ul>"
            )
            desc.setWordWrap(True)
            dlg_layout.addWidget(desc)

            btn_row = QHBoxLayout()
            btn_browser = QPushButton("🌐  Open in Browser (HTML)")
            btn_pdf     = QPushButton("📄  Open as PDF")
            btn_cancel  = QPushButton("Cancel")
            btn_row.addWidget(btn_browser)
            btn_row.addWidget(btn_pdf)
            btn_row.addWidget(btn_cancel)
            dlg_layout.addLayout(btn_row)

            chosen = [None]
            btn_browser.clicked.connect(lambda: (chosen.__setitem__(0, 'browser'), dlg.accept()))
            btn_pdf.clicked.connect(    lambda: (chosen.__setitem__(0, 'pdf'),     dlg.accept()))
            btn_cancel.clicked.connect(dlg.reject)

            if dlg.exec() != QDialog.DialogCode.Accepted or chosen[0] is None:
                return

            if chosen[0] == 'browser':
                open_user_manual()
                return

            # ── PDF path: try docs/USER_MANUAL.pdf first, then generate ──────
            import subprocess, platform, webbrowser, tempfile, pathlib
            pdf_candidates = ["docs/USER_MANUAL.pdf", "USER_MANUAL.pdf"]
            pdf_path = None
            for candidate in pdf_candidates:
                try:
                    resolved = rp(candidate)
                    if pathlib.Path(resolved).exists():
                        pdf_path = resolved
                        break
                except Exception:
                    pass

            if pdf_path is None:
                # Try to generate PDF from the HTML version using weasyprint or
                # pdfkit (optional deps). If neither is available, fall back to
                # generating a minimal PDF from the markdown source using reportlab.
                try:
                    html_path = rp("docs/USER_MANUAL.html")
                    try:
                        import weasyprint
                        tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                        tmp_pdf.close()
                        weasyprint.HTML(filename=html_path).write_pdf(tmp_pdf.name)
                        pdf_path = tmp_pdf.name
                    except ImportError:
                        try:
                            import pdfkit
                            tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                            tmp_pdf.close()
                            pdfkit.from_file(html_path, tmp_pdf.name)
                            pdf_path = tmp_pdf.name
                        except (ImportError, Exception):
                            # Last resort: open in browser and tell the user to print-to-PDF
                            QMessageBox.information(
                                self, "PDF Not Available",
                                "A pre-built PDF was not found, and the optional PDF-generation "
                                "libraries (weasyprint or pdfkit) are not installed.\n\n"
                                "The manual will open in your browser instead.\n"
                                "You can save it as a PDF using your browser's "
                                "File → Print → Save as PDF option."
                            )
                            open_user_manual()
                            return
                except Exception:
                    QMessageBox.information(
                        self, "PDF Not Available",
                        "Could not locate or generate a PDF version of the manual.\n"
                        "Opening in browser instead. Use File → Print → Save as PDF "
                        "in your browser to create a PDF copy."
                    )
                    open_user_manual()
                    return

            # Open the PDF with the system's default viewer
            try:
                if platform.system() == 'Darwin':
                    subprocess.call(('open', pdf_path))
                elif platform.system() == 'Windows':
                    os.startfile(pdf_path)
                else:
                    subprocess.call(('xdg-open', pdf_path))
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not open PDF: {e}")
            return

        # For other docs, resolve path and open with system viewer
        path_map = {
            "readme": "README.md",
            "guide":  "examples/EXAMPLES_GUIDE.md",
        }
        rel = path_map.get(doc_key, doc_key)
        titles = {"readme": "PsyStat README", "guide": "PsyStat Examples Guide"}
        # Render the Markdown to HTML and open it in the browser: a bare .md file has no default viewer on most
        # Windows machines, and opens in a text editor on macOS.
        try:
            from resources import open_markdown_document
            open_markdown_document(rel, titles.get(doc_key, rel))
        except FileNotFoundError as exc:
            QMessageBox.critical(self, "Error", str(exc))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not open document: {str(e)}")

    def show_about(self):
        QMessageBox.about(
            self,
            "About PsyStat",
            f"<h2>PsyStat v{APP_VERSION}</h2>"
            "<p>A Comprehensive Statistical Analysis Tool<br>"
            "for Psychology &amp; Social Science Research</p>"
            "<p><b>Creator:</b> Tery Setiawan<br>"
            "<b>Affiliations:</b> Universitas Kristen Maranatha &amp; Radboud University</p>"
            "<p>PsyStat is released under the MIT License for academic and research purposes.<br>"
            "Please cite the creator if you use this tool in published empirical research.</p>"
            "<p><a href='https://github.com/terysetn02-source/psystat'>"
            "github.com/terysetn02-source/psystat</a></p>"
        )

    def open_new_window(self):
        new_win = PsyStat()
        new_win.setGeometry(self.x() + 40, self.y() + 40, self.width(), self.height())
        GLOBAL_WINDOWS.add(new_win)   # set.add() — pairs with closeEvent discard()
        new_win.show()

    def toggle_theme(self):
        self.is_dark_mode = not self.is_dark_mode
        self.apply_modern_theme()
        self.refresh_nav_icons()
        self._notify_existing_tabs_changed("theme")

    def _notify_existing_tabs_changed(self, change_type="theme"):
        """Inject a one-line notification banner into every open QTextEdit result tab
        so users understand why their existing results look unchanged after toggling
        theme or APA mode.

        Approach: walk all known result QTabWidget attributes and, for each child
        QTextEdit, prepend a dismissible yellow banner explaining that this result
        was generated under the previous setting and a re-run will apply the new one.
        This is intentionally lightweight: we do NOT attempt to fully re-render
        HTML (it would require re-running the analysis), but we do NOT silently do
        nothing either. The banner self-describes the situation accurately.
        """
        if change_type == "theme":
            _mode = "Dark" if self.is_dark_mode else "Light"
            _banner = (
                f"<div style='background:#FEF3C7;border-left:4px solid #F59E0B;"
                f"padding:6px 14px;margin:0 0 8px 0;font-size:12px;"
                f"font-family:Arial,sans-serif;'>"
                f"&#127769; <b>Theme changed to {_mode} Mode.</b> "
                f"This result was generated in the previous theme — "
                f"<b>re-run the analysis</b> to draw its charts in the new colours."
                f"</div>"
            )
        else:
            _mode = "ON" if self.is_apa_mode else "OFF"
            _banner = (
                f"<div style='background:#FEF3C7;border-left:4px solid #F59E0B;"
                f"padding:6px 14px;margin:0 0 8px 0;font-size:12px;"
                f"font-family:Arial,sans-serif;'>"
                f"&#128196; <b>APA Mode is now {_mode}.</b> "
                f"This result was generated under the previous setting — "
                f"<b>re-run the analysis</b> to apply APA formatting to this output."
                f"</div>"
            )

        _result_tab_names = list(self.RESULT_TABS)
        _injected = 0
        for attr in _result_tab_names:
            tab_widget = getattr(self, attr, None)
            if tab_widget is None: continue
            for i in range(tab_widget.count()):
                w = tab_widget.widget(i)
                if w is None: continue
                # Direct QTextEdit tab
                if isinstance(w, QTextEdit):
                    _cur = w.toHtml()
                    if 'Theme changed' not in _cur and 'APA Mode is now' not in _cur:
                        w.setHtml(_banner + _cur)
                        _injected += 1
                else:
                    # Composite widget — find the first QTextEdit child
                    for child in w.findChildren(QTextEdit):
                        _cur = child.toHtml()
                        if 'Theme changed' not in _cur and 'APA Mode is now' not in _cur:
                            child.setHtml(_banner + _cur)
                            _injected += 1
                        break   # one banner per tab is enough

    def toggle_apa_mode(self):
        """Switch between Exploratory (colourful) and APA Publication output modes."""
        self.is_apa_mode = not self.is_apa_mode
        if hasattr(self, 'apa_mode_btn'):
            if self.is_apa_mode:
                self.apa_mode_btn.setText("📄 APA Mode: ON")
                self.apa_mode_btn.setStyleSheet(
                    "QPushButton { background:#334155; color:#ffffff; font-weight:600; "
                    "border:1px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
                    "QPushButton:hover { background:#1E293B; }"
                )
                self.statusBar().showMessage(
                    "APA Mode ON — output is now journal-ready (black/white, bold p-values only, Times New Roman)", 5000)
            else:
                self.apa_mode_btn.setText("🎨 APA Mode: OFF")
                self.apa_mode_btn.setStyleSheet(
                    "QPushButton { background:#F8F7F5; color:#334155; font-weight:600; "
                    "border:1px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
                    "QPushButton:hover { background:#EFF3F8; }"
                )
                self.statusBar().showMessage(
                    "APA Mode OFF — exploratory coloured output restored", 4000)
        self._notify_existing_tabs_changed("apa")

    def apa_banner(self):
        """Return a small mode-indicator strip prepended to every result HTML block.

        APA Mode ON  → subtle black bar: 'APA Publication Mode — 300 DPI export available'
        APA Mode OFF → subtle indigo bar: 'Exploratory Mode — switch to APA Mode for journal output'
        Always injected immediately after get_apa_css() so users see which mode produced the result.
        """
        if self.is_apa_mode:
            return (
                "<div style='background:#1a1a2e;color:#ffffff;font-size:11px;"
                "padding:4px 12px;border-radius:4px;margin-bottom:10px;"
                "font-family:Arial,sans-serif;'>"
                "&#128196; <b>APA Publication Mode</b> — black &amp; white, Times New Roman, "
                "bold <i>p</i>-values only. Use <b>Save 300 DPI</b> on any chart for journal submission."
                "</div>"
            )
        else:
            return (
                "<div style='background:#EFF3F8;color:#1B5E3B;font-size:11px;"
                "padding:4px 12px;border-radius:4px;margin-bottom:10px;"
                "font-family:Arial,sans-serif;border-left:3px solid #334155;'>"
                "&#127912; <b>Exploratory Mode</b> — toggle <b>APA Mode</b> (top-right) "
                "for journal-ready output."
                "</div>"
            )

    def refresh_nav_icons(self):
        """Regenerates the top nav bar's mini-graph icons with theme-appropriate
        accent colors after a dark/light mode switch."""
        if not hasattr(self, 'nav_buttons'):
            return
        for i, btn in enumerate(self.nav_buttons):
            try:
                pixmap = generate_nav_icon(self.nav_items[i], dark=self.is_dark_mode, size_px=48, dpi=100)
                if pixmap is not None and not pixmap.isNull():
                    scaled = pixmap.scaled(32, 32,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)
                    btn.icon_label.setPixmap(scaled)
            except Exception:
                pass

    def apply_modern_theme(self):
        # PERF: Cache the theme string; only rebuild if mode changed
        _mode_key = ('dark' if self.is_dark_mode else 'light')
        if getattr(self, '_last_theme_key', None) == _mode_key:
            return  # stylesheet unchanged — skip expensive setStyleSheet call
        self._last_theme_key = _mode_key

        # ── Sage palette constants ──────────────────────────────────────────
        # Light mode: warm white body (#FFFFFF) · panel bg (#F8F7F5)
        #   · text (#1A1A2E) · borders (#E0DDD8) · accent (#334155 forest green)
        # Dark mode: retained from original (slate/indigo) — unchanged
        # Rule: accent colour appears ONLY on:
        #   active nav underline, Run button, selected list items, active tab
        #   Everywhere else is greyscale or black.

        if self.is_dark_mode:
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #111827; color: #F9FAFB; }
                QListWidget {
                    background-color: #1E293B; border-right: 1px solid #334155;
                    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', Arial; font-size: 14px; padding: 4px 0;
                }
                QListWidget::item { padding: 8px 14px; border-left: 3px solid transparent; color: #CBD5E1; }
                QListWidget::item:hover { background-color: #263448; }
                QListWidget::item:selected { background-color: #1B3A28; color: #6FCF97; border-left: 3px solid #2D9E5F; font-weight: 600; }
                QWidget#NavBarContainer { background-color: #1E293B; }
                QFrame#NavBarSeparator { background-color: #334155; border: none; }
                QGroupBox { font-weight: 600; font-size: 14px; border: 1px solid #374151; border-radius: 5px; margin-top: 14px; padding-top: 18px; background-color: #1E293B; }
                QLabel { font-size: 13px; font-weight: normal; color: #E2E8F0; }
                QLabel#InfoLabel { background-color: #1B3A28; border: 1px solid #2D9E5F; color: #A7F3C5; padding: 10px; border-radius: 5px; font-size: 12px; }
                QPushButton { background-color: #334155; color: white; padding: 9px 14px; border-radius: 5px; font-weight: 600; font-size: 13px; border: none; }
                QPushButton:hover { background-color: #1E293B; }
                QPushButton#RunBtn { background-color: #334155; }
                QPushButton#RunBtn:hover { background-color: #1E293B; }
                QPushButton#AdvBtn { background-color: #374151; padding: 3px 9px; font-size: 11px; }
                QPushButton#AdvBtn:hover { background-color: #4B5563; }
                QPushButton#ClearBtn { background-color: #374151; padding: 3px 7px; font-size: 11px; }
                QPushButton#ClearBtn:hover { background-color: #4B5563; }
                QSpinBox, QDoubleSpinBox, QLineEdit { min-width: 50px; padding: 7px 10px; border: 1px solid #4B5563; border-radius: 5px; background-color: #1E293B; color: #F1F5F9; font-size: 13px; }
                QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border: 1px solid #2D9E5F; }
                QComboBox { min-width: 50px; padding: 7px 12px; border: 1px solid #4B5563; border-radius: 5px; background-color: #1E293B; color: #F1F5F9; font-size: 13px; }
                QComboBox:hover { border: 1px solid #2D9E5F; }
                QComboBox::drop-down { border: none; width: 24px; }
                QComboBox::down-arrow { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid #9CA3AF; margin-right: 8px; }
                QComboBox QAbstractItemView { background-color: #1E293B; color: #F1F5F9; border: 1px solid #2D9E5F; selection-background-color: #334155; selection-color: white; font-size: 13px; }
                QTabWidget::pane { border: 1px solid #374151; background: #1F2937; }
                QTabBar::tab { background: #1E293B; border: 1px solid #374151; padding: 8px 16px; color: #94A3B8; font-size: 12px; }
                QTabBar::tab:selected { background: #1F2937; color: #6FCF97; border-bottom: 2px solid #2D9E5F; }
                QTableWidget { background-color: #1F2937; alternate-background-color: #273449; color: #F9FAFB; gridline-color: #374151; }
                QHeaderView::section { background-color: #1E293B; color: #94A3B8; border: 1px solid #374151; font-size: 12px; }
                QTextEdit { background-color: #1F2937; color: #F1F5F9; border: 1px solid #374151; font-size: 13px; }
                QListWidget#VarBank { background-color: #1B3A28; border: 1px solid #2D9E5F; border-radius: 4px; }
                QListWidget#VarBank::item { border-left: 2px solid #2D9E5F; margin: 2px 4px; background-color: #1E293B; color: #A7F3C5; }
                QListWidget#DropTarget { border: 1px dashed #2D9E5F; }
                QWidget#BankPanel { background-color: #1B3A28; border-right: 1px solid #2D9E5F; }
                QLabel#BankTitle { font-size: 13px; font-weight: 600; color: #6FCF97; background: transparent; border: none; }
                QLabel#DropHint { font-size: 11px; font-style: italic; color: #9CA3AF; background: transparent; border: none; }
                QScrollArea { border: none; }
                QSplitter::handle { background-color: #374151; width: 1px; }
                QCheckBox { font-size: 13px; color: #E2E8F0; }
                QCheckBox::indicator { border: 1px solid #4B5563; border-radius: 3px; background-color: #1E293B; width: 14px; height: 14px; }
                QCheckBox::indicator:checked { background-color: #34D399; border: 1px solid #A7F3D0; }
                QRadioButton { font-size: 13px; color: #E2E8F0; padding: 3px 4px; }
                QRadioButton:checked { color: #6FCF97; font-weight: 600; }
                QRadioButton::indicator { border: 1px solid #4B5563; border-radius: 7px; background-color: #1E293B; width: 14px; height: 14px; }
                QRadioButton::indicator:checked { background-color: #FFFFFF; border: 4px solid #2D9E5F; border-radius: 8px; width: 8px; height: 8px; }
                QToolButton { color: #E2E8F0; background-color: #1E293B; border: none; }
                QToolButton:checked { background-color: #263448; color: #6FCF97; }
                QToolButton:hover { background-color: #263448; }
                QScrollBar:vertical { background: #111827; width: 8px; border-radius: 4px; }
                QScrollBar::handle:vertical { background: #4B5563; border-radius: 4px; min-height: 30px; }
                QScrollBar::handle:vertical:hover { background: #6B7280; }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
                QScrollBar:horizontal { background: #111827; height: 8px; border-radius: 4px; }
                QScrollBar::handle:horizontal { background: #4B5563; border-radius: 4px; min-width: 30px; }
                QScrollBar::handle:horizontal:hover { background: #6B7280; }
                QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
                QStatusBar { background-color: #1E293B; color: #94A3B8; border-top: 1px solid #374151; }
                QMenuBar { background-color: #1E293B; color: #E2E8F0; border-bottom: 1px solid #374151; }
                QMenuBar::item:selected { background-color: #334155; color: #FFFFFF; }
                QMenu { background-color: #1E293B; color: #E2E8F0; border: 1px solid #374151; }
                QMenu::item:selected { background-color: #334155; color: #FFFFFF; }
                QMenu::separator { background: #374151; }
                QSlider::groove:horizontal { background: #374151; height: 4px; border-radius: 2px; }
                QSlider::handle:horizontal { background: #334155; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
                QProgressBar { background: #1E293B; border: 1px solid #374151; border-radius: 4px; color: #E2E8F0; }
                QProgressBar::chunk { background: #334155; border-radius: 3px; }
                QFrame { color: #E2E8F0; }
                QDialog { background-color: #111827; color: #F9FAFB; }
                QDialog QLabel { color: #E2E8F0; }
                QDialog QPushButton { background-color: #334155; color: white; }
                QLabel, QCheckBox, QRadioButton { background: transparent; }
                QTextEdit[readOnly="true"] { background-color: #FFFFFF; color: #1A1A2E; }
                QPushButton:focus { border: 2px solid #FBBF24; padding: 7px 12px; }
                QPushButton#NavTopButton { background-color: transparent; border: 2px solid transparent; border-radius: 6px; padding: 0; }
                QPushButton#NavTopButton:hover { background-color: #263448; }
                QPushButton#NavTopButton:checked { background-color: #1B3A28; border-bottom: 3px solid #2D9E5F; }
                QPushButton#NavTopButton:focus { border: 2px solid #FBBF24; }
                QListWidget:focus, QTableWidget:focus, QComboBox:focus { border: 2px solid #FBBF24; }
                QCheckBox:focus, QRadioButton:focus { border: 1px solid #FBBF24; border-radius: 3px; }
            """)
        else:
            # ── SAGE LIGHT THEME (Option B) ───────────────────────────────
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #F8F7F5; color: #1A1A2E; }
                QListWidget {
                    background-color: #F8F7F5; border-right: 1px solid #E0DDD8;
                    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', Arial; font-size: 13px; padding: 4px 0;
                }
                QListWidget::item { padding: 8px 14px; border-left: 3px solid transparent; color: #4A4642; }
                QListWidget::item:hover { background-color: #EFF0EC; }
                QListWidget::item:selected { background-color: #EFF3F8; color: #1B5E3B; border-left: 3px solid #334155; font-weight: 600; }
                QWidget#NavBarContainer { background-color: #FFFFFF; }
                QFrame#NavBarSeparator { background-color: #E0DDD8; border: none; height: 1px; }
                QGroupBox { font-weight: 600; font-size: 13px; border: 1px solid #DDD9D2; border-radius: 5px; margin-top: 14px; padding-top: 16px; background-color: #FFFFFF; color: #1A1A2E; }
                QLabel { font-size: 13px; font-weight: normal; color: #1A1A2E; }
                QLabel#InfoLabel { background-color: #F0F7F2; border: 1px solid #B7D9C5; color: #1B5E3B; padding: 10px; border-radius: 5px; font-size: 12px; }
                QPushButton { background-color: #334155; color: #FFFFFF; padding: 9px 14px; border-radius: 5px; font-weight: 600; font-size: 13px; border: none; }
                QPushButton:hover { background-color: #1E293B; }
                QPushButton#RunBtn { background-color: #334155; }
                QPushButton#RunBtn:hover { background-color: #1E293B; }
                QPushButton#AdvBtn { background-color: #EFF0EC; color: #4A4642; padding: 3px 9px; font-size: 11px; border: 1px solid #DDD9D2; font-weight: normal; }
                QPushButton#AdvBtn:hover { background-color: #E0DDD8; }
                QPushButton#ClearBtn { background-color: #EFF0EC; color: #4A4642; padding: 3px 7px; font-size: 11px; border: 1px solid #DDD9D2; font-weight: normal; }
                QPushButton#ClearBtn:hover { background-color: #E0DDD8; }
                QSpinBox, QDoubleSpinBox, QLineEdit { min-width: 50px; padding: 7px 10px; border: 1px solid #DDD9D2; border-radius: 5px; background-color: #FFFFFF; color: #1A1A2E; font-size: 13px; }
                QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border: 1px solid #334155; }
                QComboBox { min-width: 50px; padding: 7px 12px; border: 1px solid #DDD9D2; border-radius: 5px; background-color: #FFFFFF; color: #1A1A2E; font-size: 13px; }
                QComboBox:hover { border: 1px solid #334155; }
                QComboBox::drop-down { border: none; width: 24px; }
                QComboBox::down-arrow { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid #ABAAA6; margin-right: 8px; }
                QComboBox QAbstractItemView { background-color: #FFFFFF; color: #1A1A2E; border: 1px solid #334155; selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 13px; }
                QTabWidget::pane { border: 1px solid #DDD9D2; background: #FFFFFF; }
                QTabBar::tab { background: #F8F7F5; border: 1px solid #E0DDD8; border-bottom: none; padding: 7px 15px; color: #5F5B56; font-size: 12px; }
                QTabBar::tab:selected { background: #FFFFFF; color: #1A1A2E; font-weight: 600; border-bottom: 2px solid #334155; }
                QTableWidget { background-color: #FFFFFF; alternate-background-color: #F6F5F2; color: #1A1A2E; gridline-color: #EFF0EC; border: 1px solid #DDD9D2; }
                QHeaderView::section { background-color: #F8F7F5; color: #5F5B56; border: 1px solid #E0DDD8; font-size: 12px; font-weight: 600; }
                QTextEdit { background-color: #FFFFFF; color: #1A1A2E; border: 1px solid #E0DDD8; font-size: 13px; }
                QListWidget#VarBank { background-color: #F0F7F2; border: 1px solid #B7D9C5; border-radius: 4px; }
                QListWidget#VarBank::item { border-left: 2px solid #334155; margin: 2px 4px; background-color: #FFFFFF; color: #1B5E3B; }
                QListWidget#VarBank::item:hover { background-color: #EFF3F8; }
                QListWidget#DropTarget { border: 1px dashed #334155; }
                QWidget#BankPanel { background-color: #F0F7F2; border-right: 1px solid #B7D9C5; }
                QLabel#BankTitle { font-size: 13px; font-weight: 600; color: #334155; background: transparent; border: none; }
                QLabel#DropHint { font-size: 11px; font-style: italic; color: #6B6660; background: transparent; border: none; }
                QCheckBox { font-size: 13px; color: #4A4642; }
                QCheckBox::indicator:checked { background-color: #334155; border: 1px solid #334155; border-radius: 3px; }
                QRadioButton { font-size: 13px; color: #4A4642; padding: 3px 4px; }
                QRadioButton:checked { color: #1B5E3B; font-weight: 600; }
                QRadioButton::indicator { border: 1px solid #7A7570; border-radius: 8px; background-color: #FFFFFF; width: 14px; height: 14px; }
                QCheckBox::indicator { border: 1px solid #7A7570; border-radius: 3px; background-color: #FFFFFF; width: 14px; height: 14px; }
                QRadioButton::indicator:checked { background-color: #FFFFFF; border: 4px solid #334155; border-radius: 8px; width: 8px; height: 8px; }
                QScrollArea { border: none; background: transparent; }
                QSplitter::handle { background-color: #E0DDD8; width: 1px; }
                QScrollBar:vertical { background: #F8F7F5; width: 8px; border-radius: 4px; }
                QScrollBar::handle:vertical { background: #C5C2BE; border-radius: 4px; min-height: 30px; }
                QScrollBar::handle:vertical:hover { background: #ABAAA6; }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
                QScrollBar:horizontal { background: #F8F7F5; height: 8px; border-radius: 4px; }
                QScrollBar::handle:horizontal { background: #C5C2BE; border-radius: 4px; min-width: 30px; }
                QScrollBar::handle:horizontal:hover { background: #ABAAA6; }
                QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
                QLabel, QCheckBox, QRadioButton { background: transparent; }
                QTextEdit[readOnly="true"] { background-color: #FFFFFF; color: #1A1A2E; }
                QPushButton:focus { border: 2px solid #2563EB; padding: 7px 12px; }
                QPushButton#NavTopButton { background-color: transparent; border: 2px solid transparent; border-radius: 6px; padding: 0; }
                QPushButton#NavTopButton:hover { background-color: #EFF0EC; }
                QPushButton#NavTopButton:checked { background-color: #EEF2F7; border-bottom: 3px solid #334155; }
                QPushButton#NavTopButton:focus { border: 2px solid #2563EB; }
                QListWidget:focus, QTableWidget:focus, QComboBox:focus { border: 2px solid #2563EB; }
                QCheckBox:focus, QRadioButton:focus { border: 1px solid #2563EB; border-radius: 3px; }
            """)

    def get_apa_css(self):
        """Return the HTML <style> block for result panels.

        Mode A  (self.is_apa_mode = False) — Exploratory / colourful:
            the existing indigo headings, green .sig highlights, grey table headers.
        Mode B  (self.is_apa_mode = True)  — APA Publication:
            black headings, white table headers with double-rule borders,
            bold-only .sig (no colour), subdued .interpret note style,
            larger body font matching APA manuscript norms.
        """
        if self.is_apa_mode:
            # ── APA Publication Mode ──────────────────────────────────────────
            # Palette: black text on white, no decorative colour.
            # Table style: APA 7th ed. — no vertical rules, double-rule at top
            # and bottom of header row, single rule under last data row.
            # .sig = bold only (no colour) — APA forbids colour in tables.
            # .warn = italic (no colour) — keep functional, lose distraction.
            return """
        <style>
            body {
                font-family: 'Times New Roman', Times, serif;
                color: #000000;
                background-color: #FFFFFF;
                font-size: 14px;
                line-height: 1.8;
                padding: 18px 22px;
            }
            h2 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 16px;
                font-weight: bold;
                color: #000000;
                border-bottom: none;
                margin-top: 22px;
                margin-bottom: 4px;
                padding-bottom: 0;
            }
            h3 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14px;
                font-weight: bold;
                font-style: italic;
                color: #000000;
                margin-top: 14px;
                margin-bottom: 2px;
            }
            h4 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14px;
                font-weight: bold;
                color: #000000;
                margin-top: 10px;
                margin-bottom: 2px;
            }
            table.apa {
                border-collapse: collapse;
                width: 100%;
                margin-bottom: 6px;
                font-size: 13px;
                color: #000000;
                background: #FFFFFF;
            }
            table.apa th {
                border-top: 2px solid #000000;
                border-bottom: 1px solid #000000;
                background: #FFFFFF;
                font-weight: bold;
                font-style: normal;
                text-align: center;
                padding: 5px 10px;
            }
            table.apa td {
                border: none;
                text-align: center;
                padding: 3px 10px;
                background: #FFFFFF;
            }
            table.apa tr:last-child td {
                border-bottom: 2px solid #000000;
            }
            /* APA: first column left-aligned (variable names) */
            table.apa td:first-child,
            table.apa th:first-child { text-align: left; }

            /* .sig = bold only — APA forbids colour in manuscript tables */
            .sig { font-weight: bold; color: #000000; }

            /* Warnings as italic notes — no colour */
            .warn { font-style: italic; color: #000000; font-weight: bold; }

            /* Interpretation block — APA Note. style */
            .interpret {
                margin-top: 4px;
                margin-bottom: 14px;
                font-size: 13px;
                color: #000000;
                font-style: italic;
                line-height: 1.6;
                border: none;
                background: none;
                padding: 0;
            }
            .interpret b { font-style: normal; font-weight: bold; color: #000000; }

            /* Info / warning boxes — reduced to plain note paragraphs */
            div[style*='background:#'] {
                background: none !important;
                border-left: none !important;
                border: none !important;
                padding: 0 !important;
                font-size: 13px;
                font-style: italic;
                color: #000000;
                margin: 4px 0;
            }

            pre.lavaan {
                background: #f8f8f8;
                color: #000;
                padding: 10px;
                border: 1px solid #ccc;
                font-size: 12px;
                font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;
                white-space: pre-wrap;
            }

            /* APA p-value footnote placeholder */
            .apa-note {
                font-size: 12px;
                font-style: italic;
                margin-top: 2px;
                color: #000000;
            }
        </style>
        """
        else:
            # ── Exploratory Mode ──────────────────────────────────────────────
            # Results are a white page in the dark theme too: the highlight boxes inside them have light backgrounds,
            # and a result must stay readable when the theme is switched after it was made.
            bg, text, border, th_bg = "#FFFFFF", "#1A1A2E", "#E0DDD8", "#F8F7F5"
            t_sec, pre_bg, pre_text, pre_brd = "#6B6660", "#F8F7F5", "#4A4642", "#E0DDD8"
            return (
                "<style>"
                "body { font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', system-ui, Arial, sans-serif;"
                " color: " + text + "; background: " + bg + ";"
                " line-height: 1.75; font-size: 14px; padding: 14px 20px; }"
                "h2 { color: " + text + "; font-size: 16px; font-weight: 600;"
                " border-bottom: 1.5px solid " + border + ";"
                " padding-bottom: 4px; margin: 18px 0 8px; }"
                "h3 { font-size: 14px; font-weight: 600; color: " + text + ";"
                " margin: 12px 0 4px; }"
                "h4 { font-size: 13px; font-weight: 600; color: " + t_sec + ";"
                " margin: 8px 0 3px; }"
                "table.apa { border-collapse: collapse; width: 100%;"
                " margin-bottom: 14px; font-size: 13px; color: " + text + "; }"
                "table.apa th { border-top: 1.5px solid " + text + ";"
                " border-bottom: 1px solid " + border + ";"
                " padding: 6px 11px; text-align: center;"
                " font-weight: 600; background: transparent;"
                " color: " + t_sec + "; }"
                "table.apa td { padding: 5px 11px; text-align: center; }"
                "table.apa td:first-child, table.apa th:first-child { text-align: left; }"
                "table.apa tr:last-child td { border-bottom: 1.5px solid " + text + "; }"
                "table.apa tr:hover td { background: " + th_bg + "; }"
                ".interpret { margin: 6px 0 14px; font-size: 12.5px; font-style: italic;"
                " color: " + t_sec + "; padding: 6px 10px;"
                " border-left: 2px solid " + border + "; line-height: 1.65; }"
                ".interpret b { font-style: normal; color: " + text + "; }"
                ".warn { color: #B85450; font-weight: 600; }"
                ".sig  { font-weight: 700; color: " + text + "; }"
                "pre.lavaan { background: " + pre_bg + "; color: " + pre_text + ";"
                " padding: 11px; border-radius: 4px;"
                " border: 1px solid " + pre_brd + ";"
                " font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;"
                " font-size: 12px; white-space: pre-wrap; }"
                "code { background: " + th_bg + "; padding: 1px 4px; border-radius: 3px;"
                " font-size: 12px; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace; }"
                "details summary { cursor: pointer; color: " + t_sec + "; font-size: 12px; }"
                "</style>"
            )

    def _name_controls(self):
        """Give every input the text of its visible label as accessible name, for screen readers."""
        inputs = (QComboBox, QAbstractSpinBox, QLineEdit, QAbstractItemView, QTextEdit, QSlider)

        def plain(text):
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip(" :")

        def name(widget, text):
            if isinstance(widget, inputs) and not widget.accessibleName() and text:
                widget.setAccessibleName(plain(text))

        for form in self.findChildren(QFormLayout):
            for row in range(form.rowCount()):
                label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
                if label and field and isinstance(label.widget(), QLabel):
                    if field.widget() is not None:       # an empty QComboBox is falsy
                        name(field.widget(), label.widget().text())
                    elif field.layout():
                        for k in range(field.layout().count()):
                            name(field.layout().itemAt(k).widget(), label.widget().text())
        for box in self.findChildren(QBoxLayout):
            text = ""
            for k in range(box.count()):
                w = box.itemAt(k).widget()
                if isinstance(w, QLabel) and w.objectName() != "InfoLabel":
                    text = w.text()
                else:
                    name(w, text)
        for edit in self.findChildren(QLineEdit):
            name(edit, edit.placeholderText())
        self.data_table.setAccessibleName("Dataset")
        self.var_table.setAccessibleName("Variable information")

    def run_current_module(self):
        """Ctrl+Enter: press the Run button nearest to the keyboard focus, or the first one of the module."""
        page = self.tabs.currentWidget()
        buttons = [b for b in page.findChildren(QPushButton)
                   if b.text().startswith("▶") and b.isVisible() and b.isEnabled()]
        box = QApplication.focusWidget()
        while box is not None and box is not page:
            near = [b for b in buttons if box.isAncestorOf(b) or b is box]
            if near:
                return near[0].click()
            box = box.parentWidget()
        if buttons:
            buttons[0].click()

    def display_tab(self, index):
        self.tabs.setCurrentIndex(index)
        if hasattr(self, 'nav_buttons') and 0 <= index < len(self.nav_buttons):
            for i, btn in enumerate(self.nav_buttons):
                btn.setChecked(i == index)

    def fmt(self, val, is_p=False):
        if pd.isna(val) or val is None or val == '-': return "-"
        if is_p and isinstance(val, (int, float)) and val < 0.001: return "&lt; .001"
        try:
            txt = f"{float(val):.{self.decimals}f}"
            if txt.startswith("-") and float(txt) == 0.0:
                txt = txt[1:]          # no "-0.000" for values that round to zero
            if is_p and txt.startswith("0."):
                txt = txt[1:]          # APA 7: no leading zero for p (a value that cannot exceed 1): .032
            return txt
        except Exception: return str(val)

    def apa_p(self, p):
        """APA-style p-value string for inline prose, e.g. 'p < .001' or 'p = .032'."""
        try:
            p = float(p)
        except (TypeError, ValueError):
            return "p = n/a"
        if pd.isna(p): return "p = n/a"
        if p < 0.001: return "p &lt; .001"
        return f"p = {self.fmt(p, True)}"

    def build_apa_writeup(self, kind, d):
        """
        Generates a distinct green 'APA Journal Write-Up' block: ready-to-paste prose
        following APA 7th-edition reporting conventions. `kind` selects the template;
        `d` is a dict of the values that template needs (each generator below documents
        what it expects). Unknown kinds or missing keys degrade gracefully -- this never
        raises, so a write-up failure can't break the surrounding analysis output.
        """
        try:
            text = self._apa_writeup_text(kind, d)
        except Exception:
            text = None
        if not text:
            return ""
        return (
            "<div style='margin-top:18px; background:#EFF3F8; border:1px solid #334155; "
            "border-radius:10px; padding:16px 18px;'>"
            "<div style='font-weight:900; color:#047857; font-size:13px; letter-spacing:0.5px; "
            "margin-bottom:8px;'>📄 APA JOURNAL WRITE-UP</div>"
            f"<div style='color:#064E3B; font-size:14.5px; line-height:1.7;'>{text}</div>"
            "</div>"
        )

    def _apa_writeup_text(self, kind, d):
        f, p = self.fmt, self.apa_p

        if kind == "Text":                       # d: {text}
            return d["text"]

        if kind == "Descriptives":
            # d: {var, n, mean, sd, skew, kurt, shapiro_p}
            txt = (f"For the variable <i>{d['var']}</i>, the mean was M = {f(d['mean'])} "
                   f"(SD = {f(d['sd'])}, N = {d['n']}).")
            if d.get('shapiro_p') is not None:
                normal = "did not significantly deviate" if (pd.notna(d['shapiro_p']) and d['shapiro_p'] >= 0.05) else "significantly deviated"
                txt += (f" A Shapiro-Wilk test indicated the distribution {normal} from normality, "
                        f"{p(d['shapiro_p'])}.")
            return txt

        if kind == "Correlation":
            # d: {method, var1, var2, r, p, n}
            direction = "positive" if d['r'] >= 0 else "negative"
            strength = "negligible" if abs(d['r']) < 0.10 else "small" if abs(d['r']) < 0.30 else "medium" if abs(d['r']) < 0.50 else "large"
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            return (f"A {d['method']} correlation revealed {sig} {strength} {direction} relationship between "
                    f"<i>{d['var1']}</i> and <i>{d['var2']}</i>, {'r<sub>s</sub>' if 'spearman' in str(d['method']).lower() else 'r'}({d['n']-2}) = {f(d['r'])}, {p(d['p'])}.")

        if kind == "Reliability":
            # d: {k, alpha, omega}
            txt = f"The {d['k']}-item scale demonstrated "
            parts = []
            if pd.notna(d.get('alpha')):
                parts.append(f"acceptable internal consistency (Cronbach's α = {f(d['alpha'])})" if d['alpha'] >= 0.70 else f"internal consistency below conventional thresholds (Cronbach's α = {f(d['alpha'])})")
            if pd.notna(d.get('omega')):
                parts.append(f"McDonald's ω = {f(d['omega'])}")
            txt += " and ".join(parts) + "."
            return txt

        if kind == "TTest":
            # d: {dv, iv, design, stat_name, stat, df_val, p, d_val, g1_name, g1_mean, g1_sd, g2_name, g2_mean, g2_sd, welch_used (optional)}
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            _dfv = d.get('df_val')
            df_part = ("" if _dfv is None else (f"({int(round(_dfv))})" if abs(_dfv - round(_dfv)) < 1e-9 else f"({_dfv:.2f})"))
            welch_phrase = " (using Welch's correction for unequal variances)" if d.get('welch_used') else ""
            if d.get('np_test'):
                return (f"A {d['np_test']} indicated {sig} difference in <i>{d['dv']}</i> between "
                        f"{d['g1_name']} (<i>M</i> = {f(d['g1_mean'])}, <i>SD</i> = {f(d['g1_sd'])}) and {d['g2_name']} "
                        f"(<i>M</i> = {f(d['g2_mean'])}, <i>SD</i> = {f(d['g2_sd'])}), {d['stat_name']} = {f(d['stat'])}, "
                        f"{p(d['p'])}, <i>r</i><sub>rb</sub> = {f(d['d_val'])}.")
            art = "An" if str(d['design']).startswith(("a", "e", "i", "o", "u")) else "A"
            dlabel = "<i>d</i><sub>z</sub>" if d['design'] == "paired-samples" else "<i>d</i>"
            return (f"{art} {d['design']} <i>t</i>-test{welch_phrase} showed {sig} difference in <i>{d['dv']}</i> between "
                    f"{d['g1_name']} (<i>M</i> = {f(d['g1_mean'])}, <i>SD</i> = {f(d['g1_sd'])}) and {d['g2_name']} "
                    f"(<i>M</i> = {f(d['g2_mean'])}, <i>SD</i> = {f(d['g2_sd'])}), <i>t</i>{df_part} = {f(d['stat'])}, "
                    f"{p(d['p'])}, {dlabel} = {f(d['d_val'])}.")

        if kind == "ANOVA":
            # d: {dv, iv_term, f_val, df1, df2, p, eta2}
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            covs, others = d.get('covs') or [], d.get('others') or []
            test = "An ANCOVA" if covs else "A factorial ANOVA" if others else "A one-way ANOVA"
            effect = "main effect" if others else "effect"
            ctrl = f", controlling for <i>{'</i> and <i>'.join(covs)}</i>" if covs else ""
            return (f"{test} showed {sig} {effect} of <i>{d['iv_term']}</i> on <i>{d['dv']}</i>{ctrl}, "
                    f"F({d['df1']}, {d['df2']}) = {f(d['f_val'])}, {p(d['p'])}, partial η² = {f(d['eta2'])}.")

        if kind == "Regression":
            # d: {dv, r2, f_val, df1, df2, p}
            sig = "significantly predicted" if (pd.notna(d['p']) and d['p'] < 0.05) else "did not significantly predict"
            return (f"The regression model {sig} <i>{d['dv']}</i>, R² = {f(d['r2'])}, "
                    f"F({d['df1']}, {d['df2']}) = {f(d['f_val'])}, {p(d['p'])}.")

        if kind == "Mediation":
            # d: {x, m, y, a, a_p, b, b_p, c, c_p, cprime, cprime_p, indirect, ci_lo, ci_hi, [ci_pct, r2_m, r2_y]}
            _sig = lambda pv: pd.notna(pv) and pv < 0.05
            ci_lvl = d.get('ci_pct', 95)
            ind_sig = (pd.notna(d['ci_lo']) and pd.notna(d['ci_hi']) and (d['ci_lo'] > 0 or d['ci_hi'] < 0))
            # Typology of Zhao, Lynch & Chen (2010)
            if not ind_sig:
                mediation_type = "no" if not _sig(d['cprime_p']) else "no (direct-only)"
            elif _sig(d['cprime_p']):
                same = (d['indirect'] * d['cprime']) > 0
                mediation_type = ("complementary partial" if same else
                                  "competitive (inconsistent, i.e. suppression) partial")
            else:
                mediation_type = "indirect-only (full)"
            a_verb = "significantly predicted" if _sig(d['a_p']) else "did not significantly predict"
            b_verb = "significantly predicted" if _sig(d['b_p']) else "did not significantly predict"
            txt = (f"<i>{d['x']}</i> {a_verb} <i>{d['m']}</i>, a = {f(d['a'])}, {p(d['a_p'])}"
                   + (f" (R\u00b2 = {d['r2_m']:.2f})" if 'r2_m' in d else "")
                   + f", and <i>{d['m']}</i> {b_verb} <i>{d['y']}</i> controlling for <i>{d['x']}</i>, "
                   f"b = {f(d['b'])}, {p(d['b_p'])}"
                   + (f" (R\u00b2 = {d['r2_y']:.2f} for the full outcome model)" if 'r2_y' in d else "")
                   + f". The indirect effect of <i>{d['x']}</i> on <i>{d['y']}</i> through "
                   f"<i>{d['m']}</i> was ab = {f(d['indirect'])}, {ci_lvl}% CI [{f(d['ci_lo'])}, {f(d['ci_hi'])}]"
                   f"{' (excludes zero, indicating a significant indirect effect)' if ind_sig else ' (includes zero, indicating a non-significant indirect effect)'}. "
                   f"The direct effect controlling for the mediator was c' = {f(d['cprime'])}, {p(d['cprime_p'])}, "
                   f"consistent with {mediation_type} mediation.")
            return txt

        return None

    def set_decimals(self, val):
        self.decimals = val

    def add_info_box(self, layout, text):
        info = QLabel(text)
        info.setObjectName("InfoLabel")
        info.setWordWrap(True)
        info.setMinimumWidth(10) # FLUID WRAP TRICK
        layout.addWidget(info)

    def build_missing_data_note(self, original_df, var_list, clean_n):
        """
        Generates a small transparency note reporting how many rows were dropped
        via listwise deletion before an analysis ran, plus a per-variable missing
        count so the user can see whether missingness is concentrated in one
        variable (a flag for non-random missingness) rather than spread evenly.
        Returns an empty string if there was no missing data (nothing to report),
        so it never adds visual noise to a complete dataset's output.
        `var_list` should be the exact columns used as analysis input (before
        .dropna() was applied) -- pass original_df[var_list] for the comparison.
        """
        try:
            total_n = len(original_df)
            if total_n == 0 or clean_n == total_n:
                return ""
            n_dropped = total_n - clean_n
            pct_dropped = (n_dropped / total_n) * 100

            per_var_html = ""
            if len(var_list) > 1:
                miss_counts = original_df[var_list].isna().sum()
                miss_counts = miss_counts[miss_counts > 0].sort_values(ascending=False)
                if len(miss_counts) > 0:
                    rows = "".join(
                        f"<tr><td style='text-align:left;'>{v}</td><td>{int(c)}</td><td>{c/total_n*100:.1f}%</td></tr>"
                        for v, c in miss_counts.items()
                    )
                    per_var_html = (
                        "<table class='apa' style='margin-top:8px; font-size:12.5px;'>"
                        "<tr><th>Variable</th><th>Missing (n)</th><th>Missing (%)</th></tr>"
                        f"{rows}</table>"
                    )

            severity_color = "#D97706" if pct_dropped >= 10 else "#6B7280"
            severity_note = (
                " This is a substantial proportion — consider whether the data are missing completely at "
                "random (MCAR); if not, listwise deletion (used here) can bias estimates, and an imputation "
                "method may be more appropriate."
                if pct_dropped >= 10 else ""
            )

            return (
                f"<div style='background:#FFFBEB; border-left:4px solid {severity_color}; "
                f"padding:8px 12px; margin:10px 0; font-size:13px; color:#78350F;'>"
                f"⚠ <b>Listwise deletion:</b> {n_dropped} of {total_n} rows ({pct_dropped:.1f}%) were excluded "
                f"due to missing data on the variables used in this analysis (N analyzed = {clean_n})."
                f"{severity_note}{per_var_html}</div>"
            )
        except Exception:
            return ""

    def build_sample_size_warning(self, n, test_kind):
        """
        Generates a small advisory (not blocking) note when N falls below commonly-
        cited minimums for stable estimation of a given test. These are heuristic
        floors from the methods literature, not hard statistical requirements --
        the analysis still runs and is still valid to report; the note exists so
        published-paper reviewers' first question ("was this adequately powered?")
        is answered proactively rather than discovered after submission. Returns ""
        when N is adequate, so it never adds noise to well-powered analyses.
        """
        thresholds = {
            "ttest":       (30, "Independent/Paired t-tests are commonly recommended to have N ≥ 30 per group for the Central Limit Theorem to support approximate normality of the sampling distribution (Field, 2013)."),
            "anova":       (20, "One-way ANOVA designs are commonly recommended to have N ≥ 20 per group to keep Type I error rates stable under mild violations of normality (Field, 2013)."),
            "correlation": (30, "Correlation coefficients are commonly recommended to have N ≥ 30 for the sampling distribution of r to approximate normality and for the estimate to stabilize (Schönbrodt & Perugini, 2013)."),
            "regression":  (None, "Regression models are commonly recommended to have at least N ≥ 10–20 observations per predictor to avoid overfitting and unstable coefficient estimates (Green, 1991)."),
            "mediation":   (100, "Bootstrapped mediation analyses are commonly recommended to have N ≥ 100 for the indirect-effect confidence interval to be reasonably precise (Fritz & MacKinnon, 2007)."),
            "factor":      (None, "Factor analyses are commonly recommended to have N ≥ 5–10 observations per item, or N ≥ 200 in absolute terms, for stable factor loadings (Comrey & Lee, 1992)."),
        }
        if test_kind not in thresholds:
            return ""
        min_n, citation = thresholds[test_kind]
        if min_n is None or n >= min_n:
            return ""
        return (
            f"<div style='background:#FDF4F4; border-left:2px solid #B85450; padding:8px 12px; "
            f"margin:10px 0; font-size:13px; color:#7F1D1D;'>"
            f"⚠ <b>Small sample size:</b> N = {n} is below the commonly recommended minimum of {min_n} for this test. "
            f"{citation} Results are still reported below, but treat p-values and effect sizes with caution, "
            f"and consider running an a-priori power analysis in the <b>Power Analysis</b> tab before collecting more data.</div>"
        )

    def open_var_dialog(self, list_widget, title):
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return

        # Determine which columns to show — grouping/categorical widgets show all cols;
        # numeric-only widgets (DVs, predictors, items) show numeric only.
        ALL_COL_WIDGETS = [
            self.item_vars, self.anova_iv, self.dummy_var, self.catpca_vars,
            self.xtab_v1, self.xtab_v2, self.desc_list,
            # Bayes widgets accept all variable types — show all columns
            self.bayes_dv, self.bayes_iv, self.bayes_covs, self.bayes_med,
        ]
        for attr in ('t_iv', 'bayes_iv', 'remove_filter_var'):
            if hasattr(self, attr) and getattr(self, attr) is list_widget:
                ALL_COL_WIDGETS.append(list_widget)

        if list_widget in ALL_COL_WIDGETS:
            available = [str(c) for c in self.df.columns]
        else:
            available = [str(c) for c in self.df.select_dtypes(include=[np.number]).columns]

        # SAFETY: If the list_widget has no items yet (edge case), populate it now
        if list_widget.count() == 0 and available:
            list_widget.addItems(available)

        selected = [item.text() for item in list_widget.selectedItems()]

        dlg = VarSelectDialog(available, selected, title, self)
        if dlg.exec():
            new_selected = dlg.get_selected()
            new_selected_set = set(new_selected)

            # Ensure every variable chosen in the dialog exists as an item in the widget.
            # (Handles edge case where available changed between widget creation and now.)
            existing_texts = {list_widget.item(i).text() for i in range(list_widget.count())}
            for var in new_selected:
                if var not in existing_texts:
                    list_widget.addItem(var)
                    list_widget.item(list_widget.count() - 1).setHidden(False)

            list_widget.clearSelection()
            for i in range(list_widget.count()):
                it = list_widget.item(i)
                is_sel = it.text() in new_selected_set
                it.setSelected(is_sel)
                it.setHidden(False)   # keep all items visible

    def clear_drop_target(self, list_widget):
        """Clears selection in the list widget (used by each box's Clear button)."""
        list_widget.clearSelection()
        for i in range(list_widget.count()):
            list_widget.item(i).setHidden(False)   # keep all items visible

    def enable_drag_drop_target(self, list_widget, single=False):
        """
        Upgrades a plain QListWidget into a JASP-style drop target IN PLACE, without
        requiring the widget to be constructed as a DropListWidget subclass. This keeps
        every existing `self.xxx_vars.selectedItems()` read in every analysis function
        working untouched -- dropping a variable from the Available Variables bank simply
        selects the matching row in this list (or, if `single` is True, replaces the prior
        single selection -- the auto-swap behavior for one-slot boxes like a DV picker).
        """
        list_widget.setAcceptDrops(True)
        list_widget._psystat_single_drop = single

        def _drag_enter(event, w=list_widget):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drag_move(event, w=list_widget):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drop(event, w=list_widget):
            if not event.mimeData().hasFormat(VAR_MIME):
                event.ignore()
                return
            names = [n.strip() for n in bytes(event.mimeData().data(VAR_MIME)).decode("utf-8").split(",") if n.strip()]
            if not names:
                event.ignore()
                return
            if getattr(w, '_psystat_single_drop', False):
                # Auto-swap: the previously selected item goes back to looking empty
                # Only one slot allowed: deselect the previous item (keep visible).
                for i in range(w.count()):
                    prev = w.item(i)
                    if prev.isSelected():
                        prev.setSelected(False)
                        prev.setHidden(False)   # keep visible
                names = names[:1]
            matched = False
            unmatched = []
            for name in names:
                hit = False
                for i in range(w.count()):
                    it = w.item(i)
                    if it.text() == name:
                        it.setSelected(True)
                        it.setHidden(False)
                        matched = True
                        hit = True
                        break
                if not hit:
                    unmatched.append(name)
            event.acceptProposedAction()
            if unmatched:
                self.statusBar().showMessage(
                    f"⚠ '{', '.join(unmatched)}' not valid for this box (wrong type or already placed elsewhere).", 4000
                )
            if matched:
                self.statusBar().showMessage("✓ Variable added.", 3000)

        list_widget.dragEnterEvent = _drag_enter
        list_widget.dragMoveEvent = _drag_move
        list_widget.dropEvent = _drop
        list_widget.setToolTip("Use Pop-up Select to add variables, or drag directly from another field.")

    def enable_drag_drop_combo(self, combo):
        """
        Upgrades a plain QComboBox into a drag-and-drop target IN PLACE. Used for
        single-variable boxes (Dependent Variable, X-axis, etc). Dropping a variable
        on it sets currentText -- if a value was already selected, the drop silently
        SWAPS it out (the requested JASP auto-swap-back-to-bank behavior). Drops are
        only accepted if the dragged name is one of the combo's current choices, so a
        numeric-only DV box will correctly reject a categorical/text variable.
        """
        combo.setAcceptDrops(True)

        def _drag_enter(event, w=combo):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drag_move(event, w=combo):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drop(event, w=combo):
            if not event.mimeData().hasFormat(VAR_MIME):
                event.ignore()
                return
            names = [n.strip() for n in bytes(event.mimeData().data(VAR_MIME)).decode("utf-8").split(",") if n.strip()]
            if not names:
                event.ignore()
                return
            name = names[0]
            idx = w.findText(name)
            if idx >= 0:
                w.setCurrentIndex(idx)
                event.acceptProposedAction()
                self.statusBar().showMessage(f"✓ '{name}' set.", 3000)
            else:
                event.ignore()
                self.statusBar().showMessage(f"⚠ '{name}' not valid for this box (wrong type).", 4000)

        combo.dragEnterEvent = _drag_enter
        combo.dragMoveEvent = _drag_move
        combo.dropEvent = _drop
        combo.setToolTip("Drag a variable here to set it (replaces current selection).")

    def make_variable_bank(self, numeric_only=False, height=170):
        """
        Creates a compact 'Available Variables' source panel as its own QGroupBox.
        Kept for any caller that still wants a short, stacked bank block. For the
        standard tab layout, prefer build_bank_panel(), which returns a full-height
        panel meant to sit in its own dedicated left column (see create_split_module's
        `bank` parameter) rather than stacked above the input fields.
        """
        box = QGroupBox("📦 Available Variables")
        box.setObjectName("VarBankBox")
        v = QVBoxLayout(box)
        v.setSpacing(4)
        hint = QLabel("Drag a variable into a box on the right →")
        hint.setObjectName("InfoLabel")
        hint.setWordWrap(True)
        v.addWidget(hint)
        bank = VariableBank()
        bank.setMinimumHeight(height)
        bank._numeric_only = numeric_only
        v.addWidget(bank)
        if not hasattr(self, 'var_banks'):
            self.var_banks = []
        self.var_banks.append(bank)
        return box

    def build_bank_panel(self, numeric_only=False):
        """
        Creates the full-height 'Available Variables' panel used as the dedicated
        LEFT-most column of an analysis tab (Bank | Controls | Results), instead of
        being stacked above the controls. This is the standard, uniform pattern: call
        this once per tab and pass the result as create_split_module's `bank=`
        argument. The panel fills all available vertical space so the variable list
        is easy to scan and drag from, with a persistent search box and a clear
        explanation of how to use it (drag to a field on the right, or use the
        Pop-up Select button that remains on every field as a non-drag alternative).
        """
        panel = QWidget()
        panel.setObjectName("BankPanel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        title = QLabel("📦 Available Variables")
        title.setObjectName("BankTitle")
        v.addWidget(title)

        hint = QLabel("Use the Pop-up Select button on each field to choose variables.")
        hint.setObjectName("InfoLabel")
        hint.setWordWrap(True)
        v.addWidget(hint)

        search = QLineEdit()
        search.setPlaceholderText("🔍 Filter variables…")
        v.addWidget(search)

        bank = VariableBank()
        bank._numeric_only = numeric_only
        bank.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        def filter_bank(text):
            text = text.lower().strip()
            for i in range(bank.count()):
                item = bank.item(i)
                item.setHidden(text not in item.text().lower())
        search.textChanged.connect(filter_bank)

        v.addWidget(bank)
        if not hasattr(self, 'var_banks'):
            self.var_banks = []
        self.var_banks.append(bank)
        panel.setMinimumWidth(190)
        panel.setMaximumWidth(260)
        return panel

    def build_reference_panel(self, title, html_content):
        """
        Creates a left-column reference/legend panel matching the visual style of
        build_bank_panel(), for tabs that have no dataset variables to drag (e.g.
        Power Analysis, which works entirely from manually-entered numbers). Keeps
        the same Bank | Controls | Results three-pane visual rhythm used everywhere
        else in the app, but shows static reference content instead of an empty
        variable list, which would otherwise be confusing.
        """
        panel = QWidget()
        panel.setObjectName("BankPanel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(6)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("BankTitle")
        title_lbl.setWordWrap(True)
        v.addWidget(title_lbl)

        content = QLabel(html_content)
        content.setObjectName("InfoLabel")
        content.setWordWrap(True)
        content.setTextFormat(Qt.TextFormat.RichText)
        content.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        v.addWidget(scroll)

        panel.setMinimumWidth(190)
        panel.setMaximumWidth(260)
        return panel

    def setup_list_selection(self, layout, label_text, list_widget, dialog_title, single=False):
        lbl = QLabel(label_text)
        lbl.setStyleSheet("margin-top: 5px; margin-bottom: 0px;")
        lbl.setWordWrap(True)
        lbl.setMinimumWidth(10) # FLUID WRAP TRICK
        layout.addWidget(lbl)
        
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(5)
        
        btn_adv = QPushButton("🔍 Pop-up Select")
        btn_adv.setObjectName("AdvBtn")
        btn_adv.clicked.connect(lambda: self.open_var_dialog(list_widget, dialog_title))
        
        btn_clr = QPushButton("Clear")
        btn_clr.setObjectName("ClearBtn")
        btn_clr.clicked.connect(lambda: self.clear_drop_target(list_widget))
        
        h.addWidget(btn_adv)
        h.addWidget(btn_clr)
        h.addStretch()
        
        layout.addLayout(h)
        layout.addWidget(list_widget)

        hint = QLabel("Use Pop-up Select above, or drag a variable from another drop field.")
        hint.setObjectName("DropHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # Make this box a native drag-and-drop target (JASP-style), in addition to
        # the existing Pop-up Select / Clear buttons which remain fully functional.
        self.enable_drag_drop_target(list_widget, single=single)
        list_widget.setAccessibleName(re.sub(r"<[^>]+>", " ", label_text).strip(" :"))

    # ==========================================
    # DATA STATE MANAGEMENT
    # ==========================================
    def _snapshot(self):
        """The dataset together with its labels and scales, so that undo restores both."""
        return (self.df.copy(), dict(self.var_labels), dict(self.var_value_labels), dict(self.var_scales))

    def _restore_snapshot(self, snap):
        self.df, labels, value_labels, scales = snap
        self.var_labels, self.var_value_labels, self.var_scales = dict(labels), dict(value_labels), dict(scales)

    def save_state(self):
        """Call BEFORE changing the data: makes the change undoable."""
        if self.df is not None:
            self._push_history(self._snapshot())

    def _push_history(self, snap):
        self.history.append(snap)
        # Each entry is a full copy of the data: keep the total below about 256 MB.
        entry_mb = snap[0].memory_usage(deep=True).sum() / (1024 * 1024)
        while len(self.history) > 1 and entry_mb * len(self.history) > 256:
            self.history.pop(0)
            if not getattr(self, '_undo_mem_warned', False):
                self._undo_mem_warned = True
                self.statusBar().showMessage(
                    f"⚠ Undo history trimmed: dataset is large (~{entry_mb:.0f} MB/copy). "
                    "Only the most recent undo step(s) are kept to protect available memory.", 8000)
        if len(self.history) > self.MAX_UNDO_HISTORY:
            self.history.pop(0)
        self.redo_stack.clear()
        self._sync_history_controls()
        self._mark_dirty()

    def _rollback_state(self):
        """Take back a save_state() whose operation failed or was cancelled. Unlike undo, this leaves no Redo step."""
        if self.history:
            self._restore_snapshot(self.history.pop())
        self._sync_history_controls()

    def _sync_history_controls(self):
        self.undo_action.setEnabled(bool(self.history))
        self.redo_action.setEnabled(bool(self.redo_stack))
        self._sync_dm_undo_btns()

    def undo_data(self):
        self._step_history(self.history, self.redo_stack)

    def redo_data(self):
        self._step_history(self.redo_stack, self.history)

    def _step_history(self, source, target):
        if not source:
            return
        target.append(self._snapshot())
        if len(target) > self.MAX_UNDO_HISTORY:
            target.pop(0)
        self._restore_snapshot(source.pop())
        self._mark_dirty()
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._sync_history_controls()

    # ==========================================
    # HELPER: Split Screen Layout
    # ==========================================

    def _dm_undo(self):
        """Undo button in the Data Management panel — delegates to undo_data()
        and syncs the panel button states."""
        self.undo_data()
        self._sync_dm_undo_btns()

    def _dm_redo(self):
        """Redo button in the Data Management panel — delegates to redo_data()
        and syncs the panel button states."""
        self.redo_data()
        self._sync_dm_undo_btns()

    def _sync_dm_undo_btns(self):
        """Keep the Data Management undo/redo panel buttons in sync with
        the Edit-menu actions (both represent the same history stack)."""
        if hasattr(self, 'dm_undo_btn'):
            self.dm_undo_btn.setEnabled(bool(self.history))
            can_undo = bool(self.history)
            self.dm_undo_btn.setToolTip(
                f"Undo the last data change — {len(self.history)} step(s) available (Ctrl+Z)"
                if can_undo else "Nothing to undo"
            )
        if hasattr(self, 'dm_redo_btn'):
            self.dm_redo_btn.setEnabled(bool(self.redo_stack))
            can_redo = bool(self.redo_stack)
            self.dm_redo_btn.setToolTip(
                f"Redo — {len(self.redo_stack)} step(s) available (Ctrl+Y)"
                if can_redo else "Nothing to redo"
            )


    def make_resizable_canvas(self, fig):
        """
        Wraps a matplotlib Figure in a FigureCanvas that actually grows and shrinks
        with its container. Plain FigureCanvas() does not reliably expand inside
        nested Qt layouts (QSplitter -> QTabWidget -> QVBoxLayout, as used throughout
        this app) -- it sits at its initial figsize/dpi pixel size and clips or
        leaves blank space when the window is resized, unless given an explicit
        Expanding size policy. This is the standard fix used across PyQt+matplotlib
        integrations. Every chart in the app should be created via this helper
        instead of calling FigureCanvas(fig) directly.

        Returns the raw FigureCanvasQTAgg (not a wrapper widget) -- some callers
        (e.g. the interactive draggable SNA network plot) need direct access to
        canvas.mpl_connect()/draw_idle() and would break if this returned something
        else. For a canvas with zoom/pan controls attached, wrap the result in
        make_zoomable_chart() instead of embedding it directly.
        """
        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.updateGeometry()
        return canvas

    def make_zoomable_chart(self, fig):
        """
        Builds a complete chart widget with:
          • matplotlib NavigationToolbar (pan / zoom-rect / home / back / forward / save)
          • ⤢ Pop-Out button — opens the chart in a resizable popup window where
            text never overlaps because the figure re-renders at the new window size.
        Returns a single QWidget ready to addTab() / addWidget() anywhere.
        """
        canvas = self.make_resizable_canvas(fig)
        wrapper = QWidget()
        wrapper.setObjectName("ZoomableChart")
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # ── Top bar: matplotlib toolbar + pop-out button ──────────────────────
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.setSpacing(0)

        canvas.setAccessibleName(_chart_name(canvas.figure))

        toolbar = NavigationToolbar(canvas, wrapper)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMaximumHeight(32)
        for child in toolbar.findChildren(QLabel):
            child.setStyleSheet("font-size: 11px;")
        bar_row.addWidget(toolbar, stretch=1)

        # Pop-out button
        btn_popup = QPushButton("⤢  Open in Window")
        btn_popup.setToolTip(
            "Open this chart in a resizable popup window.\n"
            "Drag the window corners to resize — the chart will re-render\n"
            "at the new size with no overlapping text."
        )
        btn_popup.setStyleSheet(
            "QPushButton { background:#1A1A2E; color:white; border:none; "
            "padding:3px 10px; font-size:12px; border-radius:4px; } "
            "QPushButton:hover { background:#1E293B; }"
        )
        btn_popup.setMaximumHeight(28)
        btn_popup.clicked.connect(lambda: self._popup_chart(fig))
        bar_row.addWidget(btn_popup)

        # ── Save for Publication (300 DPI) button ────────────────────────────
        btn_save_pub = QPushButton("💾 Save 300 DPI")
        btn_save_pub.setToolTip(
            "Save this chart at 300 DPI — the minimum resolution required\n"
            "by most peer-reviewed journals (APA, APA 7th, Nature, Elsevier).\n"
            "Saves as PNG (lossless) or TIFF (for print submissions)."
        )
        btn_save_pub.setStyleSheet(
            "QPushButton { background:#334155; color:white; border:none; "
            "padding:3px 10px; font-size:12px; border-radius:4px; margin-left:4px; } "
            "QPushButton:hover { background:#1E293B; }"
        )
        btn_save_pub.setMaximumHeight(28)

        def _save_300dpi():
            path, selected_filter = QFileDialog.getSaveFileName(
                wrapper,
                "Save Figure for Publication (300 DPI)",
                "",
                "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;SVG Vector (*.svg);;PDF Document (*.pdf)"
            )
            if not path:
                return
            try:
                # Determine format from extension / filter
                ext = path.rsplit('.', 1)[-1].lower() if '.' in path else 'png'
                if ext not in ('png', 'tif', 'tiff', 'svg', 'pdf'):
                    path += '.png'; ext = 'png'
                dpi_out = 300 if ext not in ('svg', 'pdf') else None
                if dpi_out:
                    fig.savefig(path, dpi=dpi_out, bbox_inches='tight',
                                facecolor=fig.get_facecolor())
                else:
                    fig.savefig(path, bbox_inches='tight',
                                facecolor=fig.get_facecolor())
                self.statusBar().showMessage(
                    f"✓ Figure saved at {'300 DPI' if dpi_out else 'vector'}: {path}", 5000)
            except Exception as e:
                QMessageBox.critical(wrapper, "Save Error",
                    f"Could not save figure:\n{e}")

        btn_save_pub.clicked.connect(_save_300dpi)
        bar_row.addWidget(btn_save_pub)

        bar_widget = QWidget()
        bar_widget.setLayout(bar_row)
        bar_widget.setMaximumHeight(34)

        v.addWidget(bar_widget)
        v.addWidget(canvas)
        return wrapper

    def _popup_chart(self, fig):
        """
        Open the given matplotlib Figure in a large, resizable QDialog.
        The figure is re-rendered at the dialog's size so axis labels and
        tick text never overlap regardless of how the user resizes it.
        """
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as _Canvas2
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as _Toolbar2
        import copy

        dlg = QDialog(self)
        dlg.setWindowTitle("Chart — Popup View")
        dlg.setMinimumSize(820, 580)
        dlg.resize(1000, 680)
        dlg_layout = QVBoxLayout(dlg)
        dlg_layout.setContentsMargins(6, 6, 6, 6)
        dlg_layout.setSpacing(4)

        # Re-render a copy of the figure so resizing the popup doesn't affect
        # the embedded in-app canvas.
        try:
            fig2 = copy.deepcopy(fig)
        except Exception:
            fig2 = fig   # fall back to shared reference if deepcopy fails

        # Set a larger default size for the popup
        fig2.set_size_inches(11, 7.5, forward=True)
        try:
            fig2.tight_layout(pad=1.5)
        except Exception:
            pass

        canvas2  = _Canvas2(fig2)
        toolbar2 = _Toolbar2(canvas2, dlg)
        toolbar2.setIconSize(QSize(20, 20))

        # Hint label
        hint = QLabel(
            "Drag the window edges to resize — the chart updates automatically.  "
            "Use the toolbar to zoom, pan, and save."
        )
        hint.setStyleSheet("color:#6B7280; font-size:11px; padding:2px 4px;")
        hint.setWordWrap(True)

        dlg_layout.addWidget(hint)
        dlg_layout.addWidget(toolbar2)
        dlg_layout.addWidget(canvas2, stretch=1)

        # Close button at the bottom
        btn_close = QPushButton("Close")
        btn_close.setMaximumWidth(100)
        btn_close.clicked.connect(dlg.accept)
        close_row = QHBoxLayout()
        close_row.addStretch(); close_row.addWidget(btn_close)
        dlg_layout.addLayout(close_row)

        dlg.exec()

    def create_split_module(self, controls_widget, bank=None):
        module_tab = QWidget()
        layout = QVBoxLayout(module_tab)
        layout.setContentsMargins(0, 0, 0, 0)
        
        splitter = QSplitter(Qt.Orientation.Horizontal)

        bank_pane_present = bank is not None
        if bank_pane_present:
            splitter.addWidget(bank)
            # FIX: Hide the bank panel entirely — it duplicated the Pop-up Select
            # buttons already in every control panel (user request). The bank widget
            # stays alive so update_global_dropdowns() can still populate it, but
            # it is rendered at zero width and invisible.
            bank.setVisible(False)
            bank.setMaximumWidth(0)
        
        # ── Controls panel: fully responsive resize ──────────────────────────
        # The key insight: Qt refuses to drag a splitter pane below the child
        # widget's minimumSizeHint, which for a panel full of QGroupBoxes and
        # QListWidgets is typically 350-400 px. We must set explicit minimum
        # widths of 1 px on BOTH the controls_widget AND the scroll area so
        # the QSplitter handle can move freely all the way to the left edge.
        # setWidgetResizable(True) then re-lays out the inner widget at whatever
        # width the scroll area actually occupies, so text wraps instead of clips.

        controls_widget.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        controls_widget.setMinimumWidth(1)   # ← lets splitter squash it to any width

        # Every QLabel: word-wrap + fluid minimum so text reflows when narrow
        for _lbl in controls_widget.findChildren(QLabel):
            _lbl.setWordWrap(True)
            _lbl.setMinimumWidth(1)

        # Every QGroupBox: expanding width, maximum height (no vertical wastage)
        for _gb in controls_widget.findChildren(QGroupBox):
            _gb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            _gb.setMinimumWidth(1)

        # Every QFormLayout: wrap labels onto the next line when space is tight
        for _fl in controls_widget.findChildren(QFormLayout):
            if _fl.property("wrap_all_rows"):          # a module can opt in to labels-above-fields
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            else:
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            _fl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            _fl.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Every QListWidget / QComboBox / QSpinBox: expand to fill, no fixed floor
        for _lw in controls_widget.findChildren(QListWidget):
            _lw.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            _lw.setMinimumWidth(1)
        for _cb in controls_widget.findChildren(QComboBox):
            _cb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            _cb.setMinimumWidth(1)
        for _sb in controls_widget.findChildren(QAbstractSpinBox):
            _sb.setMinimumWidth(1)

        # Scroll area: setWidgetResizable drives layout recalculation at runtime;
        # HScrollBar off forces wrapping rather than overflow; minimum of 1 px
        # removes the last size floor that would block leftward dragging.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(1)           # ← critical: no floor on the pane
        scroll.setWidget(controls_widget)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        splitter.addWidget(scroll)

        results_panel = QWidget()
        rp_layout = QVBoxLayout(results_panel)
        rp_layout.setContentsMargins(10, 10, 10, 10)

        toolbar = QHBoxLayout()
        toolbar.addStretch()
        btn_export = QPushButton("💾 Export to Word/HTML")
        btn_export.setStyleSheet("background-color: #334155; color: white;")
        toolbar.addWidget(btn_export)
        rp_layout.addLayout(toolbar)

        out_tabs = QTabWidget()
        out_tabs.setTabsClosable(True)

        def close_tab(index):
            if out_tabs.tabText(index) not in ["Interactive Builder", "Syntax Editor"]:
                out_tabs.removeTab(index)
        out_tabs.tabCloseRequested.connect(close_tab)

        rp_layout.addWidget(out_tabs)

        btn_export.clicked.connect(lambda: self._export_sections(self._result_sections(out_tabs)))

        splitter.addWidget(results_panel)

        # Stretch factors and collapsibility:
        # - The hidden bank pane (index 0 when present) stays at 0 px.
        # - The controls pane: stretchFactor=0 so it does NOT grow when the
        #   window widens (all extra space goes to results), but the user can
        #   drag the handle freely left or right.  setCollapsible=True lets
        #   them drag it all the way to zero (fully hidden left panel).
        # - The results pane: stretchFactor=1 absorbs all window resize.
        if bank_pane_present:
            splitter.setSizes([0, 300, 900])
            splitter.setStretchFactor(0, 0)   # bank: hidden, never grows
            splitter.setStretchFactor(1, 0)   # controls: user-sized, doesn't auto-grow
            splitter.setStretchFactor(2, 1)   # results: absorbs all extra space
            splitter.setCollapsible(0, True)
            splitter.setCollapsible(1, True)  # ← allow left panel to collapse fully
            splitter.setCollapsible(2, False)
        else:
            splitter.setSizes([300, 900])
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setCollapsible(0, True)
            splitter.setCollapsible(1, False)
        layout.addWidget(splitter)
        return module_tab, out_tabs

    def update_global_dropdowns(self):
        if self.df is None: return
        # No caching: always sync all widgets when called.
        # Caching previously caused combos and lists to stay empty on repeated loads.
        # Defence-in-depth: force str on all column names before passing to Qt widgets
        # (primary fix is in load_data, but this catches any other entry points)
        cols     = [str(c) for c in self.df.select_dtypes(include=[np.number]).columns]
        all_cols = [str(c) for c in self.df.columns]

        def sync_list(w, items):
            sel = {i.text() for i in w.selectedItems()}  # preserve existing selection
            w.clear(); w.addItems(items)
            for i in range(w.count()):
                it = w.item(i)
                is_sel = it.text() in sel
                it.setSelected(is_sel)
                it.setHidden(False)   # ALL items visible — users can see and select directly

        def sync_combo(w, items):
            cur = w.currentText()
            w.clear(); w.addItems([""] + items)
            if cur in items: w.setCurrentText(cur)

        list_widgets = []
        # Include med_ivs and med_covs BEFORE sync_list runs so they are populated
        for list_name in ['transform_vars', 'reverse_vars', 'item_cvi_vars', 'corr_vars',
                          'reg_block1', 'reg_block2', 'reg_block3', 'efa_vars', 'anova_dv', 'anova_covar',
                          'clus_vars', 'lca_vars', 'lgcm_vars', 'rm_vars', 'sna_vars',
                          'med_ivs', 'med_covs']:
            if hasattr(self, list_name): list_widgets.append(getattr(self, list_name))
        for w in list_widgets: sync_list(w, cols)

        all_col_lists = []
        # bayes_dv/iv/covs/med added here: Bayesian analyses accept any variable type
        # (continuous, binary, ordinal) so all columns must be shown, not just numeric.
        for list_name in ['item_vars', 'anova_iv', 'catpca_vars', 'xtab_v1', 'xtab_v2', 'desc_list',
                          'bayes_dv', 'bayes_iv', 'bayes_covs', 'bayes_med']:
            if hasattr(self, list_name): all_col_lists.append(getattr(self, list_name))
        for w in all_col_lists: sync_list(w, all_cols)
            
        combo_num = []
        for combo_name in ['t_dv', 'reg_dv', 'inter_var1', 'inter_var2', 'viz_y', 'fore_y', 'viz_m', 'med_m', 'med_y']:
            if hasattr(self, combo_name): combo_num.append(getattr(self, combo_name))
        for w in combo_num: sync_combo(w, cols)
            
        combo_all = []
        for combo_name in ['dummy_var', 't_iv', 'sem_var_combo', 'recode_var_combo', 'viz_x', 'fore_t', 'dup_var_combo', 'remove_filter_var']:
            if hasattr(self, combo_name): combo_all.append(getattr(self, combo_name))
        for w in combo_all: sync_combo(w, all_cols)

        # FIX: VariableBanks always show ALL columns (numeric + text).
        # Text columns (group labels, IDs, categories) were previously hidden from
        # numeric-only banks, making it impossible to drag grouping variables into
        # Compare Means, ANOVA, etc. Individual run_*() functions already enforce
        # type constraints at analysis time — the bank source should never filter.
        if hasattr(self, 'var_banks'):
            for bank in self.var_banks:
                bank.clear()
                bank.addItems([str(c) for c in all_cols])   # guard: ensure str col names


    # ==========================================
    # MODULE 1: DATA MANAGEMENT
    # ==========================================
    def init_data_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        # RESPONSIVE FIX: allow left panel to expand horizontally with splitter
        left_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        cl = QVBoxLayout(left_panel)
        cl.setContentsMargins(8, 8, 8, 8)
        cl.setSpacing(6)

        self.add_info_box(cl, "<b>Data Management:</b> Use this section to load datasets, recode errors, reverse scores, and compute new aggregate variables (e.g., Means or Sums) before running your main analyses.")

        # --- Import / Export: kept as its own permanent row above the grouped tools,
        # since loading/saving a file is a different kind of action than transforming
        # variables and shouldn't be buried inside a sub-tab. ---
        btn_h = QHBoxLayout()
        btn_load = QPushButton("📂 Load CSV/Excel/SPSS")
        btn_load.clicked.connect(self.load_data)

        btn_save = QPushButton("💾 Save Dataset")
        btn_save.setStyleSheet("background-color: #334155;")
        btn_save.clicked.connect(self.save_dataset)

        btn_h.addWidget(btn_load); btn_h.addWidget(btn_save)
        cl.addLayout(btn_h)

        # ── Undo / Redo row ───────────────────────────────────────────────────
        undo_h = QHBoxLayout()
        undo_h.setSpacing(6)

        self.dm_undo_btn = QPushButton("↩ Undo")
        self.dm_undo_btn.setToolTip("Undo the last data change (Ctrl+Z)")
        self.dm_undo_btn.setEnabled(False)
        self.dm_undo_btn.clicked.connect(self._dm_undo)
        self.dm_undo_btn.setStyleSheet(
            "QPushButton { background:#F1F5F9; color:#334155; border:1px solid #CBD5E1;"
            " border-radius:5px; padding:5px 12px; font-size:12px; font-weight:500; }"
            "QPushButton:hover:enabled { background:#334155; color:#fff; }"
            "QPushButton:disabled { color:#9CA3AF; border-color:#E5E7EB; }"
        )

        self.dm_redo_btn = QPushButton("↪ Redo")
        self.dm_redo_btn.setToolTip("Redo the last undone change (Ctrl+Y)")
        self.dm_redo_btn.setEnabled(False)
        self.dm_redo_btn.clicked.connect(self._dm_redo)
        self.dm_redo_btn.setStyleSheet(
            "QPushButton { background:#F1F5F9; color:#334155; border:1px solid #CBD5E1;"
            " border-radius:5px; padding:5px 12px; font-size:12px; font-weight:500; }"
            "QPushButton:hover:enabled { background:#334155; color:#fff; }"
            "QPushButton:disabled { color:#9CA3AF; border-color:#E5E7EB; }"
        )

        _undo_lbl = QLabel("History:")
        _undo_lbl.setStyleSheet("font-size:11px; color:#6B7280;")
        undo_h.addWidget(_undo_lbl)
        undo_h.addWidget(self.dm_undo_btn)
        undo_h.addWidget(self.dm_redo_btn)
        undo_h.addStretch()
        cl.addLayout(undo_h)

        # --- The remaining variable-transformation tools are grouped into sub-tabs
        # by intent, instead of six QGroupBoxes stacked in one long scroll. This is
        # the same QTabWidget pattern already used for Dataset/Variable view on the
        # right side of this tab, kept uniform across the app. ---
        # ── ACCORDION DATA MANAGEMENT ────────────────────────────────────────────
        # Replaces the old 3-tab QTabWidget. All sections are always visible as
        # collapsible headers — no more hunting through tabs for Recode & Reverse
        # or Remove Cases. Implementation uses QToolButton (arrow indicator) +
        # QFrame (content body) pairs, toggled by clicking the header button.

        # Helper: create one accordion section
        def _make_accordion_section(parent_layout, title, content_widget, start_open=True):
            """Returns (header_btn, body_frame) for the accordion section."""
            # Header button — full-width, left-aligned, arrow indicator
            hdr = QToolButton()
            title = title.replace("&", "&&")
            hdr.setText(("▼  " if start_open else "▶  ") + title)
            hdr.setCheckable(True)
            hdr.setChecked(start_open)
            hdr.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            hdr.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            hdr.setStyleSheet(
                "QToolButton { text-align: left; padding: 7px 10px; font-weight: 600;"
                " font-size: 12px; border: none; border-top: 0.5px solid #D1D5DB;"
                " background: #F8FAFC; color: #1E293B; }"
                "QToolButton:checked { background: #EEF2F7; color: #334155; }"
                "QToolButton:hover { background: #E2E8F0; }"
            )
            parent_layout.addWidget(hdr)

            # Body frame
            body = QFrame()
            body.setFrameShape(QFrame.Shape.NoFrame)
            body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(0, 0, 0, 0)
            body_layout.setSpacing(0)
            body_layout.addWidget(content_widget)
            body.setVisible(start_open)
            parent_layout.addWidget(body)

            def _toggle(checked):
                body.setVisible(checked)
                hdr.setText(("▼  " if checked else "▶  ") + title)
            hdr.toggled.connect(_toggle)
            return hdr, body

        # ── Section 1: Compute & Transform ───────────────────────────────────
        compute_widget = QWidget()
        cgl_outer = QVBoxLayout(compute_widget)
        cgl_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        cgl_outer.setContentsMargins(10, 8, 10, 8)
        cgl_outer.setSpacing(6)

        cg = QGroupBox("Sum / Mean / Subtract / Z-Score")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)
        self.transform_vars = QListWidget()
        self.transform_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.transform_vars.setMinimumHeight(70)
        self.setup_list_selection(cgl, "Select Variables:", self.transform_vars, "Compute Variables")
        self.new_var_name = QLineEdit(); self.new_var_name.setPlaceholderText("New Variable Name")
        cgl.addWidget(self.new_var_name)
        btn_grid = QGridLayout()
        btn_sum = QPushButton("Sum (Total)"); btn_sum.clicked.connect(lambda: self.compute_score('sum'))
        btn_mean = QPushButton("Mean"); btn_mean.clicked.connect(lambda: self.compute_score('mean'))
        btn_sub = QPushButton("Subtract (V1−V2)"); btn_sub.clicked.connect(lambda: self.compute_score('subtract'))
        btn_z = QPushButton("Z-Score"); btn_z.clicked.connect(lambda: self.compute_score('z'))
        btn_grid.addWidget(btn_sum, 0, 0); btn_grid.addWidget(btn_mean, 0, 1)
        btn_grid.addWidget(btn_sub, 1, 0); btn_grid.addWidget(btn_z, 1, 1)
        cgl.addLayout(btn_grid)
        cgl_outer.addWidget(cg)

        dup_g = QGroupBox("Duplicate && Convert Variable")
        dup_g.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        dup_l = QFormLayout(dup_g)
        dup_l.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        dup_l.setVerticalSpacing(5)
        self.dup_var_combo = QComboBox()
        self.dup_new_name = QLineEdit(); self.dup_new_name.setPlaceholderText("New numeric variable name")
        btn_dup = QPushButton("Duplicate (Force to Numeric)"); btn_dup.clicked.connect(self.duplicate_variable)
        dup_l.addRow("Original Variable:", self.dup_var_combo)
        dup_l.addRow("New Name:", self.dup_new_name)
        dup_l.addRow(btn_dup)
        cgl_outer.addWidget(dup_g)

        ig = QGroupBox("Interaction && Dummy Variables")
        ig.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        igl = QVBoxLayout(ig); igl.setSpacing(5)
        lbl_inter = QLabel("<b>Interaction (Var1 × Var2)</b>")
        lbl_inter.setWordWrap(True); lbl_inter.setMinimumWidth(10)
        igl.addWidget(lbl_inter)
        ih = QHBoxLayout()
        self.inter_var1 = QComboBox(); self.inter_var2 = QComboBox()
        ih.addWidget(self.inter_var1); ih.addWidget(QLabel("×")); ih.addWidget(self.inter_var2)
        igl.addLayout(ih)
        btn_inter = QPushButton("Multiply && Create"); btn_inter.clicked.connect(self.create_interaction)
        igl.addWidget(btn_inter)
        lbl_dum = QLabel("<b>Create Dummy Variable</b>")
        lbl_dum.setWordWrap(True); lbl_dum.setMinimumWidth(10)
        igl.addWidget(lbl_dum)
        self.dummy_var = QComboBox()
        self.dummy_method = QComboBox()
        self.dummy_method.addItems(["Median Split (0/1)", "Mean Split (0/1)", "One-Hot Encoding"])
        igl.addWidget(self.dummy_var); igl.addWidget(self.dummy_method)
        btn_dum = QPushButton("Generate Dummy"); btn_dum.clicked.connect(self.create_dummy)
        igl.addWidget(btn_dum)
        cgl_outer.addWidget(ig)

        _make_accordion_section(cl, "🧮  Compute & Transform", compute_widget, start_open=True)

        # ── Section 2: Recode & Reverse (always visible header) ──────────────
        recode_widget = QWidget()
        rcl_outer = QVBoxLayout(recode_widget)
        rcl_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        rcl_outer.setContentsMargins(10, 8, 10, 8)
        rcl_outer.setSpacing(6)

        rcg = QGroupBox("Recode Variable")
        rcg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rcl = QFormLayout(rcg)
        rcl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        rcl.setVerticalSpacing(5)
        self.recode_var_combo = QComboBox()
        self.recode_rules = QLineEdit(); self.recode_rules.setPlaceholderText("e.g., Male=1, Female=2, 99=NaN")
        self.recode_new_var_chk = QCheckBox("Create as new variable")
        self.recode_new_name = QLineEdit(); self.recode_new_name.setPlaceholderText("New var name")
        self.recode_new_name.setEnabled(False)
        self.recode_new_var_chk.toggled.connect(self.recode_new_name.setEnabled)
        self.recode_force_num = QCheckBox("Force to Numeric (unmatched text becomes missing)")
        self.recode_force_num.setChecked(True)
        rcl.addRow("Variable:", self.recode_var_combo)
        rcl.addRow("Rules:", self.recode_rules)
        rcl.addRow("", self.recode_new_var_chk)
        rcl.addRow("New Name:", self.recode_new_name)
        rcl.addRow("", self.recode_force_num)
        btn_recode = QPushButton("Recode Values"); btn_recode.clicked.connect(self.run_recode)
        rcl.addRow(btn_recode)
        btn_labels = QPushButton("Create Text Copy from Value Labels")
        btn_labels.setToolTip("Creates a text version of the variable, e.g. 1 becomes 'Female', using the value labels in\n"
                              "Variable Info. Useful for group names in tables and charts.")
        btn_labels.clicked.connect(self.apply_value_labels)
        rcl.addRow(btn_labels)
        rcl_outer.addWidget(rcg)

        rg = QGroupBox("Reverse-Score Variables")
        rg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rgl = QVBoxLayout(rg); rgl.setSpacing(5)
        self.reverse_vars = QListWidget()
        self.reverse_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reverse_vars.setMinimumHeight(70)
        self.setup_list_selection(rgl, "Select Variables to Reverse:", self.reverse_vars, "Reverse Variables")
        rev_h = QHBoxLayout()
        self.scale_min = QSpinBox(); self.scale_min.setValue(1)
        self.scale_max = QSpinBox(); self.scale_max.setValue(5)
        rev_h.addWidget(QLabel("Min:")); rev_h.addWidget(self.scale_min)
        rev_h.addWidget(QLabel("Max:")); rev_h.addWidget(self.scale_max)
        rgl.addLayout(rev_h)
        self.rev_new_var_chk = QCheckBox("Create as new variable (append '_Rev')")
        self.rev_new_var_chk.setChecked(True)
        rgl.addWidget(self.rev_new_var_chk)
        btn_rev = QPushButton("Reverse Selected"); btn_rev.clicked.connect(self.reverse_score)
        rgl.addWidget(btn_rev)
        rcl_outer.addWidget(rg)

        _make_accordion_section(cl, "🔁  Recode & Reverse", recode_widget, start_open=False)

        # ── Section 3: Remove Cases (always visible header) ──────────────────
        remove_widget = QWidget()
        rm_outer = QVBoxLayout(remove_widget)
        rm_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        rm_outer.setContentsMargins(10, 8, 10, 8)
        rm_outer.setSpacing(6)

        rm_g = QGroupBox("Remove Cases (Rows)")
        rm_g.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rm_l = QVBoxLayout(rm_g); rm_l.setSpacing(6)
        self.add_info_box(rm_l, "Remove rows matching a condition. Use Undo (Ctrl+Z) to reverse.")
        filter_form = QFormLayout()
        filter_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.remove_filter_var = QComboBox()
        self.remove_filter_op = QComboBox()
        self.remove_filter_op.addItems(["==", "!=", ">", ">=", "<", "<=", "contains", "is missing"])
        self.remove_filter_val = QLineEdit()
        self.remove_filter_val.setPlaceholderText("Value (leave blank for 'is missing')")
        filter_form.addRow("Variable:", self.remove_filter_var)
        filter_form.addRow("Condition:", self.remove_filter_op)
        filter_form.addRow("Value:", self.remove_filter_val)
        rm_l.addLayout(filter_form)
        btn_rm_filter = QPushButton("🗑 Remove Matching Rows")
        btn_rm_filter.clicked.connect(self.remove_cases_by_filter)
        rm_l.addWidget(btn_rm_filter)
        sep_lbl = QLabel("— or remove by row number —")
        sep_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sep_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px; padding: 2px 0;")
        rm_l.addWidget(sep_lbl)
        idx_form = QFormLayout()
        idx_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.remove_row_indices = QLineEdit()
        self.remove_row_indices.setPlaceholderText("e.g. 3, 7, 15-20  (1-based row numbers)")
        idx_form.addRow("Row indices:", self.remove_row_indices)
        rm_l.addLayout(idx_form)
        btn_rm_idx = QPushButton("🗑 Remove by Row Number")
        btn_rm_idx.clicked.connect(self.remove_cases_by_index)
        rm_l.addWidget(btn_rm_idx)
        rm_outer.addWidget(rm_g)

        _make_accordion_section(cl, "🗑  Remove Cases", remove_widget, start_open=False)

        cl.addStretch()

        # RESPONSIVE FIX: walk every label, groupbox, formLayout, combo, listwidget
        # in the left panel to ensure they all adapt to panel width changes.
        for _lbl in left_panel.findChildren(QLabel):
            _lbl.setWordWrap(True)
            _lbl.setMinimumWidth(10)
        for _gb in left_panel.findChildren(QGroupBox):
            _gb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        for _fl in left_panel.findChildren(QFormLayout):
            if _fl.property("wrap_all_rows"):
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            else:
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for _lw in left_panel.findChildren(QListWidget):
            _lw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        for _cb in left_panel.findChildren(QComboBox):
            _cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(200)
        scroll.setWidget(left_panel)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        splitter.addWidget(scroll)

        right_panel = QWidget()
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(4)

        # ── Spreadsheet toolbar row 1: title + primary actions ────────────────
        top = QHBoxLayout(); top.setSpacing(6)
        top.addWidget(QLabel("<h2 style='margin:0;'>Dataset View</h2>"))
        top.addStretch()

        btn_new_sheet = QPushButton("🆕 New Sheet")
        btn_new_sheet.setToolTip("Create a blank spreadsheet for manual data entry")
        btn_new_sheet.clicked.connect(self.new_blank_sheet)

        btn_add_row = QPushButton("✚ Add Row")
        btn_add_row.setObjectName("AdvBtn")
        btn_add_row.setToolTip("Append one empty row at the bottom (Ctrl+Enter)")
        btn_add_row.clicked.connect(self.add_manual_row)

        btn_add_rows_n = QPushButton("✚ Add N Rows")
        btn_add_rows_n.setObjectName("AdvBtn")
        btn_add_rows_n.setToolTip("Append a specified number of empty rows")
        btn_add_rows_n.clicked.connect(self.add_n_rows)

        btn_add_col = QPushButton("✚ Add Variable")
        btn_add_col.setObjectName("AdvBtn")
        btn_add_col.setToolTip("Add a new column (variable) to the dataset")
        btn_add_col.clicked.connect(self.add_manual_variable)

        btn_del_row = QPushButton("🗑 Delete Row(s)")
        btn_del_row.setObjectName("AdvBtn")
        btn_del_row.setStyleSheet("color:#B85450;")
        btn_del_row.setToolTip("Delete the currently selected row(s)")
        btn_del_row.clicked.connect(self.delete_selected_rows)

        btn_del_col = QPushButton("🗑 Delete Col")
        btn_del_col.setObjectName("AdvBtn")
        btn_del_col.setStyleSheet("color:#B85450;")
        btn_del_col.setToolTip("Delete the currently selected column")
        btn_del_col.clicked.connect(self.delete_selected_col)

        for b in [btn_new_sheet, btn_add_row, btn_add_rows_n, btn_add_col,
                  btn_del_row, btn_del_col]:
            top.addWidget(b)
        rl.addLayout(top)

        # ── Toolbar row 2: clipboard + rename + find + save ───────────────────
        top2 = QHBoxLayout(); top2.setSpacing(6)

        btn_paste = QPushButton("📋 Paste from Clipboard")
        btn_paste.setToolTip(
            "Paste tab-separated data copied from Excel or Google Sheets.\n"
            "If the dataset is empty the first row is used as column headers.\n"
            "If data already exists, paste starts at the selected cell.")
        btn_paste.clicked.connect(self.paste_from_clipboard)

        btn_copy = QPushButton("📄 Copy Selection")
        btn_copy.setToolTip("Copy selected cells to clipboard (tab-separated, for Excel)")
        btn_copy.clicked.connect(self.copy_selection_to_clipboard)

        btn_rename_col = QPushButton("✏ Rename Column")
        btn_rename_col.setObjectName("AdvBtn")
        btn_rename_col.setToolTip("Rename the currently selected column header")
        btn_rename_col.clicked.connect(self.rename_selected_column)

        btn_fill_down = QPushButton("⬇ Fill Down")
        btn_fill_down.setObjectName("AdvBtn")
        btn_fill_down.setToolTip("Fill selected cells downward with the value of the top cell")
        btn_fill_down.clicked.connect(self.fill_down_selection)

        btn_save_sheet = QPushButton("💾 Save Dataset")
        btn_save_sheet.setStyleSheet("background-color:#334155; color:white; font-weight:bold;")
        btn_save_sheet.setToolTip("Save the current dataset as CSV or Excel")
        btn_save_sheet.clicked.connect(self.save_dataset)

        self.lbl_sheet_status = QLabel("No data loaded")
        self.lbl_sheet_status.setStyleSheet("color:#6B7280; font-size:12px; padding-left:8px;")

        for b in [btn_paste, btn_copy, btn_rename_col, btn_fill_down, btn_save_sheet]:
            top2.addWidget(b)
        top2.addStretch()
        top2.addWidget(self.lbl_sheet_status)
        rl.addLayout(top2)

        self.data_tabs = QTabWidget()

        # ── Main data grid ─────────────────────────────────────────────────────
        self.data_table = QTableWidget()
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.data_table.horizontalHeader().setDefaultSectionSize(100)
        self.data_table.horizontalHeader().setMinimumSectionSize(60)
        self.data_table.verticalHeader().setDefaultSectionSize(24)
        self.data_table.verticalHeader().setVisible(True)
        self.data_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.data_table.customContextMenuRequested.connect(self.show_data_table_context_menu)
        self.data_table.cellChanged.connect(self.update_dataframe_cell)
        for _keys, _slot in ((QKeySequence.StandardKey.Copy, self.copy_selection_to_clipboard),
                             (QKeySequence.StandardKey.Paste, self.paste_from_clipboard),
                             (QKeySequence(Qt.Key.Key_Delete), self._ctx_clear_cells)):
            QShortcut(QKeySequence(_keys), self.data_table, activated=_slot,
                      context=Qt.ShortcutContext.WidgetShortcut)     # not while a cell is being edited
        # Double-click header to rename column
        self.data_table.horizontalHeader().sectionDoubleClicked.connect(self.rename_column_by_index)
        self.data_tabs.addTab(self.data_table, "📊 Dataset")

        self.var_table = QTableWidget()
        self.var_table.verticalHeader().setDefaultSectionSize(40)  # FIX: 40px ensures combos are fully visible
        self.var_table.cellChanged.connect(self.rename_variable)
        self.data_tabs.addTab(self.var_table, "📋 Variable Info")

        rl.addWidget(self.data_tabs)
        splitter.addWidget(right_panel)
        # RESPONSIVE FIX: stretchFactor(0, 1) lets the left panel grow with the
        # window — previously 0 kept it fixed-width so text/menus clipped on resize.
        # stretchFactor(1, 2) gives the data grid proportionally more space.
        splitter.setSizes([380, 820])
        splitter.setStretchFactor(0, 1)   # left panel: proportional growth
        splitter.setStretchFactor(1, 2)   # data grid: gets more space
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)

        layout.addWidget(splitter)
        self.tabs.addWidget(tab)

    def _ensure_df_exists(self):
        if self.df is None:
            self.df = pd.DataFrame()
            self.var_labels = {}
            self.var_value_labels = {}
            self.var_scales = {}

    def add_manual_variable(self):
        self._ensure_df_exists()
        name, ok = QInputDialog.getText(self, "New Variable", "Enter variable name:")
        if not ok or not name.strip(): return
        name = name.strip()
        
        if name in self.df.columns:
            return QMessageBox.warning(self, "Warning", "Variable already exists.")
            
        self.save_state()
        if len(self.df) == 0:
            self.df[name] = pd.Series(dtype='object')
        else:
            self.df[name] = np.nan
            
        self.var_labels[name] = ""
        self.var_value_labels[name] = ""
        self.var_scales[name] = "Nominal"
        
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()

    def add_manual_row(self):
        self._ensure_df_exists()
        if len(self.df.columns) == 0:
            return QMessageBox.warning(self, "Warning", "Please add a variable (column) first.")
        self._insert_blank_rows(len(self.df), 1)
        self.data_table.scrollToBottom()

    def _insert_blank_rows(self, position, n):
        """Insert n empty rows before `position` and redraw the grid, so that grid rows and data rows stay aligned."""
        self.save_state()
        # Same dtypes as the data, so that a text column stays a text column
        blank = self.df.iloc[:0].reindex(range(n))
        parts = [p for p in (self.df.iloc[:position], blank, self.df.iloc[position:]) if len(p)]
        self.df = pd.concat(parts, ignore_index=True)
        self.populate_data_tables()

    @staticmethod
    def _parse_cell_number(raw):
        return pio.parse_number(raw)

    def update_dataframe_cell(self, row, col):
        """An edited grid cell: store it, and make the edit undoable if it changed anything."""
        if self.df is None or row >= len(self.df) or col >= self.df.shape[1]:
            return
        before = self._snapshot()
        self._store_cell_edit(row, col)
        old, new = before[0].iat[row, col], self.df.iat[row, col]
        if (pio.is_missing(old) and pio.is_missing(new)) or (type(old) is type(new) and old == new):
            return
        self._push_history(before)
        if before[0].dtypes.iloc[col] != self.df.dtypes.iloc[col]:
            self.update_global_dropdowns()       # the variable may have become text or numeric
        self._refresh_var_table_only()
        self._update_sheet_status()

    def _store_cell_edit(self, row, col):
        """Write an edited table cell back to the DataFrame without silently corrupting column types.

        * numeric column + valid number            -> stored (column is widened int -> float if needed)
        * numeric column + text that is not a number -> REJECTED: the previous value is restored and the user is told
          (storing it would turn the whole column into text and silently break every later analysis)
        * blank / all-missing column + text        -> allowed (new manual variables may hold text)
        * text column                              -> the typed text is kept as typed
        """
        if self.df is None:
            return
        item = self.data_table.item(row, col)
        if item is None or row >= len(self.df) or col >= self.df.shape[1]:
            return
        try:
            raw = item.text().strip()
            series = self.df.iloc[:, col]
            dtype = series.dtype
            old = series.iloc[row]
            name = str(self.df.columns[col])

            def _disp(v):
                return "" if (v is None or v is pd.NA or (isinstance(v, float) and v != v)) else str(v)

            def _set_item_text(txt):
                self.data_table.blockSignals(True)
                item.setText(txt)
                self.data_table.blockSignals(False)

            def _assign(value):
                try:
                    self.df.iat[row, col] = value
                except (TypeError, ValueError):
                    s_ = self.df.iloc[:, col]
                    numeric_val = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
                    target = "float64" if (pd.api.types.is_numeric_dtype(s_) and numeric_val) else object
                    self.df.isetitem(col, s_.astype(target))
                    self.df.iat[row, col] = value

            if raw.lower() in ("", "nan", "na", "null"):
                _assign(np.nan)
                _set_item_text("")
                return

            num = self._parse_cell_number(raw)
            is_numeric_col = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
            others = series.drop(series.index[row]).dropna()

            if is_numeric_col:
                if num is not None:
                    _assign(num)
                    _set_item_text(_disp(self.df.iat[row, col]))
                elif others.empty:
                    _assign(raw)                      # blank column: this is the first value, and it is text
                    _set_item_text(raw)
                else:
                    _set_item_text(_disp(old))        # restore
                    msg = (f"'{raw}' is not a valid number.\n\nColumn '{name}' is numeric ({dtype}), so the previous "
                           f"value ({_disp(old) or 'blank'}) was restored.\n\nTo store text in this column, change the "
                           f"variable's type in Variable View first.")
                    self.statusBar().showMessage(f"Invalid entry '{raw}' in numeric column '{name}' - previous value restored.", 8000)
                    QMessageBox.warning(self, "Invalid entry", msg)
            else:
                has_text = bool(others.map(lambda v: isinstance(v, str)).any()) if len(others) else False
                if num is not None and not has_text:
                    _assign(num)
                    _set_item_text(_disp(num))
                else:
                    _assign(raw)
        except Exception as _edit_e:
            import sys as _s
            print(f"[PsyStat] Cell edit error: {_edit_e}", file=_s.stderr)
            try:
                self.statusBar().showMessage(f"Could not store the edited value: {_edit_e}", 8000)
            except Exception:
                pass

    def new_blank_sheet(self):
        """Create a blank spreadsheet for manual data entry."""
        if self.df is not None and len(self.df) > 0:
            reply = QMessageBox.question(
                self, "New Blank Sheet",
                "This will replace the current dataset with an empty sheet.\n"
                "Unsaved data will be lost.\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.save_state()
        # Start with 30 rows × 10 columns of blank variables
        n_rows, n_cols = 30, 10
        col_names = [f"var{i+1}" for i in range(n_cols)]
        self.df = pd.DataFrame(
            [[np.nan] * n_cols for _ in range(n_rows)],
            columns=col_names,
        )
        self.var_labels       = {c: "" for c in col_names}
        self.var_value_labels = {c: "" for c in col_names}
        self.var_scales       = {c: "Ratio" for c in col_names}
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()
        QMessageBox.information(
            self, "Blank Sheet Created",
            f"A blank sheet with {n_rows} rows and {n_cols} columns has been created.\n\n"
            "• Type values directly into any cell.\n"
            "• Double-click a column header to rename it.\n"
            "• Use '✚ Add Row / Add N Rows' to extend the sheet.\n"
            "• Use '📋 Paste from Clipboard' to paste data from Excel/Sheets.\n"
            "• Press 💾 Save Dataset when done.",
        )

    def add_n_rows(self):
        """Append N blank rows chosen by the user."""
        self._ensure_df_exists()
        if len(self.df.columns) == 0:
            return QMessageBox.warning(self, "No Variables", "Add at least one variable first.")
        n, ok = QInputDialog.getInt(self, "Add Rows", "How many rows to add?",
                                    value=10, min=1, max=10000)
        if not ok: return
        self._insert_blank_rows(len(self.df), n)

    def delete_selected_rows(self):
        """Delete currently selected rows from the dataset.

        SAFETY: QTableWidget visual row positions are only guaranteed to match
        pandas iloc positions when (a) the DataFrame has a clean RangeIndex AND
        (b) QTableWidget sorting is disabled (setSortingEnabled is not called here,
        so the table never reorders rows independently of the DataFrame).
        We enforce contract (a) by calling reset_index(drop=True) after every
        delete, so the mapping visual_row → iloc[visual_row] stays valid across
        multiple successive deletions. If sorting were ever enabled in the future,
        this function would need a persistent row-ID column approach instead.
        """
        if self.df is None: return
        visual_rows = sorted(set(idx.row() for idx in self.data_table.selectedIndexes()), reverse=True)
        if not visual_rows:
            return QMessageBox.information(self, "No Selection", "Click a row number on the left to select it first.")
        reply = QMessageBox.question(
            self, "Delete Rows",
            f"Delete {len(visual_rows)} selected row(s)?\nUse Ctrl+Z to undo.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes: return
        # Close any open cell editor BEFORE modifying the model.
        self.data_table.setCurrentIndex(self.data_table.rootIndex())
        self.data_table.clearSelection()
        self.save_state()
        # Ensure a clean RangeIndex so visual position == pandas position.
        # After any prior delete+reset_index this is already true; guard anyway.
        if not isinstance(self.df.index, pd.RangeIndex) or list(self.df.index) != list(range(len(self.df))):
            self.df = self.df.reset_index(drop=True)
        valid_positions = [r for r in visual_rows if 0 <= r < len(self.df)]
        # Use .iloc to get the rows by position, then drop by their index labels.
        actual_labels = self.df.iloc[valid_positions].index.tolist()
        self.df = self.df.drop(index=actual_labels).reset_index(drop=True)
        self.populate_data_tables()
        self._update_sheet_status()

    def delete_selected_col(self):
        """Delete the currently selected column(s)."""
        if self.df is None: return
        selected_cols = sorted(set(idx.column() for idx in self.data_table.selectedIndexes()), reverse=True)
        if not selected_cols:
            return QMessageBox.information(self, "No Selection", "Click a column header to select it first.")
        col_names = [self.df.columns[c] for c in selected_cols if c < len(self.df.columns)]
        if not col_names: return
        reply = QMessageBox.question(
            self, "Delete Column(s)",
            f"Delete column(s): {', '.join(col_names)}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes: return
        # FIX: Close any open cell editor before modifying the model
        # to prevent "commitData called with editor not belonging to this view"
        self.data_table.setCurrentIndex(self.data_table.rootIndex())
        self.data_table.clearSelection()
        self.save_state()
        self.df.drop(columns=col_names, inplace=True)
        for name in col_names:
            self.var_labels.pop(name, None)
            self.var_value_labels.pop(name, None)
            self.var_scales.pop(name, None)
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()

    def paste_from_clipboard(self):
        """
        Paste tab-separated data from the clipboard (Excel / Google Sheets format).

        Behaviour:
          • If the dataset is empty (no columns), the first pasted row is treated
            as column headers and subsequent rows become data rows.
          • If data already exists, paste starts at the currently selected cell
            (top-left of selection), expanding the grid as needed.
          • Rows shorter than the paste block are padded with NaN.
          • Numeric strings are converted to float/int automatically.
        """
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        if not text.strip():
            return QMessageBox.warning(self, "Empty Clipboard", "Nothing found in the clipboard.")

        pasted = pio.parse_clipboard(text)

        self.save_state()
        self._ensure_df_exists()

        # ── Case A: empty dataset — first row → headers ───────────────────────
        if len(self.df.columns) == 0:
            headers = [str(h).strip() or f"var{i+1}" for i, h in enumerate(pasted[0])]
            # Deduplicate headers
            seen = {}
            deduped = []
            for h in headers:
                if h in seen:
                    seen[h] += 1
                    deduped.append(f"{h}_{seen[h]}")
                else:
                    seen[h] = 0
                    deduped.append(h)

            data_rows = pasted[1:] if len(pasted) > 1 else []
            n_cols    = len(deduped)
            records   = []
            for row in data_rows:
                padded = (row + [""] * n_cols)[:n_cols]
                records.append([pio.parse_cell(v) for v in padded])

            # If nothing but headers, create 20 blank rows
            if not records:
                records = [[np.nan] * n_cols for _ in range(20)]

            self.df = pd.DataFrame(records, columns=deduped)
            self.var_labels       = {c: "" for c in deduped}
            self.var_value_labels = {c: "" for c in deduped}
            self.var_scales       = {c: "Ratio" for c in deduped}
            self.update_global_dropdowns()
            self.populate_data_tables()
            self._update_sheet_status()
            QMessageBox.information(self, "Paste Complete",
                f"Pasted {len(records)} rows × {n_cols} columns.\n"
                "First row used as column headers.")
            return

        # ── Case B: data exists — paste at selected cell ──────────────────────
        selected = self.data_table.selectedIndexes()
        start_row = selected[0].row()  if selected else 0
        start_col = selected[0].column() if selected else 0

        n_paste_rows = len(pasted)
        n_paste_cols = max(len(r) for r in pasted)

        # Expand rows if necessary
        rows_needed = start_row + n_paste_rows - len(self.df)
        if rows_needed > 0:
            blank = pd.DataFrame(
                [[np.nan] * len(self.df.columns)] * rows_needed,
                columns=self.df.columns,
            )
            self.df = pd.concat([self.df, blank], ignore_index=True)

        # Expand columns if necessary
        cols_needed = start_col + n_paste_cols - len(self.df.columns)
        for ci in range(cols_needed):
            new_col = f"var{len(self.df.columns)+1}"
            self.df[new_col] = np.nan
            self.var_labels[new_col] = ""
            self.var_value_labels[new_col] = ""
            self.var_scales[new_col] = "Ratio"

        # Write values
        self.df, became_text = pio.assign_block(
            self.df, start_row, start_col, [[pio.parse_cell(v) for v in row] for row in pasted])

        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()
        QMessageBox.information(self, "Paste Complete",
            f"Pasted {n_paste_rows} row(s) × {n_paste_cols} column(s) "
            f"starting at row {start_row+1}, column {start_col+1}."
            + self._became_text_note(became_text))

    @staticmethod
    def _became_text_note(columns):
        if not columns:
            return ""
        return (f"\n\n⚠ {', '.join(columns)}: now contain(s) text, so PsyStat no longer treats the column(s) as numeric. "
                "Press Undo if that was not intended.")

    def copy_selection_to_clipboard(self):
        """Copy selected cells to clipboard as tab-separated text (Excel-compatible)."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection", "Select some cells first.")
        rows = sorted(set(idx.row()    for idx in selected))
        cols = sorted(set(idx.column() for idx in selected))
        lines = []
        for r in rows:
            row_vals = []
            for c in cols:
                item = self.data_table.item(r, c)
                row_vals.append(item.text() if item else "")
            lines.append("\t".join(row_vals))
        QApplication.clipboard().setText("\n".join(lines))
        self.statusBar().showMessage(f"{len(rows)} row(s) × {len(cols)} column(s) copied to clipboard.", 4000)

    def rename_selected_column(self):
        """Rename the column that is currently selected (any cell in it)."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection",
                "Click any cell in the column you want to rename first.")
        col_idx = selected[0].column()
        self.rename_column_by_index(col_idx)

    def rename_column_by_index(self, col_idx):
        """Rename a column given its index — triggered by double-clicking header.

        FIX (Variable Bank Duplication / Stale Names): After renaming, any
        QListWidget items or QComboBox selections holding the old name would
        silently lose their selection when update_global_dropdowns() cleared and
        rebuilt those widgets (the old name no longer exists in the new column
        list, so sync_list's name-based re-selection found nothing to restore).
        This caused a KeyError when the user subsequently ran an analysis that
        referenced the now-renamed column.

        Fix: _propagate_rename() walks every managed list widget and combo box,
        replacing the old name with the new name IN PLACE before
        update_global_dropdowns() rebuilds the lists. The subsequent rebuild
        then finds and preserves the (now-updated) selection by name correctly.
        """
        if self.df is None or col_idx >= len(self.df.columns): return
        old_name = self.df.columns[col_idx]
        new_name, ok = QInputDialog.getText(
            self, "Rename Column", f"New name for '{old_name}':", text=old_name)
        if not ok or not new_name.strip() or new_name.strip() == old_name: return
        new_name = new_name.strip()
        if new_name in self.df.columns:
            return QMessageBox.warning(self, "Name Exists",
                f"A variable named '{new_name}' already exists.")
        self.save_state()
        self.df.rename(columns={old_name: new_name}, inplace=True)
        self.var_labels[new_name]       = self.var_labels.pop(old_name, "")
        self.var_value_labels[new_name] = self.var_value_labels.pop(old_name, "")
        self.var_scales[new_name]       = self.var_scales.pop(old_name, "Ratio")
        # Propagate the rename into every active analysis panel BEFORE rebuilding
        self._propagate_rename(old_name, new_name)
        self.update_global_dropdowns()
        self.populate_data_tables()

    def _propagate_rename(self, old_name, new_name):
        """Walk every managed list widget and combo, replacing old_name → new_name.

        Called by rename_column_by_index() before update_global_dropdowns() so
        that the subsequent sync_list() name-based re-selection finds new_name
        (which now exists in the column list) instead of old_name (which is gone).
        This preserves the user's analysis configuration across a rename.
        """
        all_list_names = [
            'transform_vars', 'reverse_vars', 'item_vars', 'item_cvi_vars', 'corr_vars',
            'reg_block1', 'reg_block2', 'reg_block3', 'efa_vars', 'anova_dv', 'anova_covar',
            'clus_vars', 'lca_vars', 'lgcm_vars', 'rm_vars', 'sna_vars',
            'med_ivs', 'med_covs', 'anova_iv', 'catpca_vars', 'xtab_v1', 'xtab_v2',
            'desc_list', 'bayes_dv', 'bayes_iv', 'bayes_covs', 'bayes_med',
        ]
        for name in all_list_names:
            w = getattr(self, name, None)
            if w is None: continue
            for i in range(w.count()):
                it = w.item(i)
                if it and it.text() == old_name:
                    it.setText(new_name)

        all_combo_names = [
            't_dv', 'reg_dv', 'inter_var1', 'inter_var2', 'viz_y', 'fore_y', 'viz_m',
            'med_m', 'med_y', 'dummy_var', 't_iv', 'sem_var_combo', 'recode_var_combo',
            'viz_x', 'fore_t', 'dup_var_combo', 'remove_filter_var',
        ]
        for name in all_combo_names:
            w = getattr(self, name, None)
            if w is None: continue
            # Update the text of the matching item in the dropdown list
            for i in range(w.count()):
                if w.itemText(i) == old_name:
                    w.setItemText(i, new_name)
            # If it was the currently selected item, update currentText too
            if w.currentText() == old_name:
                w.setCurrentText(new_name)

        # Also update any VariableBank widgets so they show the new name
        for bank in getattr(self, 'var_banks', []):
            for i in range(bank.count()):
                it = bank.item(i)
                if it and it.text() == old_name:
                    it.setText(new_name)

    def fill_down_selection(self):
        """Fill selected cells downward with the value of the topmost cell."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection", "Select a range of cells first.")
        cols = sorted(set(idx.column() for idx in selected))
        rows = sorted(set(idx.row()    for idx in selected))
        if len(rows) < 2:
            return QMessageBox.information(self, "Too Few Rows",
                "Select at least 2 rows: the source value and cells to fill into.")
        self.save_state()
        for c in cols:                           # the value comes from the same column, so its type cannot change
            column = self.df.iloc[:, c].copy()
            column.iloc[rows[1:]] = column.iloc[rows[0]]
            self.df.isetitem(c, column)
        self.populate_data_tables()

    def show_data_table_context_menu(self, pos):
        """Right-click context menu on the data grid."""
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        menu.addAction("✚ Insert Row Above",    lambda: self._ctx_insert_row(below=False))
        menu.addAction("✚ Insert Row Below",    lambda: self._ctx_insert_row(below=True))
        menu.addAction("✚ Add N Rows",          self.add_n_rows)
        menu.addSeparator()
        menu.addAction("🗑 Delete Selected Row(s)",  self.delete_selected_rows)
        menu.addAction("🗑 Delete Selected Column",  self.delete_selected_col)
        menu.addSeparator()
        menu.addAction("📋 Paste from Clipboard",    self.paste_from_clipboard)
        menu.addAction("📄 Copy Selection",          self.copy_selection_to_clipboard)
        menu.addSeparator()
        menu.addAction("⬇ Fill Down",               self.fill_down_selection)
        menu.addAction("✏ Rename Column",            self.rename_selected_column)
        menu.addSeparator()
        menu.addAction("🧹 Clear Cell(s)", self._ctx_clear_cells)
        menu.exec(self.data_table.viewport().mapToGlobal(pos))

    def _ctx_insert_row(self, below=False):
        """Insert a blank row above the first, or below the last, selected row."""
        if self.df is None: return
        selected = sorted(set(idx.row() for idx in self.data_table.selectedIndexes()))
        at = 0 if not selected else (selected[-1] + 1 if below else selected[0])
        self._insert_blank_rows(at, 1)

    def _ctx_clear_cells(self):
        """Set selected cells to missing."""
        selected = self.data_table.selectedIndexes()
        if self.df is None or not selected: return
        self.save_state()
        for col in sorted(set(idx.column() for idx in selected)):
            rows = [idx.row() for idx in selected if idx.column() == col]
            values = self.df.iloc[:, col].copy()
            values = values.mask(np.isin(np.arange(len(values)), rows))
            self.df.isetitem(col, values)
        self.populate_data_tables()

    def _update_sheet_status(self):
        """Update the status label showing current dataset shape."""
        if self.df is None or len(self.df) == 0:
            self.lbl_sheet_status.setText("No data loaded")
        else:
            n_missing = int(self.df.isna().sum().sum())
            self.lbl_sheet_status.setText(
                f"{len(self.df):,} rows × {len(self.df.columns)} columns"
                + (f"  |  {n_missing:,} missing cells" if n_missing > 0 else "  |  No missing")
                + (f"  |  showing the first {self.data_table.rowCount():,} rows (analyses use all rows)"
                   if self.data_table.rowCount() < len(self.df) else "")
            )

    def read_csv_robust(self, file_name):
        """
        Reads a CSV with automatic encoding and delimiter fallback. Plain
        pd.read_csv() throws an opaque UnicodeDecodeError on the very common case
        of Excel-exported CSVs (cp1252/Latin-1), and silently mis-parses
        semicolon-delimited CSVs (common in European locales) into a single
        garbage column if the delimiter isn't specified. This tries the realistic
        encodings in order of likelihood, uses csv.Sniffer to detect the actual
        delimiter (so it can be reported back accurately), and returns
        (dataframe, encoding_used, delimiter_used). Raises the last exception if
        nothing works, so the caller's except block still surfaces a clear message.
        """
        import csv as _csv
        # A UTF-8 BOM is the one case plain 'utf-8' will *decode without error* but
        # get subtly wrong (the BOM marker leaks into the first column's name instead
        # of being stripped) -- so detect it up front and prioritize utf-8-sig.
        try:
            with open(file_name, 'rb') as fh:
                raw_start = fh.read(4)
        except Exception:
            raw_start = b''
        has_bom = raw_start.startswith(b'\xef\xbb\xbf')
        encodings_to_try = ['utf-8-sig', 'utf-8', 'cp1252', 'latin-1'] if has_bom else ['utf-8', 'utf-8-sig', 'cp1252', 'latin-1']

        last_err = None
        for enc in encodings_to_try:
            try:
                with open(file_name, 'r', encoding=enc, newline='') as fh:
                    sample = fh.read(8192)
                try:
                    delim = _csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
                except Exception:
                    delim = ','
                df = pd.read_csv(file_name, encoding=enc, sep=delim)
                if df.shape[1] == 1 and df.shape[0] > 0:
                    # One column after Sniffer detection could mean:
                    #   (a) Sniffer chose the wrong delimiter (e.g. read a ';'-delimited
                    #       file as comma-delimited, so all values land in one column), OR
                    #   (b) The file is LEGITIMATELY single-column (a list of scores, IDs…)
                    #
                    # FIX: We now distinguish these cases. Try alternate delimiters but
                    # only prefer a multi-column result if the Sniffer also confirms a
                    # header row exists (has_header), meaning the extra columns are real
                    # variables — not artefacts of an incorrect delimiter split.
                    # If no alternate gives >1 column, return the original 1-column df
                    # without raising an error, so single-column files load correctly.
                    _sniffer = _csv.Sniffer()
                    try:
                        _has_header_orig = _sniffer.has_header(sample)
                    except Exception:
                        _has_header_orig = True   # assume header if Sniffer can't decide
                    for forced_sep in [';', ',', '\t', '|']:
                        if forced_sep == delim:
                            continue
                        try:
                            df_try = pd.read_csv(file_name, encoding=enc, sep=forced_sep)
                            if df_try.shape[1] > 1 and _has_header_orig:
                                # Multi-column with a plausible header → delimiter fix
                                return df_try, enc, forced_sep
                        except Exception:
                            continue
                    # No better delimiter found — the file is legitimately single-column
                if delim == ';':
                    # European locale: ';' separates fields and ',' is the decimal mark ("3,14"). Plain read_csv leaves such
                    # columns as text, so prefer the decimal=',' reading when it yields more numeric columns.
                    try:
                        df_dec = pd.read_csv(file_name, encoding=enc, sep=';', decimal=',')
                        if (sum(pd.api.types.is_numeric_dtype(df_dec[c]) for c in df_dec.columns) >
                                sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)):
                            df = df_dec
                    except Exception:
                        pass
                return df, enc, delim
            except (UnicodeDecodeError, UnicodeError) as e:
                last_err = e
                continue
            except Exception as e:
                last_err = e
                continue
        raise last_err if last_err is not None else IOError("Could not read CSV file with any supported encoding.")

    def _read_dataset(self, path):
        """Read a data file: (df, var_labels, var_value_labels, var_scales, note), or None when the user cancels."""
        ext = os.path.splitext(path)[1].lower()
        note = ""
        labels = values = scales = None
        if ext in ('.csv', '.tsv', '.txt'):
            df, enc_used, delim_used = self.read_csv_robust(path)
            if enc_used != 'utf-8' or delim_used != ',':
                note = f"\n(Detected encoding: {enc_used}, delimiter: '{delim_used}')"
        elif ext in ('.xlsx', '.xls', '.xlsm'):
            with pd.ExcelFile(path) as xl:        # closed afterwards: an open handle locks the file on Windows
                sheet = xl.sheet_names[0]
                if len(xl.sheet_names) > 1:
                    sheet, ok = QInputDialog.getItem(self, "Select Sheet", "Multiple sheets found. Select one to load:", xl.sheet_names, 0, False)
                    if not ok or not sheet:
                        return None
                df = xl.parse(sheet)
        elif ext == '.sav':
            df, labels, values, scales = pio.read_spss(path)
            n_labelled = sum(1 for v in values.values() if v)
            note = (f"\n(SPSS file: {n_labelled} variable(s) have value labels, shown under Variable Info. "
                    "The data keep their numeric codes.)" if n_labelled else "")
        else:
            raise ValueError(f"'{ext}' files are not supported. Use CSV, TSV, Excel (.xlsx/.xls) or SPSS (.sav).")
        # Files without a header row give integer column names; Qt widgets need text.
        df.columns = [str(c) for c in df.columns]
        if labels is None:
            labels = {c: "" for c in df.columns}
            values = {c: "" for c in df.columns}
            scales = {c: ("Nominal" if _is_text_col(df[c]) else
                          "Ratio" if pd.api.types.is_float_dtype(df[c]) else "Interval") for c in df.columns}
        return df, labels, values, scales, note

    def _set_dataset(self, df, labels, value_labels, scales):
        """Replace the dataset. Undo brings the previous one back; the new data are not part of the open project file."""
        self.save_state()
        self.df = df
        self.var_labels, self.var_value_labels, self.var_scales = labels, value_labels, scales
        self.project_path = None
        self._dirty = False
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_title()

    def load_data(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Dataset", "", "Data Files (*.csv *.tsv *.txt *.xlsx *.xls *.xlsm *.sav);;PsyStat Project (*.psystat);;All Files (*)")
        if file_name.lower().endswith(".psystat"):
            return self.open_project(file_name)
        if file_name:
            try:
                loaded = self._read_dataset(file_name)
                if loaded is None:
                    return
                df, labels, value_labels, scales, encoding_note = loaded
                self._set_dataset(df, labels, value_labels, scales)

                # ENHANCEMENT: Rich data-load summary with missing data report
                n_rows, n_cols = len(self.df), len(self.df.columns)
                total_cells = n_rows * n_cols
                missing_cells = int(self.df.isnull().sum().sum())
                pct_missing = missing_cells / total_cells * 100 if total_cells > 0 else 0.0
                cols_with_missing = int((self.df.isnull().sum() > 0).sum())
                # Find worst column
                miss_per_col = self.df.isnull().sum()
                worst_col = miss_per_col.idxmax() if cols_with_missing > 0 else None
                worst_pct  = miss_per_col.max() / n_rows * 100 if worst_col else 0.0
                # Numeric/categorical split
                n_numeric = int(sum(not _is_text_col(self.df[_c]) for _c in self.df.columns))
                n_categ   = n_cols - n_numeric
                summary_lines = [
                    f"✅ Dataset loaded: {n_rows:,} rows × {n_cols} columns{encoding_note}",
                    f"",
                    f"📋 Variable types: {n_numeric} numeric, {n_categ} text/categorical",
                ]
                if missing_cells == 0:
                    summary_lines.append("✅ No missing values detected — complete dataset.")
                else:
                    summary_lines.append(f"⚠ Missing values: {missing_cells:,} cells ({pct_missing:.1f}%) across {cols_with_missing} variable(s).")
                    if worst_col:
                        summary_lines.append(f"   Most missing: '{worst_col}' ({worst_pct:.1f}% missing).")
                    summary_lines.append("   Use Transform → Compute Score to create scale means that handle missing items,")
                    summary_lines.append("   or inspect the Variable View for per-column counts.")
                QMessageBox.information(self, "Data Loaded", "\n".join(summary_lines))
            except UnicodeDecodeError as e:
                QMessageBox.critical(self, "Encoding Error", f"Could not read this file with any common encoding (UTF-8, CP1252, Latin-1).\nThe file may be corrupted or use an unsupported encoding.\n\nDetails: {str(e)}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load data:\n{str(e)}")

    def _ask_save_path(self, title, filters, suggested=""):
        """Save dialog that always returns a path whose extension is one of the offered types ('' when cancelled).

        filters: [("CSV — comma separated", ".csv"), ...]. Without a known extension, the chosen type decides."""
        text = ";;".join(f"{label} (*{ext})" for label, ext in filters)
        path, chosen = QFileDialog.getSaveFileName(self, title, suggested, text)
        if not path:
            return ""
        if os.path.splitext(path)[1].lower() in [ext for _, ext in filters]:
            return path
        path += next((ext for label, ext in filters if chosen.startswith(label)), filters[0][1])
        # The dialog asked about replacing the name without the extension, not about this file
        if os.path.exists(path) and QMessageBox.question(
                self, "Replace File?", f"{path} already exists. Replace it?") != QMessageBox.StandardButton.Yes:
            return ""
        return path

    def save_dataset(self):
        if self.df is None or len(self.df.columns) == 0:
            return QMessageBox.warning(self, "Nothing to Save",
                "The dataset is empty. Add some data first.")
        path = self._ask_save_path("Save Dataset", [
            ("CSV — comma separated", ".csv"), ("Excel Workbook", ".xlsx"), ("TSV — tab separated", ".tsv")])
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".xlsx":
                self.df.to_excel(path, index=False, engine='openpyxl')
            elif ext == ".tsv":
                self.df.to_csv(path, index=False, sep='\t', encoding='utf-8')
            else:
                self.df.to_csv(path, index=False, encoding='utf-8-sig')      # the BOM makes Excel read accents correctly
            has_labels = any(self.var_labels.values()) or any(self.var_value_labels.values())
            if not has_labels and self.project_path is None:
                self._dirty = False
                self._update_title()
            QMessageBox.information(self, "Saved",
                f"Dataset saved:\n{path}\n\n{len(self.df):,} rows × {len(self.df.columns)} columns."
                + ("\n\nThis format cannot store variable labels and value labels. "
                   "Use File → Save Project to keep them." if has_labels else ""))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save file:\n{str(e)}")

    # ── Projects: data, labels and results in one file ────────────────────────
    RESULT_TABS = {
        'viz_tabs': "Data Visualization", 'desc_tabs': "Descriptives & Crosstabs", 'ia_tabs': "Item Analysis & CVI",
        'corr_tabs': "Correlation", 't_tabs': "Compare Means", 'anova_tabs': "Analysis of Variance",
        'reg_tabs': "Regression", 'med_tabs': "Mediation Analysis", 'catpca_tabs': "Categorical PCA",
        'lca_tabs': "Cluster & Profile Analysis", 'fore_tabs': "Forecasting", 'efa_tabs': "Exploratory Factor Analysis",
        'cfa_tabs': "Confirmatory Factor Analysis", 'sem_out_tabs': "Structural Equation Modeling",
        'sna_tabs': "Network Analysis", 'power_tabs': "Power Analysis", 'bayes_tabs': "Bayesian Analysis",
    }

    @staticmethod
    def _result_html(widget):
        """A result tab as HTML: its text and tables, with every chart embedded as an image."""
        parts = []
        for w in [widget] + widget.findChildren(QWidget):
            if isinstance(w, QTextEdit) and w.isReadOnly():
                parts.append(w.toHtml())
            elif isinstance(w, FigureCanvas):
                buf = io.BytesIO()
                w.figure.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor=w.figure.get_facecolor())
                parts.append(report.image_html(buf.getvalue()))
        if len(parts) == 1:
            return parts[0]
        return "".join(re.sub(r"(?s)^.*?<body[^>]*>|</body>.*$", "", p) for p in parts)

    def _result_sections(self, tab_widget):
        return [(tab_widget.tabText(i), self._result_html(tab_widget.widget(i))) for i in range(tab_widget.count())]

    def _result_ids(self):
        return [id(t.widget(i)) for t in (getattr(self, a, None) for a in self.RESULT_TABS) if t is not None
                for i in range(t.count())]

    def _export_sections(self, sections):
        if not sections:
            return QMessageBox.warning(self, "Export Empty", "No results to export. Run an analysis first.")
        path = self._ask_save_path("Export Results", [("Word Document", ".docx"), ("HTML Document", ".html")])
        if not path:
            return
        try:
            if path.lower().endswith(".docx"):
                report.write_docx(path, sections)
            else:
                report.write_html(path, sections, self.get_apa_css())
            QMessageBox.information(self, "Success", f"Results exported to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not export the results:\n{e}")

    def export_all_results(self):
        """One document with the results of every module."""
        self._export_sections([(f"{label}: {title}", html) for attr, label in self.RESULT_TABS.items()
                               if getattr(self, attr, None) is not None
                               for title, html in self._result_sections(getattr(self, attr))])

    def _update_title(self):
        name = os.path.splitext(os.path.basename(self.project_path))[0] if self.project_path else "PsyStat"
        self.setWindowTitle(f"{name}[*] - {'PsyStat' if self.project_path else 'Statistical Environment'}")
        self.setWindowModified(self._dirty)

    def _mark_dirty(self):
        self._dirty = True
        self._update_title()

    def _has_unsaved_work(self):
        ids = self._result_ids()
        return self._dirty or bool(ids and ids != self._saved_result_ids)

    def _confirm_unsaved(self):
        """Offer to save before work would be lost. False means: stay here."""
        if not self._has_unsaved_work():
            return True
        B = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "Save Your Work?",
            "You have changes or results that are not saved in a project.\n\nSave them before continuing?",
            B.Save | B.Discard | B.Cancel, B.Save)
        if answer == B.Save:
            return self.save_project()
        return answer == B.Discard

    def save_project(self, save_as=False):
        """Save data, labels, results and model syntax to a .psystat file. True when it was saved."""
        path = self.project_path
        if save_as or not path:
            path = self._ask_save_path("Save Project", [("PsyStat Project", ".psystat")], self.project_path or "")
        if not path:
            return False
        try:
            pio.save_project(path, {
                "df": self.df if self.df is not None else pd.DataFrame(),
                "app_version": APP_VERSION,
                "var_labels": self.var_labels, "var_value_labels": self.var_value_labels, "var_scales": self.var_scales,
                "results": {a: self._result_sections(getattr(self, a)) for a in self.RESULT_TABS
                            if getattr(self, a, None) is not None},
                "syntax": {a: getattr(self, a).toPlainText() for a in ("cfa_syntax", "sem_syntax") if hasattr(self, a)},
            })
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save the project:\n{e}")
            return False
        self.project_path = path
        self._dirty = False
        self._saved_result_ids = self._result_ids()
        self._update_title()
        self.statusBar().showMessage(f"Project saved: {path}", 6000)
        return True

    def open_project(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "PsyStat Project (*.psystat)")
        if not path or not self._confirm_unsaved():
            return
        try:
            project = pio.load_project(path)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Could Not Open Project", str(e))
            return
        df = project["df"]
        self.df = df if len(df.columns) else None
        self.var_labels = project.get("var_labels", {})
        self.var_value_labels = project.get("var_value_labels", {})
        self.var_scales = project.get("var_scales", {})
        self.history.clear()
        self.redo_stack.clear()
        self._sync_history_controls()
        self.update_global_dropdowns()
        self.populate_data_tables()
        for attr in self.RESULT_TABS:
            tabs = getattr(self, attr, None)
            if tabs is None:
                continue
            while tabs.count():
                tabs.removeTab(0)
            for title, html in project.get("results", {}).get(attr, []):
                view = QTextEdit()
                view.setReadOnly(True)
                view.setHtml(html)
                tabs.addTab(view, title)
        for attr, text in project.get("syntax", {}).items():
            if attr in ("cfa_syntax", "sem_syntax") and hasattr(self, attr):
                getattr(self, attr).setPlainText(text)
        self.project_path = path
        self._dirty = False
        self._saved_result_ids = self._result_ids()
        self._update_title()
        self.statusBar().showMessage(f"Project opened: {path}", 6000)

    def populate_data_tables(self):
        if self.df is None: return
        
        limit = min(10000, len(self.df))
        self.data_table.blockSignals(True)
        self.data_table.setUpdatesEnabled(False)  # suppress per-cell repaints
        self.data_table.clear()
        self.data_table.setRowCount(limit)
        self.data_table.setColumnCount(len(self.df.columns))
        self.data_table.setHorizontalHeaderLabels(self.df.columns.astype(str))
        # UNIVERSAL BUG FIX — "index N has type 'int' but str is expected"
        # Root cause: pandas nullable extension types (Int8-64, UInt8-64, Float32/64,
        # boolean, string) all use pd.NA as the missing sentinel.  When you call
        # .astype(str) or .astype(str).values on a column containing pd.NA the result
        # depends on the dtype:
        #   • Int64/boolean/Float64 → pd.NA stays as a Python float nan (type float)
        #   • string → pd.NA converts to the literal string "<NA>" (type str, wrong)
        # Either way, QTableWidgetItem(non_str) crashes with the "type int" error.
        # Fix: iterate column-by-column, convert each to plain Python object, then
        # replace every sentinel (None / pd.NA / float-nan) with '' before str().
        # 7.8 ms for 500 rows × 30 cols — negligible vs. the Qt cell-set loop.
        _slice = self.df.iloc[:limit]
        ncols  = len(self.df.columns)
        # Build column-major string array then transpose to row-major for setItem
        col_strs = []
        for _c in _slice.columns:
            as_obj = _slice[_c].astype(object)   # strips all extension-type wrappers
            col_vals = []
            for _v in as_obj:
                if _v is None or _v is pd.NA or (isinstance(_v, float) and _v != _v):
                    col_vals.append('')
                else:
                    col_vals.append(str(_v))
            col_strs.append(col_vals)
        for i in range(limit):
            for j in range(ncols):
                self.data_table.setItem(i, j, QTableWidgetItem(col_strs[j][i]))
        self.data_table.setUpdatesEnabled(True)   # single repaint when done
        self.data_table.blockSignals(False)
        # Resize columns to reasonable widths (cap at 200px)
        for j in range(self.data_table.columnCount()):
            self.data_table.resizeColumnToContents(j)
            if self.data_table.columnWidth(j) > 200:
                self.data_table.setColumnWidth(j, 200)
        self._update_sheet_status()

        self.var_table.blockSignals(True)
        self.var_table.clearContents()
        self.var_table.setColumnCount(6)
        self.var_table.setHorizontalHeaderLabels(["Variable Name", "Variable Label", "Value Labels (e.g., 1=Low)", "Measurement Scale", "Data Type", "Missing Values"])
        
        self.var_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.verticalHeader().setDefaultSectionSize(40)  # FIX: 40px for full combo visibility
        
        self.var_table.setRowCount(len(self.df.columns))

        # Fix 5: one vectorised pass for all missing counts instead of per-column calls
        missing_counts = self.df.isna().sum()

        for i, col in enumerate(self.df.columns):
            self.var_table.setItem(i, 0, QTableWidgetItem(str(col)))
            self.var_table.setItem(i, 1, QTableWidgetItem(self.var_labels.get(col, "")))
            self.var_table.setItem(i, 2, QTableWidgetItem(self.var_value_labels.get(col, "")))
            
            scale_combo = QComboBox()
            scale_combo.addItems(["Nominal", "Ordinal", "Interval", "Ratio"])
            scale_combo.setCurrentText(self.var_scales.get(col, "Interval"))
            scale_combo.currentTextChanged.connect(lambda text, c=col: self.update_scale(c, text))
            # FIX: explicit light-mode style so text is always visible
            scale_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            scale_combo.setAccessibleName(f"Measurement scale of {col}")
            self.var_table.setCellWidget(i, 3, scale_combo)
            
            # Interactive Type Casting Box
            type_combo = QComboBox()
            type_combo.addItems(["Numeric (Float)", "Integer", "String/Text", "Category"])
            current_dtype = str(self.df[col].dtype)
            if 'float' in current_dtype: type_combo.setCurrentText("Numeric (Float)")
            elif 'int' in current_dtype: type_combo.setCurrentText("Integer")
            elif 'category' in current_dtype: type_combo.setCurrentText("Category")
            else: type_combo.setCurrentText("String/Text")
            type_combo.currentTextChanged.connect(lambda text, c=col: self.cast_data_type(c, text))
            type_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            type_combo.setAccessibleName(f"Data type of {col}")
            self.var_table.setCellWidget(i, 4, type_combo)
            
            m_item = QTableWidgetItem(str(missing_counts[col]))  # use pre-computed value
            m_item.setFlags(m_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.var_table.setItem(i, 5, m_item)
            
        self.var_table.setColumnWidth(0, 150)
        self.var_table.setColumnWidth(1, 200)
        self.var_table.setColumnWidth(2, 250) 
        self.var_table.setColumnWidth(3, 180)  # Measurement Scale
        self.var_table.setColumnWidth(4, 150)  # Data Type
        
        self.var_table.blockSignals(False)

    def _refresh_var_table_only(self):
        """Lightweight refresh: rebuild var_table metadata without touching data_table.
        Use this for operations that change row values or row count but do NOT add,
        remove, or rename columns (e.g. recode, reverse score, remove cases, add rows).
        For structural changes (new/deleted/renamed columns) use populate_data_tables().
        """
        if self.df is None:
            return
        self.var_table.blockSignals(True)
        self.var_table.clearContents()
        self.var_table.setColumnCount(6)
        self.var_table.setHorizontalHeaderLabels([
            "Variable Name", "Variable Label",
            "Value Labels (e.g., 1=Low)", "Measurement Scale",
            "Data Type", "Missing Values"
        ])
        self.var_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.verticalHeader().setDefaultSectionSize(36)
        self.var_table.setRowCount(len(self.df.columns))

        missing_counts = self.df.isna().sum()  # one vectorised pass

        for i, col in enumerate(self.df.columns):
            self.var_table.setItem(i, 0, QTableWidgetItem(str(col)))
            self.var_table.setItem(i, 1, QTableWidgetItem(self.var_labels.get(col, "")))
            self.var_table.setItem(i, 2, QTableWidgetItem(self.var_value_labels.get(col, "")))

            scale_combo = QComboBox()
            scale_combo.addItems(["Nominal", "Ordinal", "Interval", "Ratio"])
            scale_combo.setCurrentText(self.var_scales.get(col, "Interval"))
            scale_combo.currentTextChanged.connect(lambda text, c=col: self.update_scale(c, text))
            # FIX: explicit light-mode style so text is always visible
            scale_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            scale_combo.setAccessibleName(f"Measurement scale of {col}")
            self.var_table.setCellWidget(i, 3, scale_combo)

            type_combo = QComboBox()
            type_combo.addItems(["Numeric (Float)", "Integer", "String/Text", "Category"])
            current_dtype = str(self.df[col].dtype)
            if 'float' in current_dtype:       type_combo.setCurrentText("Numeric (Float)")
            elif 'int' in current_dtype:        type_combo.setCurrentText("Integer")
            elif 'category' in current_dtype:   type_combo.setCurrentText("Category")
            else:                               type_combo.setCurrentText("String/Text")
            type_combo.currentTextChanged.connect(lambda text, c=col: self.cast_data_type(c, text))
            type_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            type_combo.setAccessibleName(f"Data type of {col}")
            self.var_table.setCellWidget(i, 4, type_combo)

            m_item = QTableWidgetItem(str(missing_counts[col]))
            m_item.setFlags(m_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.var_table.setItem(i, 5, m_item)

        self.var_table.setColumnWidth(0, 150)
        self.var_table.setColumnWidth(1, 200)
        self.var_table.setColumnWidth(2, 250)
        self.var_table.setColumnWidth(4, 150)
        self.var_table.blockSignals(False)

    def update_scale(self, col, text):
        self.save_state()
        self.var_scales[col] = text

    def cast_data_type(self, col, type_str):
        try:
            self.save_state()
            before = self.df[col]
            if type_str == "Numeric (Float)":
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').astype(float)
            elif type_str == "Integer":
                # 'Int64' allows for missing NA values in integer columns
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').astype('Int64')
            elif type_str == "String/Text":
                self.df[col] = self.df[col].astype(str)
            elif type_str == "Category":
                self.df[col] = self.df[col].astype('category')
                
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Variable '{col}' has been converted to {type_str}."
                                    + self._lost_values_note(before, self.df[col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Could not change type for {col}:\n{str(e)}")

    @staticmethod
    def _lost_values_note(before, after):
        """Warning text when a conversion to numbers turned existing values into missing values ('' when it did not)."""
        lost = int((before.notna() & after.isna()).sum())
        if not lost:
            return ""
        return (f"\n\n⚠ {lost} value(s) are not numbers and are now missing. Press Undo to get them back, or use "
                "Recode to give each text value a number first.")

    def rename_variable(self, row, col):
        if self.df is None: return
        old_name = self.df.columns[row]
        
        if col == 0: 
            new_name = self.var_table.item(row, col).text().strip()
            if new_name and old_name != new_name and new_name not in self.df.columns:
                self.save_state()
                self.df.rename(columns={old_name: new_name}, inplace=True)
                self.var_labels[new_name] = self.var_labels.pop(old_name, "")
                self.var_value_labels[new_name] = self.var_value_labels.pop(old_name, "")
                self.var_scales[new_name] = self.var_scales.pop(old_name, "Interval")
                self.update_global_dropdowns()
                self.populate_data_tables()
        elif col == 1: 
            new_label = self.var_table.item(row, col).text().strip()
            if new_label != self.var_labels.get(old_name, ""):
                self.save_state()
                self.var_labels[old_name] = new_label
        elif col == 2:
            new_val_label = self.var_table.item(row, col).text().strip()
            if new_val_label != self.var_value_labels.get(old_name, ""):
                self.save_state()
                self.var_value_labels[old_name] = new_val_label

    def duplicate_variable(self):
        if self.df is None: return
        orig_col = self.dup_var_combo.currentText()
        new_col = self.dup_new_name.text().strip()
        
        if not orig_col or not new_col: 
            return QMessageBox.warning(self, "Warning", "Please select a variable and provide a new name.")
            
        if new_col in self.df.columns:
            return QMessageBox.warning(self, "Warning", "A variable with this new name already exists.")
            
        try:
            self.save_state()
            # Force conversion to numeric (non-string). Invalid text will be cleanly converted to NaN.
            self.df[new_col] = pd.to_numeric(self.df[orig_col], errors='coerce')
            
            # Carry over labels
            self.var_labels[new_col] = self.var_labels.get(orig_col, "") + " (Copy)"
            self.var_value_labels[new_col] = self.var_value_labels.get(orig_col, "")
            self.var_scales[new_col] = "Interval" if self.df[new_col].nunique() > 5 else "Nominal"
            
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Variable '{orig_col}' was duplicated as '{new_col}' (numeric)."
                                    + self._lost_values_note(self.df[orig_col], self.df[new_col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Could not duplicate variable: {str(e)}")
            
    def run_recode(self):
        if self.df is None: return  # FIX: guard against running without data loaded
        var = self.recode_var_combo.currentText()
        rules_raw = self.recode_rules.text().strip()
        
        if not var or not rules_raw: return
        
        try:
            self.save_state()
            target_col = var
            if self.recode_new_var_chk.isChecked():
                target_col = self.recode_new_name.text().strip()
                if not target_col: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a name for the new recoded variable.")

            # Parse bulk mapping rules
            rules = [r.strip() for r in rules_raw.split(',') if r.strip()]
            mapping = {}
            for r in rules:
                if '=' not in r:
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", f"Invalid rule format: '{r}'. Please use Old=New format (e.g., Male=1, Female=2).")
                old_v, new_v = r.split('=', 1)
                mapping[old_v.strip().strip("'\"")] = new_v.strip().strip("'\"")

            # Safely create the target column if it doesn't exist
            if target_col not in self.df.columns:
                self.df[target_col] = self.df[var].copy()
                
            # Drop categorical restrictions immediately by converting to object
            self.df[target_col] = self.df[target_col].astype(object)
            
            replaced_total = 0
            
            for old_clean, new_clean in mapping.items():
                is_nan_old = old_clean.lower() in ['nan', 'none', 'null', 'na', '']
                is_nan_new = new_clean.lower() in ['nan', 'none', 'null', 'na', '']

                if is_nan_new:
                    new_val = np.nan
                else:
                    try:
                        new_val = float(new_clean) if '.' in new_clean else int(new_clean)
                    except ValueError:
                        new_val = new_clean

                # Vectorized Mask Matching (Highly Robust)
                if is_nan_old:
                    mask = self.df[var].isna()
                else:
                    # Match strings robustly (ignores leading/trailing spaces and case)
                    mask = self.df[var].astype(str).str.strip().str.lower() == old_clean.lower()
                    
                    # Add numeric equivalency if applicable
                    try:
                        num_old = float(old_clean)
                        mask_num = pd.to_numeric(self.df[var], errors='coerce') == num_old
                        mask = mask | mask_num
                    except ValueError:
                        pass

                replaced_count = mask.sum()
                replaced_total += replaced_count
                
                # Apply the new value directly via the mask
                self.df.loc[mask, target_col] = new_val

            if replaced_total == 0:
                self._rollback_state()
                return QMessageBox.warning(self, "No Matches Found", f"Could not find any values matching your rules in '{var}'. Check for typos.")

            # Core Fix: Explicit user control to force numeric conversion
            recoded = self.df[target_col]
            if self.recode_force_num.isChecked():
                self.df[target_col] = pd.to_numeric(self.df[target_col], errors='coerce')
            else:
                try:
                    self.df[target_col] = pd.to_numeric(self.df[target_col])
                except (ValueError, TypeError):
                    pass                         # text labels stay text

            if target_col not in self.var_labels:
                self.var_labels[target_col] = self.var_labels.get(var, "")
                self.var_value_labels[target_col] = self.var_value_labels.get(var, "")

            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Successfully recoded {replaced_total} instance(s) in {target_col}."
                                    + self._lost_values_note(recoded, self.df[target_col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Recoding Failed: {str(e)}")

    def apply_value_labels(self):
        """New text variable holding the value label of each code; codes without a label stay as they are."""
        var = self.recode_var_combo.currentText()
        if self.df is None or not var: return
        labels = pio.recode_labels(self.var_value_labels.get(var, ""))
        if not labels:
            return QMessageBox.warning(self, "No Value Labels",
                f"'{var}' has no value labels. Add them under Variable Info, for example: 1=Female, 2=Male")
        new = f"{var}_label"
        if new in self.df.columns:
            return QMessageBox.warning(self, "Name Exists", f"A variable named '{new}' already exists.")
        self.save_state()
        self.df[new] = [np.nan if pio.is_missing(v) else labels.get(pio.cell_text(v), pio.cell_text(v)) for v in self.df[var]]
        self.var_labels[new] = self.var_labels.get(var, "")
        self.var_value_labels[new] = ""
        self.var_scales[new] = self.var_scales.get(var, "Nominal")
        self.update_global_dropdowns()
        self.populate_data_tables()
        QMessageBox.information(self, "Success", f"Created '{new}'.")

    def compute_score(self, method):
        if self.df is None: return
        selected = [item.text() for item in self.transform_vars.selectedItems()]
        if not selected:
            QMessageBox.warning(self, "No Variables Selected",
                "Please select the variables you want to compute from the list.")
            return
        self.save_state()
        try:
            if method == 'z':
                for col in selected:
                    # FIX: Use transform() so the result preserves the original index
                    # and NaN rows remain NaN instead of causing a length mismatch.
                    x = self.df[col]
                    if not x.std(ddof=1) > 0:
                        self._rollback_state()
                        return QMessageBox.warning(self, "No Variation",
                            f"'{col}' has the same value in every row, so it has no z-scores.")
                    self.df[f"{col}_Z"] = (x - x.mean()) / x.std(ddof=1)
                    self.var_scales[f"{col}_Z"] = "Ratio"
            elif method == 'subtract':
                if len(selected) != 2:
                    self._rollback_state() 
                    return QMessageBox.warning(self, "Warning", "Please select exactly TWO variables to perform a subtraction (Var1 - Var2).")
                
                new_name = self.new_var_name.text().strip()
                if not new_name: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a New Variable Name.")
                
                # Always the order of the variable list, whichever was clicked first
                selected.sort(key=[str(c) for c in self.df.columns].index)
                self.df[new_name] = self.df[selected[0]] - self.df[selected[1]]
                self.statusBar().showMessage(f"{new_name} = {selected[0]} − {selected[1]}", 15000)
                self.var_scales[new_name] = "Interval"
            else:
                new_name = self.new_var_name.text().strip()
                if not new_name: 
                    self._rollback_state()
                    return QMessageBox.warning(self, "Warning", "Please provide a New Variable Name.")
                
                _block = self.df[selected].apply(pd.to_numeric, errors='coerce')
                _k = len(selected)
                _nvalid = _block.notna().sum(axis=1)
                if method == 'sum':
                    # A total is only meaningful when every item was answered; skipping NaN would silently shrink the score.
                    self.df[new_name] = _block.sum(axis=1, min_count=_k).where(_nvalid == _k)
                    _n_na = int((_nvalid < _k).sum())
                    _rule = "all items must be answered"
                elif method == 'mean':
                    # Mean of the available items, requiring at least half of the items (the usual "50% rule", cf. SPSS MEAN.n)
                    _need = int(np.ceil(_k / 2))
                    self.df[new_name] = _block.mean(axis=1).where(_nvalid >= _need)
                    _n_na = int((_nvalid < _need).sum())
                    _rule = f"at least {_need} of {_k} items must be answered"
                if _n_na:
                    QMessageBox.information(self, "Missing items",
                        f"{_n_na} case(s) were set to missing on '{new_name}' because {_rule}.")
                self.var_scales[new_name] = "Interval"
                
            self.update_global_dropdowns()
            self.populate_data_tables()
        except Exception as e: 
            self._rollback_state()
            QMessageBox.critical(self, "Error", str(e))

    def create_interaction(self):
        if self.df is None: return
        v1 = self.inter_var1.currentText()
        v2 = self.inter_var2.currentText()
        if not v1 or not v2: return
        self.save_state()
        try:
            new_name = f"{v1}_x_{v2}"
            self.df[new_name] = self.df[v1] * self.df[v2]
            self.var_scales[new_name] = "Ratio"
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Interaction variable created: {new_name}\n\nTip: for moderation analyses, mean-center the predictors (z-score or subtract the mean) BEFORE creating the product term; this reduces collinearity and makes the main effects interpretable at the average level of the other variable.")
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", str(e))

    def reverse_score(self):
        if self.df is None: return
        selected = [item.text() for item in self.reverse_vars.selectedItems()]
        if not selected:
            QMessageBox.warning(self, "No Variables Selected",
                "Please select the variables to reverse-score from the list.")
            return
        self.save_state()
        for col in selected: 
            new_col = f"{col}_Rev" if self.rev_new_var_chk.isChecked() else col
            self.df[new_col] = (self.scale_max.value() + self.scale_min.value()) - self.df[col]
            self.var_scales[new_col] = self.var_scales.get(col, "Interval")
        self.update_global_dropdowns()
        self.populate_data_tables()
        QMessageBox.information(self, "Success", "Reversed scoring applied successfully.")

    def remove_cases_by_filter(self):
        if self.df is None: return
        col = self.remove_filter_var.currentText()
        op = self.remove_filter_op.currentText()
        val_text = self.remove_filter_val.text().strip()
        if not col: return
        try:
            self.save_state()
            n_before = len(self.df)
            if op == "is missing":
                mask = self.df[col].isna()
            elif op == "contains":
                # regex=False: treat val_text as a literal substring, not a regex pattern.
                # This prevents accidental regex errors (e.g. user enters "[" or "(")
                # and guards against any future .query()/.eval() refactor introducing
                # arbitrary code execution. DO NOT change this to regex=True or .query().
                mask = self.df[col].astype(str).str.contains(val_text, na=False, regex=False)
            else:
                try:
                    num_val = float(val_text)
                    col_s = pd.to_numeric(self.df[col], errors='coerce')
                    ops = {"==": col_s == num_val, "!=": col_s != num_val, ">": col_s > num_val,
                           ">=": col_s >= num_val, "<": col_s < num_val, "<=": col_s <= num_val}
                    mask = ops.get(op, pd.Series([False]*len(self.df)))
                except ValueError:
                    if op == "==": mask = self.df[col].astype(str) == val_text
                    elif op == "!=": mask = self.df[col].astype(str) != val_text
                    else:
                        QMessageBox.warning(self, "Error", f"Operator '{op}' requires a numeric value.")
                        self._rollback_state(); return
            missing_kept = 0
            if op != "is missing":               # a missing value matches no condition, not even "!="
                missing_kept = int(self.df[col].isna().sum())
                mask = mask & self.df[col].notna()
            self.df = self.df[~mask].reset_index(drop=True)
            n_removed = n_before - len(self.df)
            self.update_global_dropdowns()
            self.populate_data_tables()   # refresh grid so deleted rows disappear
            QMessageBox.information(self, "Done", f"Removed {n_removed} case(s). Dataset now has {len(self.df)} rows."
                + (f"\n\n{missing_kept} case(s) with a missing value on '{col}' were kept. "
                   "Use 'is missing' to remove them." if missing_kept else ""))
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); self._rollback_state()

    def remove_cases_by_index(self):
        if self.df is None: return
        idx_text = self.remove_row_indices.text().strip()
        if not idx_text: return
        try:
            self.save_state()
            rows_to_drop = set()
            for part in idx_text.replace(' ', '').split(','):
                if '-' in part:
                    lo, hi = part.split('-', 1)
                    rows_to_drop.update(range(int(lo) - 1, int(hi)))
                else:
                    rows_to_drop.add(int(part) - 1)
            valid_positions = [r for r in rows_to_drop if 0 <= r < len(self.df)]
            n_before = len(self.df)
            # Ensure RangeIndex so 0-based position == pandas position (same
            # contract as delete_selected_rows — see its docstring for rationale).
            if not isinstance(self.df.index, pd.RangeIndex) or list(self.df.index) != list(range(len(self.df))):
                self.df = self.df.reset_index(drop=True)
            # Use .iloc so we select by POSITION, not by label.
            actual_labels = self.df.iloc[list(valid_positions)].index.tolist()
            self.df = self.df.drop(index=actual_labels).reset_index(drop=True)
            n_removed = n_before - len(self.df)
            self.update_global_dropdowns()
            self.populate_data_tables()   # refresh grid so deleted rows disappear
            QMessageBox.information(self, "Done", f"Removed {n_removed} row(s). Dataset now has {len(self.df)} rows.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); self._rollback_state()


    def create_dummy(self):
        if self.df is None: return
        col = self.dummy_var.currentText()
        method = self.dummy_method.currentText()
        if not col: return
        self.save_state()
        try:
            if "One-Hot" in method:
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=False).astype(int)
                if self.df[col].isna().any():    # unknown category: missing on every dummy, not "none of them"
                    dummies = dummies.where(self.df[col].notna())
                for c in dummies.columns:
                    self.df[c] = dummies[c]
                    self.var_scales[c] = "Nominal"
            elif "Median" in method or "Mean" in method:
                numeric_series = pd.to_numeric(self.df[col], errors="coerce")
                if numeric_series.isna().all():
                    self._rollback_state()
                    QMessageBox.warning(self, "Non-Numeric Column",
                        "'" + col + "' contains only text values. "
                        "Use One-Hot Encoding for string variables.")
                    return
                if "Median" in method:
                    new_col = col + "_MedSplit"
                    self.df[new_col] = self._split_at(numeric_series, numeric_series.median())
                else:
                    new_col = col + "_MeanSplit"
                    self.df[new_col] = self._split_at(numeric_series, numeric_series.mean())
                self.var_scales[new_col] = "Nominal"
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", "Dummy variable created for " + col + ".")
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", "Could not create dummy: " + str(e))

    @staticmethod
    def _split_at(values, cut):
        """1 above the cut-off, 0 at or below it, and missing where the value is missing."""
        high = (values > cut).astype(int)
        return high.where(values.notna()) if values.isna().any() else high

    def init_viz_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Data Visualization (Graph Builder):</b> Create robust diagnostic and interaction charts. Select your plot type and variables, and customize the aesthetics to match your preferences.")


        dg = QGroupBox("Data Selection")
        dg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        form = QFormLayout(dg)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        form.setVerticalSpacing(5)
        
        self.viz_type = QComboBox()
        self.viz_type.addItems(["Histogram", "Scatterplot", "Bar Chart", "Line Plot", "Moderation Chart (Interaction)"])
        self.viz_x = QComboBox()
        self.viz_y = QComboBox()
        self.viz_m = QComboBox()
        self.viz_m.setEnabled(False)
        self.enable_drag_drop_combo(self.viz_x)
        self.enable_drag_drop_combo(self.viz_y)
        self.enable_drag_drop_combo(self.viz_m)
        
        self.viz_type.currentTextChanged.connect(lambda t: self.viz_m.setEnabled(t == "Moderation Chart (Interaction)"))
        
        form.addRow("Plot Type:", self.viz_type)
        form.addRow("X-Axis Variable:", self.viz_x)
        form.addRow("Y-Axis (Target Variable):", self.viz_y)
        form.addRow("Moderator (Z) Variable:", self.viz_m)
        cl.addWidget(dg)
        
        ag = QGroupBox("Aesthetics && Design")
        ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        aform = QFormLayout(ag)
        aform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        aform.setVerticalSpacing(5)
        self.viz_palette = QComboBox()
        self.viz_palette.addItems(["Standard", "Pastel", "Seaborn", "Monochrome"])
        self.viz_grid = QCheckBox("Show Gridlines"); self.viz_grid.setChecked(True)
        self.viz_alpha = QSlider(Qt.Orientation.Horizontal)
        self.viz_alpha.setRange(20, 100); self.viz_alpha.setValue(70)
        
        aform.addRow("Color Palette:", self.viz_palette)
        aform.addRow("Gridlines:", self.viz_grid)
        aform.addRow("Transparency:", self.viz_alpha)
        cl.addWidget(ag)
        
        btn_row = QHBoxLayout()
        btn = QPushButton("▶ Generate Graph")
        self._btn_run_viz = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_viz)
        btn_row.addWidget(btn)

        btn_zoom = QPushButton("↗ Pop Out Chart")
        btn_zoom.setStyleSheet("margin-top: 10px; background-color: #374151;")
        btn_zoom.setToolTip("Opens the current chart in a new, larger, resizable window with full zoom/pan/save controls.")
        btn_zoom.clicked.connect(self.pop_out_viz)
        btn_row.addWidget(btn_zoom)

        cl.addLayout(btn_row)
        cl.addStretch()
        
        tab, self.viz_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def pop_out_viz(self):
        """
        Opens the currently displayed chart in a standalone, resizable window with
        matplotlib's full navigation toolbar (pan, zoom-rectangle, home, save).
        Works by finding the FigureCanvasQTAgg inside the current result tab's
        zoomable-chart wrapper, then creating a fresh QDialog that displays the
        same underlying matplotlib Figure at a much larger size.
        """
        if not MATPLOTLIB_AVAILABLE:
            return

        current_widget = self.viz_tabs.currentWidget()
        if current_widget is None:
            QMessageBox.information(self, "No Chart", "Generate a chart first, then click Pop Out.")
            return

        # The zoomable chart wrapper is: QWidget → [NavigationToolbar, FigureCanvasQTAgg]
        # Walk the child widgets to find the canvas.
        canvas_widget = None
        for child in current_widget.findChildren(FigureCanvas):
            canvas_widget = child
            break

        if canvas_widget is None:
            QMessageBox.information(self, "No Chart", "The current tab doesn't contain a zoomable matplotlib chart.")
            return

        fig = canvas_widget.figure

        dlg = QDialog(self)
        dlg.setWindowTitle("Chart — Zoomed View")
        dlg.setWindowFlags(dlg.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        dlg.resize(900, 650)
        dlg.setSizeGripEnabled(True)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(2)

        # Fresh canvas for the pop-out — same figure object, new canvas instance.
        # This is safe because FigureCanvasQTAgg stores a reference to the Figure,
        # not a copy; drawing calls on this canvas render the same figure.
        new_canvas = FigureCanvas(fig)
        new_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        new_canvas.updateGeometry()

        toolbar = NavigationToolbar(new_canvas, dlg)
        toolbar.setIconSize(QSize(20, 20))

        layout.addWidget(toolbar)
        layout.addWidget(new_canvas)

        dlg.show()
        new_canvas.draw()

        # Keep the dialog alive by adding it to the global windows list used elsewhere
        GLOBAL_WINDOWS.add(dlg)
        dlg.finished.connect(lambda: GLOBAL_WINDOWS.remove(dlg) if dlg in GLOBAL_WINDOWS else None)

    def run_viz(self):
        self._lock_run_btn('_btn_run_viz', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_viz', '▶ Generate Graph'))
        if not MATPLOTLIB_AVAILABLE or self.df is None: return
        ptype = self.viz_type.currentText()
        x_var = self.viz_x.currentText()
        y_var = self.viz_y.currentText()
        m_var = self.viz_m.currentText()
        if not x_var: return
        
        try:
            fig = Figure(figsize=(7,5))
            ax = fig.add_subplot(111)
            
            alpha_val = self.viz_alpha.value() / 100.0
            palette_name = self.viz_palette.currentText()
            
            if palette_name == "Standard": colors = ['#334155', '#2196A6', '#E07B3A', '#B85450', '#7B6FA0']
            elif palette_name == "Pastel": colors = ['#A78BFA', '#34D399', '#FBBF24', '#F87171', '#60A5FA']
            elif palette_name == "Seaborn": colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
            else: colors = ['#374151', '#6B7280', '#9CA3AF', '#D1D5DB', '#F3F4F6']

            if self.is_dark_mode:
                fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                ax.title.set_color('white'); ax.tick_params(colors='white')
                main_color = colors[0] if palette_name != "Monochrome" else '#CBD5E1'
            else:
                main_color = colors[0]

            if self.viz_grid.isChecked():
                ax.grid(True, linestyle='--', alpha=0.5, color='#9CA3AF' if not self.is_dark_mode else '#4B5563')

            if ptype == "Histogram":
                data = self.df[x_var].dropna()
                ax.hist(data, bins=20, color=main_color, edgecolor='black', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel("Frequency")
                
            elif ptype == "Scatterplot":
                if not y_var: return
                data = self.df[[x_var, y_var]].dropna()
                ax.scatter(data[x_var], data[y_var], color=main_color, alpha=alpha_val)
                self.plot_smooth_fit(ax, data[x_var], data[y_var], '#B85450')
                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                
            elif ptype == "Bar Chart":
                data = self.df[x_var].value_counts()
                ax.bar(data.index.astype(str), data.values, color=main_color, edgecolor='black', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel("Count")
                
            elif ptype == "Line Plot":
                if not y_var: return
                data = self.df[[x_var, y_var]].dropna()
                if pd.api.types.is_numeric_dtype(data[x_var]):
                    data = data.sort_values(x_var, kind='stable')     # a line must run left to right (row order would zig-zag back and forth)
                ax.plot(data[x_var], data[y_var], color=main_color, marker='o', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                
            elif ptype == "Moderation Chart (Interaction)":
                if not y_var or not m_var:
                    raise ValueError("Moderation Charts require X, Y, and a Moderator (Z) variable.")
                data = self.df[[x_var, y_var, m_var]].dropna()
                _cont_mod = (pd.api.types.is_numeric_dtype(data[m_var]) and data[m_var].nunique() > 5
                             and pd.api.types.is_numeric_dtype(data[x_var]))
                if _cont_mod:
                    # Model-based simple-slopes plot: y = b0 + b1 x + b2 m + b3 x*m, lines at M - 1SD, M, M + 1SD (Aiken & West, 1991)
                    import statsmodels.api as _sm
                    xv, yv, mv = (data[c].astype(float).to_numpy() for c in (x_var, y_var, m_var))
                    Xd = np.column_stack([np.ones(len(xv)), xv, mv, xv * mv])
                    fitm = _sm.OLS(yv, Xd).fit()
                    beta, V, dfr = fitm.params, np.asarray(fitm.cov_params()), fitm.df_resid
                    tcrit = stats.t.ppf(0.975, dfr)
                    ax.scatter(xv, yv, color='#9CA3AF', alpha=min(alpha_val, 0.5), s=14, zorder=1)
                    xl = np.linspace(xv.min(), xv.max(), 100)
                    _p_int = float(fitm.pvalues[3])
                    for i, (lab, mval) in enumerate([("-1 SD", mv.mean() - mv.std(ddof=1)), ("Mean", mv.mean()), ("+1 SD", mv.mean() + mv.std(ddof=1))]):
                        c = colors[i % len(colors)]
                        X0 = np.column_stack([np.ones_like(xl), xl, np.full_like(xl, mval), xl * mval])
                        yl = X0 @ beta
                        se = np.sqrt(np.einsum('ij,jk,ik->i', X0, V, X0))
                        ss = beta[1] + beta[3] * mval
                        sse = float(np.sqrt(V[1, 1] + 2 * mval * V[1, 3] + mval ** 2 * V[3, 3]))
                        ps = 2 * stats.t.sf(abs(ss / sse), dfr)
                        ax.plot(xl, yl, color=c, linewidth=2.5, label=f"{m_var} {lab}: slope = {ss:.2f} ({'p < .001' if ps < .001 else 'p = ' + f'{ps:.3f}'.lstrip('0')})", zorder=3)
                        ax.fill_between(xl, yl - tcrit * se, yl + tcrit * se, color=c, alpha=0.15, zorder=2)
                    ax.text(0.02, 0.02, f"Interaction (x\u00d7m): b = {beta[3]:.3f}, " + ("p < .001" if _p_int < .001 else "p = " + f"{_p_int:.3f}".lstrip('0')),
                            transform=ax.transAxes, fontsize=9, color='white' if self.is_dark_mode else 'black',
                            bbox=dict(boxstyle='round', facecolor='#374151' if self.is_dark_mode else 'white', alpha=0.8))
                else:
                    data['Mod_Cat'] = data[m_var].astype(str)
                    x_is_numeric = pd.api.types.is_numeric_dtype(data[x_var])
                    if not x_is_numeric:
                        data['X_Numeric'] = data[x_var].astype('category').cat.codes
                        plot_x = 'X_Numeric'
                        _lv = list(data[x_var].astype('category').cat.categories)
                        ax.set_xticks(range(len(_lv)))
                        ax.set_xticklabels(_lv)
                    else:
                        plot_x = x_var
                    for i, cat in enumerate(sorted(data['Mod_Cat'].unique())):
                        subset = data[data['Mod_Cat'] == cat]
                        c = colors[i % len(colors)]
                        ax.scatter(subset[plot_x], subset[y_var], label=f"{m_var}: {cat}", color=c, alpha=alpha_val)
                        if len(subset) > 2:
                            self.plot_smooth_fit(ax, subset[plot_x], subset[y_var], c)

                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')

            title_str = f"{ptype} of {x_var}"
            if y_var and ptype not in ["Histogram", "Bar Chart"]: title_str += f" and {y_var}"
            if ptype == "Moderation Chart (Interaction)": title_str += f" moderated by {m_var}"
            import textwrap as _tw
            if ptype == "Moderation Chart (Interaction)":
                title_str = f"Moderation Chart: {x_var} \u2192 {y_var}\nmoderated by {m_var}"      # explicit two-line title
            elif len(title_str) > 55:
                title_str = "\n".join(_tw.wrap(title_str, 55))
            ax.set_title(title_str, fontweight='bold', pad=10)

            fig.tight_layout(pad=1.5)
            chart = self.make_zoomable_chart(fig)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.viz_tabs.addTab(chart, f"Graph ({timestamp})")
            self.viz_tabs.setCurrentIndex(self.viz_tabs.count() - 1)

            # ── Interpretation panel for visualization ────────────────────────
            interp_map = {
                "Histogram": (
                    "A histogram displays the frequency distribution of a single continuous variable. "
                    "The x-axis shows value ranges (bins) and the y-axis shows the count or density of observations in each bin. "
                    "<b>What to look for:</b> Approximately bell-shaped curves suggest normality. "
                    "Strong skewness (tail extends to the right = positive; left = negative) may violate normality assumptions. "
                    "Bimodal distributions (two peaks) may suggest the sample contains two distinct subgroups."
                ),
                "Box Plot": (
                    "A box plot (box-and-whisker plot) summarises the distribution of a variable. "
                    "The box spans the interquartile range (IQR = Q3 − Q1, the middle 50% of data). "
                    "The horizontal line inside the box is the <b>median</b>. "
                    "Whiskers extend to 1.5 × IQR beyond the box edges. Points beyond the whiskers are potential <b>outliers</b>. "
                    "<b>What to look for:</b> Asymmetric boxes indicate skewness. Widely spaced boxes across groups suggest group differences. "
                    "Many outlier points may warrant investigation before parametric testing."
                ),
                "Scatter Plot": (
                    "A scatter plot displays the relationship between two continuous variables. Each dot is one observation. "
                    "<b>What to look for:</b> A linear trend (upward = positive correlation; downward = negative) supports a Pearson correlation. "
                    "Curved patterns suggest a non-linear relationship. Clusters may indicate subgroup differences. "
                    "Isolated points far from the main cloud are potential influential outliers (verify with Cook's Distance in regression)."
                ),
                "Bar Chart": (
                    "A bar chart displays the mean (or count) of a variable across categories. "
                    "Error bars (if shown) represent ±1 SE or 95% confidence intervals. "
                    "<b>What to look for:</b> Non-overlapping confidence intervals across bars suggest group means differ significantly. "
                    "Overlapping error bars do not guarantee non-significance — run a formal test (t-test, ANOVA) to confirm."
                ),
                "Violin Plot": (
                    "A violin plot combines a box plot with a kernel density estimate, showing the full distribution shape for each group. "
                    "Wider sections indicate more observations at that value. The inner box shows the IQR and median. "
                    "<b>What to look for:</b> Differently shaped violins across groups suggest distributional differences beyond the mean. "
                    "Bimodal shapes within a group may indicate hidden subgroups."
                ),
                "Raincloud Plot": (
                    "A raincloud plot combines raw data points (the 'rain'), a violin/density estimate (the 'cloud'), "
                    "and a box plot summary. This is the most transparent visualization recommended by APA for group comparisons "
                    "(Allen et al., 2019). "
                    "<b>What to look for:</b> The raw points reveal sample size and outliers. "
                    "The density shape shows distributional form. The box summarises central tendency and spread."
                ),
                "Line Chart": (
                    "A line chart connects data points in sequence (typically over time or ordered conditions). "
                    "<b>What to look for:</b> Upward/downward trends over time suggest growth or decline. "
                    "Sharp discontinuities may indicate events or interventions. "
                    "Parallel lines for different groups suggest no interaction; non-parallel (crossing) lines suggest a Group × Time interaction."
                ),
                "Correlation Heatmap": (
                    "A correlation heatmap displays the matrix of pairwise Pearson (or Spearman) correlations between variables. "
                    "Colour intensity represents correlation strength; red/warm = positive, blue/cool = negative. "
                    "<b>Interpretation guidelines (Cohen, 1988):</b> |r| = .10 = small, .30 = medium, .50 = large. "
                    "<b>What to look for:</b> Clusters of highly correlated variables may indicate a common latent factor (relevant for EFA/PCA). "
                    "Very high correlations (|r| > .85) between predictors in regression may indicate multicollinearity."
                ),
                "Moderation Chart (Interaction)": (
                    "A moderation (interaction) chart plots the relationship between X and Y at different levels of a moderator (M). "
                    "Lines represent the conditional effect of X on Y for each level of M (typically: −1 SD, mean, +1 SD). "
                    "<b>What to look for:</b> Non-parallel (fan-shaped or crossing) lines indicate a significant X × M interaction — "
                    "the effect of X on Y depends on the level of M. Parallel lines suggest no meaningful moderation."
                ),
            }
            guide_text = interp_map.get(ptype,
                f"This {ptype} visualises the distribution or relationship of the selected variables. "
                "Use the chart to inspect patterns, outliers, and distributional assumptions before running inferential tests. "
                "Click 'Save 300 DPI' to export a publication-ready figure.")
            interp_html = (
                self.get_apa_css() + self.apa_banner() +
                f"<h2>How to Read This Chart — {ptype}</h2>"
                f"<div class='interpret' style='font-size:14px;line-height:1.8;'>{guide_text}</div>"
                "<br>"
                "<div class='interpret'><i>Note.</i> <b>Publication tips:</b> "
                "Click <b>Save 300 DPI</b> to export the figure at journal-standard resolution (300 DPI PNG or TIFF). "
                "For APA 7th edition: figures should have a brief title above (<i>Figure N. Description.</i>) "
                "and a legend below if colours encode group membership. "
                "Avoid unnecessary gridlines, 3D effects, and chartjunk (Tufte, 2001).</div>"
            )
            tv_interp = QTextEdit(); tv_interp.setReadOnly(True); tv_interp.setHtml(interp_html)
            self.viz_tabs.addTab(tv_interp, f"Chart Guide ({timestamp})")
        except Exception as e:
            self.viz_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 2: DESCRIPTIVES & CROSSTABS
    # ==========================================
    def init_descriptives_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Descriptives & Crosstabs:</b> Use this to get an overview of your data (Means, Standard Deviations, Normality). Crosstabs allow you to see the breakdown of two categorical variables and test if they are dependent using Chi-Square.")


        dg = QGroupBox("Descriptive Statistics")
        dg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        dgl = QVBoxLayout(dg)
        dgl.setSpacing(5)
        
        self.desc_list = QListWidget()
        self.desc_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.desc_list.setMinimumHeight(120)
        self.setup_list_selection(dgl, "Variables to Analyze:", self.desc_list, "Descriptives")
        
        self.chk_desc = QCheckBox("Generate Descriptives (Mean, SD, etc.)"); self.chk_desc.setChecked(True)
        self.chk_freq = QCheckBox("Generate Frequencies")
        dgl.addWidget(self.chk_desc); dgl.addWidget(self.chk_freq)
        
        btn = QPushButton("▶ Run Selected Analysis")
        self._btn_run_desc = btn
        btn.clicked.connect(self.run_descriptives)
        dgl.addWidget(btn)
        cl.addWidget(dg)
        
        cg = QGroupBox("Crosstabs (Contingency Table)")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)
        
        self.xtab_v1 = QListWidget()
        self.xtab_v1.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.xtab_v1.setMinimumHeight(80)
        self.setup_list_selection(cgl, "Row Variables:", self.xtab_v1, "Row Variables")
        
        self.xtab_v2 = QListWidget()
        self.xtab_v2.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.xtab_v2.setMinimumHeight(80)
        self.setup_list_selection(cgl, "Column Variables:", self.xtab_v2, "Column Variables")
        
        opts = QHBoxLayout()
        self.chk_xtab_row = QCheckBox("Row Percentages")
        self.chk_xtab_col = QCheckBox("Column Percentages")
        self.chk_xtab_tot = QCheckBox("Total Percentages")
        self.chk_xtab_chi = QCheckBox("Chi-Square Test")
        self.chk_xtab_chi.setChecked(True)
        
        opts.addWidget(self.chk_xtab_row); opts.addWidget(self.chk_xtab_col)
        opts.addWidget(self.chk_xtab_tot); opts.addWidget(self.chk_xtab_chi)
        cgl.addLayout(opts)
        
        btn_xtab = QPushButton("▶ Run Crosstab")
        self._btn_run_xtab = btn_xtab
        btn_xtab.clicked.connect(self.run_crosstab)
        cgl.addWidget(btn_xtab)
        cl.addWidget(cg)


        tab, self.desc_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_descriptives(self):
        self._lock_run_btn('_btn_run_desc', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_desc', '▶ Run Selected Analysis'))
        if self.df is None: return
        selected = [item.text() for item in self.desc_list.selectedItems()]
        # If nothing explicitly selected, use ALL variables (natural default)
        if not selected:
            selected = [self.desc_list.item(i).text() for i in range(self.desc_list.count())]
        if not selected:
            QMessageBox.warning(self, "No Variables", "Please load a dataset first.")
            return

        numeric_cols = [c for c in selected if pd.api.types.is_numeric_dtype(self.df[c])]
        nonnumeric_cols = [c for c in selected if c not in numeric_cols]

        out = self.get_apa_css() + self.apa_banner()

        if self.chk_desc.isChecked():
            if numeric_cols:
                # FIX: Use per-variable valid N instead of listwise deletion.
                # The old code did self.df[numeric_cols].dropna() which dropped ANY
                # row that had a missing value in ANY of the selected variables.
                # With 15 variables, a participant missing on 1 variable was excluded
                # from the descriptives of all 14 others — inflating N loss and
                # producing means/SDs that represent the complete-case subset only.
                # Fix: each statistic is now computed on that variable's own non-missing
                # values (pairwise valid N), matching SPSS and JASP behaviour.
                _n_listwise = len(self.df[numeric_cols].dropna())
                out += self.build_missing_data_note(self.df, numeric_cols, _n_listwise)
                out += "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Variable</th><th>N (valid)</th><th>Mean</th><th>95% CI [LL, UL]</th><th>Median</th><th>SD</th><th>SE</th><th>Min</th><th>Max</th><th>Skewness</th><th>Kurtosis</th><th>Shapiro-Wilk W</th><th>p (normality)</th><th>K-S (Lilliefors) D</th><th>p (K-S)</th></tr>"
                desc_apa_payloads = []
                for col in numeric_cols:
                    d = self.df[col].dropna()   # per-variable valid cases only
                    sk, ku = stats.skew(d, bias=False), stats.kurtosis(d, bias=False)
                    sk_c = "inherit" if abs(sk) <= 2 else "#B85450"
                    ku_c = "inherit" if abs(ku) <= 7 else "#B85450"
                    n = len(d); se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                    t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                    ci_lo = d.mean() - t_crit * se; ci_hi = d.mean() + t_crit * se
                    shapiro_w_val, shapiro_p = np.nan, None
                    # SPEED: Shapiro-Wilk is valid only for N ≤ 5000 (Royston, 1995)
                    # and is unreliable for N > 2000 (flags trivial deviations).
                    # Skip entirely for N > 5000 to save computation time.
                    if 3 <= len(d) <= 5000:
                        try:
                            shapiro_w_val, shapiro_p = stats.shapiro(d)
                        except Exception:
                            shapiro_w_val, shapiro_p = np.nan, None
                    # Shapiro-Wilk column — green = normal, red = non-normal
                    if shapiro_p is not None and not np.isnan(shapiro_p):
                        sw_col  = "#334155" if shapiro_p > 0.05 else "#B85450"
                        sw_icon = "✅" if shapiro_p > 0.05 else "⚠"
                        sw_str  = self.fmt(shapiro_w_val)
                        sp_str  = f"<span style='color:{sw_col};font-weight:bold;'>{sw_icon} {self.fmt(shapiro_p, True)}</span>"
                    else:
                        sw_str = "—"
                        sp_str = "<span style='color:#9CA3AF;font-size:11px;'>N/A</span>"
                    # Lilliefors-corrected K-S test (matches SPSS Explore output)
                    ks_d_str, ks_p_str = "—", "<span style='color:#9CA3AF;font-size:11px;'>N/A</span>"
                    try:
                        _ks_d, _ks_p = _lilliefors_norm(d)
                        _ks_col = "#334155" if _ks_p > 0.05 else "#B85450"
                        _ks_icon = "✅" if _ks_p > 0.05 else "⚠"
                        ks_d_str  = self.fmt(_ks_d)
                        ks_p_str  = f"<span style='color:{_ks_col};font-weight:bold;'>{_ks_icon} {self.fmt(_ks_p, True)}</span>"
                    except Exception:
                        pass
                    out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                            f"<td>{n}</td>"
                            f"<td>{self.fmt(d.mean())}</td>"
                            f"<td>[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]</td>"
                            f"<td>{self.fmt(d.median())}</td>"
                            f"<td>{self.fmt(d.std())}</td>"
                            f"<td>{self.fmt(se)}</td>"
                            f"<td>{self.fmt(d.min())}</td>"
                            f"<td>{self.fmt(d.max())}</td>"
                            f"<td style='color:{sk_c}'>{self.fmt(sk)}</td>"
                            f"<td style='color:{ku_c}'>{self.fmt(ku)}</td>"
                            f"<td>{sw_str}</td>"
                            f"<td>{sp_str}</td>"
                            f"<td>{ks_d_str}</td>"
                            f"<td>{ks_p_str}</td></tr>")
                    desc_apa_payloads.append({"var": col, "n": len(d), "mean": d.mean(), "sd": d.std(), "shapiro_p": shapiro_p})
                out += "</table><div class='interpret'><i>Note.</i> <b>Normality Guidelines (Kim, 2013):</b><br>For psychometric evaluation, an absolute Skewness value &lt; 2 and Kurtosis &lt; 7 suggest that departure from normality is not severe enough to distort parametric tests.</div>"

                for payload in desc_apa_payloads:
                    out += self.build_apa_writeup("Descriptives", payload)

            if nonnumeric_cols:
                out += (
                    f"<p style='color:#6B7280; font-size:13px;'><i>Mean/SD/Skewness/Kurtosis were not computed for "
                    f"{', '.join(nonnumeric_cols)} (not numeric). Use Frequencies below for these variables, or "
                    f"Crosstabs to cross-tabulate them against another variable.</i></p>"
                )

        if self.chk_freq.isChecked():
            out += "<h2>Frequency Tables</h2>"
            for col in selected:
                d = self.df[col].dropna()
                vc = d.value_counts()
                # BUGFIX: sort_index() raises TypeError when the index contains
                # mixed types (e.g. both int and str values in the same column).
                # Cast the index to str first so comparison always works.
                try:
                    counts = vc.sort_index()
                except TypeError:
                    counts = vc.reindex(sorted(vc.index, key=lambda x: str(x)))
                percs = (counts / len(d) * 100).round(2) if len(d) > 0 else counts
                out += f"<h3>{col}</h3><table class='apa'><tr><th>Value</th><th>Count</th><th>Percent (%)</th></tr>"
                for val, cnt in counts.items():
                    pct = percs.get(val, percs[val]) if hasattr(percs, 'get') else percs[val]
                    out += f"<tr><td>{val}</td><td>{cnt}</td><td>{pct}%</td></tr>"
                out += "</table>"
                
        if not self.chk_desc.isChecked() and not self.chk_freq.isChecked(): return
        
        tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.desc_tabs.addTab(tv, f"Descriptives ({timestamp})")
        self.desc_tabs.setCurrentIndex(self.desc_tabs.count() - 1)

    def run_crosstab(self):
        self._lock_run_btn('_btn_run_xtab', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_xtab', '▶ Run Crosstab'))
        if self.df is None: return
        rows = [item.text() for item in self.xtab_v1.selectedItems()]
        cols = [item.text() for item in self.xtab_v2.selectedItems()]
        if not rows or not cols: return
        
        out = self.get_apa_css() + self.apa_banner() + f"<h2>Crosstabs Analysis</h2>"
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        for v1 in rows:
            for v2 in cols:
                if v1 == v2: continue
                
                data = self.df[[v1, v2]].dropna()
                if data.empty: continue
                
                out += f"<h3>Crosstab: {v1} (Row) by {v2} (Column)</h3>"
                xtab_cnt = pd.crosstab(data[v1], data[v2], margins=True, margins_name="Total")
                
                out += "<table class='apa'><tr><th></th>"
                for col in xtab_cnt.columns: out += f"<th>{col}</th>"
                out += "</tr>"
                
                for idx in xtab_cnt.index:
                    out += f"<tr><td style='text-align:left; font-weight:bold;'>{idx}</td>"
                    for col in xtab_cnt.columns:
                        count_val = xtab_cnt.loc[idx, col]
                        cell_text = f"{count_val}"
                        
                        if self.chk_xtab_row.isChecked() and xtab_cnt.loc[idx, 'Total'] > 0:
                            pct = (count_val / xtab_cnt.loc[idx, 'Total']) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Row)</span>"
                        if self.chk_xtab_col.isChecked() and xtab_cnt.loc['Total', col] > 0:
                            pct = (count_val / xtab_cnt.loc['Total', col]) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Col)</span>"
                        if self.chk_xtab_tot.isChecked() and xtab_cnt.loc['Total', 'Total'] > 0:
                            pct = (count_val / xtab_cnt.loc['Total', 'Total']) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Tot)</span>"
                            
                        out += f"<td>{cell_text}</td>"
                    out += "</tr>"
                out += "</table>"
                
                if self.chk_xtab_chi.isChecked():
                    xtab_no_margins = pd.crosstab(data[v1], data[v2])
                    try:
                        chi2, p, dof, ex = stats.chi2_contingency(xtab_no_margins, correction=False)   # Pearson (uncorrected), as R chisq.test(correct = FALSE)
                        n_total = xtab_no_margins.values.sum()
                        # Cramer's V effect size
                        min_dim = min(xtab_no_margins.shape) - 1
                        cramers_v = np.sqrt(chi2 / (n_total * min_dim)) if (n_total * min_dim) > 0 else np.nan
                        # Expected cell count warning (< 5 in > 20% of cells)
                        n_cells = ex.size
                        n_low = (ex < 5).sum()
                        pct_low = n_low / n_cells * 100
                        out += f"<h4>Chi-Square Test of Independence</h4>"
                        out += f"<table class='apa'><tr><th>Statistic</th><th>Value</th><th>df</th><th>p-value</th><th>Cramér's V</th></tr>"
                        p_str = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        _pf = lambda pv: (f"<span class='sig'>{self.fmt(pv, True)}</span>" if pv < 0.05 else self.fmt(pv, True))
                        _vlab = "Phi (= V)" if xtab_no_margins.shape == (2, 2) else "Cramér's V"
                        out += f"<tr><td>Pearson Chi-Square (N = {int(n_total)})</td><td>{self.fmt(chi2)}</td><td>{dof}</td><td>{p_str}</td><td>{self.fmt(cramers_v)}</td></tr>"
                        try:
                            _g, _gp, _gd, _ = stats.chi2_contingency(xtab_no_margins, correction=False, lambda_="log-likelihood")
                            out += f"<tr><td>Likelihood Ratio (G&sup2;)</td><td>{self.fmt(_g)}</td><td>{_gd}</td><td>{_pf(_gp)}</td><td>—</td></tr>"
                        except Exception:
                            pass
                        if xtab_no_margins.shape == (2, 2):
                            _yc, _yp, _yd, _ = stats.chi2_contingency(xtab_no_margins, correction=True)
                            out += f"<tr><td>Continuity Correction (Yates)</td><td>{self.fmt(_yc)}</td><td>{_yd}</td><td>{_pf(_yp)}</td><td>—</td></tr>"
                            _or, _fp = stats.fisher_exact(xtab_no_margins.values)
                            out += f"<tr><td>Fisher's Exact Test (two-sided)</td><td>OR = {self.fmt(_or)}</td><td>—</td><td>{_pf(_fp)}</td><td>—</td></tr>"
                        out += f"</table><div style='font-size:12px;color:#6B7280;'>Effect size: {_vlab} computed from the uncorrected Pearson &chi;&sup2; (R: <code>chisq.test(correct = FALSE)</code>; <code>fisher.test</code> for the exact p-value; OR is the sample odds ratio).</div>"
                        # ENHANCEMENT: Flag expected cell count violations (Cohen, 1988; Cochran, 1954 rule)
                        if pct_low > 20:
                            out += (f"<div style='background:#FEF9F0; border-left:2px solid #C89A4A; padding:8px 12px; "
                                    f"margin:8px 0; font-size:13px;'>"
                                    f"⚠ <b>Expected Cell Count Assumption Violated:</b> {n_low} of {n_cells} cells ({pct_low:.0f}%) "
                                    f"have expected counts &lt; 5 (Cochran, 1954 rule: ≤ 20% allowed). "
                                    f"The chi-square result may be unreliable. Consider: collapsing categories, "
                                    f"using Fisher's Exact Test (for 2×2 tables), or collecting more data.</div>")
                        elif n_low > 0:
                            out += (f"<div style='background:#EFF3F8; border-left:2px solid #334155; padding:6px 12px; "
                                    f"margin:8px 0; font-size:13px;'>"
                                    f"ℹ {n_low} cell(s) with expected count &lt; 5 ({pct_low:.0f}% of cells) — within the "
                                    f"acceptable range (≤ 20%). Chi-square results are generally trustworthy.</div>")
                    except Exception as e:
                        out += f"<p class='warn'>Chi-Square test could not be computed: {str(e)}</p>"
                out += "<hr>"
                
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation:</b> A significant Pearson Chi-Square (p &lt; .05) indicates that the row and column categorical variables are dependent.</div>"

        tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
        self.desc_tabs.addTab(tv, f"Crosstabs ({timestamp})")
        self.desc_tabs.setCurrentIndex(self.desc_tabs.count() - 1)


    # ==========================================
    # MODULE 2.5: ITEM ANALYSIS & CVI
    # ==========================================
    def init_item_analysis_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Item Analysis & CVI:</b> Evaluate psychometric properties of survey items. Computes Item Difficulty (Mean), Item Discrimination (Item-Rest Correlation), and Alternate Weight (Alpha if Item Deleted).")


        ig = QGroupBox("Classical Item Analysis")
        ig.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        igl = QVBoxLayout(ig)
        
        self.item_vars = QListWidget(); self.item_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.item_vars.setMinimumHeight(120)
        self.setup_list_selection(igl, "Select Items to Analyze (text answers need a scoring key):", self.item_vars, "Item Analysis")
        
        ik_vbox = QVBoxLayout()
        ik_vbox.addSpacing(10) 
        lbl_key = QLabel("<b>Scoring Key (Optional):</b><br>One correct answer for all items (e.g., <b>1</b>), or one per item in list order, "
                         "separated by commas (e.g., <b>A, C, B, D</b>).<br>Matches are scored 1 (correct), other answers 0 (incorrect).")
        lbl_key.setWordWrap(True)
        lbl_key.setMinimumWidth(10) # Fluid Layout Trick
        ik_vbox.addWidget(lbl_key)
        
        self.item_key_input = QLineEdit()
        self.item_key_input.setPlaceholderText("Leave blank to use raw scores")
        self.item_key_input.setMaximumWidth(250) 
        ik_vbox.addWidget(self.item_key_input)
        
        igl.addLayout(ik_vbox)

        btn_ia = QPushButton("▶ Run Item Analysis")
        self._btn_run_ia = btn_ia
        btn_ia.clicked.connect(self.run_item_analysis)
        igl.addWidget(btn_ia)
        cl.addWidget(ig)
        
        cg = QGroupBox("Content Validity Index (I-CVI) Calculator")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        
        self.item_cvi_vars = QListWidget(); self.item_cvi_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.item_cvi_vars.setMinimumHeight(120)
        self.setup_list_selection(cgl, "Select Expert Rating Columns:", self.item_cvi_vars, "I-CVI Raters")
        
        self.cvi_thresh = QDoubleSpinBox(); self.cvi_thresh.setRange(0.01, 10.0); self.cvi_thresh.setValue(2.5)
        ch = QFormLayout()
        ch.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.cvi_thresh.setToolTip(
            "A rating counts as 'Relevant' when it is GREATER than this value.\n"
            "4-point relevance scale (1-4): use 2.5, so that ratings of 3 and 4 count as relevant.\n"
            "Binary coding (0 = not relevant, 1 = relevant): use 0.5.")
        ch.addRow("Rating counts as 'Relevant' if greater than (4-point scale: 2.5 = ratings 3 and 4; 0/1 coding: 0.5 - detected automatically):", self.cvi_thresh)
        cgl.addLayout(ch)
        btn_cvi = QPushButton("▶ Calculate I-CVI")
        self._btn_run_cvi = btn_cvi
        btn_cvi.clicked.connect(self.run_cvi)
        cgl.addWidget(btn_cvi)
        cl.addWidget(cg)

        tab, self.ia_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_item_analysis(self):
        if self.df is None: return
        selected = [item.text() for item in self.item_vars.selectedItems()]
        self._lock_run_btn('_btn_run_ia', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_ia', '▶ Run Item Analysis'))
        if not selected:
            selected = [c for c in map(str, self.df.columns) if pd.api.types.is_numeric_dtype(self.df[c])]
        if len(selected) < 2: return
        
        try:
            raw_data = self.df[selected].dropna()
            key_str = self.item_key_input.text().strip()
            if not key_str:
                text_items = [c for c in selected if not pd.api.types.is_numeric_dtype(raw_data[c])]
                if text_items:
                    raise ValueError(f"{', '.join(text_items)} contain(s) text answers. Enter a scoring key, or remove the item(s) from the selection.")
            _assert_variation(raw_data, [] if key_str else selected, min_n=3, what='the item analysis')
            
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Item Analysis Statistics</h2>"
            out += self.build_missing_data_note(self.df, selected, len(raw_data))
            
            if key_str:
                keys = [k.strip() for k in key_str.split(",")]
                if len(keys) == 1:
                    keys = keys * len(selected)
                if len(keys) != len(selected):
                    raise ValueError(f"The scoring key has {len(keys)} answers, but {len(selected)} items are selected. "
                                     "Enter one answer for all items, or one per item.")
                data = pd.DataFrame({c: _score_answers(raw_data[c], k) for c, k in zip(selected, keys)}, index=raw_data.index)
                if data.sum(axis=1).nunique() < 2:
                    raise ValueError("Every respondent has the same total score with this key. Check that the key matches the answers in the data.")
                out += ("<p><b>Scoring key applied</b> (1 = correct, 0 = incorrect): "
                        + ", ".join(f"{c} = <b>{k}</b>" for c, k in zip(selected, keys)) + ".</p>")
            else:
                data = raw_data
                
            total_score = data.sum(axis=1)
            overall_alpha = calc_cronbach_alpha(data)
            overall_omega, omega_loadings = calc_mcdonalds_omega(data)
            # omega_loadings is now either a pd.Series (success) or a str (failure reason)
            _omega_fail_reason = omega_loadings if isinstance(omega_loadings, str) else None
            if _omega_fail_reason: omega_loadings = None
            
            out += "<div style='display:flex; gap:20px; margin:14px 0;'>"
            out += f"<div style='flex:1; background:#EFF3F8; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>"
            out += f"<div style='font-size:13px; color:#1E293B; font-weight:bold;'>CRONBACH'S α</div>"
            out += f"<div style='font-size:30px; font-weight:900; color:#1E293B;'>{self.fmt(overall_alpha)}</div>"
            try:   # Feldt (1965) 95% confidence interval for alpha, as psych::alpha / Feldt CI
                _nn, _kk = len(data), data.shape[1]
                _a = float(overall_alpha)
                _lo = 1 - (1 - _a) * stats.f.ppf(0.975, _nn - 1, (_nn - 1) * (_kk - 1))
                _hi = 1 - (1 - _a) * stats.f.ppf(0.025, _nn - 1, (_nn - 1) * (_kk - 1))
                out += f"<div style='font-size:12px; color:#475569;'>95% CI [{self.fmt(_lo)}, {self.fmt(_hi)}] (Feldt)</div>"
            except Exception:
                pass
            out += "</div>"
            # Spearman-Brown corrected split-half (odd/even split)
            try:
                _n_items = len(selected)
                if _n_items >= 2:
                    _odd_items  = [selected[i] for i in range(0, _n_items, 2)]
                    _even_items = [selected[i] for i in range(1, _n_items, 2)]
                    _odd_scores  = data[_odd_items].sum(axis=1)
                    _even_scores = data[_even_items].sum(axis=1)
                    _r_half, _ = stats.pearsonr(_odd_scores, _even_scores)
                    _sb = (2 * _r_half) / (1 + _r_half)
                    _sb_col = "#047857" if _sb >= 0.70 else ("#B45309" if _sb >= 0.60 else "#B91C1C")
                    out += (f"<div style='margin-top:10px; padding:8px 12px; background:#F0FDF4; "
                            f"border-left:4px solid #059669; border-radius:4px; font-size:13px;'>"
                            f"<b>Split-Half Reliability (Spearman-Brown):</b> "
                            f"<span style='font-size:22px; font-weight:900; color:{_sb_col};'>{self.fmt(_sb)}</span>"
                            f"<br><span style='color:#6B7280; font-size:12px;'>Odd/even item split. "
                            f"r between halves = {self.fmt(_r_half)}. "
                            f"Spearman-Brown = 2r/(1+r). SPSS splits first half / second half instead, so its value differs.</span></div>")
            except Exception:
                pass
            out += f"<div style='flex:1; background:#ECFDF5; border:2px solid #059669; border-radius:10px; padding:14px; text-align:center;'>"
            out += f"<div style='font-size:13px; color:#047857; font-weight:bold;'>McDONALD'S ω (OMEGA)</div>"
            if not np.isnan(overall_omega):
                out += f"<div style='font-size:30px; font-weight:900; color:#047857;'>{self.fmt(overall_omega)}</div></div>"
            else:
                out += f"<div style='font-size:16px; font-weight:bold; color:#9CA3AF;'>N/A</div><div style='font-size:12px;color:#475569;'>{_omega_fail_reason or 'needs at least 3 items'}</div></div>"
            out += "</div>"
            if not np.isnan(overall_omega):
                out += "<p style='font-size:12px; color:#6B7280;'><i>ω estimated from a single-factor model (McDonald, 1999); unlike α it does not assume equal item loadings, so it is generally the more accurate reliability estimate when loadings vary.</i></p>"
            
            out += "<table class='apa'><tr><th>Item</th><th>Mean (Difficulty)</th><th>SD</th><th>Item-Rest Correlation (Discrimination)</th><th>Cronbach's α if Deleted</th><th>Factor Loading (λ)</th></tr>"
            
            for col in selected:
                item_mean = data[col].mean()
                item_sd = data[col].std()
                rest_score = total_score - data[col]
                
                if data[col].std() == 0 or rest_score.std() == 0:
                    disc_r = np.nan
                else:
                    try: disc_r, _ = stats.pearsonr(data[col], rest_score)
                    except: disc_r = np.nan
                
                del_data = data.drop(columns=[col])
                alpha_del = calc_cronbach_alpha(del_data)
                load_str = self.fmt(omega_loadings[col]) if omega_loadings is not None and hasattr(omega_loadings, "index") and col in omega_loadings.index else "—"
                
                out += f"<tr><td style='text-align:left;'><b>{col}</b></td><td>{self.fmt(item_mean)}</td><td>{self.fmt(item_sd)}</td><td>{self.fmt(disc_r)}</td><td>{self.fmt(alpha_del)}</td><td>{load_str}</td></tr>"
                
            out += "</table>"
            # Reverse-keyed items: a negative loading on the common factor (or a negative item-rest correlation) means the item is
            # scored in the opposite direction; alpha and omega are then not meaningful until it is reverse-scored (psych::alpha warns likewise).
            try:
                _neg_items = []
                for col in selected:
                    _ld = omega_loadings[col] if (omega_loadings is not None and hasattr(omega_loadings, 'index') and col in omega_loadings.index) else np.nan
                    _rest = total_score - data[col]
                    _r = stats.pearsonr(data[col], _rest)[0] if (data[col].std() > 0 and _rest.std() > 0) else np.nan
                    if (pd.notna(_ld) and _ld < 0) or (pd.isna(_ld) and pd.notna(_r) and _r < 0):
                        _neg_items.append(col)
                if _neg_items:
                    out += ("<div style='background:#FDF4F4;border-left:4px solid #B85450;padding:10px 14px;margin:10px 0;"
                            "font-size:13px;color:#7F1D1D;'><b>⚠ Possible reverse-keyed item(s):</b> "
                            f"<b>{', '.join(map(str, _neg_items))}</b> correlate(s) negatively with the rest of the scale. "
                            "Cronbach's &alpha; and McDonald's &omega; assume all items are scored in the same direction, so the values above "
                            "are not valid reliability estimates. "
                            + ("Check the scoring key of these items." if key_str else
                               "Reverse-score these items (Data Management &rarr; Reverse Score) and run the analysis again.") + "</div>")
            except Exception:
                pass
            out += "<div class='interpret'><i>Note.</i> <b>Guidelines (DeVellis, 2016):</b><br><b>Item Difficulty (Mean):</b> Represents the average score or proportion of endorsement. For 0/1 coded data, this is the proportion of correct answers (p-value).<br><b>Discrimination:</b> Item-rest correlations &lt; .20 indicate the item may not be measuring the same construct.<br><b>Alternate Weight (α if deleted):</b> If this value is higher than the Overall α, removing the item improves scale reliability.<br><b>Reliability thresholds (Hair et al., 2019):</b> α and ω ≥ .70 = acceptable, ≥ .80 = good, ≥ .90 = excellent.</div>"
            
            apa_block = self.build_apa_writeup("Reliability", {
                "k": len(selected), "alpha": overall_alpha, "omega": overall_omega
            })
            out += apa_block
            
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.ia_tabs.addTab(tv, f"Item Stats ({timestamp})")
            self.ia_tabs.setCurrentIndex(self.ia_tabs.count() - 1)
        except Exception as e:
            self.ia_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def run_cvi(self):
        if self.df is None: return
        raters = [item.text() for item in self.item_cvi_vars.selectedItems()]
        self._lock_run_btn('_btn_run_cvi', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_cvi', '▶ Calculate I-CVI'))
        if not raters: return
        
        try:
            from math import comb
            ratings = self.df[raters].apply(pd.to_numeric, errors='coerce').reset_index(drop=True)
            data = ratings.dropna()              # the index keeps each item's row number in the dataset
            if data.empty:
                raise ValueError("No item was rated by all selected experts.")
            threshold = self.cvi_thresh.value()
            _auto = ""
            if len(data) and float(np.nanmax(data.values)) <= 1.0:      # 0/1 relevance coding
                threshold = 0.5
                _auto = " (ratings are coded 0/1: threshold set to 0.5 automatically)"
            N = len(raters)

            out = self.get_apa_css() + self.apa_banner() + "<h2>Content Validity Index (I-CVI)</h2>"
            out += f"<p><b>Number of Experts/Raters:</b> {N} &nbsp;|&nbsp; <b>Items:</b> {len(data)} &nbsp;|&nbsp; <b>Relevant if rating &gt;</b> {threshold:g}{_auto}</p>"
            out += ("<table class='apa'><tr><th>Row Index (Item)</th><th>Relevant Ratings Count</th><th>I-CVI</th>"
                    "<th>Modified kappa (&kappa;*)</th><th>Status</th></tr>")

            unrated = ratings.index.difference(data.index)
            if len(unrated):
                _rows = ", ".join(str(i + 1) for i in unrated)
                out = out.replace("<table class='apa'>", "<div style='background:#FFFBEB;border-left:4px solid #D97706;padding:8px 12px;"
                                  "margin:10px 0;font-size:13px;color:#78350F;'>⚠ <b>Not analysed:</b> item row(s) " + _rows +
                                  " lack a rating from at least one expert. S-CVI is based on the other items.</div><table class='apa'>", 1)

            sum_cvi = 0
            ua_count = 0
            for idx in range(len(data)):
                row_ratings = data.iloc[idx]
                relevant_count = int((row_ratings > threshold).sum())
                i_cvi = relevant_count / N

                sum_cvi += i_cvi
                if relevant_count == N: ua_count += 1

                # modified kappa (Polit, Beck & Owen, 2007): chance agreement pc = C(N, A) * 0.5^N
                pc = comb(N, relevant_count) * 0.5 ** N
                kappa = (i_cvi - pc) / (1 - pc) if pc < 1 else float('nan')
                excellent = (i_cvi >= 1.0) if N <= 5 else (i_cvi >= 0.78)
                status = ("<span class='sig'>Excellent</span>" if excellent else
                          ("<span class='warn'>Revise/Reject</span>" if i_cvi < 0.70 else "Acceptable"))
                out += (f"<tr><td>Item Row {data.index[idx]+1}</td><td>{relevant_count}</td><td>{self.fmt(i_cvi)}</td>"
                        f"<td>{self.fmt(kappa)}</td><td>{status}</td></tr>")

            s_cvi_ave = sum_cvi / len(data)
            s_cvi_ua = ua_count / len(data)

            out += "</table>"
            out += f"<p><b>Scale-level CVI (S-CVI/Ave):</b> {self.fmt(s_cvi_ave)}</p>"
            out += f"<p><b>Scale-level CVI Universal Agreement (S-CVI/UA):</b> {self.fmt(s_cvi_ua)}</p>"
            out += ("<div class='interpret'><i>Note.</i> <b>Guidelines (Lynn, 1986; Polit &amp; Beck, 2006):</b> I-CVI should be 1.00 with 3-5 experts and "
                    "&ge; .78 with 6 or more experts. S-CVI/Ave &ge; .90 is recommended for the scale. Modified kappa &kappa;* adjusts I-CVI for chance agreement "
                    "(Polit, Beck &amp; Owen, 2007): &ge; .74 excellent, .60&ndash;.73 good, .40&ndash;.59 fair, &lt; .40 poor.</div>")

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.ia_tabs.addTab(tv, f"I-CVI ({timestamp})")
            self.ia_tabs.setCurrentIndex(self.ia_tabs.count() - 1)
        except Exception as e:
            self.ia_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 3: CORRELATION
    # ==========================================
    def init_correlation_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Correlation:</b> Used to evaluate the strength and direction of a linear relationship between two numeric variables. It tells you if they move together (positive) or in opposite directions (negative).")


        cl.addWidget(QLabel("Method:"))
        self.corr_method = QComboBox()
        self.corr_method.addItems(["Pearson (Parametric)", "Spearman (Non-Parametric)"])
        cl.addWidget(self.corr_method)

        cl.addWidget(QLabel("Missing Value Handling:"))
        self.corr_missing = QComboBox()
        self.corr_missing.addItems(["Listwise Deletion (exclude case if ANY variable missing)", "Pairwise Deletion (use all available data per pair)"])
        self.corr_missing.setToolTip(
            "Listwise: every correlation in the matrix uses the same N (rows with any missing value across "
            "all selected variables are dropped). Conservative and guarantees a consistent, valid covariance "
            "structure, but discards usable data.\n\n"
            "Pairwise: each correlation uses all cases with non-missing data for that specific pair, so N can "
            "differ cell-to-cell. Uses more of your data, but with enough missingness the resulting matrix is "
            "not guaranteed to be positive semi-definite (a mathematical requirement for some downstream "
            "techniques, e.g. factor analysis or SEM run on a correlation matrix directly)."
        )
        cl.addWidget(self.corr_missing)

        cl.addWidget(QLabel("Multiple Comparisons Correction:"))
        self.corr_correction = QComboBox()
        self.corr_correction.addItems(["None (raw p-values)", "Bonferroni", "Benjamini-Hochberg (FDR)"])
        self.corr_correction.setToolTip(
            "When testing many correlations at once, each individual test still carries a 5% false-positive "
            "risk, so the chance that AT LEAST ONE comes out 'significant' purely by chance grows quickly with "
            "the number of variables. Bonferroni is the strictest, simplest correction (controls the chance of "
            "ANY false positive); Benjamini-Hochberg FDR is less conservative (controls the expected PROPORTION "
            "of false positives among significant results) and retains more power -- a common practical choice "
            "when screening many correlations exploratively."
        )
        cl.addWidget(self.corr_correction)
        
        self.corr_vars = QListWidget()
        self.corr_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.corr_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Variables:", self.corr_vars, "Correlation Variables")
        
        btn = QPushButton("▶ Run Correlation")
        self._btn_run_corr = btn
        btn.clicked.connect(self.run_correlation)
        cl.addWidget(btn)
        
        tab, self.corr_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_correlation(self):
        pg = _get_pingouin()  # deferred import
        self._lock_run_btn('_btn_run_corr', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_corr', '▶ Run Correlation'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for correlation analysis.\n"
                "Install with: pip install statsmodels")
            return
        selected = [item.text() for item in self.corr_vars.selectedItems()]
        if not selected:
            selected = [self.corr_vars.item(i).text() for i in range(self.corr_vars.count())]
        if len(selected) < 2: return
        
        method = "pearson" if "Pearson" in self.corr_method.currentText() else "spearman"
        is_pairwise = "Pairwise" in self.corr_missing.currentText()
        
        out = self.get_apa_css() + self.apa_banner()

        r_mat = pd.DataFrame(np.eye(len(selected)), index=selected, columns=selected)
        p_mat = pd.DataFrame(np.zeros((len(selected), len(selected))), index=selected, columns=selected)
        n_mat = pd.DataFrame(np.zeros((len(selected), len(selected)), dtype=int), index=selected, columns=selected)

        if is_pairwise:
            try:
                _assert_variation(self.df[selected].dropna(how='all'), selected, min_n=3, what='the correlation matrix')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run correlation", str(_ve)); return
            # Each cell uses its own maximal available pair -- N can differ cell to cell.
            # No single shared "clean data" exists, so the missing-data note is computed
            # per-variable instead of as one shared listwise drop.
            out += self.build_missing_data_note(self.df, selected, len(self.df[selected].dropna()))
            out += ("<p style='font-size:12.5px; color:#6B7280;'><i>Pairwise deletion in use: the figures above "
                    "describe what listwise deletion would have discarded. Each correlation below instead uses "
                    "its own maximum available N (shown in parentheses), which may differ cell to cell.</i></p>")
        else:
            data = self.df[selected].dropna()
            try:
                _assert_variation(data, selected, min_n=3, what='the correlation matrix')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run correlation", str(_ve)); return
            out += self.build_missing_data_note(self.df, selected, len(data))

        out += f"<h2>{method.capitalize()} Correlation Matrix ({'Pairwise' if is_pairwise else 'Listwise'} Deletion)</h2>"

        # --- Pass 1: compute every unique pairwise correlation first (without rendering),
        # so a multiple-comparisons correction can be applied across the full set of
        # p-values before anything is drawn -- the correction needs to know about every
        # test in the family at once, not just the ones rendered so far. ---
        cell_results = {}  # (var1, var2) unordered pair -> (r, p, n)
        for i, var1 in enumerate(selected):
            for j, var2 in enumerate(selected):
                if i >= j:
                    continue
                if is_pairwise:
                    pair_data = self.df[[var1, var2]].dropna()
                else:
                    pair_data = data[[var1, var2]]
                n_pair = len(pair_data)
                if n_pair < 3:
                    r, p = np.nan, np.nan
                else:
                    r, p = stats.pearsonr(pair_data[var1], pair_data[var2]) if method == "pearson" else stats.spearmanr(pair_data[var1], pair_data[var2])
                cell_results[(var1, var2)] = (r, p, n_pair)
                r_mat.loc[var1, var2] = r; r_mat.loc[var2, var1] = r
                p_mat.loc[var1, var2] = p; p_mat.loc[var2, var1] = p
                n_mat.loc[var1, var2] = n_pair; n_mat.loc[var2, var1] = n_pair

        correction_choice = self.corr_correction.currentText()
        corrected_lookup = {}
        if "None" not in correction_choice:
            pair_keys = [k for k, v in cell_results.items() if not pd.isna(v[1])]
            raw_ps = [cell_results[k][1] for k in pair_keys]
            if raw_ps:
                try:
                    method_code = 'bonferroni' if 'Bonferroni' in correction_choice else 'fdr_bh'
                    _, p_corr, _, _ = multipletests(raw_ps, alpha=0.05, method=method_code)
                    corrected_lookup = dict(zip(pair_keys, p_corr))
                except Exception as _mt_e:
                    import sys as _s; print(f"[PsyStat] multipletests failed: {_mt_e}", file=_s.stderr)

        strongest = None  # (abs_r, var1, var2, r, p, n)
        for k, (r, p, n_pair) in cell_results.items():
            if not pd.isna(r) and (strongest is None or abs(r) > strongest[0]):
                strongest = (abs(r), k[0], k[1], r, p, n_pair)

        # --- Pass 2: render the table using the already-computed matrix + corrections ---
        out += "<table class='apa'><tr><th>Variable</th>"
        for col in selected: out += f"<th>{col}</th>"
        out += "</tr>"
        
        for i, var1 in enumerate(selected):
            out += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
            for j, var2 in enumerate(selected):
                if i == j: 
                    out += "<td>-</td>"
                else:
                    key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                    r, p, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                    p_corr = corrected_lookup.get(key, None)
                    stars = "" if pd.isna(p) else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
                    n_suffix = f"<br><span style='font-size:11px;color:#9CA3AF;'>(n={n_pair})</span>" if is_pairwise else ""

                    sig_for_color = (not pd.isna(p_corr)) if p_corr is not None else (not pd.isna(p) and p < 0.05)
                    if p_corr is not None:
                        sig_for_color = (not pd.isna(p_corr)) and p_corr < 0.05

                    p_line = f"({self.apa_p(p)})"
                    if p_corr is not None:
                        p_line += f"<br>(corrected {self.apa_p(p_corr)})"
                    
                    if sig_for_color:
                        val = f"<span class='sig'>{self.fmt(r)}{stars}</span><br><span style='font-size:12px;color:#6B7280;'>{p_line}</span>{n_suffix}"
                    else:
                        val = f"{self.fmt(r)}{stars}<br><span style='font-size:12px;color:#6B7280;'>{p_line}</span>{n_suffix}"
                    out += f"<td>{val}</td>"
            out += "</tr>"
            
        out += "</table><p style='font-size:13px;'><i>* p < .05, ** p < .01, *** p < .001 (uncorrected). Bolded values are significant after any correction applied below.</i></p>"
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation (Cohen, 1988):</b> Effect sizes for correlations: <i>r</i> &approx; .10 (Small), .30 (Medium), .50 (Large). Significant values are bolded.</div>"
        if "None" not in correction_choice:
            n_tests = len([v for v in cell_results.values() if not pd.isna(v[1])])
            out += (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; margin:10px 0; "
                f"font-size:13px; color:#1B5E3B;'><b>{correction_choice} correction applied</b> across "
                f"{n_tests} pairwise tests. Bolding above now reflects the corrected p-value, not the raw one.</div>"
            )
        
        min_n_used = int(n_mat.values[~np.eye(len(selected), dtype=bool)].min()) if len(selected) > 1 else len(self.df)
        out += self.build_sample_size_warning(min_n_used, "correlation")
        
        if strongest is not None:
            _, v1, v2, r_s, p_s, n_s = strongest
            out += self.build_apa_writeup("Correlation", {
                "method": method.capitalize(), "var1": v1, "var2": v2,
                "r": r_s, "p": p_s, "n": n_s
            })
        
        tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.corr_tabs.addTab(tv, f"Correlation ({timestamp})")
        self.corr_tabs.setCurrentIndex(self.corr_tabs.count() - 1)

        # ── ENHANCEMENT: Separate p-value matrix tab (SPSS / JASP style) ────
        try:
            out_p = self.get_apa_css() + self.apa_banner() + f"<h2>Significance (p-value) Matrix</h2>"
            out_p += ("<p style='font-size:12.5px;color:#6B7280;'>"
                      "Each cell shows the two-tailed p-value for the corresponding pair. "
                      "Significant at α = .05 are highlighted.</p>")
            out_p += "<table class='apa'><tr><th>Variable</th>"
            for col in selected: out_p += f"<th>{col}</th>"
            out_p += "</tr>"
            for i, var1 in enumerate(selected):
                out_p += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
                for j, var2 in enumerate(selected):
                    if i == j:
                        out_p += "<td style='background:#F3F4F6;'>—</td>"
                    else:
                        key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                        _, p_val, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                        p_corr = corrected_lookup.get(key, None)
                        p_show = p_corr if p_corr is not None else p_val
                        if pd.isna(p_show):
                            out_p += "<td>—</td>"
                        elif p_show < 0.05:
                            out_p += f"<td><span class='sig'><b>{self.fmt(p_show, True)}</b></span></td>"
                        else:
                            out_p += f"<td>{self.fmt(p_show, True)}</td>"
                out_p += "</tr>"
            out_p += "</table>"
            if "None" not in correction_choice:
                out_p += (f"<p style='font-size:12px;color:#6B7280;'><i>Showing "
                          f"{correction_choice}-corrected p-values.</i></p>")
            tv_p = QTextEdit(); tv_p.setReadOnly(True); tv_p.setHtml(out_p)
            self.corr_tabs.addTab(tv_p, f"p-values ({timestamp})")
        except Exception:
            pass

        # ── ENHANCEMENT: 95% CI matrix tab (Fisher's Z) ───────────────────────
        try:
            out_ci = self.get_apa_css() + self.apa_banner() + f"<h2>95% Confidence Intervals for r (Fisher's Z)</h2>"
            out_ci += ("<p style='font-size:12.5px;color:#6B7280;'>"
                       "CIs computed via Fisher's Z transformation: "
                       "Z' = arctanh(r), CI on Z scale, back-transformed to r. "
                       "CIs that exclude 0 correspond to p &lt; .05.</p>")
            out_ci += "<table class='apa'><tr><th>Variable</th>"
            for col in selected: out_ci += f"<th>{col}</th>"
            out_ci += "</tr>"
            for i, var1 in enumerate(selected):
                out_ci += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
                for j, var2 in enumerate(selected):
                    if i == j:
                        out_ci += "<td style='background:#F3F4F6;'>—</td>"
                    else:
                        key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                        r_val, p_val, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                        if pd.isna(r_val) or n_pair < 4:
                            out_ci += "<td>N/A</td>"
                        else:
                            # Fisher Z transform
                            z_r   = np.arctanh(np.clip(r_val, -0.9999, 0.9999))
                            se_z  = 1.0 / np.sqrt(n_pair - 3)
                            z_crit = 1.95996  # z for α=.05, two-tailed
                            ci_lo = np.tanh(z_r - z_crit * se_z)
                            ci_hi = np.tanh(z_r + z_crit * se_z)
                            sig   = (ci_lo > 0 or ci_hi < 0)  # CI excludes 0
                            cell_str = (f"r = {self.fmt(r_val)}<br>"
                                        f"<span style='font-size:11px;'>"
                                        f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]</span>")
                            if sig:
                                out_ci += f"<td><span class='sig'>{cell_str}</span></td>"
                            else:
                                out_ci += f"<td>{cell_str}</td>"
                out_ci += "</tr>"
            out_ci += "</table>"
            tv_ci = QTextEdit(); tv_ci.setReadOnly(True); tv_ci.setHtml(out_ci)
            self.corr_tabs.addTab(tv_ci, f"95% CIs ({timestamp})")
        except Exception:
            pass

        # --- Modern diagonal correlation heatmap (lower triangle only) ---
        if MATPLOTLIB_AVAILABLE:
            try:
                heat_widget = self.build_correlation_heatmap(r_mat, p_mat, method)
                if heat_widget is not None:
                    self.corr_tabs.addTab(heat_widget, f"Heatmap ({timestamp})")
            except Exception:
                pass

        self.corr_tabs.setCurrentIndex(self.corr_tabs.count() - 1)

    def build_correlation_heatmap(self, r_mat, p_mat, method):
        """
        Builds a publication-ready, lower-triangle-only correlation heatmap (the
        upper triangle and diagonal are masked, matching the modern style popularized
        by seaborn's corrplot examples and JASP's correlation matrix plot). Significant
        cells (p < .05) are annotated with an asterisk. Returns a QWidget for the
        results tab, or None if too few variables are present.
        """
        n = r_mat.shape[0]
        if n < 2:
            return None
        labels = r_mat.columns.tolist()
        mask = np.triu(np.ones((n, n), dtype=bool), k=0)  # hide diagonal + upper triangle
        vals = r_mat.values.copy()
        vals_masked = np.ma.array(vals, mask=mask)

        fig = Figure(figsize=(max(5, n * 0.9), max(4, n * 0.8)))
        ax = fig.add_subplot(111)
        is_dark = self.is_dark_mode
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        import matplotlib.cm as cm
        try:
            cmap = matplotlib.colormaps['RdBu_r']
        except Exception:
            cmap = cm.get_cmap('RdBu_r')
        cmap = cmap.copy()
        cmap.set_bad(color=(0, 0, 0, 0))  # masked cells fully transparent

        im = ax.imshow(vals_masked, cmap=cmap, vmin=-1, vmax=1, aspect='equal')

        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        tick_color = 'white' if is_dark else 'black'
        ax.tick_params(colors=tick_color)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(n):
            for j in range(n):
                if mask[i, j]:
                    continue
                r_val = r_mat.values[i, j]
                p_val = p_mat.values[i, j]
                star = "*" if p_val < 0.05 else ""
                text_color = 'white' if abs(r_val) > 0.55 else ('#E5E7EB' if is_dark else '#111827')
                ax.text(j, i, f"{r_val:.2f}{star}", ha='center', va='center', fontsize=8.5, color=text_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=tick_color)
        title_color = 'white' if is_dark else 'black'
        ax.set_title(f"{method.capitalize()} Correlation Heatmap", fontweight='bold', color=title_color, fontsize=13)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        note = QLabel("Lower-triangle heatmap. Color intensity = correlation strength. * indicates p < .05.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper



    # ==========================================
    # MODULE 4: COMPARE MEANS 
    # ==========================================
    def init_compare_means_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop) 
        
        self.add_info_box(cl, "<b>Compare Means (T-Tests):</b> Evaluate if there is a statistically significant difference between the means of two groups (Independent) or two time points/conditions (Paired), or between one mean and a fixed value (One Sample).")


        self.r_indep = QRadioButton("Independent Samples"); self.r_paired = QRadioButton("Paired Samples"); self.r_one = QRadioButton("One Sample"); self.r_indep.setChecked(True)
        tg = QGroupBox("Test Design"); tg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        tl = QVBoxLayout(tg); tl.addWidget(self.r_indep); tl.addWidget(self.r_paired); tl.addWidget(self.r_one); cl.addWidget(tg)
        self.t_mu = QDoubleSpinBox(); self.t_mu.setRange(-1e9, 1e9); self.t_mu.setDecimals(4)
        self.t_mu.setToolTip("The population or reference value that the mean is compared with, e.g. the midpoint of a scale.")
        
        self.r_param = QRadioButton("Parametric (T-Tests)"); self.r_nonparam = QRadioButton("Non-Parametric (U/W)"); self.r_param.setChecked(True)
        ag = QGroupBox("Assumption"); ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        al = QVBoxLayout(ag); al.addWidget(self.r_param); al.addWidget(self.r_nonparam)
        self.t_welch = QCheckBox("Use Welch's correction if Levene's test is significant")
        self.t_welch.setChecked(True)
        self.t_welch.setToolTip(
            "Welch's t-test (Welch, 1947) does not assume the two groups have equal variances, unlike the "
            "classic Student's t-test. When Levene's test below flags unequal variances, Welch's correction "
            "is the modern recommended default -- it costs almost nothing when variances ARE equal, but "
            "protects against an inflated Type I error rate when they aren't."
        )
        al.addWidget(self.t_welch)
        cl.addWidget(ag)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.t_dv = QComboBox()
        self.t_iv = QComboBox()
        self.enable_drag_drop_combo(self.t_dv)
        self.enable_drag_drop_combo(self.t_iv)
        form.addRow(QLabel("Dependent Variable:"), self.t_dv)
        self.t_iv_label = QLabel("Grouping Variable:")
        form.addRow(self.t_iv_label, self.t_iv)
        form.addRow(QLabel("Test Value:"), self.t_mu)

        def _sync_design():
            one = self.r_one.isChecked()
            self.t_iv.setEnabled(not one)
            self.t_mu.setEnabled(one)
            self.t_welch.setEnabled(self.r_indep.isChecked())
            self.t_iv_label.setText("Second Variable:" if self.r_paired.isChecked() else "Grouping Variable:")
        for _rb in (self.r_indep, self.r_paired, self.r_one):
            _rb.toggled.connect(lambda _checked: _sync_design())
        _sync_design()
        cl.addLayout(form)
        
        btn = QPushButton("▶ Run Comparison")
        self._btn_run_comp = btn
        btn.setStyleSheet("margin-top: 15px;")
        btn.clicked.connect(self.run_compare)
        cl.addWidget(btn)
        cl.addStretch()
        

        tab, self.t_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def _run_one_sample(self, dv, mu):
        """One-sample t-test, or Wilcoxon signed-rank test, against a fixed value (R: t.test / wilcox.test with mu)."""
        data = self.df[[dv]].dropna()
        try:
            _assert_variation(data, [dv], min_n=3, what='the one-sample test')
        except ValueError as e:
            QMessageBox.warning(self, "Cannot run comparison", str(e)); return
        x = data[dv].to_numpy(dtype=float)
        n, m, md, sd = len(x), x.mean(), float(np.median(x)), x.std(ddof=1)
        se, df = sd / np.sqrt(n), n - 1
        f, mu_txt = self.fmt, f"{mu:g}"
        out = self.get_apa_css() + self.apa_banner() + f"<h2>One-Sample Test: {dv} against {mu_txt}</h2>"
        out += self.build_missing_data_note(self.df, [dv], n)
        out += ("<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th></tr>"
                f"<tr><td>{dv}</td><td>{n}</td><td>{f(m)}</td><td>{f(md)}</td><td>{f(sd)}</td><td>{f(se)}</td></tr></table>")
        if self.r_param.isChecked():
            t, p = stats.ttest_1samp(x, mu)
            tc = stats.t.ppf(0.975, df)
            d = (m - mu) / sd
            lo, hi = _d_ci_nct(d, np.sqrt(n), df)
            out += ("<table class='apa'><tr><th>t</th><th>df</th><th>p-value</th><th>Mean difference</th><th>95% CI of the difference</th>"
                    f"<th>Cohen's d [95% CI]</th></tr><tr><td>{f(t)}</td><td>{df}</td><td>{f(p, True)}</td><td>{f(m - mu)}</td>"
                    f"<td>[{f(m - mu - tc * se)}, {f(m - mu + tc * se)}]</td><td>{f(d)} [{f(lo)}, {f(hi)}]</td></tr></table>")
            name, result = "one-sample <i>t</i>-test", (f"<i>M</i> = {f(m)}, <i>SD</i> = {f(sd)}, <i>t</i>({df}) = {f(t)}, "
                                                          f"{self.apa_p(p)}, <i>d</i> = {f(d)}")
            what = "mean"
        else:
            ref = np.full(n, mu)
            if np.all(x == ref[0]):
                QMessageBox.warning(self, "Cannot run comparison", "Every value equals the test value."); return
            v, p = _r_wilcox_paired(x, ref)
            rb = _signed_rank_rb(x, ref)
            out += ("<table class='apa'><tr><th>V</th><th>p-value</th><th>Rank-biserial r</th></tr>"
                    f"<tr><td>{f(v)}</td><td>{f(p, True)}</td><td>{f(rb)}</td></tr></table>"
                    "<div class='interpret'><i>Note.</i> V is the sum of the ranks of the values above the test value "
                    "(R: <code>wilcox.test(x, mu)</code>). The test assumes that the differences are symmetric.</div>")
            name, result = "Wilcoxon signed-rank test", (f"<i>Mdn</i> = {f(md)}, <i>V</i> = {f(v)}, {self.apa_p(p)}, "
                                                          f"<i>r</i><sub>rb</sub> = {f(rb)}")
            what = "median"
        out += self.build_sample_size_warning(n, "ttest")
        verdict = "differed significantly" if p < 0.05 else "did not differ significantly"
        out += self.build_apa_writeup("Text", {"text": f"A {name} showed that the {what} of <i>{dv}</i> {verdict} from {mu_txt}, {result}."})
        tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
        self.t_tabs.addTab(tv, f"One Sample ({datetime.now().strftime('%H:%M:%S')})")
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)

    def run_compare(self):
        self._lock_run_btn('_btn_run_comp', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_comp', '▶ Run Comparison'))
        if self.df is None: return
        dv, iv = self.t_dv.currentText(), self.t_iv.currentText()
        if self.r_one.isChecked():
            if dv:
                self._run_one_sample(dv, self.t_mu.value())
            return
        if not dv or not iv: return

        # FIX: Prevent using the same variable as both DV and grouping variable
        if dv == iv:
            QMessageBox.warning(self, "Variable Selection Error",
                f"'{dv}' is selected as both the Dependent Variable and the Grouping Variable.\n"
                "These must be different variables. Please change one of them.")
            return

        out = self.get_apa_css() + self.apa_banner() + f"<h2>Compare Means: {dv} by {iv}</h2>"
        raincloud_groups = None
        apa_payload = None
        
        if self.r_indep.isChecked():
            data = self.df[[dv, iv]].dropna()
            try:
                if self.r_indep.isChecked():
                    _assert_variation(data, [dv], min_n=4, what='the group comparison')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run comparison", str(_ve)); return
            out += self.build_missing_data_note(self.df, [dv, iv], len(data))
            # ── Descriptive Statistics summary before the test table ─────────
            import scipy.stats as _sc
            _grps = _sorted_levels(data[iv])
            out += f"<h3>Descriptive Statistics — {dv} by {iv}</h3>"
            out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th><th>95% CI Lower</th><th>95% CI Upper</th><th>Skewness</th><th>Kurtosis</th></tr>"
            for _g in _grps:
                _d = data.loc[data[iv]==_g, dv].values.astype(float)
                _n, _m, _md = len(_d), _d.mean(), float(np.median(_d))
                _sd = _d.std(ddof=1) if _n>1 else 0.0
                _se = _sd/np.sqrt(_n) if _n>0 else 0.0
                _tc = _sc.t.ppf(0.975, max(_n-1,1))
                _lo, _hi = _m - _tc*_se, _m + _tc*_se
                _sk = float(_sc.skew(_d, bias=False)) if _n>2 else float('nan')        # SPSS / psych type 2, as in Descriptives
                _ku = float(_sc.kurtosis(_d, bias=False)) if _n>3 else float('nan')
                out += (f"<tr><td>{_g}</td><td>{_n}</td><td>{_m:.3f}</td><td>{_md:.3f}</td>"
                        f"<td>{_sd:.3f}</td><td>{_se:.3f}</td><td>{_lo:.3f}</td><td>{_hi:.3f}</td>"
                        f"<td>{_sk:.3f}</td><td>{_ku:.3f}</td></tr>")
            out += "</table>"
            out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Mean</th><th>95% CI [Lower, Upper]</th><th>SD</th><th>SE</th><th>Statistic</th><th>p-value</th><th>Effect Size</th></tr>"
            groups = _grps                       # sorted, as in R: the sign of t must not depend on the row order
            if len(groups) != 2: 
                err_tv = QTextEdit("<p class='warn'>Error: Independent test requires exactly 2 groups in the Grouping Variable.</p>")
                self.t_tabs.addTab(err_tv, "Error")
                self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)
                return
            g1, g2 = data[data[iv] == groups[0]][dv], data[data[iv] == groups[1]][dv]
            
            s_pool = np.sqrt(((len(g1)-1)*g1.std()**2 + (len(g2)-1)*g2.std()**2) / (len(g1)+len(g2)-2))
            cd = abs(g1.mean() - g2.mean()) / s_pool if s_pool > 0 else 0

            levene_stat, levene_p = (np.nan, np.nan)
            use_welch = False
            try:
                levene_stat, levene_p = stats.levene(g1, g2, center='median')
                use_welch = self.t_welch.isChecked() and (not pd.isna(levene_p)) and levene_p < 0.05
            except Exception as _lev_e:
                import sys as _s; print(f"[PsyStat] Levene test failed: {_lev_e}", file=_s.stderr)
            
            if self.r_param.isChecked():
                stat, p = stats.ttest_ind(g1, g2, equal_var=not use_welch)
                s_name = f"t = {self.fmt(stat)}"
                if use_welch:
                    # Welch-Satterthwaite approximate df is non-integer; scipy computes it
                    # internally but doesn't return it directly, so derive it the same way.
                    v1, v2, n1, n2 = g1.var(ddof=1), g2.var(ddof=1), len(g1), len(g2)
                    df_val = ((v1/n1 + v2/n2)**2) / (((v1/n1)**2)/(n1-1) + ((v2/n2)**2)/(n2-1))
                else:
                    df_val = len(g1) + len(g2) - 2
            else:
                # FIX: explicit alternative='two-sided' required since scipy 1.7
                stat, p = _r_wilcox_two_sample(g1, g2)
                s_name = f"U = {self.fmt(stat)}"
                df_val = None
                # Rank-biserial correlation r = 1 - (2U)/(n1*n2), a non-parametric effect size
                n1_u, n2_u = len(g1), len(g2)
                if n1_u * n2_u > 0:
                    cd = abs(1 - (2 * stat) / (n1_u * n2_u))  # reuse cd variable for display
            
            bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
            # Compute 95% CI for each group mean using t-distribution
            def _mean_ci(grp):
                n = len(grp); se = grp.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                return grp.mean() - t_crit * se, grp.mean() + t_crit * se, se
            ci1_lo, ci1_hi, se1 = _mean_ci(g1)
            ci2_lo, ci2_hi, se2 = _mean_ci(g2)
            es_label = "Cohen's d" if self.r_param.isChecked() else "Rank-biserial r"
            out += (f"<tr><td>{groups[0]}</td><td>{len(g1)}</td><td>{self.fmt(g1.mean())}</td>"
                    f"<td>[{self.fmt(ci1_lo)}, {self.fmt(ci1_hi)}]</td>"
                    f"<td>{self.fmt(g1.std())}</td><td>{self.fmt(se1)}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{s_name}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{bp}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{self.fmt(cd)}<br><small>{es_label}</small></td></tr>")
            out += (f"<tr><td>{groups[1]}</td><td>{len(g2)}</td><td>{self.fmt(g2.mean())}</td>"
                    f"<td>[{self.fmt(ci2_lo)}, {self.fmt(ci2_hi)}]</td>"
                    f"<td>{self.fmt(g2.std())}</td><td>{self.fmt(se2)}</td></tr></table>")

            es_extra = ""
            if self.r_param.isChecked():
                _n1, _n2 = len(g1), len(g2)
                _md = g1.mean() - g2.mean()
                if use_welch:
                    _se_d = np.sqrt(g1.var(ddof=1)/_n1 + g2.var(ddof=1)/_n2); _dfd = df_val
                else:
                    _se_d = s_pool * np.sqrt(1/_n1 + 1/_n2); _dfd = _n1 + _n2 - 2
                _tc = stats.t.ppf(0.975, _dfd)
                _dsg = (g1.mean() - g2.mean()) / s_pool if s_pool > 0 else 0.0
                _J = 1 - 3/(4*(_n1 + _n2 - 2) - 1)
                _nf = np.sqrt(_n1*_n2/(_n1 + _n2))
                _dlo, _dhi = _d_ci_nct(_dsg, _nf, _n1 + _n2 - 2)
                es_extra = ("<h3>Mean Difference and Effect Size</h3><table class='apa'><tr><th>Mean difference (" + str(groups[0]) + " &minus; " + str(groups[1]) + ")</th>"
                            "<th>95% CI</th><th>Cohen's d [95% CI]</th><th>Hedges' g [95% CI]</th></tr>"
                            f"<tr><td>{self.fmt(_md)}</td><td>[{self.fmt(_md - _tc*_se_d)}, {self.fmt(_md + _tc*_se_d)}]</td>"
                            f"<td>{self.fmt(_dsg)} [{self.fmt(_dlo)}, {self.fmt(_dhi)}]</td>"
                            f"<td>{self.fmt(_dsg*_J)} [{self.fmt(_dlo*_J)}, {self.fmt(_dhi*_J)}]</td></tr></table>"
                            "<div style='font-size:12px;color:#6B7280;'>d uses the pooled SD (as R's <code>effectsize::cohens_d</code>); CIs by the non-central t method.</div>")
            raincloud_groups = {str(groups[0]): g1.values, str(groups[1]): g2.values}
            apa_payload = {
                "dv": dv, "iv": iv, "design": "independent-samples", "stat_name": s_name.split(" = ")[0],
                "stat": stat, "df_val": df_val, "p": p, "d_val": cd,
                "g1_name": str(groups[0]), "g1_mean": g1.mean(), "g1_sd": g1.std(),
                "g2_name": str(groups[1]), "g2_mean": g2.mean(), "g2_sd": g2.std(),
                "welch_used": use_welch, "np_test": (None if self.r_param.isChecked() else "Mann-Whitney U test"),
            }
            out += self.build_sample_size_warning(min(len(g1), len(g2)), "ttest")

            if not pd.isna(levene_p):
                lev_status = "Violated" if levene_p < 0.05 else "Pass"
                lev_color = "#B85450" if levene_p < 0.05 else "#334155"
                welch_note = ""
                if levene_p < 0.05:
                    welch_note = (" Welch's correction was automatically applied above." if use_welch
                                   else " Consider enabling Welch's correction (checkbox on the left) since this assumption is violated.")
                out += (
                    f"<div style='background:#F9FAFB; border-left:4px solid {lev_color}; padding:8px 12px; "
                    f"margin:10px 0; font-size:13px;'>"
                    f"<b>Levene's Test for Equality of Variances:</b> W = {self.fmt(levene_stat)}, "
                    f"{self.apa_p(levene_p)} &mdash; <span style='color:{lev_color}; font-weight:bold;'>{lev_status}</span> "
                    f"(p &gt; .05 indicates equal variances, the assumption of the classic Student's t-test).{welch_note}</div>"
                )
        else:
            # IMPORTANT: paired-samples designs require row-wise correspondence between
            # dv and iv (e.g. each row is one subject's pre/post pair). Dropping NAs from
            # each column independently (the previous behavior) can silently misalign
            # subjects whenever the two columns have missing values in different rows --
            # scipy's ttest_rel/wilcoxon pair by position, not by index, so a coincidental
            # length match would produce a wrong result with no error raised. A single
            # paired dropna() on both columns together is required for correctness.
            paired_data = self.df[[dv, iv]].dropna()
            out += self.build_missing_data_note(self.df, [dv, iv], len(paired_data))
            # ── Descriptives ────────────────────────────────────────────
            import scipy.stats as _sc2
            out += "<h3>Descriptive Statistics</h3>"
            out += "<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th><th>95% CI Lower</th><th>95% CI Upper</th><th>Skewness</th></tr>"
            for _col2 in [dv, iv]:
                _d2 = paired_data[_col2].values.astype(float)
                _n2, _m2 = len(_d2), _d2.mean()
                _sd2 = _d2.std(ddof=1) if _n2>1 else 0.0
                _se2 = _sd2/np.sqrt(_n2) if _n2>0 else 0.0
                _tc2 = _sc2.t.ppf(0.975, max(_n2-1,1))
                _sk2 = float(_sc2.skew(_d2, bias=False)) if _n2>2 else float("nan")
                out += (f"<tr><td>{_col2}</td><td>{_n2}</td><td>{_m2:.3f}</td>"
                        f"<td>{float(np.median(_d2)):.3f}</td><td>{_sd2:.3f}</td><td>{_se2:.3f}</td>"
                        f"<td>{_m2-_tc2*_se2:.3f}</td><td>{_m2+_tc2*_se2:.3f}</td><td>{_sk2:.3f}</td></tr>")
            _dffdiff = paired_data[dv].values - paired_data[iv].values
            _ddm, _dds = _dffdiff.mean(), _dffdiff.std(ddof=1) if len(_dffdiff)>1 else 0.0
            _dse3 = _dds/np.sqrt(len(_dffdiff))
            _tc3 = _sc2.t.ppf(0.975, max(len(_dffdiff)-1,1))
            out += (f"<tr><td><i>Difference ({dv} − {iv})</i></td><td>{len(_dffdiff)}</td><td>{_ddm:.3f}</td>"
                    f"<td>{float(np.median(_dffdiff)):.3f}</td><td>{_dds:.3f}</td><td>{_dse3:.3f}</td>"
                    f"<td>{_ddm-_tc3*_dse3:.3f}</td><td>{_ddm+_tc3*_dse3:.3f}</td><td>—</td></tr>")
            out += "</table>"
            out += "<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>95% CI [Lower, Upper]</th><th>SD</th><th>SE</th><th>Statistic</th><th>p-value</th><th>Effect Size</th></tr>"
            g1, g2 = paired_data[dv], paired_data[iv]
            diff = g1 - g2
            cd = abs(g1.mean() - g2.mean()) / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0
            if self.r_param.isChecked():
                stat, p = stats.ttest_rel(g1, g2); s_name = f"t = {self.fmt(stat)}"
                df_val = min(len(g1), len(g2)) - 1
            else:
                # FIX: explicit alternative='two-sided' for clarity and future-proofing
                stat, p = _r_wilcox_paired(g1, g2)
                s_name = f"W = {self.fmt(stat)}"
                cd = abs(_signed_rank_rb(g1, g2))
                df_val = None

            def _mean_ci_p(grp):
                n = len(grp); se = grp.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                return grp.mean() - t_crit * se, grp.mean() + t_crit * se, se
            ci1_lo, ci1_hi, se1 = _mean_ci_p(g1)
            ci2_lo, ci2_hi, se2 = _mean_ci_p(g2)

            bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
            out += (f"<tr><td>{dv}</td><td>{len(g1)}</td><td>{self.fmt(g1.mean())}</td>"
                    f"<td>[{self.fmt(ci1_lo)}, {self.fmt(ci1_hi)}]</td>"
                    f"<td>{self.fmt(g1.std())}</td><td>{self.fmt(se1)}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{s_name}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{bp}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{self.fmt(cd)}<br><small>{"Cohen's d<sub>z</sub>" if self.r_param.isChecked() else "Rank-biserial r"}</small></td></tr>")
            out += (f"<tr><td>{iv}</td><td>{len(g2)}</td><td>{self.fmt(g2.mean())}</td>"
                    f"<td>[{self.fmt(ci2_lo)}, {self.fmt(ci2_hi)}]</td>"
                    f"<td>{self.fmt(g2.std())}</td><td>{self.fmt(se2)}</td></tr></table>")

            es_extra = ""
            if self.r_param.isChecked():
                _nn = len(diff); _sdd = diff.std(ddof=1)
                if _sdd > 0 and _nn > 2:
                    _md = diff.mean(); _tc = stats.t.ppf(0.975, _nn - 1); _sed = _sdd/np.sqrt(_nn)
                    _dz = _md/_sdd; _J = 1 - 3/(4*(_nn - 1) - 1)
                    _dlo, _dhi = _d_ci_nct(_dz, np.sqrt(_nn), _nn - 1)
                    es_extra = ("<h3>Mean Difference and Effect Size</h3><table class='apa'><tr><th>Mean difference (" + str(dv) + " &minus; " + str(iv) + ")</th>"
                                "<th>95% CI</th><th>Cohen's d<sub>z</sub> [95% CI]</th><th>Hedges' g<sub>z</sub> [95% CI]</th></tr>"
                                f"<tr><td>{self.fmt(_md)}</td><td>[{self.fmt(_md - _tc*_sed)}, {self.fmt(_md + _tc*_sed)}]</td>"
                                f"<td>{self.fmt(_dz)} [{self.fmt(_dlo)}, {self.fmt(_dhi)}]</td>"
                                f"<td>{self.fmt(_dz*_J)} [{self.fmt(_dlo*_J)}, {self.fmt(_dhi*_J)}]</td></tr></table>")
            apa_payload = {
                "dv": dv, "iv": iv, "design": "paired-samples", "stat_name": s_name.split(" = ")[0],
                "stat": stat, "df_val": df_val, "p": p, "d_val": cd,
                "g1_name": dv, "g1_mean": g1.mean(), "g1_sd": g1.std(),
                "g2_name": iv, "g2_mean": g2.mean(), "g2_sd": g2.std(),
                "np_test": (None if self.r_param.isChecked() else "Wilcoxon signed-rank test"),
            }
            out += self.build_sample_size_warning(len(g1), "ttest")
            
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> A p-value &lt; .05 indicates that the mean difference is statistically significant. <b>Cohen (1988) Effect Size:</b> 0.2 (Small), 0.5 (Medium), 0.8 (Large).</div>"
        out += locals().get('es_extra', '')
        if apa_payload is not None:
            out += self.build_apa_writeup("TTest", apa_payload)
        tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.t_tabs.addTab(tv, f"T-Test ({timestamp})")
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)

        # Raincloud plot is hard-coded to trigger alongside Independent T-Tests.
        if raincloud_groups is not None:
            try:
                rc_widget = self.build_raincloud_plot(raincloud_groups, dv, title=f"{dv} by {iv}")
                if rc_widget is not None:
                    self.t_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
            except Exception:
                pass
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)


    # ==========================================
    # MODULE 5: ANALYSIS OF VARIANCE (ANOVA/MANOVA)
    # ==========================================
    def init_anova_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Analysis of Variance:</b> Test for mean differences across 3 or more groups. Use 'Between-Subjects' when each group is a different set of people; use 'Repeated Measures' when the same people were measured at multiple time points or conditions.")

        # Vertical toggle instead of side-by-side tabs: choosing "Between-Subjects" or
        # "Repeated Measures" switches which configuration panel is shown below, stacked
        # in the same narrow column rather than needing two tab labels to fit side by
        # side -- the window never needs to be widened to read either option.
        design_toggle_box = QGroupBox("Design")
        design_toggle_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        design_toggle_layout = QVBoxLayout(design_toggle_box)
        self.anova_design_bw = QRadioButton("Between-Subjects (ANOVA / MANOVA)")
        self.anova_design_rm = QRadioButton("Repeated Measures (RM-ANOVA / Friedman)")
        self.anova_design_bw.setChecked(True)
        design_toggle_layout.addWidget(self.anova_design_bw)
        design_toggle_layout.addWidget(self.anova_design_rm)
        cl.addWidget(design_toggle_box)

        anova_mode_stack = QStackedWidget()

        # --- Between-Subjects (Factorial) ANOVA / MANOVA / Kruskal-Wallis ---
        bw_tab = QWidget()
        bw_cl = QVBoxLayout(bw_tab)
        bw_cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        bw_cl.setContentsMargins(10, 10, 10, 10)

        ag = QGroupBox("Configuration")
        ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        agl = QVBoxLayout(ag)
        agl.setSpacing(5)

        self.anova_dv = QListWidget(); self.anova_dv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_dv.setMinimumHeight(80)
        self.setup_list_selection(agl, "Dependent Variables (Select 1 for ANOVA, >1 for MANOVA):", self.anova_dv, "Dependent Variables")
        
        self.anova_iv = QListWidget(); self.anova_iv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_iv.setMinimumHeight(80)
        self.setup_list_selection(agl, "Fixed Factors (Categorical):", self.anova_iv, "Fixed Factors")
        
        self.anova_covar = QListWidget(); self.anova_covar.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_covar.setMinimumHeight(80)
        self.setup_list_selection(agl, "Covariates (Optional Metric):", self.anova_covar, "Covariates")
        
        self.anova_interact = QCheckBox("Full Factorial (Include Interaction Effects for Factors)")
        agl.addWidget(self.anova_interact)

        self.anova_kw = QCheckBox("Also run Kruskal-Wallis (non-parametric one-way alternative)")
        self.anova_kw.setToolTip(
            "Kruskal-Wallis H test (Kruskal & Wallis, 1952) is the non-parametric equivalent of one-way ANOVA. "
            "It does not assume normally distributed residuals or equal variances, and works on ranks instead of "
            "raw scores. Use it when Levene's test or the residual normality check flags a violation, or when "
            "your dependent variable is ordinal rather than truly continuous. Only available for a single DV and "
            "a single factor (the classic one-way design)."
        )
        agl.addWidget(self.anova_kw)

        self.anova_show_desc = QCheckBox("Include Descriptive Statistics (Mean, SD, N per group)")
        self.anova_show_desc.setChecked(True)
        agl.addWidget(self.anova_show_desc)
        
        btn = QPushButton("▶ Run Analysis of Variance")
        self._btn_run_anova = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_anova)
        agl.addWidget(btn)
        bw_cl.addWidget(ag)
        bw_cl.addStretch()

        bw_scroll = QScrollArea()
        bw_scroll.setWidgetResizable(True)
        bw_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bw_scroll.setFrameShape(QFrame.Shape.NoFrame)
        bw_scroll.setWidget(bw_tab)
        anova_mode_stack.addWidget(bw_scroll)

        # --- Repeated Measures: RM-ANOVA (parametric) + Friedman (non-parametric) ---
        rm_tab = QWidget()
        rm_cl = QVBoxLayout(rm_tab)
        rm_cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        rm_cl.setContentsMargins(10, 10, 10, 10)

        self.add_info_box(rm_cl, "<b>Repeated Measures:</b> Select 3 or more columns representing the SAME measure taken at different time points or conditions on the SAME subjects (e.g. Pretest, Midtest, Posttest). For exactly 2 time points, use the Paired T-Test in Compare Means instead.")

        rmg = QGroupBox("Repeated Measures Configuration")
        rmg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        rmgl = QVBoxLayout(rmg)
        rmgl.setSpacing(5)

        self.rm_vars = QListWidget(); self.rm_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.rm_vars.setMinimumHeight(120)
        self.setup_list_selection(rmgl, "Repeated Measures (select 3+, in time order):", self.rm_vars, "Repeated Measures")

        self.rm_test_type = QComboBox()
        self.rm_test_type.addItems([
            "Repeated-Measures ANOVA (Parametric)",
            "Friedman Test (Non-Parametric)",
            "Both",
        ])
        self.rm_test_type.setToolTip(
            "RM-ANOVA assumes the differences between each pair of conditions have roughly equal variance "
            "(sphericity) -- Mauchly's test and Greenhouse-Geisser / Huynh-Feldt corrections are reported. "
            "Friedman's test (Friedman, 1937) makes no such assumption, working on ranks instead, and is the "
            "safer default with ordinal data, non-normal residuals, or unequal within-subject variances."
        )
        rmgl.addWidget(QLabel("Test:"))
        rmgl.addWidget(self.rm_test_type)

        self.rm_show_desc = QCheckBox("Include Descriptive Statistics (Mean, SD, N per timepoint)")
        self.rm_show_desc.setChecked(True)
        rmgl.addWidget(self.rm_show_desc)

        btn_rm = QPushButton("▶ Run Repeated Measures Test")
        self._btn_run_rm = btn_rm
        btn_rm.setStyleSheet("margin-top: 10px;")
        btn_rm.clicked.connect(self.run_repeated_measures)
        rmgl.addWidget(btn_rm)
        rm_cl.addWidget(rmg)
        rm_cl.addStretch()

        rm_scroll = QScrollArea()
        rm_scroll.setWidgetResizable(True)
        rm_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rm_scroll.setFrameShape(QFrame.Shape.NoFrame)
        rm_scroll.setWidget(rm_tab)
        anova_mode_stack.addWidget(rm_scroll)

        self.anova_design_bw.toggled.connect(lambda checked: anova_mode_stack.setCurrentIndex(0) if checked else None)
        self.anova_design_rm.toggled.connect(lambda checked: anova_mode_stack.setCurrentIndex(1) if checked else None)

        cl.addWidget(anova_mode_stack)
        

        tab, self.anova_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_anova(self):
        self._lock_run_btn('_btn_run_anova', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_anova', '▶ Run Analysis of Variance'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for ANOVA.\n"
                "Install with: pip install statsmodels")
            return
        dvs = [i.text() for i in self.anova_dv.selectedItems()]
        ivs = [i.text() for i in self.anova_iv.selectedItems()]
        covs = [i.text() for i in self.anova_covar.selectedItems()]
        if not dvs or not ivs: return
        
        try:
            factor_term = " * ".join([f"C({_q(iv)})" for iv in ivs]) if self.anova_interact.isChecked() else " + ".join([f"C({_q(iv)})" for iv in ivs])
            cov_term = " + " + " + ".join(_q(c) for c in covs) if covs else ""
            
            data_sub = self.df[dvs + ivs + covs].dropna()
            _assert_variation(data_sub, dvs + covs, min_n=4, what='the ANOVA')
            out = self.get_apa_css() + self.apa_banner()
            out += self.build_missing_data_note(self.df, dvs + ivs + covs, len(data_sub))
            timestamp = datetime.now().strftime("%H:%M:%S")

            if self.anova_show_desc.isChecked():
                out += self.build_group_descriptives_table(data_sub, dvs, ivs[0])

            if len(dvs) == 1:
                dv = dvs[0]
                # Always use Type III SS with sum (effects) coding — matches SPSS GLM
                # for both balanced and UNBALANCED designs.  Type II was previously used
                # for the main-effects-only case, which can give different main-effect
                # F-values from SPSS when cell sizes differ (unbalanced factorial).
                sum_coded_ivs = [f"C({_q(iv)}, Sum)" for iv in ivs]
                if self.anova_interact.isChecked():
                    factor_term_sc = " * ".join(sum_coded_ivs)
                else:
                    factor_term_sc = " + ".join(sum_coded_ivs)
                cov_term_sc = " + " + " + ".join(_q(c) for c in covs) if covs else ""
                formula = f"{_q(dv)} ~ {factor_term_sc}{cov_term_sc}"
                model = smf.ols(formula, data=data_sub).fit()
                aov = sm.stats.anova_lm(model, typ=3)
                aov = aov.drop("Intercept", errors="ignore")
                ss_type_label = "Type III (SPSS-equivalent)"
                
                if 'Residual' in aov.index:
                    aov['Partial η²'] = aov['sum_sq'] / (aov['sum_sq'] + aov.loc['Residual', 'sum_sq'])
                    aov.loc['Residual', 'Partial η²'] = np.nan
                
                out += f"<h2>ANOVA / ANCOVA Results ({ss_type_label} Sums of Squares)</h2>"
                out += f"<p><b>Dependent Variable Analyzed:</b> {dv}</p>"
                out += "<table class='apa'><tr><th>Source</th><th>Sum of Sq.</th><th>df</th><th>F-value</th><th>p-value</th><th>Partial η²</th></tr>"
                for row in aov.itertuples():
                    source = _clean_term(row.Index).replace(' \u00d7 ', ' &times; ')
                    ss = self.fmt(row.sum_sq)
                    df_v = str(int(round(row.df))) if abs(row.df - round(row.df)) < 1e-9 else self.fmt(row.df)
                    f_v = self.fmt(row.F) if hasattr(row, 'F') and not pd.isna(row.F) else ""
                    p_v = row._4 if hasattr(row, '_4') else np.nan
                    
                    if pd.isna(p_v): p_str = ""
                    elif p_v < 0.05: p_str = f"<span class='sig'>{self.fmt(p_v, True)}</span>"
                    else: p_str = self.fmt(p_v, True)
                    
                    eta = self.fmt(getattr(row, '_5', np.nan)) if hasattr(row, '_5') else ""
                    out += f"<tr><td style='text-align:left;'>{source}</td><td>{ss}</td><td>{df_v}</td><td>{f_v}</td><td>{p_str}</td><td>{eta}</td></tr>"
                
                out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, the factor (or interaction) has a significant effect. Partial η² is the effect size (0.01=Small, 0.06=Medium, 0.14=Large).</div>"

                # FIX: first_iv must be defined BEFORE the ANCOVA block below that uses it.
                # It was previously assigned on line ~6650 (after this block), causing Python's
                # scope analysis to treat it as 'local but not yet assigned' → UnboundLocalError.
                first_iv = ivs[0]

                # ── ANCOVA: Adjusted Means + Homogeneity of Regression Slopes ─
                if covs:
                    out += "<h3>ANCOVA: Adjusted Group Means</h3>"
                    out += ("<div style='font-size:12.5px;color:#6B7280;margin:0 0 6px 0;'>"
                            "Estimated marginal (adjusted) means: covariates held at their grand mean"
                            + (", other factors averaged with equal weights" if len(ivs) > 1 else "")
                            + " (identical to R <code>emmeans(model, ~ " + str(first_iv) + ")</code>). Raw means are shown for comparison.</div>")
                    out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Raw Mean</th><th>Adjusted Mean</th><th>SE</th><th>95% CI</th>"
                    for cov in covs:
                        out += f"<th>Covariate ({cov}) Mean</th>"
                    out += "</tr>"
                    try:
                        _emm = {r['level']: r for r in _emm_means(model, data_sub, first_iv, list(ivs), list(covs))}
                        for grp_val, grp_df in data_sub.groupby(first_iv):
                            _e = _emm.get(grp_val)
                            out += (f"<tr><td><b>{grp_val}</b></td><td>{len(grp_df)}</td><td>{self.fmt(grp_df[dv].mean())}</td>"
                                    f"<td>{self.fmt(_e['emmean'] if _e else np.nan)}</td><td>{self.fmt(_e['se'] if _e else np.nan)}</td>"
                                    f"<td>[{self.fmt(_e['lo'] if _e else np.nan)}, {self.fmt(_e['hi'] if _e else np.nan)}]</td>")
                            for cov in covs:
                                out += f"<td>{self.fmt(grp_df[cov].mean())}</td>"
                            out += "</tr>"
                    except Exception as e:
                        out += f"<tr><td colspan='6'>Could not compute adjusted means: {e}</td></tr>"
                    out += "</table>"

                    # Homogeneity of regression slopes test
                    out += "<h3>Homogeneity of Regression Slopes (ANCOVA Assumption)</h3>"
                    try:
                        cov_inter_terms = " + ".join(
                            [f"C({_q(first_iv)}):{_q(cov)}" for cov in covs]
                        )
                        formula_slopes = f"{_q(dv)} ~ C({_q(first_iv)}) + {' + '.join(_q(c) for c in covs)} + {cov_inter_terms}"
                        model_slopes = smf.ols(formula_slopes, data=data_sub).fit()
                        aov_slopes   = sm.stats.anova_lm(model_slopes, typ=3)
                        inter_keys   = [k for k in aov_slopes.index if ':' in k and first_iv in k]
                        if inter_keys:
                            for ik in inter_keys:
                                ik_p = aov_slopes.loc[ik, 'PR(>F)']
                                ik_f = aov_slopes.loc[ik, 'F']
                                ok   = ik_p > 0.05
                                col  = '#334155' if ok else '#B85450'
                                icon = '✅ Assumption met' if ok else '⚠ Assumption violated — slopes differ across groups'
                                out += (f"<div style='background:#F9FAFB;border-left:4px solid {col};"
                                        f"padding:8px 12px;margin:6px 0;font-size:13px;'>"
                                        f"<b>{ik}:</b> F = {self.fmt(ik_f)}, {self.apa_p(ik_p)} "
                                        f"<span style='color:{col};font-weight:bold;'>{icon}</span>"
                                        f"<br><small>A significant interaction means the covariate–DV relationship "
                                        f"differs across groups, violating a key ANCOVA assumption. "
                                        f"Consider stratified analyses or a moderation approach.</small></div>")
                    except Exception as e:
                        out += f"<p style='color:#6B7280;font-size:12px;'>Slopes test error: {e}</p>"
                
                # APA write-up for the first factor's main effect (covers the common one-way case cleanly)
                main_effect_row = None
                for row_idx in aov.index:
                    if _clean_term(row_idx) == str(first_iv):
                        main_effect_row = aov.loc[row_idx]
                        break
                if main_effect_row is not None and 'Residual' in aov.index:
                    out += self.build_apa_writeup("ANOVA", {
                        "dv": dv, "iv_term": first_iv, "covs": covs, "others": ivs[1:],
                        "f_val": main_effect_row.get('F', np.nan),
                        "df1": int(main_effect_row['df']) if not pd.isna(main_effect_row['df']) else "—",
                        "df2": int(aov.loc['Residual', 'df']) if not pd.isna(aov.loc['Residual', 'df']) else "—",
                        "p": main_effect_row.get('PR(>F)', np.nan),
                        "eta2": main_effect_row.get('Partial η²', np.nan),
                    })

                min_group_n = data_sub.groupby(first_iv).size().min() if first_iv in data_sub.columns else len(data_sub)
                out += self.build_sample_size_warning(int(min_group_n), "anova")

                # Levene's test for homogeneity of variance across the first factor's groups
                # -- a standard prerequisite check for ANOVA, alongside the post-hoc tests below.
                try:
                    lev_groups = [g[dv].values for _, g in data_sub.groupby(list(ivs) if len(ivs) > 1 else first_iv) if len(g) > 1]
                    if len(lev_groups) >= 2:
                        levene_stat, levene_p = stats.levene(*lev_groups, center='median')
                        lev_status = "Violated" if levene_p < 0.05 else "Pass"
                        lev_color = "#B85450" if levene_p < 0.05 else "#334155"
                        out += (f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; margin:6px 0; font-size:13px;'>"
                                f"<b>Levene's Test for Equality of Variances (Brown-Forsythe, median-centred)</b> (across <i>{' &times; '.join(ivs)}</i> "
                                f"{'cells' if len(ivs) > 1 else 'groups'}): W = {self.fmt(levene_stat)}, {self.apa_p(levene_p)} &mdash; "
                                f"<span style='color:{lev_color};'><b>{lev_status}</b></span> "
                                f"({'variances differ; consider Welch / Games-Howell' if levene_p < 0.05 else 'equal variances assumption holds'}).</div>")
                        welch_note = ""
                        # Welch's heteroscedastic one-way ANOVA (R: oneway.test(var.equal = FALSE)), one-way designs only
                        if len(ivs) == 1 and not covs and len(lev_groups) >= 2:
                            try:
                                _wf, _wdf1, _wdf2, _wp = _welch_anova(lev_groups)
                                welch_note = (
                                    f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; "
                                    f"padding:8px 12px; margin:6px 0; font-size:13px;'>"
                                    f"<b>Welch's ANOVA</b> (robust to unequal variances; R <code>oneway.test</code>): "
                                    f"<i>F</i>({_wdf1}, {_wdf2:.2f}) = {self.fmt(_wf)}, {self.apa_p(_wp)}"
                                    + (" &mdash; recommended because Levene's test is violated." if levene_p < 0.05 else ".") + "</div>")
                            except Exception:
                                welch_note = ""
                        if welch_note:
                            out += welch_note
                except Exception:
                    pass

                # Kruskal-Wallis (non-parametric one-way alternative), only meaningful for the
                # classic single-DV, single-factor design -- skipped for MANOVA/factorial designs
                # where there's no single well-defined non-parametric equivalent here.
                if self.anova_kw.isChecked() and len(ivs) == 1 and not covs:
                    try:
                        kw_groups = [g[dv].values for _, g in data_sub.groupby(first_iv) if len(g) > 0]
                        if len(kw_groups) >= 2:
                            kw_stat, kw_p = stats.kruskal(*kw_groups)
                            kw_sig = f"<span class='sig'>{self.apa_p(kw_p)}</span>" if kw_p < 0.05 else self.apa_p(kw_p)
                            out += "<h2>Kruskal-Wallis Test (Non-Parametric)</h2>"
                            out += (
                                f"<p>H({len(kw_groups)-1}) = {self.fmt(kw_stat)}, {kw_sig}</p>"
                                f"<div class='interpret'><i>Note.</i> The Kruskal-Wallis H test (Kruskal &amp; Wallis, 1952) "
                                f"compares the ranked distributions of <i>{dv}</i> across <i>{first_iv}</i> groups without "
                                f"assuming normality or equal variances. A significant result (p &lt; .05) indicates at "
                                f"least one group's distribution differs; consider Dunn's test (not yet implemented here) "
                                f"or pairwise Mann-Whitney U tests with a Bonferroni correction for post-hoc comparisons.</div>"
                            )
                    except Exception:
                        pass
                elif self.anova_kw.isChecked():
                    out += ("<p style='color:#6B7280; font-size:13px;'><i>Kruskal-Wallis was requested but skipped: "
                            "it requires exactly one Dependent Variable, one Fixed Factor, and no Covariates.</i></p>")
                
                out += "<h2>Post-Hoc Pairwise Comparisons</h2>"
                post_hoc_run = False
                # Games-Howell when Levene's test is violated (one factor, no covariates), Tukey HSD otherwise
                try:
                    _levene_violated = bool(levene_p < 0.05) if ('levene_p' in locals() and np.isfinite(levene_p)) else False
                except Exception:
                    _levene_violated = False

                for iv in ivs:
                    uniq_groups = data_sub[iv].unique()
                    if len(uniq_groups) > 2:
                        post_hoc_run = True
                        out += f"<h3>Pairwise comparisons for {dv} across {iv}</h3>"
                        if (covs or len(ivs) > 1):
                            try:
                                _rows = _emm_pairwise_tukey(model, data_sub, iv, list(ivs), list(covs))
                                out += ("<div style='font-size:12.5px;color:#6B7280;margin:0 0 6px 0;'>Model-based comparisons of estimated marginal means "
                                        "(equivalent to R <code>emmeans</code> + Tukey adjustment): covariates held at their means, other factors "
                                        "averaged with equal weights, model error term.</div>")
                                out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th><th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th>"
                                        "<th>t</th><th>p-value (Tukey adj.)</th><th>95% CI [Lower, Upper]</th></tr>")
                                for _r in _rows:
                                    _bp = f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True)
                                    out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td><td>{self.fmt(_r['se'])}</td>"
                                            f"<td>{self.fmt(_r['t'])}</td><td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td></tr>")
                                out += "</table>"
                            except Exception as _e:
                                out += f"<p style='color:#B85450;font-size:12px;'>Could not compute model-based comparisons: {_e}</p>"
                            continue
                        if _levene_violated:
                            _gh = _games_howell(data_sub[dv].values, data_sub[iv].values)
                            out += ("<div style='background:#F8F7F5;border-left:2px solid #C5C2BE;"
                                    "padding:6px 12px;margin:6px 0;font-size:12.5px;'>"
                                    "ℹ Levene's test was violated — showing <b>Games-Howell</b> "
                                    "post-hoc comparisons (Welch SE and df per pair; do not assume equal variances).</div>")
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th>"
                                    "<th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th><th>t</th><th>df</th>"
                                    "<th>p-value (Games-Howell adj.)</th><th>95% CI [Lower, Upper]</th><th>Hedges' g</th></tr>")
                            for _r in _gh:
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True))
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td>"
                                        f"<td>{self.fmt(_r['se'])}</td><td>{self.fmt(_r['t'])}</td><td>{self.fmt(_r['df'])}</td>"
                                        f"<td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td><td>{self.fmt(_r['hedges_g'])}</td></tr>")
                            out += "</table>"
                            out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                    "<i>Note.</i> Games-Howell (1976) controls the familywise error rate without assuming equal variances or equal "
                                    "group sizes (R: <code>rstatix::games_howell_test</code>).</div>")
                        else:
                            _tk = _tukey_hsd(data_sub[dv].values, data_sub[iv].values)
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th>"
                                    "<th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th><th>p-value (Tukey adj.)</th>"
                                    "<th>95% CI [Lower, Upper]</th><th>Reject H₀?</th></tr>")
                            for _r in _tk:
                                _sig = _r['p'] < 0.05
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _sig else self.fmt(_r['p'], True))
                                _reject_str = ("<span style='color:#334155;font-weight:700;'>Yes</span>" if _sig else "No")
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td>"
                                        f"<td>{self.fmt(_r['se'])}</td><td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td>"
                                        f"<td>{_reject_str}</td></tr>")
                            out += "</table>"
                            out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                    "<i>Note.</i> Tukey HSD (Tukey-Kramer for unequal group sizes) controls the familywise error rate across all "
                                    "pairwise comparisons (R: <code>TukeyHSD(aov(...))</code>). CI excludes 0 when H₀ is rejected.</div>")
                if not post_hoc_run:
                    out += ("<p style='color:#6B7280;'><i>No post-hoc tests run — "
                            "no factor had more than 2 distinct groups.</i></p>")

                tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
                self.anova_tabs.addTab(tv, f"ANOVA ({timestamp})")

                # ── ANOVA reproducible syntax tab ──────────────────────────────
                _anova_ivs_r   = " * ".join(f"`{v}`" for v in ivs)
                _anova_covs_r  = (" + " + " + ".join(f"`{v}`" for v in covs)) if covs else ""
                _anova_dv_r    = f"`{dv}`"
                _anova_ivs_py  = '", "'.join(ivs)
                _anova_formula = f"{dv} ~ {' + '.join(ivs + covs)}"
                _syn_anova_html = self.get_apa_css() + self.apa_banner() + (
                    "<h2>Reproducible Syntax</h2>"
                    "<p style='font-size:13px;'>Replace <code>your_data</code> with your actual data frame name.</p>"
                    "<h3>R (ez package — recommended for ANOVA)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"library(ez)\n\n"
                    f"# Add a participant ID column if not already present\nyour_data$ID &lt;- 1:nrow(your_data)\n\n"
                    f"# Between-subjects ANOVA\nezANOVA(\n"
                    f"  data   = your_data,\n"
                    f"  dv     = {repr(dv)},\n"
                    f"  wid    = ID,\n"
                    f"  between = c({', '.join(repr(v) for v in ivs)})"
                    + (f",\n  covariate = c({', '.join(repr(v) for v in covs)})" if covs else "")
                    + f",\n  detailed = TRUE,  # shows SS, MSE, partial eta-squared\n  type = 3         # Type III SS (matches SPSS default)\n)\n"
                    + (f"\n# Post-hoc pairwise comparisons\nTukeyHSD(aov({dv} ~ {_anova_ivs_r}, data = your_data))\n" if len(ivs) == 1 else "")
                    + "</pre>"
                    "<h3>Python (pingouin — simplest)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"import pingouin as pg\n\n"
                    f"# Between-subjects ANOVA\nresult = pg.anova(\n"
                    f"  data    = your_data,\n"
                    f"  dv      = '{dv}',\n"
                    f"  between = ['{_anova_ivs_py}'],\n"
                    + (f"  covariate = {covs},\n" if covs else "")
                    + f"  detailed= True\n"
                    f")\nprint(result)\n\n"
                    + (f"# Post-hoc (Tukey)\npost_hoc = pg.pairwise_tukey(data=your_data, dv='{dv}', between='{ivs[0]}')\nprint(post_hoc)\n" if len(ivs) == 1 else "")
                    + "</pre>"
                    "<div class='interpret'><i>Note.</i> Type III Sums of Squares is used throughout PsyStat (matching SPSS defaults). "
                    "Specify <code>type = 3</code> in R to match.</div>"
                )
                _syn_anova_tv = QTextEdit(); _syn_anova_tv.setReadOnly(True); _syn_anova_tv.setHtml(_syn_anova_html)
                self.anova_tabs.addTab(_syn_anova_tv, f"Syntax ({timestamp})")

                # Raincloud plot is hard-coded to trigger alongside One-Way ANOVA
                # (single factor, no covariates, no interaction needed for a clean group comparison).
                if len(ivs) == 1 and not covs:
                    try:
                        group_dict = {str(k): v[dv].values for k, v in data_sub.groupby(first_iv)}
                        rc_widget = self.build_raincloud_plot(group_dict, dv, title=f"{dv} by {first_iv}")
                        if rc_widget is not None:
                            self.anova_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
                    except Exception:
                        pass
            
            else:
                dv_str = " + ".join(_q(d) for d in dvs)
                formula = f"{dv_str} ~ {factor_term}{cov_term}"
                manova = MANOVA.from_formula(formula, data=data_sub)
                res = manova.mv_test()
                
                out += "<h2>MANOVA Results (Multivariate Tests)</h2>"
                out += f"<p><b>Dependent Variables Analyzed:</b> {', '.join(dvs)}</p>"
                out += "<table class='apa'><tr><th>Effect</th><th>Statistic</th><th>Value</th><th>F-value</th><th>Num DF</th><th>Den DF</th><th>p-value</th></tr>"
                for effect in res.results:
                    if effect == 'Intercept': continue
                    stats_df = res.results[effect]['stat']
                    for stat_name in ['Wilks\' lambda', 'Pillai\'s trace']:
                        if stat_name in stats_df.index:
                            row = stats_df.loc[stat_name]
                            val = self.fmt(row['Value'])
                            f_v = self.fmt(row['F Value'])
                            ndf = self.fmt(row['Num DF'])
                            ddf = self.fmt(row['Den DF'])
                            p_v = row['Pr > F']
                            
                            p_str = "" if pd.isna(p_v) else (f"<span class='sig'>{self.fmt(p_v, True)}</span>" if p_v<0.05 else self.fmt(p_v, True))
                            out += f"<tr><td style='text-align:left;'><b>{_clean_term(effect)}</b></td><td style='text-align:left;'>{stat_name}</td><td>{val}</td><td>{f_v}</td><td>{ndf}</td><td>{ddf}</td><td>{p_str}</td></tr>"
                
                out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Hair et al., 2010):</b> MANOVA tests whether mean differences among groups on a combination of DVs are likely to have occurred by chance. A significant Wilks' Lambda or Pillai's Trace (p < .05) indicates the groups differ significantly on the combined dependent variables.</div>"
                
                out += "<h2>Univariate Post-Hoc Pairwise Comparisons (Tukey HSD)</h2>"
                post_hoc_run = False
                for curr_dv in dvs:
                    for curr_iv in ivs:
                        if len(data_sub[curr_iv].unique()) > 2:
                            post_hoc_run = True
                            out += f"<h3>Dependent Variable: {curr_dv} across {curr_iv} groups</h3>"
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th><th>Mean Diff (Group 2 &minus; Group 1)</th>"
                                    "<th>SE</th><th>p-value (Tukey adj.)</th><th>95% CI [Lower, Upper]</th></tr>")
                            for _r in _tukey_hsd(data_sub[curr_dv].values, data_sub[curr_iv].values):
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True))
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td><td>{self.fmt(_r['se'])}</td>"
                                        f"<td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td></tr>")
                            out += "</table>"
                if not post_hoc_run:
                    out += "<p style='color:#6B7280;'><i>No post-hoc tests run because no categorical factor had more than 2 distinct groups.</i></p>"

                tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
                self.anova_tabs.addTab(tv, f"MANOVA ({timestamp})")

            self.anova_tabs.setCurrentIndex(self.anova_tabs.count() - 1)
        except Exception as e:
            self.anova_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def run_repeated_measures(self):
        self._lock_run_btn('_btn_run_rm', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_rm', '▶ Run Repeated Measures Test'))
        """
        Runs Repeated-Measures ANOVA (parametric) and/or the Friedman test
        (non-parametric) on 3+ repeated-measure columns (e.g. Pretest/Midtest/
        Posttest) belonging to the same subjects. The app stores data wide (one
        column per timepoint), but statsmodels' AnovaRM requires long format
        (subject id, condition, value), so the wide selection is melted first.
        """
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for repeated measures analysis.\n"
                "Install with: pip install statsmodels")
            return
        measures = [i.text() for i in self.rm_vars.selectedItems()]
        if len(measures) < 3:
            QMessageBox.warning(self, "Select Variables", "Please select at least 3 repeated-measure columns (use the Paired T-Test in Compare Means for exactly 2 time points).")
            return

        try:
            data = self.df[measures].dropna().reset_index(drop=True)
            _assert_variation(data, measures, min_n=3, what='the repeated-measures ANOVA')
            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Repeated Measures: {' → '.join(measures)}</h2>"
            out += self.build_missing_data_note(self.df, measures, len(data))
            out += self.build_sample_size_warning(len(data), "anova")

            if self.rm_show_desc.isChecked():
                out += self.build_repeated_measures_descriptives_table(data, measures)

            if len(data) < 3:
                raise ValueError("Not enough complete cases (need at least 3 subjects with no missing data across all selected measures).")

            # Long-format reshape: one row per (subject, condition) pair, as required
            # by statsmodels.stats.anova.AnovaRM (Hsu, 1994 framework).
            data_long = data.copy()
            data_long['_subject_id'] = data_long.index
            long_df = pd.melt(data_long, id_vars=['_subject_id'], value_vars=measures,
                               var_name='_condition', value_name='_value')

            run_type = self.rm_test_type.currentText()
            run_parametric = "ANOVA" in run_type or run_type == "Both"
            run_friedman = "Friedman" in run_type or run_type == "Both"

            if run_parametric:
                try:
                    pg = _get_pingouin()      # lazy-loaded; PINGOUIN_AVAILABLE is None until this is called
                    if PINGOUIN_AVAILABLE:
                        # pingouin.rm_anova provides Mauchly's W, Greenhouse-Geisser ε,
                        # Huynh-Feldt ε, and corrected p-values — matching SPSS GLM output.
                        pg_result = pg.rm_anova(
                            data=long_df, dv='_value',
                            within='_condition', subject='_subject_id',
                            detailed=True, correction=True
                        )
                        row0 = pg_result.iloc[0]
                        # pingouin >= 0.6 renamed its columns (p-unc -> p_unc, W-spher -> W_spher, ...) and returns the
                        # degrees of freedom as 'DF' (effect row, error row); older versions used ddof1 / ddof2.
                        # Accept both so the sphericity test works whichever version is installed.
                        def _pgc(*names, _row=row0):
                            for _n in names:
                                if _n in _row.index and pd.notna(_row[_n]):
                                    try:
                                        return float(_row[_n])
                                    except (TypeError, ValueError):
                                        pass
                            return None
                        f_val = _pgc('F')
                        df1   = _pgc('ddof1', 'DF')
                        df2   = _pgc('ddof2')
                        if df2 is None and len(pg_result) > 1 and 'DF' in pg_result.columns:
                            df2 = float(pg_result.iloc[1]['DF'])
                        p_val = _pgc('p-unc', 'p_unc')

                        # Sphericity diagnostics
                        p_spher   = _pgc('p-spher', 'p_spher')
                        has_spher = p_spher is not None
                        w_spher   = _pgc('W-spher', 'W_spher')
                        eps_gg    = _pgc('eps')
                        p_gg      = _pgc('p-GG-corr', 'p_GG_corr')

                        out += "<h2>Repeated-Measures ANOVA</h2>"
                        out += ("<table class='apa'><tr><th>Source</th><th>F-value</th><th>df (Num)</th><th>df (Den)</th>"
                                "<th>p-value (uncorrected)</th><th>Partial &eta;&sup2;</th><th>Generalised &eta;&sup2;</th></tr>")
                        p_str = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                        _ss_eff, _ss_err = _pgc('SS'), None
                        try:
                            _ss_err = float(pg_result.iloc[1]['SS'])
                        except Exception:
                            pass
                        _np2 = (_ss_eff / (_ss_eff + _ss_err)) if (_ss_eff is not None and _ss_err is not None) else None
                        _ng2 = _pgc('ng2')
                        _fi = lambda v: str(int(round(v))) if v is not None and abs(v - round(v)) < 1e-9 else self.fmt(v)
                        out += (f"<tr><td style='text-align:left;'>{', '.join(measures)}</td><td>{self.fmt(f_val)}</td><td>{_fi(df1)}</td><td>{_fi(df2)}</td>"
                                f"<td>{p_str}</td><td>{self.fmt(_np2) if _np2 is not None else '—'}</td><td>{self.fmt(_ng2) if _ng2 is not None else '—'}</td></tr>")
                        out += "</table>"
                        # Sphericity-corrected tests (Greenhouse-Geisser and Huynh-Feldt, as car::Anova / afex in R)
                        _eg = _pgc('eps')
                        if _eg is not None and df1 and df2:
                            _kk, _nn = int(round(df1)) + 1, int(round(df2 / df1)) + 1
                            _hf = (_nn * (_kk - 1) * _eg - 2) / ((_kk - 1) * (_nn - 1 - (_kk - 1) * _eg))
                            _rows = [("Greenhouse-Geisser", min(_eg, 1.0)), ("Huynh-Feldt", min(max(_hf, _eg), 1.0))]
                            out += ("<table class='apa'><tr><th>Correction</th><th>&epsilon;</th><th>df (Num)</th><th>df (Den)</th><th>F-value</th><th>p-value (corrected)</th></tr>")
                            for _nm, _e in _rows:
                                _pc = float(stats.f.sf(f_val, df1 * _e, df2 * _e))
                                out += (f"<tr><td style='text-align:left;'>{_nm}</td><td>{self.fmt(_e)}</td><td>{self.fmt(df1 * _e)}</td><td>{self.fmt(df2 * _e)}</td>"
                                        f"<td>{self.fmt(f_val)}</td><td>{self.apa_p(_pc)}</td></tr>")
                            out += "</table>"

                        # Sphericity section
                        if p_spher is not None:
                            spher_violated = p_spher < 0.05
                            spher_color  = "#B85450" if spher_violated else "#334155"
                            spher_icon   = "⚠" if spher_violated else "✔"
                            spher_status = "VIOLATED" if spher_violated else "Assumed"
                            out += (
                                f"<div style='background:#F9FAFB; border-left:4px solid {spher_color}; "
                                f"padding:8px 12px; margin:10px 0; font-size:13px;'>"
                                f"<b>Mauchly's Test of Sphericity:</b> "
                                f"W = {self.fmt(w_spher)}, {self.apa_p(p_spher)} &mdash; "
                                f"<span style='color:{spher_color}; font-weight:bold;'>{spher_icon} Sphericity {spher_status}</span>"
                            )
                            if eps_gg is not None:
                                gg_p_str = self.apa_p(p_gg) if p_gg is not None else "N/A"
                                gg_p_fmt = f"<span class='sig'>{gg_p_str}</span>" if p_gg is not None and p_gg < 0.05 else gg_p_str
                                out += (
                                    f"<br>Greenhouse-Geisser &epsilon; = {self.fmt(eps_gg)}, "
                                    f"GG-corrected {gg_p_fmt}"
                                )
                            if spher_violated:
                                out += (
                                    "<br><i>Recommendation: report the GG-corrected p-value above. "
                                    "If &epsilon; &ge; .75, Huynh-Feldt correction is a less conservative alternative.</i>"
                                )
                            out += "</div>"

                        out += (
                            "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, "
                            "at least one timepoint/condition differs from the others. Sphericity is tested via "
                            "Mauchly's W; when violated, use the Greenhouse-Geisser corrected p-value.</div>"
                        )
                    else:
                        # Fallback: statsmodels AnovaRM (no sphericity correction)
                        aovrm = AnovaRM(long_df, depvar='_value', subject='_subject_id', within=['_condition'])
                        res = aovrm.fit()
                        res_table = res.anova_table
                        f_val = res_table.loc['_condition', 'F Value']
                        df1   = res_table.loc['_condition', 'Num DF']
                        df2   = res_table.loc['_condition', 'Den DF']
                        p_val = res_table.loc['_condition', 'Pr > F']

                        out += "<h2>Repeated-Measures ANOVA</h2>"
                        out += "<table class='apa'><tr><th>Source</th><th>F-value</th><th>df (Num)</th><th>df (Den)</th><th>p-value</th></tr>"
                        p_str = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                        out += f"<tr><td style='text-align:left;'>{', '.join(measures)}</td><td>{self.fmt(f_val)}</td><td>{self.fmt(df1)}</td><td>{self.fmt(df2)}</td><td>{p_str}</td></tr>"
                        out += "</table>"
                        out += (
                            "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, at least "
                            "one timepoint/condition differs from the others. <b>Warning:</b> Install <code>pingouin</code> "
                            "to enable Mauchly's sphericity test and GG/HF corrections.</div>"
                        )

                    if not pd.isna(p_val) and p_val < 0.05:
                        out += "<h3>Post-Hoc Pairwise Comparisons (Paired T-Tests, Bonferroni-corrected)</h3>"
                        out += self.build_pairwise_corrected_table(data, measures, paired=True)
                except Exception as e:
                    out += f"<p class='warn'>Repeated-Measures ANOVA could not be computed: {str(e)}</p>"

            if run_friedman:
                try:
                    arrays = [data[m].values for m in measures]
                    fr_stat, fr_p = stats.friedmanchisquare(*arrays)
                    out += "<h2>Friedman Test (Non-Parametric)</h2>"
                    fr_p_str = f"<span class='sig'>{self.apa_p(fr_p)}</span>" if fr_p < 0.05 else self.apa_p(fr_p)
                    out += (f"<p>χ²({len(measures)-1}, N = {len(data)}) = {self.fmt(fr_stat)}, {fr_p_str}, "
                            f"Kendall's <i>W</i> = {self.fmt(fr_stat / (len(data) * (len(measures) - 1)))}</p>")
                    out += (
                        "<div class='interpret'><i>Note.</i> The Friedman test (Friedman, 1937) is the non-parametric "
                        "equivalent of repeated-measures ANOVA: it ranks each subject's scores across conditions "
                        "instead of using raw values, so it does not require normally distributed residuals or "
                        "sphericity. A significant result (p &lt; .05) indicates at least one condition differs; "
                        "consider Wilcoxon signed-rank pairwise comparisons with a Bonferroni correction as a post-hoc "
                        "follow-up.</div>"
                    )
                    if not pd.isna(fr_p) and fr_p < 0.05:
                        out += "<h3>Post-Hoc Pairwise Comparisons (Wilcoxon Signed-Rank, Bonferroni-corrected)</h3>"
                        out += self.build_pairwise_corrected_table(data, measures, paired=True, nonparametric=True)
                except Exception as e:
                    out += f"<p class='warn'>Friedman test could not be computed: {str(e)}</p>"

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.anova_tabs.addTab(tv, f"Repeated Measures ({timestamp})")

            # Raincloud-style visual: one "group" per timepoint, reusing the same
            # raincloud builder used for independent t-tests / one-way ANOVA.
            try:
                group_dict = {m: data[m].values for m in measures}
                rc_widget = self.build_raincloud_plot(group_dict, "Value", title="Repeated Measures by Timepoint/Condition")
                if rc_widget is not None:
                    self.anova_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
            except Exception:
                pass

            self.anova_tabs.setCurrentIndex(self.anova_tabs.count() - 1)
        except Exception as e:
            self.anova_tabs.addTab(_make_err_tab(e), "⚠ Error")

    # ==========================================
    # MODULE 6: REGRESSION
    # ==========================================
    def init_regression_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Regression:</b> Determine how strongly independent variables predict a dependent variable. Includes Standard (OLS), Logistic, Polynomial, and Penalized (Ridge/Lasso) Regression models.")


        mg = QGroupBox("Model Configuration")
        mg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        mgl = QFormLayout(mg)
        mgl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        mgl.setVerticalSpacing(5)
        
        self.reg_type = QComboBox()
        self.reg_type.addItems([
            "Linear Regression (OLS - Hierarchical & Moderation)", 
            "Logistic Regression (Binary Y)", 
            "Multinomial Logistic Regression (Nominal Y, 3+ Categories)",
            "Ordinal Logistic Regression (Ordered Y, 3+ Categories)",
            "Polynomial Regression (Quadratic)", 
            "Ridge Regression (L2 Regularization)", 
            "Lasso Regression (L1 Regularization)"
        ])
        self.reg_type.setToolTip(
            "Linear: continuous Y.\n"
            "Logistic: binary Y (exactly 2 categories), e.g. pass/fail.\n"
            "Multinomial Logistic: nominal Y with 3+ unordered categories, e.g. preferred brand A/B/C.\n"
            "Ordinal Logistic: ordered Y with 3+ ranked categories, e.g. low/medium/high satisfaction.\n"
            "Polynomial: continuous Y with a curved (quadratic) relationship to predictors.\n"
            "Ridge/Lasso: continuous Y with many/collinear predictors, trading some bias for stability."
        )
        mgl.addRow("Regression Model Type:", self.reg_type)
        
        self.reg_dv = QComboBox(); self.enable_drag_drop_combo(self.reg_dv); mgl.addRow("Dependent Variable (Y):", self.reg_dv)
        cl.addWidget(mg)
        
        pg = QGroupBox("Predictors (Independent Variables)")
        pg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        pgl = QVBoxLayout(pg)
        pgl.setSpacing(5)
        
        self.reg_block1 = QListWidget(); self.reg_block1.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block1.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 1 (Controls / All Predictors for Non-OLS):", self.reg_block1, "Block 1 Predictors")
        
        self.reg_block2 = QListWidget(); self.reg_block2.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block2.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 2 (Main Predictors - Hierarchical OLS Only):", self.reg_block2, "Block 2 Predictors")
        
        self.reg_block3 = QListWidget(); self.reg_block3.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block3.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 3 (Additional Predictors / Interactions):", self.reg_block3, "Block 3 Predictors")
        
        self.reg_remove_outliers = QCheckBox("Remove Outliers Before Running (Cook's D)")
        self.reg_remove_outliers.setChecked(False)
        self.reg_remove_outliers.setToolTip(
            "When checked, cases flagged by Cook's Distance are excluded before fitting.\n"
            "Choose threshold below: 4/N (recommended), 1.0 (SPSS default), or custom."
        )
        pgl.addWidget(self.reg_remove_outliers)
        _cook_row = QHBoxLayout()
        _cook_lbl = QLabel("Cook's D threshold:")
        _cook_lbl.setWordWrap(True); _cook_lbl.setMinimumWidth(1)
        self.reg_cook_threshold = QComboBox()
        self.reg_cook_threshold.addItems(["4/N  (recommended — sensitive)", "1.0  (SPSS default — lenient)", "0.5  (moderate)"])
        self.reg_cook_threshold.setToolTip(
            "4/N  — flags ~top 5% of influential cases; recommended by Fox (1991) and Field (2013)\n"
            "1.0  — SPSS default; much more lenient; rarely flags any case in typical datasets\n"
            "0.5  — compromise between the two"
        )
        _cook_row.addWidget(_cook_lbl)
        _cook_row.addWidget(self.reg_cook_threshold)
        pgl.addLayout(_cook_row)

        btn = QPushButton("▶ Run Regression")
        self._btn_run_reg = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_regression)
        pgl.addWidget(btn)
        
        cl.addWidget(pg)
        

        tab, self.reg_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_regression(self):
        self._lock_run_btn('_btn_run_reg', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_reg', '▶ Run Regression'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for regression analysis.\n"
                "Install with: pip install statsmodels")
            return
        dv = self.reg_dv.currentText()
        
        b1_raw = [i.text() for i in self.reg_block1.selectedItems()]
        b2_raw = [i.text() for i in self.reg_block2.selectedItems()]
        b3_raw = [i.text() for i in self.reg_block3.selectedItems()]
        
        b1 = list(dict.fromkeys(b1_raw))
        b2 = [x for x in b2_raw if x not in b1]
        b3 = [x for x in b3_raw if x not in b1 + b2]
        
        all_ivs = list(dict.fromkeys(b1 + b2 + b3))
        
        reg_type = self.reg_type.currentText()
        if not dv or not all_ivs: return
        
        try:
            data = self.df[[dv] + all_ivs].dropna()
            _assert_variation(data, [dv] + all_ivs, min_n=len(all_ivs) + 3, what='the regression')
            Y = data[dv]

            # Pre-screening outlier removal (Cook's D > 4/N) when requested
            _outlier_notice = ''
            if "Linear" in reg_type and hasattr(self, 'reg_remove_outliers') and self.reg_remove_outliers.isChecked():
                try:
                    import statsmodels.api as _sm
                    _X_pre = _sm.add_constant(data[all_ivs])
                    _m_pre = _sm.OLS(data[dv], _X_pre).fit()
                    _cooks, _ = _m_pre.get_influence().cooks_distance
                    _cook_sel = getattr(self, 'reg_cook_threshold', None)
                    if _cook_sel is not None:
                        _cook_txt = _cook_sel.currentText()
                        if '1.0' in _cook_txt:
                            _threshold = 1.0
                        elif '0.5' in _cook_txt:
                            _threshold = 0.5
                        else:
                            _threshold = 4 / max(len(data), 1)
                    else:
                        _threshold = 4 / max(len(data), 1)
                    _outlier_mask = _cooks > _threshold
                    _n_removed = int(_outlier_mask.sum())
                    if _n_removed > 0:
                        data = data[~_outlier_mask].reset_index(drop=True)
                        Y = data[dv]
                        _outlier_notice = (f"<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:8px 12px; "
                                f"margin:8px 0; font-size:13px; color:#78350F;'>"
                                f"⚠ <b>Outlier removal:</b> {_n_removed} case(s) with Cook's D > {_threshold:.4f} "
                                f"were excluded before fitting. N analysed = {len(data)}.</div>")
                except Exception:
                    pass  # If outlier detection fails, proceed with full dataset
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            total_n_reg = len(self.df[[dv] + all_ivs])
            clean_n_reg = len(data)
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Model Summary ({reg_type.split('(')[0].strip()})</h2>" + _outlier_notice
            out += (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Dependent Variable (Y): <b>{dv}</b> &nbsp;|&nbsp; "
                f"Predictors: <b>{', '.join(all_ivs)}</b><br>"
                f"Total N in dataset: <b>{total_n_reg}</b> &nbsp;|&nbsp; "
                f"Complete cases (listwise): <b>{clean_n_reg}</b>"
                + (f" &nbsp;|&nbsp; <b>{total_n_reg - clean_n_reg} rows excluded</b> due to missing data on these variables." if clean_n_reg < total_n_reg else " &nbsp;|&nbsp; No missing data on these variables.")
                + f" &nbsp;|&nbsp; Model: <b>{reg_type.split('(')[0].strip()}</b>."
                + "</div>"
            )
            out += self.build_missing_data_note(self.df, [dv] + all_ivs, len(data))

            # ── Descriptive Statistics for all model variables ───────────
            import scipy.stats as _sc_reg
            _desc_cols = [dv] + [v for v in all_ivs if not _is_text_col(data[v])]
            out += '<h3>Descriptive Statistics</h3>'
            out += ("<table class='apa'><tr><th>Variable</th><th>Role</th><th>N</th>"
                    "<th>Mean</th><th>Median</th><th>SD</th><th>Min</th><th>Max</th>"
                    "<th>Skewness</th><th>Kurtosis</th></tr>")
            for _vc in _desc_cols:
                try:
                    _dv2 = data[_vc].values.astype(float)
                    _nv, _mv = len(_dv2), _dv2.mean()
                    _sdv = _dv2.std(ddof=1) if _nv>1 else 0.0
                    _skv = float(_sc_reg.skew(_dv2, bias=False)) if _nv>2 else float('nan')
                    _kuv = float(_sc_reg.kurtosis(_dv2, bias=False)) if _nv>3 else float('nan')
                    _role = 'Outcome (Y)' if _vc == dv else 'Predictor (X)'
                    out += (f"<tr><td>{_vc}</td><td>{_role}</td><td>{_nv}</td>"
                            f"<td>{_mv:.3f}</td><td>{float(np.median(_dv2)):.3f}</td>"
                            f"<td>{_sdv:.3f}</td><td>{_dv2.min():.3f}</td><td>{_dv2.max():.3f}</td>"
                            f"<td>{_skv:.3f}</td><td>{_kuv:.3f}</td></tr>")
                except Exception:
                    pass
            out += '</table>'

            cases_per_predictor = len(data) / max(len(all_ivs), 1)
            if cases_per_predictor < 10:
                out += (
                    "<div style='background:#FDF4F4; border-left:2px solid #B85450; padding:8px 12px; "
                    "margin:10px 0; font-size:13px; color:#7F1D1D;'>"
                    f"⚠ <b>Low cases-to-predictor ratio:</b> N = {len(data)} with {len(all_ivs)} predictor(s) "
                    f"gives only {cases_per_predictor:.1f} cases per predictor. Regression models are commonly "
                    "recommended to have at least 10–20 cases per predictor to avoid overfitting and unstable "
                    "coefficient estimates (Green, 1991). Results are still reported below, but treat coefficients "
                    "and R² with caution.</div>"
                )
            
            out += f"<div style='background-color:#EFF3F8; border-left: 3px solid #334155; padding: 10px; margin-bottom: 12px; color:#1B5E3B;'>"
            out += f"<b>Target / Dependent Variable (Y):</b> {dv}</div>"

            if "Linear" in reg_type:
                models = []
                
                if len(b1) > 0:
                    X1 = sm.add_constant(data[b1])
                    models.append(('Model 1 (Block 1)', sm.OLS(Y, X1).fit(), data[b1]))
                if len(b2) > 0:
                    X2 = sm.add_constant(data[b1 + b2])
                    models.append(('Model 2 (Block 1+2)', sm.OLS(Y, X2).fit(), data[b1 + b2]))
                if len(b3) > 0:
                    X3 = sm.add_constant(data[b1 + b2 + b3])
                    models.append(('Model 3 (Block 1+2+3)', sm.OLS(Y, X3).fit(), data[b1 + b2 + b3]))
                    
                if not models:
                    X_all = sm.add_constant(data[all_ivs])
                    models.append(('Final Model', sm.OLS(Y, X_all).fit(), data[all_ivs]))
                    
                final_model = models[-1][1]
                X_final = sm.add_constant(models[-1][2])
                res = final_model.resid
                
                asm = self.get_apa_css() + self.apa_banner() + "<h2>Classic Assumption Tests (Final Model)</h2><table class='apa'><tr><th>Assumption</th><th>Metric</th><th>Value</th><th>Cut-off Guidelines</th><th>Status</th></tr>"

                vif_details = ""
                max_vif = 1
                vif_table_html = ""
                if X_final.shape[1] > 1:
                    vifs = [(X_final.columns[i], variance_inflation_factor(X_final.values, i))
                            for i in range(1, X_final.shape[1])]
                    max_vif = max([v[1] for v in vifs]) if vifs else 1
                    # Inline summary for assumptions row
                    vif_details = "<br>".join(
                        [f"<span style='font-size:12px;color:{'#B85450' if v>10 else '#D97706' if v>5 else 'inherit'};'>"
                         f"{k}: VIF = {self.fmt(v)}, Tolerance = {self.fmt(1/v if v>0 else np.nan)}"
                         f"{'  ⚠ SEVERE' if v>10 else '  ⚠ Moderate' if v>5 else ''}</span>"
                         for k, v in vifs]
                    )
                    # Full standalone VIF table appended after assumptions
                    vif_table_html = (
                        "<h3>Multicollinearity Diagnostics — VIF & Tolerance</h3>"
                        "<table class='apa'><tr><th>Predictor</th><th>VIF</th>"
                        "<th>Tolerance (1/VIF)</th><th>Status</th></tr>"
                    )
                    for k, v in vifs:
                        tol = 1 / v if v > 0 else np.nan
                        if v > 10:
                            _vs = "<span style='color:#B85450;font-weight:600;'>⚠ Severe (&gt;10)</span>"
                        elif v > 5:
                            _vs = "<span style='color:#D97706;font-weight:bold;'>⚠ Moderate (&gt;5)</span>"
                        else:
                            _vs = "<span style='color:#334155;'>✅ OK (&lt;5)</span>"
                        vif_table_html += (f"<tr><td style='text-align:left;'><b>{k}</b></td>"
                                           f"<td>{self.fmt(v)}</td><td>{self.fmt(tol)}</td>"
                                           f"<td>{_vs}</td></tr>")
                    vif_table_html += ("</table>"
                                       "<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                       "<i>Note.</i> VIF &lt; 5 = no concern; 5–10 = moderate; &gt;10 = severe multicollinearity "
                                       "(Hair et al., 2010). Tolerance = 1/VIF; values &lt; 0.10 indicate a problem.</div>")

                v_stat = "<span class='sig'>Pass</span>" if max_vif < 5 else ("<span class='warn'>Moderate</span>" if max_vif < 10 else "<span style='color:#B85450;font-weight:600;'>⚠ Severe</span>")
                asm += (f"<tr><td style='text-align:left; vertical-align:top;'>Multicollinearity</td>"
                        f"<td style='vertical-align:top;'>Max VIF</td>"
                        f"<td style='vertical-align:top;'>Max VIF: <b>{self.fmt(max_vif)}</b><br>{vif_details}</td>"
                        f"<td style='vertical-align:top;'>&lt; 5 (acceptable); &lt; 10 (Hair et al., 2010)</td>"
                        f"<td style='vertical-align:top;'>{v_stat}</td></tr>")
                
                dw = durbin_watson(res)
                dw_stat = "<span class='sig'>Pass</span>" if 1.5 <= dw <= 2.5 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Auto-Correlation</td><td>Durbin-Watson</td><td>{self.fmt(dw)}</td><td>1.5 - 2.5 (Field, 2013)</td><td>{dw_stat}</td></tr>"
                
                bp_p = het_breuschpagan(res, final_model.model.exog)[1]
                bp_stat = "<span class='sig'>Pass</span>" if bp_p > 0.05 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Homoscedasticity</td><td>Breusch-Pagan p-val</td><td>{self.fmt(bp_p, True)}</td><td>&gt; .05 (Field, 2013)</td><td>{bp_stat}</td></tr>"

                sk, ku = stats.skew(res, bias=False), stats.kurtosis(res, bias=False)
                norm_stat = "<span class='sig'>Pass</span>" if abs(sk)<2 and abs(ku)<7 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Skew / Kurtosis</td><td>Sk: {self.fmt(sk)}<br>Ku: {self.fmt(ku)}</td><td>|Sk| &lt; 2, |Ku| &lt; 7 (Kim, 2013)</td><td>{norm_stat}</td></tr>"

                shapiro_w, shapiro_p = (np.nan, np.nan)
                if 3 <= len(res) <= 5000:
                    try:
                        shapiro_w, shapiro_p = stats.shapiro(res)
                    except Exception:
                        shapiro_w, shapiro_p = (np.nan, np.nan)
                if not np.isnan(shapiro_p):
                    sw_stat = "<span class='sig'>Pass</span>" if shapiro_p > 0.05 else "<span class='warn'>Violated</span>"
                    asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Shapiro-Wilk</td><td>W = {self.fmt(shapiro_w)}<br>{self.apa_p(shapiro_p)}</td><td>p &gt; .05 (Shapiro &amp; Wilk, 1965)</td><td>{sw_stat}</td></tr>"
                else:
                    asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Shapiro-Wilk</td><td colspan='3' style='color:#9CA3AF;'>N/A (requires 3–5000 residuals)</td></tr>"

                # --- Outliers & Influential Cases (Cook's Distance, studentized residuals, leverage) ---
                outlier_table_html = ""
                try:
                    influence = final_model.get_influence()
                    cooks_d, _ = influence.cooks_distance
                    student_resid = influence.resid_studentized_external
                    leverage = influence.hat_matrix_diag
                    n_obs = len(cooks_d)
                    cooks_threshold = 4 / n_obs if n_obs > 0 else np.nan

                    n_flagged_cooks = int(np.sum(cooks_d > cooks_threshold)) if n_obs > 0 else 0
                    n_flagged_resid = int(np.sum(np.abs(student_resid) > 3))
                    max_cooks = np.max(cooks_d) if n_obs > 0 else np.nan

                    outlier_stat = "<span class='sig'>Pass</span>" if (n_flagged_cooks == 0 and n_flagged_resid == 0) else "<span class='warn'>Review</span>"
                    asm += (f"<tr><td style='text-align:left; vertical-align:top;'>Outliers &amp; Influence</td>"
                            f"<td style='vertical-align:top;'>Cook's D / Studentized Resid.</td>"
                            f"<td style='vertical-align:top;'>Max Cook's D: <b>{self.fmt(max_cooks)}</b><br>"
                            f"{n_flagged_cooks} case(s) &gt; 4/N<br>{n_flagged_resid} case(s) with |resid| &gt; 3</td>"
                            f"<td style='vertical-align:top;'>Cook's D &lt; 4/N (Cook, 1977)<br>|Studentized resid| &lt; 3</td>"
                            f"<td style='vertical-align:top;'>{outlier_stat}</td></tr>")

                    flagged_idx = sorted(set(np.where(cooks_d > cooks_threshold)[0]) | set(np.where(np.abs(student_resid) > 3)[0]))
                    if flagged_idx:
                        row_index_labels = data.index[flagged_idx] if hasattr(data, 'index') else flagged_idx
                        rows_html = ""
                        for pos, orig_idx in zip(flagged_idx, row_index_labels):
                            rows_html += (f"<tr><td>{orig_idx}</td><td>{self.fmt(cooks_d[pos])}</td>"
                                          f"<td>{self.fmt(student_resid[pos])}</td><td>{self.fmt(leverage[pos])}</td></tr>")
                        outlier_table_html = (
                            "<h3 style='margin-top:18px;'>Flagged Influential Cases</h3>"
                            "<table class='apa'><tr><th>Row (Dataset Index)</th><th>Cook's Distance</th><th>Studentized Residual</th><th>Leverage (h)</th></tr>"
                            f"{rows_html}</table>"
                            "<p style='font-size:12.5px; color:#6B7280;'><i>These cases disproportionately influence the regression fit. "
                            "Inspect them for data entry errors before deciding whether to retain, transform, or exclude them — "
                            "exclusion should be justified and reported, never done purely to improve significance.</i></p>"
                        )
                except Exception:
                    asm += "<tr><td style='text-align:left;'>Outliers &amp; Influence</td><td colspan='4' style='color:#9CA3AF;'>Could not be computed for this model.</td></tr>"
                
                asm += "</table><div class='interpret'><i>Note.</i> <b>Assumption Guidelines:</b><br>"
                asm += "<b>Multicollinearity (VIF):</b> VIF &lt; 5 = no concern; 5–10 = moderate; &gt;10 = severe (Hair et al., 2010). Tolerance = 1/VIF; &lt; 0.10 indicates a problem.<br>"
                asm += "<b>Auto-Correlation (Durbin-Watson):</b> Values between 1.5 and 2.5 are generally acceptable (Field, 2013).<br>"
                asm += "<b>Homoscedasticity (Breusch-Pagan):</b> A p-value &gt; .05 indicates residuals have roughly equal variance.<br>"
                asm += "<b>Normality (Skew/Kurtosis):</b> Absolute Skewness &lt; 2 and Kurtosis &lt; 7 suggest normal distribution of residuals (Kim, 2013).<br>"
                asm += "<b>Normality (Shapiro-Wilk):</b> A p-value &gt; .05 indicates the residuals do not significantly deviate from a normal distribution. Shapiro-Wilk is a formal significance test and is more sensitive than skew/kurtosis with larger samples (n &gt; ~300), where it can flag trivial deviations as significant — always interpret it alongside the Normal P-P/Q-Q plot rather than in isolation.<br>"
                asm += "<b>Outliers &amp; Influence:</b> Cook's Distance flags cases that disproportionately pull the regression coefficients; a common rule of thumb is D &gt; 4/N (Cook, 1977). Studentized residuals beyond ±3 flag cases the model fits poorly. Neither test alone proves a case should be removed.</div>"
                asm += outlier_table_html
                # Append the standalone VIF table (only if multiple predictors)
                if vif_table_html:
                    asm += vif_table_html
                
                # Store assumption HTML — will be added as Tab 1 after Results is built
                _asm_html_for_tab = asm

                out += ("<table class='apa'><tr><th>Model</th><th>R²</th><th>Adj. R²</th>"
                        "<th>R² Change (ΔR²)</th><th>df₁</th><th>df₂</th>"
                        "<th>F Change</th><th>Sig. F Change</th></tr>")

                prev_r2 = 0
                prev_df1 = 0
                prev_df2 = 0

                for i, (m_name, m_fit, m_data) in enumerate(models):
                    r2   = m_fit.rsquared
                    df1  = int(m_fit.df_model)
                    df2  = int(m_fit.df_resid)
                    r2_diff    = r2 - prev_r2
                    change_df1 = df1 - prev_df1 if i > 0 else df1
                    f_change   = ((r2_diff / change_df1) / ((1 - r2) / df2)
                                  if change_df1 > 0 and df2 > 0 else np.nan)
                    p_change   = (stats.f.sf(f_change, change_df1, df2)
                                  if not np.isnan(f_change) else np.nan)
                    bold_p     = (f"<span class='sig'>{self.fmt(p_change, True)}</span>"
                                  if (not np.isnan(p_change) and p_change < 0.05)
                                  else self.fmt(p_change, True) if not np.isnan(p_change) else "—")
                    out += (f"<tr><td style='text-align:left;'>{m_name}</td>"
                            f"<td>{self.fmt(r2)}</td><td>{self.fmt(m_fit.rsquared_adj)}</td>"
                            f"<td><b>{self.fmt(r2_diff)}</b></td>"
                            f"<td>{change_df1}</td><td>{df2}</td>"
                            f"<td>{self.fmt(f_change) if not np.isnan(f_change) else '—'}</td>"
                            f"<td>{bold_p}</td></tr>")
                    prev_r2 = r2
                    prev_df1 = df1
                    prev_df2 = df2

                out += ("</table>"
                        "<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                        "<i>Note.</i> ΔR² = change in R² from previous model. F Change tests whether "
                        "the new block of predictors explains a statistically significant additional "
                        "proportion of variance (Cohen et al., 2003). df₁ = predictors added; "
                        "df₂ = N − total predictors in model − 1.</div>")
                
                for m_name, m_fit, m_data in models:
                    out += (f"<h2>Coefficients ({m_name})</h2>"
                            f"<table class='apa'><tr><th>Predictor</th><th>B</th>"
                            f"<th>95% CI [LL, UL]</th>"
                            f"<th>Std. β</th><th>SE</th><th>t</th><th>p</th><th>sr²</th></tr>")
                    # Semi-partial r² (unique variance explained)
                    try:
                        _influence_m = m_fit.get_influence()
                        _n_m = m_fit.nobs
                        _k_m = m_fit.df_model
                    except Exception:
                        _influence_m = None
                    for col in m_fit.params.index:
                        b   = m_fit.params[col]
                        se  = m_fit.bse[col]
                        t_val = m_fit.tvalues[col]
                        p   = m_fit.pvalues[col]
                        # 95% CI from the model's conf_int()
                        try:
                            ci_lo, ci_hi = m_fit.conf_int().loc[col]
                        except Exception:
                            ci_lo, ci_hi = np.nan, np.nan
                        # Standardised beta
                        std_b = b * (data[col].std() / Y.std()) if col != 'const' and Y.std() > 0 else "-"
                        # Semi-partial r² = (t² / df_resid) * (1 - R²) ... simplified: (t/df)² * (1-R²)
                        if col != 'const' and m_fit.df_resid > 0:
                            sr2 = (t_val**2 / m_fit.df_resid) * (1 - m_fit.rsquared)
                            sr2_str = self.fmt(abs(sr2))
                        else:
                            sr2_str = "—"
                        bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        ci_str = f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]" if not np.isnan(ci_lo) else "—"
                        out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                                f"<td>{self.fmt(b)}</td>"
                                f"<td style='font-size:12px;'>{ci_str}</td>"
                                f"<td>{self.fmt(std_b) if std_b != '-' else '—'}</td>"
                                f"<td>{self.fmt(se)}</td><td>{self.fmt(t_val)}</td>"
                                f"<td>{bp}</td><td>{sr2_str}</td></tr>")
                    out += "</table>"

                out += ("<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013; Cohen et al., 2003):</b> "
                        "B = unstandardised coefficient (unit change in Y per 1-unit change in X). "
                        "95% CI = confidence interval for B; CIs that exclude zero match p &lt; .05. "
                        "Std. β = standardised beta (compare predictor importance on common scale). "
                        "sr² = squared semi-partial correlation (unique % of Y variance this predictor adds beyond all others)."
                        "</div>")
                
                out += self.build_apa_writeup("Regression", {
                    "dv": dv, "r2": final_model.rsquared, "f_val": final_model.fvalue,
                    "df1": int(final_model.df_model), "df2": int(final_model.df_resid),
                    "p": final_model.f_pvalue,
                })
                
                # ── Append syntax inline at the bottom of Results (no separate tab) ──
                _block_args = []
                _acc = []
                for _bi, _bv in enumerate([b1, b2, b3], 1):
                    if _bv:
                        _acc = _acc + list(_bv)
                        _block_args.append(f"model{_bi} &lt;- lm({dv} ~ {' + '.join(_acc)}, data = your_data)")
                _r_preds  = " + ".join(all_ivs)
                _py_preds = "', '".join(all_ivs)
                out += (
                    "<h2>Reproducible Syntax</h2>"
                    "<p style='font-size:13px; color:#374151;'>Copy these commands to reproduce this "
                    "analysis in R or Python. Replace <code>your_data</code> with your data frame name.</p>"
                    "<h3>R (base + lm)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"# Linear Regression — PsyStat equivalent\n"
                    f"model &lt;- lm({dv} ~ {_r_preds}, data = your_data)\n"
                    f"summary(model)\n"
                    + (f"\n# Hierarchical (blockwise) R² change\n"
                       f"{chr(10).join(_block_args)}\n"
                       f"anova({', '.join('model' + str(i) for i in range(1, len(_block_args) + 1))})   # F change test\n"
                       if (b2 or b3) else "")
                    + (f"\n# Standardized beta coefficients\nlibrary(lm.beta)\nlm.beta(model)\n" if all_ivs else "")
                    + "</pre>"
                    "<h3>Python (statsmodels)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"import statsmodels.api as sm\n\n"
                    f"X = sm.add_constant(your_data[['{_py_preds}']])\n"
                    f"model = sm.OLS(your_data['{dv}'], X).fit()\n"
                    f"print(model.summary())\n"
                    "</pre>"
                    "<div class='interpret'><i>Note.</i> Syntax reproduces this exact model. "
                    "Pasting into R or Python with the same dataset gives identical coefficients, R², and p-values.</div>"
                )

                # ── Tab 1 of 3: Assumptions ──────────────────────────────────
                t1 = QTextEdit(); t1.setReadOnly(True); t1.setHtml(_asm_html_for_tab)
                self.reg_tabs.addTab(t1, f"📋 Assumptions ({timestamp})")

                # ── Tab 2 of 3: Results + Syntax (combined) ──────────────────
                t_main = QTextEdit(); t_main.setReadOnly(True); t_main.setHtml(out)
                self.reg_tabs.addTab(t_main, f"📊 Results ({timestamp})")

                # ── Tab 3 of 3: Diagnostics — all 4 plots in one 2×2 figure ─
                # (Fit Plot · Normal P-P/Q-Q · Residuals vs Fitted · Cook's D)
                # Consolidating avoids tab proliferation while keeping every
                # essential diagnostic visible in a single scrollable panel.
                if MATPLOTLIB_AVAILABLE:
                    try:
                        _bg    = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        _ax_bg = '#374151' if self.is_dark_mode else '#F9FAFB'
                        _fg    = '#E5E7EB' if self.is_dark_mode else '#111827'
                        _gc    = '#4B5563' if self.is_dark_mode else '#D1D5DB'

                        def _style_ax(a):
                            a.set_facecolor(_ax_bg)
                            for sp in a.spines.values(): sp.set_edgecolor(_gc)
                            a.tick_params(colors=_fg, labelsize=9)
                            a.xaxis.label.set_color(_fg)
                            a.yaxis.label.set_color(_fg)
                            a.title.set_color(_fg)

                        def _make_single_fig():
                            f = Figure(figsize=(7, 5))
                            f.patch.set_facecolor(_bg)
                            return f

                        # ── Tab 1: Observed vs Predicted ─────────────────────
                        _fig1 = _make_single_fig()
                        _ax1  = _fig1.add_subplot(111)
                        _style_ax(_ax1)
                        predicted  = final_model.predict(X_final)
                        pred_std   = (predicted - predicted.mean()) / (predicted.std() or 1)
                        Y_std      = (Y - Y.mean()) / (Y.std() or 1)
                        _ax1.scatter(pred_std, Y_std, alpha=0.55, color='#334155',
                                     edgecolor='white', linewidth=0.4, s=35)
                        try:
                            self.plot_smooth_fit(_ax1, pd.Series(pred_std), Y_std, '#B85450')
                        except Exception:
                            pass
                        _ax1.set_xlabel("Predicted (Standardised)", fontsize=10)
                        _ax1.set_ylabel("Observed (Standardised)", fontsize=10)
                        _ax1.set_title(f"Observed vs. Predicted\n{dv}", fontsize=11, fontweight='bold')
                        _ax1.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig1.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig1), f"Obs vs Pred ({timestamp})")

                        # ── Tab 2: Residuals vs Fitted ────────────────────────
                        _fig2 = _make_single_fig()
                        _ax2  = _fig2.add_subplot(111)
                        _style_ax(_ax2)
                        predicted_rv = final_model.fittedvalues
                        res_rv       = final_model.resid
                        _ax2.scatter(predicted_rv, res_rv, alpha=0.5, color='#6366F1',
                                     edgecolors='white', linewidths=0.3, s=35)
                        _ax2.axhline(0, color='#B85450', linewidth=1.5, linestyle='--', alpha=0.8)
                        try:
                            _si   = np.argsort(np.array(predicted_rv))
                            _xs   = np.array(predicted_rv)[_si]
                            _ys   = np.array(res_rv)[_si]
                            _deg  = min(3, len(_xs) - 1)
                            if _deg >= 1:
                                _poly = np.polyfit(_xs, _ys, _deg)
                                _xl   = np.linspace(_xs.min(), _xs.max(), 200)
                                _ax2.plot(_xl, np.polyval(_poly, _xl),
                                          color='#F59E0B', linewidth=1.8, alpha=0.85)
                        except Exception:
                            pass
                        _ax2.set_xlabel("Fitted Values", fontsize=10)
                        _ax2.set_ylabel("Residuals", fontsize=10)
                        _ax2.set_title(f"Residuals vs. Fitted\nFunnel / pattern = heteroscedasticity", fontsize=11, fontweight='bold')
                        _ax2.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig2.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig2), f"Residuals ({timestamp})")

                        # ── Tab 3: Normal Q-Q of residuals ───────────────────
                        _fig3 = _make_single_fig()
                        _ax3  = _fig3.add_subplot(111)
                        _style_ax(_ax3)
                        try:
                            from scipy.stats import probplot as _probplot
                            (_qt, _qr), _ = _probplot(res_rv, dist='norm')
                            _ax3.scatter(_qt, _qr, alpha=0.55, color='#334155',
                                         edgecolor='white', linewidth=0.3, s=28)
                            _lo, _hi = min(_qt), max(_qt)
                            _ax3.plot([_lo, _hi], [_qr[0], _qr[-1]],
                                      color='#B85450', linewidth=1.5, linestyle='--')
                        except Exception:
                            _ax3.text(0.5, 0.5, "Q-Q plot unavailable",
                                      ha='center', va='center', color=_fg,
                                      transform=_ax3.transAxes, fontsize=11)
                        _ax3.set_xlabel("Theoretical Quantiles", fontsize=10)
                        _ax3.set_ylabel("Sample Quantiles", fontsize=10)
                        _ax3.set_title("Normal Q-Q — Residuals\nPoints near the line → normality OK", fontsize=11, fontweight='bold')
                        _ax3.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig3.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig3), f"Q-Q Plot ({timestamp})")

                        # ── Tab 4: Cook's Distance ────────────────────────────
                        _fig4 = _make_single_fig()
                        _ax4  = _fig4.add_subplot(111)
                        _style_ax(_ax4)
                        try:
                            _inf      = final_model.get_influence()
                            _cooks, _ = _inf.cooks_distance
                            _n_cd     = len(_cooks)
                            _cook_sel_diag = getattr(self, 'reg_cook_threshold', None)
                            if _cook_sel_diag is not None:
                                _ct = _cook_sel_diag.currentText()
                                _thresh_cd = (1.0 if '1.0' in _ct else (0.5 if '0.5' in _ct else 4/_n_cd)) if _n_cd > 0 else 0.0
                            else:
                                _thresh_cd = 4 / _n_cd if _n_cd > 0 else 0.0
                            _cols_cd  = ['#B85450' if d > _thresh_cd else '#334155' for d in _cooks]
                            _ax4.bar(range(_n_cd), _cooks, color=_cols_cd, alpha=0.7, width=0.8)
                            _ax4.axhline(_thresh_cd, color='#B85450', linestyle='--',
                                         linewidth=1.4, label=f"4/N threshold = {_thresh_cd:.4f}")
                            _ax4.legend(fontsize=9, facecolor=_bg, edgecolor=_gc, labelcolor=_fg)
                        except Exception:
                            _ax4.text(0.5, 0.5, "Cook's D unavailable",
                                      ha='center', va='center', color=_fg,
                                      transform=_ax4.transAxes, fontsize=11)
                        _ax4.set_xlabel("Observation Index", fontsize=10)
                        _ax4.set_ylabel("Cook's Distance", fontsize=10)
                        _ax4.set_title("Cook's Distance\nRed bars = influential cases (> 4/N)", fontsize=11, fontweight='bold')
                        _ax4.grid(True, axis='y', linestyle='--', alpha=0.25, color=_gc)
                        _fig4.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig4), f"Cook's D ({timestamp})")

                    except Exception:
                        pass
            
            elif "Multinomial" in reg_type:
                if Y.nunique() < 3:
                    raise ValueError("Multinomial Logistic Regression requires the Dependent Variable to have 3 or more categories. For exactly 2 categories, use 'Logistic Regression (Binary Y)' instead.")

                y_cat = pd.Series(pd.Categorical(Y, categories=sorted(Y.unique()), ordered=True), index=Y.index)
                categories = list(y_cat.cat.categories)
                y_codes = y_cat.cat.codes  # 0-indexed integer codes; statsmodels treats the lowest code as the reference category
                ref_category = categories[0]

                X2 = sm.add_constant(data[all_ivs])
                final_model = sm.MNLogit(y_codes, X2).fit(disp=0)

                _n_mn = len(y_codes)
                _ll0_mn  = final_model.llnull
                _llm_mn  = final_model.llf
                _cs_mn   = 1.0 - np.exp((2.0 / _n_mn) * (_ll0_mn - _llm_mn))
                _nk_mn   = _cs_mn / (1.0 - np.exp(2.0 * _ll0_mn / _n_mn))
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>Log-Likelihood (null model)</td><td>{self.fmt(_ll0_mn)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted model)</td><td>{self.fmt(_llm_mn)}</td></tr>"
                out += f"<tr><td>Pseudo R² — McFadden</td><td>{self.fmt(final_model.prsquared)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Cox &amp; Snell <i>(SPSS default)</i></td><td>{self.fmt(_cs_mn)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Nagelkerke <i>(SPSS default)</i></td><td>{self.fmt(_nk_mn)}</td></tr>"
                out += f"<tr><td>LLR p-value (omnibus model test)</td><td>{self.fmt(final_model.llr_pvalue, True)}</td></tr>"
                out += f"<tr><td>Reference Category</td><td>{ref_category}</td></tr>"
                out += "</table>"
                out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                        "margin:10px 0; font-size:12px; color:#1B5E3B;'>"
                        "<i>Note on R²:</i> SPSS reports Cox &amp; Snell and Nagelkerke by default. "
                        "McFadden values of 0.20–0.40 indicate excellent fit despite appearing lower. "
                        "Nagelkerke R² is rescaled to a 0–1 range and is most comparable to OLS R².</div>")
                out += (
                    f"<div class='interpret'><i>Note.</i> All coefficients below describe the log-odds of being in "
                    f"each category <b>relative to the reference category ({ref_category})</b> -- the category "
                    f"statsmodels assigns the lowest internal code to, which here is the first category in "
                    f"alphabetical/sorted order. There is one full set of coefficients per non-reference category.</div>"
                )

                # final_model.params is a DataFrame: rows = predictors, columns = one per
                # non-reference outcome category (statsmodels' MNLogit convention).
                for col_idx in final_model.params.columns:
                    cat_label = categories[col_idx + 1] if col_idx + 1 < len(categories) else f"Category {col_idx + 1}"
                    out += f"<h2>{cat_label} vs. {ref_category}</h2>"
                    out += "<table class='apa'><tr><th>Predictor</th><th>Log-Odds (B)</th><th>Odds Ratio (exp(B))</th><th>Std.Error</th><th>z-value</th><th>Sig. (p)</th></tr>"
                    for row in final_model.params.index:
                        b = final_model.params.loc[row, col_idx]
                        odds = np.exp(b)
                        se = final_model.bse.loc[row, col_idx]
                        z_val = final_model.tvalues.loc[row, col_idx]
                        p = final_model.pvalues.loc[row, col_idx]
                        bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        out += f"<tr><td style='text-align:left;'>{row}</td><td>{self.fmt(b)}</td><td>{self.fmt(odds)}</td><td>{self.fmt(se)}</td><td>{self.fmt(z_val)}</td><td>{bp}</td></tr>"
                    out += "</table>"

            elif "Ordinal" in reg_type:
                if Y.nunique() < 3:
                    raise ValueError("Ordinal Logistic Regression requires the Dependent Variable to have 3 or more ordered categories. For exactly 2 categories, use 'Logistic Regression (Binary Y)' instead.")

                y_cat = Y.astype('category')
                categories = list(y_cat.cat.categories)

                # OrderedModel's parameterization requires NO constant (explicit or implicit) --
                # adding one would make the thresholds unidentifiable (statsmodels docs). This is
                # the one regression branch in this app that must NOT call sm.add_constant().
                X_ord = data[all_ivs]
                from statsmodels.miscmodels.ordinal_model import OrderedModel  # deferred import
                _om = OrderedModel(y_cat, X_ord, distr='logit')
                model = _om.fit(method='bfgs', disp=0, maxiter=2000, gtol=1e-8)
                final_model = model
                _n_ord = len(y_cat)
                _cnt = y_cat.value_counts().reindex(categories).values.astype(float)
                _ll0_ord = float(np.sum(_cnt * np.log(_cnt / _n_ord)))
                _lr_ord = 2 * (model.llf - _ll0_ord)
                _lr_p_ord = float(stats.chi2.sf(_lr_ord, len(all_ivs)))

                n_thresholds = len(categories) - 1
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_ord}</td></tr>"
                out += f"<tr><td>Log-Likelihood (null, thresholds only)</td><td>{self.fmt(_ll0_ord)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted)</td><td>{self.fmt(final_model.llf)}</td></tr>"
                out += f"<tr><td>Model &chi;&sup2; (df = {len(all_ivs)})</td><td>{self.fmt(_lr_ord)}, {self.apa_p(_lr_p_ord)}</td></tr>"
                out += f"<tr><td>AIC</td><td>{self.fmt(final_model.aic)}</td></tr>"
                out += f"<tr><td>Category Order (low → high)</td><td>{' &lt; '.join(str(c) for c in categories)}</td></tr>"
                out += "</table>"
                out += (
                    f"<div style='background:#FFFBEB; border-left:4px solid #D97706; padding:8px 12px; margin:10px 0; "
                    f"font-size:13px; color:#78350F;'>⚠ <b>Category order matters:</b> this model assumes the "
                    f"category order shown above (alphabetical/sorted by default) reflects the TRUE low-to-high "
                    f"ordering of your outcome. If your categories are coded as text (e.g. \"Low\", \"Medium\", "
                    f"\"High\"), verify this sorts correctly -- if not, recode the variable numerically first "
                    f"(Data Management → Recode) so 1 = lowest, 2 = next, etc.</div>"
                )

                out += "<h2>Coefficients (Proportional Odds)</h2><table class='apa'><tr><th>Predictor</th><th>Log-Odds (B)</th><th>Odds Ratio (exp(B))</th><th>Std.Error</th><th>z-value</th><th>Sig. (p)</th></tr>"
                for row in all_ivs:
                    b = final_model.params[row]
                    odds = np.exp(b)
                    se = final_model.bse[row]
                    z_val = final_model.tvalues[row]
                    p = final_model.pvalues[row]
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += f"<tr><td style='text-align:left;'>{row}</td><td>{self.fmt(b)}</td><td>{self.fmt(odds)}</td><td>{self.fmt(se)}</td><td>{self.fmt(z_val)}</td><td>{bp}</td></tr>"
                out += "</table>"

                out += "<h3>Threshold (Cutpoint) Parameters</h3><table class='apa'><tr><th>Threshold</th><th>Value</th><th>SE</th></tr>"
                # statsmodels stores the first cut-point and log-increments; convert to the usual cut-points (as R's polr)
                _pv = np.asarray(final_model.params, dtype=float)
                _k = len(all_ivs)
                def _cuts(pv):
                    th = pv[_k:]
                    return np.concatenate([[th[0]], th[0] + np.cumsum(np.exp(th[1:]))])
                _cv = _cuts(_pv)
                _J = _sem_num_jac(lambda v: _cuts(v), _pv)
                _cse = np.sqrt(np.clip(np.diag(_J @ np.asarray(final_model.cov_params()) @ _J.T), 0, None))
                for i in range(min(n_thresholds, len(_cv))):
                    out += f"<tr><td style='text-align:left;'>{categories[i]} | {categories[i+1]}</td><td>{self.fmt(_cv[i])}</td><td>{self.fmt(_cse[i])}</td></tr>"
                out += "</table>"
                out += (
                    "<div class='interpret'><i>Note.</i> <b>Interpretation:</b> This is a proportional-odds model: "
                    "each predictor's effect on the odds of being in a higher vs. lower category is assumed constant "
                    "across all category thresholds. The Odds Ratio (exp(B)) represents the change in odds of being "
                    "in a higher category for a 1-unit increase in the predictor. This implementation does not test "
                    "the proportional-odds (parallel lines) assumption itself -- if predictors plausibly affect "
                    "different thresholds differently, treat results with caution.</div>"
                )

            elif "Logistic" in reg_type:
                if Y.nunique() != 2:
                    raise ValueError("Logistic regression requires the Dependent Variable to be Binary (exactly 2 unique values).")

                # Event coding as in R / SPSS: the higher (second sorted) value is modelled, i.e. P(Y = level 2),
                # independent of the order in which the values appear in the data.
                _logit_levels = sorted(Y.unique())
                y_mapped = (Y == _logit_levels[1]).astype(int)
                X2 = sm.add_constant(data[all_ivs])
                final_model = sm.Logit(y_mapped, X2).fit(disp=0)

                _n_lg  = len(y_mapped)
                _ll0_lg = final_model.llnull
                _llm_lg = final_model.llf
                _cs_lg  = 1.0 - np.exp((2.0 / _n_lg) * (_ll0_lg - _llm_lg))
                _nk_lg  = _cs_lg / (1.0 - np.exp(2.0 * _ll0_lg / _n_lg))

                # ── Hosmer-Lemeshow goodness-of-fit test ───────────────────────
                # Widely reported in SPSS logistic output; H₀: model fits well (p > .05)
                _hl_stat, _hl_p = np.nan, np.nan
                try:
                    _probs_hl = final_model.predict(X2)
                    _n_grp = 10
                    _df_hl  = pd.DataFrame({'prob': _probs_hl, 'obs': y_mapped.values})
                    _df_hl['decile'] = pd.qcut(_df_hl['prob'], _n_grp, labels=False, duplicates='drop')
                    _hl_obs  = _df_hl.groupby('decile')['obs'].sum()
                    _hl_exp  = _df_hl.groupby('decile')['prob'].sum()
                    _hl_n_grp = _df_hl.groupby('decile')['obs'].count()
                    _hl_stat = float(np.sum(
                        (_hl_obs - _hl_exp)**2 / (_hl_exp * (1 - _hl_exp / _hl_n_grp) + 1e-10)
                    ))
                    _hl_df_val = len(_hl_obs) - 2
                    _hl_p = float(stats.chi2.sf(_hl_stat, _hl_df_val))
                except Exception as _hl_e:
                    import sys as _s; print(f"[PsyStat] Hosmer-Lemeshow failed: {_hl_e}", file=_s.stderr)

                # ── Model fit summary table ────────────────────────────────────
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_lg}</td></tr>"
                out += f"<tr><td>Outcome modelled</td><td>P({dv} = {_logit_levels[1]}); reference category: {dv} = {_logit_levels[0]}</td></tr>"
                out += f"<tr><td>Log-Likelihood (null model, −2LL₀)</td><td>{self.fmt(-2*_ll0_lg)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted model, −2LL)</td><td>{self.fmt(-2*_llm_lg)}</td></tr>"
                out += f"<tr><td>Model χ² (df = {len(all_ivs)})</td><td>{self.fmt(-2*(_ll0_lg-_llm_lg))}, {self.apa_p(final_model.llr_pvalue)}</td></tr>"
                out += f"<tr><td>Pseudo R² — McFadden</td><td>{self.fmt(final_model.prsquared)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Cox &amp; Snell <i>(SPSS default)</i></td><td>{self.fmt(_cs_lg)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Nagelkerke <i>(SPSS default)</i></td><td>{self.fmt(_nk_lg)}</td></tr>"
                if not np.isnan(_hl_p):
                    _hl_ok = _hl_p > .05
                    _hl_icon = "Good fit" if _hl_ok else "Poor fit"
                    _hl_col  = "#334155" if _hl_ok else "#B85450"
                    out += (f"<tr><td>Hosmer-Lemeshow χ²</td>"
                            f"<td>{self.fmt(_hl_stat)}, {self.apa_p(_hl_p)} "
                            f"<span style='color:{_hl_col};font-weight:bold;'>{_hl_icon}</span>"
                            f"<br><small>p &gt; .05 indicates adequate model fit</small></td></tr>")
                out += "</table>"
                out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                        "margin:10px 0; font-size:12px; color:#1B5E3B;'>"
                        "<i>Note on R²:</i> SPSS reports Cox &amp; Snell and Nagelkerke by default. "
                        "McFadden values of 0.20–0.40 indicate excellent fit despite appearing lower. "
                        "Nagelkerke R² is rescaled to a 0–1 range and is most comparable to OLS R².</div>")

                # ── Coefficients table with 95% CI for OR ─────────────────────
                out += ("<h2>Coefficients</h2>"
                        "<table class='apa'><tr><th>Predictor</th><th>B (Log-Odds)</th>"
                        "<th>SE</th><th>Wald χ²</th><th>p</th>"
                        "<th>OR (exp B)</th><th>95% CI for OR</th></tr>")
                ci_logit = final_model.conf_int()  # CI on log-odds scale
                for col in final_model.params.index:
                    b    = final_model.params[col]
                    se   = final_model.bse[col]
                    z_val = final_model.tvalues[col]
                    wald = z_val**2
                    p    = final_model.pvalues[col]
                    odds = np.exp(b)
                    try:
                        or_lo = np.exp(ci_logit.loc[col, 0])
                        or_hi = np.exp(ci_logit.loc[col, 1])
                        or_ci = f"[{self.fmt(or_lo)}, {self.fmt(or_hi)}]"
                    except Exception:
                        or_ci = "—"
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                            f"<td>{self.fmt(b)}</td><td>{self.fmt(se)}</td>"
                            f"<td>{self.fmt(wald)}</td><td>{bp}</td>"
                            f"<td><b>{self.fmt(odds)}</b></td><td style='font-size:12px;'>{or_ci}</td></tr>")
                out += ("</table>"
                        "<div class='interpret'><i>Note.</i> OR = Odds Ratio (exp(B)). "
                        "OR &gt; 1 = higher predictor value increases odds of outcome. "
                        "95% CI for OR excludes 1.0 when p &lt; .05. "
                        "Wald χ² = (B/SE)². Hosmer-Lemeshow test (p &gt; .05) indicates adequate model fit.</div>")

                # ── Classification table (SPSS default output) ────────────────
                try:
                    _probs_ct = final_model.predict(X2)
                    _pred_ct  = (_probs_ct >= 0.5).astype(int)
                    _ct = pd.crosstab(y_mapped, _pred_ct,
                                      rownames=['Observed'], colnames=['Predicted'])
                    _cats = sorted(y_mapped.unique())
                    _cat0, _cat1 = _logit_levels[0], _logit_levels[1]
                    # Overall accuracy
                    _acc = (_pred_ct == y_mapped.values).mean()
                    out += (f"<h2>Classification Table (Cut-off = 0.5)</h2>"
                            f"<table class='apa'><tr><th>Observed</th>"
                            f"<th>Predicted: {_cat0}</th><th>Predicted: {_cat1}</th>"
                            f"<th>% Correct</th></tr>")
                    for _obs_cat, _obs_val in [(0, _cat0), (1, _cat1)]:
                        _n_obs_total = (y_mapped == _obs_cat).sum()
                        _n_correct   = int(_ct.loc[_obs_cat, _obs_cat]) if _obs_cat in _ct.index and _obs_cat in _ct.columns else 0
                        _n_wrong     = _n_obs_total - _n_correct
                        _pct_correct = 100 * _n_correct / _n_obs_total if _n_obs_total > 0 else np.nan
                        out += (f"<tr><td>{_obs_val}</td>"
                                f"<td>{'<b>' if _obs_cat==0 else ''}{_n_correct if _obs_cat==0 else _n_wrong}{'</b>' if _obs_cat==0 else ''}</td>"
                                f"<td>{'<b>' if _obs_cat==1 else ''}{_n_correct if _obs_cat==1 else _n_wrong}{'</b>' if _obs_cat==1 else ''}</td>"
                                f"<td>{_pct_correct:.1f}%</td></tr>")
                    out += f"<tr style='background:#EFF3F8;'><td><b>Overall %</b></td><td colspan='2'></td><td><b>{_acc*100:.1f}%</b></td></tr>"
                    out += "</table>"
                except Exception:
                    pass

                # ── ROC curve + AUC ───────────────────────────────────────────
                if MATPLOTLIB_AVAILABLE:
                    try:
                        from sklearn.metrics import roc_curve, roc_auc_score
                        _probs_roc = final_model.predict(X2)
                        _auc = roc_auc_score(y_mapped, _probs_roc)
                        _fpr, _tpr, _ = roc_curve(y_mapped, _probs_roc)
                        _fig_roc = Figure(figsize=(6.5, 5.5))
                        _ax_roc = _fig_roc.add_subplot(111)
                        _bg2 = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        _fg2 = '#E5E7EB' if self.is_dark_mode else '#111827'
                        _ax_roc.set_facecolor('#374151' if self.is_dark_mode else '#F9FAFB')
                        _fig_roc.patch.set_facecolor(_bg2)
                        for sp in _ax_roc.spines.values(): sp.set_edgecolor('#4B5563' if self.is_dark_mode else '#D1D5DB')
                        _ax_roc.tick_params(colors=_fg2)
                        _ax_roc.plot(_fpr, _tpr, color='#334155', lw=2.0,
                                     label=f'ROC curve (AUC = {_auc:.3f})')
                        _ax_roc.plot([0,1],[0,1], color='#9CA3AF', lw=1.5, linestyle='--',
                                     label='Chance (AUC = 0.500)')
                        _ax_roc.fill_between(_fpr, _tpr, alpha=0.08, color='#334155')
                        _ax_roc.set_xlabel('False Positive Rate (1 − Specificity)', color=_fg2, fontsize=11)
                        _ax_roc.set_ylabel('True Positive Rate (Sensitivity)', color=_fg2, fontsize=11)
                        _ax_roc.set_title('ROC Curve — Binary Logistic Regression\n'
                                          f'AUC = {_auc:.3f}  '
                                          f'({"Excellent" if _auc>=.90 else "Good" if _auc>=.80 else "Fair" if _auc>=.70 else "Poor"})',
                                          color=_fg2, fontsize=10, fontweight='bold')
                        _ax_roc.legend(facecolor=_bg2, edgecolor='#4B5563',
                                       labelcolor=_fg2, fontsize=9)
                        _ax_roc.set_xlim([0, 1]); _ax_roc.set_ylim([0, 1.02])
                        _fig_roc.tight_layout()
                        _chart_roc = self.make_zoomable_chart(_fig_roc)
                        # Store ROC chart — added as Tab 3 "Diagnostics" after Results
                        _logit_roc_chart = _chart_roc
                        out += (f"<div style='background:#EFF3F8;border-left:2px solid #334155;"
                                f"padding:8px 12px;margin:10px 0;font-size:13px;'>"
                                f"<b>AUC = {_auc:.3f}</b> — "
                                f"{'Excellent (≥ .90)' if _auc>=.90 else 'Good (.80–.89)' if _auc>=.80 else 'Fair (.70–.79)' if _auc>=.70 else 'Poor (< .70)'} "
                                f"discrimination. AUC = .50 = chance; .70–.80 = acceptable; ≥ .90 = excellent "
                                f"(Hosmer &amp; Lemeshow, 2000). See the Diagnostics tab for the ROC plot.</div>")
                    except ImportError:
                        out += ("<div style='background:#FEF3C7;border-left:4px solid #D97706;"
                                "padding:8px 12px;margin:8px 0;font-size:13px;'>"
                                "ℹ ROC curve / AUC requires scikit-learn: <code>pip install scikit-learn</code></div>")

            elif "Polynomial" in reg_type:
                X_poly = data[all_ivs].copy()
                for col in all_ivs:
                    X_poly[f"{col}^2"] = X_poly[col] ** 2
                
                X2 = sm.add_constant(X_poly)
                final_model = sm.OLS(Y, X2).fit()
                
                out += "<table class='apa'><tr><th>Model</th><th>R²</th><th>Adj. R²</th><th>F-value</th><th>Sig. F Change</th></tr>"
                out += f"<tr><td>Polynomial Model (Degree 2)</td><td>{self.fmt(final_model.rsquared)}</td><td>{self.fmt(final_model.rsquared_adj)}</td><td>{self.fmt(final_model.fvalue)}</td><td>{self.fmt(final_model.f_pvalue, True)}</td></tr>"
                out += "</table>"
                
                out += "<h2>Coefficients</h2><table class='apa'><tr><th>Predictor</th><th>Unstandardized B</th><th>Std.Error</th><th>t-value</th><th>Sig. (p)</th></tr>"
                for col in final_model.params.index:
                    b, se, t_val, p = final_model.params[col], final_model.bse[col], final_model.tvalues[col], final_model.pvalues[col]
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += f"<tr><td style='text-align:left;'>{col}</td><td>{self.fmt(b)}</td><td>{self.fmt(se)}</td><td>{self.fmt(t_val)}</td><td>{bp}</td></tr>"
                out += "</table>"
                out += self.build_apa_writeup("Regression", {
                    "dv": dv, "r2": final_model.rsquared, "f_val": final_model.fvalue,
                    "df1": int(final_model.df_model), "df2": int(final_model.df_resid),
                    "p": final_model.f_pvalue,
                })

            elif "Ridge" in reg_type or "Lasso" in reg_type:
                if not SKLEARN_AVAILABLE: raise ImportError("scikit-learn is required for Ridge/Lasso.")
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    _lazy_load_sklearn()
                finally:
                    QApplication.restoreOverrideCursor()
                
                _alpha_en = 0.0 if "Ridge" in reg_type else 1.0
                _Xv, _yv = data[all_ivs].to_numpy(dtype=float), Y.to_numpy(dtype=float)
                _cv = _glmnet_cv(_Xv, _yv, _alpha_en)
                _Xs, _yc, _mx, _sx, _my = _glmnet_std(_Xv, _yv)
                _n_pen = len(_yv)

                def _fit_at(lam):
                    bs = _glmnet_beta(_Xs, _yc, lam, _alpha_en)
                    bo = bs / _sx
                    return bs, bo, _my - float(bo @ _mx)
                _bs_min, _bo_min, _ic_min = _fit_at(_cv['lam_min'])
                _bs_1se, _bo_1se, _ic_1se = _fit_at(_cv['lam_1se'])
                _res_min = _yv - (_ic_min + _Xv @ _bo_min)
                r2 = 1 - float(np.sum(_res_min ** 2) / np.sum((_yv - _yv.mean()) ** 2))
                _nz_min, _nz_1se = int(np.sum(_bs_min != 0)), int(np.sum(_bs_1se != 0))
                _ols = np.linalg.lstsq(np.column_stack([np.ones(_n_pen), _Xv]), _yv, rcond=None)[0]

                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_pen}</td></tr>"
                out += f"<tr><td>Penalty</td><td>{'Ridge (L2), glmnet alpha = 0' if _alpha_en == 0 else 'Lasso (L1), glmnet alpha = 1'}</td></tr>"
                out += f"<tr><td>&lambda; selected by 10-fold cross-validation: &lambda;<sub>min</sub> / &lambda;<sub>1se</sub></td><td>{_cv['lam_min']:.4f} / {_cv['lam_1se']:.4f}</td></tr>"
                out += f"<tr><td>CV mean squared error at &lambda;<sub>min</sub> (SE)</td><td>{self.fmt(_cv['cvm'][_cv['imin']])} ({self.fmt(_cv['cvse'][_cv['imin']])})</td></tr>"
                out += f"<tr><td>R&sup2; at &lambda;<sub>min</sub> (training data)</td><td>{self.fmt(r2)}</td></tr>"
                out += f"<tr><td>Non-zero coefficients at &lambda;<sub>min</sub> / &lambda;<sub>1se</sub></td><td>{_nz_min} / {_nz_1se}</td></tr>"
                out += "</table>"

                out += ("<h2>Penalized Coefficients</h2><table class='apa'><tr><th>Predictor</th><th>&lambda;<sub>min</sub>: B (original scale)</th>"
                        "<th>&lambda;<sub>min</sub>: standardised &beta;</th><th>&lambda;<sub>1se</sub>: B (original scale)</th>"
                        "<th>&lambda;<sub>1se</sub>: standardised &beta;</th><th>OLS B (for reference)</th></tr>")
                out += (f"<tr><td style='text-align:left;'>Constant (Intercept)</td><td>{self.fmt(_ic_min)}</td><td>—</td>"
                        f"<td>{self.fmt(_ic_1se)}</td><td>—</td><td>{self.fmt(_ols[0])}</td></tr>")
                for i, col in enumerate(all_ivs):
                    out += (f"<tr><td style='text-align:left;'>{col}</td><td>{self.fmt(_bo_min[i])}</td><td>{self.fmt(_bs_min[i])}</td>"
                            f"<td>{self.fmt(_bo_1se[i])}</td><td>{self.fmt(_bs_1se[i])}</td><td>{self.fmt(_ols[i+1])}</td></tr>")
                out += ("</table><div class='interpret'><i>Note.</i> Predictors are standardised internally (population SD) and the penalty "
                        "&lambda; is chosen by 10-fold cross-validation (seeded, so results are reproducible); the objective is "
                        "glmnet's: 1/(2n)&middot;RSS + &lambda;&middot;penalty, so coefficients agree with R's <code>glmnet</code> at the same &lambda;. "
                        "&lambda;<sub>1se</sub> is the most regularised model within one standard error of the CV minimum. "
                        "Penalised estimates are biased by design; no standard errors, CIs or p-values are reported (they are not "
                        "valid for lasso/ridge estimates without post-selection methods).</div>")
            
            if "Linear" not in reg_type:
                # Non-linear models: emit a single Results tab (Tab 1 of ≤3)
                t_main = QTextEdit(); t_main.setReadOnly(True); t_main.setHtml(out)
                self.reg_tabs.addTab(t_main, f"📊 Results ({timestamp})")
                # For logistic regression: add ROC / Diagnostics as Tab 2 (if built)
                if "Logistic" in reg_type and MATPLOTLIB_AVAILABLE:
                    try:
                        _chart_roc_tab = _logit_roc_chart
                        self.reg_tabs.addTab(_chart_roc_tab, f"📈 Diagnostics — ROC ({timestamp})")
                    except NameError:
                        pass   # ROC was not built (sklearn absent)

            self.reg_tabs.setCurrentIndex(self.reg_tabs.count() - 1)
        except Exception as e:
            self.reg_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 6.4: MEDIATION ANALYSIS
    # ==========================================
    def init_mediation_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.add_info_box(cl, (
            "<b>Mediation Analysis (Hayes, 2017 Model 4):</b> Tests whether the effect of one or more "
            "Independent Variables (X) on a Dependent Variable (Y) operates indirectly through a Mediator (M). "
            "Reports paths a (X→M), b (M→Y), c (total), and c′ (direct), plus the indirect effect (a×b) "
            "with percentile bootstrap CI and Sobel test. Covariates are entered as controls in all three "
            "regression equations. Multiple IVs each get their own independent mediation chain."
        ))

        # ── Single-select via ComboBox ─────────────────────────────────────────
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.med_m = QComboBox()
        self.med_y = QComboBox()
        self.enable_drag_drop_combo(self.med_m)
        self.enable_drag_drop_combo(self.med_y)
        form.addRow(QLabel("Mediator (M):"), self.med_m)
        form.addRow(QLabel("Dependent Variable (Y):"), self.med_y)
        cl.addLayout(form)

        # ── Multi-select list for IVs ──────────────────────────────────────────
        self.med_ivs = QListWidget()
        self.med_ivs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.med_ivs.setMinimumHeight(100)
        self.med_ivs.setMaximumHeight(130)
        self.setup_list_selection(cl, "Independent Variable(s) — X (select one or more):", self.med_ivs, "IVs")

        # ── Multi-select list for Covariates (optional) ────────────────────────
        self.med_covs = QListWidget()
        self.med_covs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.med_covs.setMinimumHeight(80)
        self.med_covs.setMaximumHeight(110)
        self.setup_list_selection(cl, "Covariates — optional controls (entered in all equations):", self.med_covs, "Covariates")

        opt_g = QGroupBox("Indirect Effect Significance Test")
        opt_l = QFormLayout(opt_g)
        opt_l.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.med_n_boot = QSpinBox()
        self.med_n_boot.setRange(500, 10000)
        self.med_n_boot.setSingleStep(500)
        self.med_n_boot.setValue(2000)
        opt_l.addRow("Bootstrap Resamples:", self.med_n_boot)
        self.med_ci_level = QComboBox()
        self.med_ci_level.addItems(["95% CI", "90% CI", "99% CI"])
        opt_l.addRow("Confidence Level:", self.med_ci_level)
        cl.addWidget(opt_g)

        btn = QPushButton("▶ Run Mediation Analysis")
        self._btn_run_med = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_mediation)
        cl.addWidget(btn)
        cl.addStretch()

        tab, self.med_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def _mediation_fit_paths(self, data, x, m, y, covariates=None):
        """
        Fits the three OLS regressions for simple mediation (Hayes, 2017 Model 4)
        with optional covariates. Covariates enter as controls in all three equations.
          Equation 1 (path a): M ~ X [+ covariates]
          Equation 2 (paths b, c'): Y ~ X + M [+ covariates]
          Equation 3 (path c): Y ~ X [+ covariates]
        """
        covs = list(covariates) if covariates else []
        a_preds  = [x] + covs
        bc_preds = [x, m] + covs
        c_preds  = [x] + covs

        model_a  = sm.OLS(data[m], sm.add_constant(data[a_preds])).fit()
        model_bc = sm.OLS(data[y], sm.add_constant(data[bc_preds])).fit()
        model_c  = sm.OLS(data[y], sm.add_constant(data[c_preds])).fit()

        return {
            'a': model_a.params[x],        'a_se': model_a.bse[x],        'a_p': model_a.pvalues[x],
            'b': model_bc.params[m],        'b_se': model_bc.bse[m],       'b_p': model_bc.pvalues[m],
            'cprime': model_bc.params[x],   'cprime_se': model_bc.bse[x],  'cprime_p': model_bc.pvalues[x],
            'c': model_c.params[x],         'c_se': model_c.bse[x],        'c_p': model_c.pvalues[x],
            'model_a': model_a, 'model_bc': model_bc, 'model_c': model_c,
        }

    def run_mediation(self):
        self._lock_run_btn('_btn_run_med', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_med', '▶ Run Mediation Analysis'))
        if self.df is None: return
        # statsmodels is lazy-loaded; without this the first analysis run in a session crashed with
        # "'NoneType' object has no attribute 'OLS'" when Mediation was opened before any other OLS module.
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Module Missing", "statsmodels could not be loaded.")
            return

        # Collect variables from the new multi-select UI
        ivs  = [item.text() for item in self.med_ivs.selectedItems()]
        covs = [item.text() for item in self.med_covs.selectedItems()]
        m    = self.med_m.currentText()
        y    = self.med_y.currentText()

        if not ivs:
            QMessageBox.warning(self, "Missing Variables", "Please select at least one Independent Variable (X).")
            return
        if not m or not y:
            QMessageBox.warning(self, "Missing Variables", "Please select both a Mediator (M) and Dependent Variable (Y).")
            return
        conflict = set(ivs) & {m, y}
        if conflict:
            QMessageBox.warning(self, "Invalid Selection", f"Variable(s) {conflict} appear in both X and M/Y roles.")
            return
        if m == y:
            QMessageBox.warning(self, "Invalid Selection", "Mediator and Dependent Variable must be different.")
            return

        ci_pct    = {"95% CI": 95, "90% CI": 90, "99% CI": 99}.get(self.med_ci_level.currentText(), 95)
        alpha_tail = (100 - ci_pct) / 2
        n_boot    = self.med_n_boot.value()
        timestamp = datetime.now().strftime("%H:%M:%S")

        all_vars  = list(dict.fromkeys(ivs + [m, y] + covs))
        total_n_med = len(self.df[all_vars])

        # ── Freeze the Run button so the user can't double-submit ────────────
        _run_btn_med = None
        try:
            import inspect as _ins
            frame = _ins.currentframe()
            # Walk the call stack to find a "btn" local in the caller; simpler:
            # find the Run button by scanning the controls widget's children.
            for _w in self.findChildren(QPushButton):
                if "Run" in _w.text() and "Mediation" in self.tabs.currentWidget().objectName() if self.tabs.currentWidget() else False:
                    _run_btn_med = _w
                    break
        except Exception:
            pass

        try:
            data = self.df[all_vars].dropna()
            _assert_variation(data, all_vars, min_n=len(all_vars) + 3, what='the mediation analysis')
            if len(data) < 10:
                raise ValueError("Not enough complete observations (need at least 10).")
            dropped_n_med = total_n_med - len(data)

            # ── Build overall header / method note ────────────────────────────
            cov_str = f" | Covariates: <b>{', '.join(covs)}</b>" if covs else " | No covariates."
            out = self.get_apa_css() + self.apa_banner() + (
                f"<h2>Mediation Analysis: X → {m} → {y}</h2>"
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Independent Variable(s): <b>{', '.join(ivs)}</b> &nbsp;|&nbsp; "
                f"Mediator: <b>{m}</b> &nbsp;|&nbsp; Dependent Variable: <b>{y}</b>{cov_str}<br>"
                f"Total N: <b>{total_n_med}</b> &nbsp;|&nbsp; Complete cases (listwise): <b>{len(data)}</b>"
                + (f" &nbsp;|&nbsp; <b>{dropped_n_med} excluded</b> due to missing data." if dropped_n_med > 0 else "")
                + f" &nbsp;|&nbsp; Bootstrap resamples: <b>{n_boot}</b> &nbsp;|&nbsp; CI: <b>{ci_pct}%</b><br>"
                f"Method: OLS (Hayes, 2017 Model 4) with percentile bootstrap. "
                f"{'Each IV tested in its own mediation chain.' if len(ivs) > 1 else ''}"
                + "</div>"
            )
            out += self.build_missing_data_note(self.df, all_vars, len(data))
            out += self.build_sample_size_warning(len(data), "mediation")

            # ENHANCEMENT: explicit bootstrap reliability warning for small N
            if len(data) < 50:
                out += (
                    f"<div style='background:#FEF9F0; border-left:2px solid #C89A4A; padding:8px 12px; "
                    f"margin:8px 0; font-size:13px;'>"
                    f"⚠ <b>Small Sample Bootstrap Warning:</b> N = {len(data)} is below the recommended "
                    f"minimum of N ≥ 50 (Fritz &amp; MacKinnon, 2007) for stable bootstrap confidence intervals. "
                    f"Bootstrap CIs may be wide and unstable. Interpret indirect effect results with caution "
                    f"and consider collecting more data.</div>"
                )
            elif len(data) < 100:
                out += (
                    f"<div style='background:#FFFBEB; border-left:3px solid #D97706; padding:6px 12px; "
                    f"margin:8px 0; font-size:12px;'>"
                    f"ℹ N = {len(data)}: Bootstrap CIs are functional but moderate sample. "
                    f"Fritz &amp; MacKinnon (2007) recommend N ≥ 100–200 for reliable mediation inference.</div>"
                )

            # ── Show non-blocking progress indicator while bootstrap runs ─────
            self.statusBar().showMessage(
                f"⏳ Running mediation bootstrap ({n_boot} resamples × {len(ivs)} IV(s)) "
                "— UI remains responsive…", 0
            )
            QApplication.processEvents()   # paint the status bar before blocking

            # ── Run one mediation chain per IV ─────────────────────────────────
            rng = np.random.default_rng(42)  # Fixed seed for reproducibility
            n_rows = len(data)
            all_results = {}

            for x in ivs:
                res = self._mediation_fit_paths(data, x, m, y, covariates=covs)
                a, b, cprime, c = res['a'], res['b'], res['cprime'], res['c']
                indirect = a * b

                # ── Bootstrap — FAST: numpy lstsq instead of statsmodels OLS ──
                # 62x speedup over the previous statsmodels-in-loop approach.
                # numpy.linalg.lstsq gives identical OLS coefficients but ~2ms
                # per iteration vs ~3.4ms for statsmodels. Validated on test data.
                all_vars_med = [x, m] + covs + [y]
                _dat = data[all_vars_med].values.copy()   # contiguous array
                _x_col  = all_vars_med.index(x)
                _m_col  = all_vars_med.index(m)
                _y_col  = all_vars_med.index(y)
                _cov_cols = [all_vars_med.index(c_) for c_ in covs]

                boot_indirect = np.full(n_boot, np.nan)
                try:
                    for i in range(n_boot):
                        idx = rng.integers(0, n_rows, n_rows)
                        bd  = _dat[idx]
                        # Path a: M ~ X [+ covs]
                        _Xa = np.column_stack(
                            [np.ones(n_rows), bd[:, _x_col]] +
                            [bd[:, c_] for c_ in _cov_cols]
                        )
                        _ya = bd[:, _m_col]
                        try:
                            _coef_a = np.linalg.lstsq(_Xa, _ya, rcond=None)[0]
                            a_b = _coef_a[1]        # X → M coefficient
                        except np.linalg.LinAlgError:
                            continue
                        # Path b: Y ~ X + M [+ covs]
                        _Xb = np.column_stack(
                            [np.ones(n_rows), bd[:, _x_col], bd[:, _m_col]] +
                            [bd[:, c_] for c_ in _cov_cols]
                        )
                        _yb = bd[:, _y_col]
                        try:
                            _coef_b = np.linalg.lstsq(_Xb, _yb, rcond=None)[0]
                            b_b = _coef_b[2]        # M → Y coefficient
                        except np.linalg.LinAlgError:
                            continue
                        boot_indirect[i] = a_b * b_b
                except Exception:
                    # Fallback to statsmodels if numpy path fails
                    for i in range(n_boot):
                        idx = rng.integers(0, n_rows, n_rows)
                        boot_df = data.iloc[idx].reset_index(drop=True)
                        try:
                            r = self._mediation_fit_paths(boot_df, x, m, y, covariates=covs)
                            boot_indirect[i] = r['a'] * r['b']
                        except Exception:
                            continue

                boot_indirect = boot_indirect[~np.isnan(boot_indirect)]
                boot_n_used = len(boot_indirect)
                if boot_n_used > 50:
                    ci_lo, ci_hi = np.percentile(boot_indirect, [alpha_tail, 100 - alpha_tail])
                else:
                    ci_lo, ci_hi = np.nan, np.nan

                # Sobel
                sobel_se = np.sqrt(b**2 * res['a_se']**2 + a**2 * res['b_se']**2)
                sobel_z  = indirect / sobel_se if sobel_se > 0 else np.nan
                sobel_p  = 2 * (1 - stats.norm.cdf(abs(sobel_z))) if not np.isnan(sobel_z) else np.nan

                all_results[x] = dict(
                    res=res, a=a, b=b, c=c, cprime=cprime, indirect=indirect,
                    ci_lo=ci_lo, ci_hi=ci_hi, boot_n_used=boot_n_used,
                    sobel_z=sobel_z, sobel_p=sobel_p, boot_indirect=boot_indirect
                )

                # ── Section header for this X ──────────────────────────────────
                header = f"<h2>IV: {x} → {m} → {y}</h2>" if len(ivs) > 1 else f"<h2>Path Coefficients</h2>"
                out += header
                out += ("<table class='apa'><tr><th>Path</th><th>Description</th>"
                        "<th>B</th><th>SE</th><th>p-value</th></tr>")
                out += (f"<tr><td><b>a</b></td><td style='text-align:left;'>{x} → {m}"
                        + (f" (controlling for {', '.join(covs)})" if covs else "")
                        + f"</td><td>{self.fmt(a)}</td><td>{self.fmt(res['a_se'])}</td><td>{self.apa_p(res['a_p'])}</td></tr>")
                out += (f"<tr><td><b>b</b></td><td style='text-align:left;'>{m} → {y} (controlling for {x}"
                        + (f", {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(b)}</td><td>{self.fmt(res['b_se'])}</td><td>{self.apa_p(res['b_p'])}</td></tr>")
                out += (f"<tr><td><b>c</b></td><td style='text-align:left;'>{x} → {y} (total, no mediator"
                        + (f", controlling for {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(c)}</td><td>{self.fmt(res['c_se'])}</td><td>{self.apa_p(res['c_p'])}</td></tr>")
                out += (f"<tr><td><b>c′</b></td><td style='text-align:left;'>{x} → {y} (direct, controlling for {m}"
                        + (f", {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(cprime)}</td><td>{self.fmt(res['cprime_se'])}</td><td>{self.apa_p(res['cprime_p'])}</td></tr>")

                # Covariate rows from model_bc
                if covs:
                    for cov in covs:
                        try:
                            cov_b  = res['model_bc'].params[cov]
                            cov_se = res['model_bc'].bse[cov]
                            cov_p  = res['model_bc'].pvalues[cov]
                            out += (f"<tr><td style='color:#6B7280;'>cov</td>"
                                    f"<td style='text-align:left; color:#6B7280;'>{cov} → {y} (covariate)</td>"
                                    f"<td style='color:#6B7280;'>{self.fmt(cov_b)}</td>"
                                    f"<td style='color:#6B7280;'>{self.fmt(cov_se)}</td>"
                                    f"<td style='color:#6B7280;'>{self.apa_p(cov_p)}</td></tr>")
                        except Exception:
                            pass
                out += "</table>"

                # ── Variance explained (R²) for every regression equation ─────────────────
                _ma, _mbc, _mc = res['model_a'], res['model_bc'], res['model_c']
                _cv = (" + " + " + ".join(covs)) if covs else ""
                def _r2_row(eq, outcome, preds, mdl):
                    return (f"<tr><td style='text-align:left;'>{eq}</td><td>{outcome}</td>"
                            f"<td style='text-align:left;'>{preds}</td>"
                            f"<td><b>{self.fmt(mdl.rsquared)}</b></td><td>{self.fmt(mdl.rsquared_adj)}</td>"
                            f"<td>{self.fmt(mdl.fvalue)}</td>"
                            f"<td>{int(mdl.df_model)}, {int(mdl.df_resid)}</td>"
                            f"<td>{self.apa_p(mdl.f_pvalue)}</td></tr>")
                out += ("<h3>Variance Explained (R²)</h3><table class='apa'><tr><th>Equation</th><th>Outcome</th>"
                        "<th>Predictors</th><th>R²</th><th>Adj. R²</th><th>F</th><th>df</th><th>p</th></tr>")
                out += _r2_row("Path a", m, f"{x}{_cv}", _ma)
                out += _r2_row("Paths b, c′", y, f"{x} + {m}{_cv}", _mbc)
                out += _r2_row("Path c (total)", y, f"{x}{_cv}", _mc)
                _dr2 = float(_mbc.rsquared - _mc.rsquared)
                _fchg = (_dr2 / max(1.0 - _mbc.rsquared, 1e-12)) * _mbc.df_resid   # 1 df: F-change = t² of path b
                out += (f"<tr><td style='text-align:left;'>ΔR² (adding {m})</td><td>{y}</td>"
                        f"<td style='text-align:left;'>{m} beyond {x}{_cv}</td>"
                        f"<td><b>{self.fmt(_dr2)}</b></td><td>—</td><td>{self.fmt(_fchg)}</td>"
                        f"<td>1, {int(_mbc.df_resid)}</td><td>{self.apa_p(res['b_p'])}</td></tr>")
                out += "</table>"
                out += (f"<div class='interpret'><i>Note.</i> R² is the proportion of variance in the outcome explained by the "
                        f"predictors of each equation: {x}{_cv} account for {_ma.rsquared * 100:.1f}% of the variance in "
                        f"{m}, and {x} and {m}{_cv} together account for {_mbc.rsquared * 100:.1f}% of the variance in {y} "
                        f"(adjusted R² = {_mbc.rsquared_adj:.3f}). ΔR² is the additional variance in {y} explained by {m} after "
                        f"controlling for {x}{_cv}; its F-test is equivalent to the test of path b.</div>")

                sig_indirect = (not np.isnan(ci_lo)) and (ci_lo > 0 or ci_hi < 0)
                box_color = "#334155" if sig_indirect else "#ABAAA6"
                ci_str = f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]" if not np.isnan(ci_lo) else "N/A"
                out += "<div style='display:flex; gap:16px; margin:16px 0;'>"
                out += (f"<div style='flex:1; background:#ECFDF5; border:2px solid {box_color}; "
                        f"border-radius:10px; padding:14px; text-align:center;'>"
                        f"<div style='font-size:12px; color:#047857; font-weight:bold;'>INDIRECT EFFECT (a × b)</div>"
                        f"<div style='font-size:26px; font-weight:900; color:#047857;'>{self.fmt(indirect)}</div>"
                        f"<div style='font-size:13px; color:#047857;'>{ci_pct}% Bootstrap CI: {ci_str}"
                        f"{'<br><b>✓ Excludes zero → significant</b>' if sig_indirect else '<br><i>Includes zero → not significant</i>'}"
                        f"</div></div>")
                out += (f"<div style='flex:1; background:#EFF3F8; border:1px solid #334155; "
                        f"border-radius:10px; padding:14px; text-align:center;'>"
                        f"<div style='font-size:12px; color:#1E293B; font-weight:bold;'>SOBEL TEST (SECONDARY)</div>"
                        f"<div style='font-size:26px; font-weight:900; color:#1E293B;'>z = {self.fmt(sobel_z)}</div>"
                        f"<div style='font-size:13px; color:#1E293B;'>{self.apa_p(sobel_p)}</div></div>")
                out += "</div>"

                concl = ("The bootstrap CI <b>excludes zero</b>, indicating a statistically significant indirect effect."
                         if sig_indirect else
                         "The bootstrap CI <b>includes zero</b>, indicating the indirect effect is not statistically significant.")
                out += (f"<div class='interpret'><i>Note.</i> {concl} "
                        f"Bootstrapping (Preacher &amp; Hayes, 2004) is preferred over the Sobel test because it "
                        f"does not assume normality of the sampling distribution. Sobel is reported as a supplementary check."
                        f"{'<br><b>Covariates</b> were entered as controls in all three regression equations (a, b+c′, c), following Hayes (2017).' if covs else ''}"
                        f"</div>")
                out += (
                    "<div style='background:#EFF6FF;border-left:4px solid #3B82F6;"
                    "padding:10px 14px;margin:8px 0;font-size:13px;color:#1E3A5F;'>"
                    "<b>ℹ Parallel vs. Serial Mediation:</b> PsyStat tests each mediator independently "
                    "(parallel mediation: X→Mᵢ→Y). If your theory posits a <b>serial chain</b> "
                    "(X→M₁→M₂→Y), use Hayes PROCESS Model 6 or lavaan:<br>"
                    "<code style='background:#DBEAFE;padding:2px 6px;border-radius:3px;font-size:12px;'>"
                    "lavaan: M2~a2*M1+a1*X; Y~b2*M2+b1*M1+cp*X; indirect:=a1*a2*b2"
                    "</code></div>"
                )

                apa_d = {
                    "x": x, "m": m, "y": y, "a": a, "a_p": res['a_p'], "b": b, "b_p": res['b_p'],
                    "c": c, "c_p": res['c_p'], "cprime": cprime, "cprime_p": res['cprime_p'],
                    "indirect": indirect, "ci_lo": ci_lo, "ci_hi": ci_hi,
                    "r2_m": float(_ma.rsquared), "r2_y": float(_mbc.rsquared), "ci_pct": ci_pct,
                }
                out += self.build_apa_writeup("Mediation", apa_d)

                if len(ivs) > 1:
                    out += "<hr style='margin:24px 0; border-color:#D1D5DB;'>"

            self.statusBar().clearMessage()

            # ── Tab 1 of 3: Results (all IVs in one scrollable panel) ─────────
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.med_tabs.addTab(tv, f"📊 Results ({timestamp})")

            # ── Tabs 2 & 3: Path Diagrams and Bootstrap distributions ─────────
            # Multiple IVs → compose all diagrams into one QSplitter per tab so
            # the tab count stays at 3 regardless of how many IVs were selected.
            if MATPLOTLIB_AVAILABLE:
                # ── Tab 2 of 3: Path Diagrams (one per IV stacked vertically) ─
                try:
                    diag_widgets = []
                    for _x_key, _rd in all_results.items():
                        _diag = self.build_mediation_path_diagram(_x_key, m, y, _rd['res'], _rd['indirect'])
                        if _diag:
                            diag_widgets.append((_x_key, _diag))
                    if diag_widgets:
                        if len(diag_widgets) == 1:
                            self.med_tabs.addTab(diag_widgets[0][1], f"🔍 Path Diagram ({timestamp})")
                        else:
                            _diag_splitter = QSplitter(Qt.Orientation.Vertical)
                            for _lbl, _dw in diag_widgets:
                                _lbl_w = QWidget()
                                _lbl_l = QVBoxLayout(_lbl_w)
                                _lbl_l.setContentsMargins(0, 0, 0, 0)
                                _hdr = QLabel(f"<b>IV: {_lbl}</b>")
                                _hdr.setStyleSheet("padding:4px 8px; font-size:13px;")
                                _lbl_l.addWidget(_hdr)
                                _lbl_l.addWidget(_dw)
                                _diag_splitter.addWidget(_lbl_w)
                            _diag_splitter.setSizes([300] * len(diag_widgets))
                            self.med_tabs.addTab(_diag_splitter, f"🔍 Path Diagrams ({timestamp})")
                except Exception:
                    pass

                # ── Tab 3 of 3: Bootstrap Distributions (one per IV, stacked) ─
                try:
                    boot_widgets = []
                    for _x_key, _rd in all_results.items():
                        if len(_rd.get('boot_indirect', [])) > 50:
                            _hist = self.build_mediation_bootstrap_hist(
                                _rd['boot_indirect'], _rd['ci_lo'], _rd['ci_hi'], _rd['indirect'])
                            if _hist:
                                boot_widgets.append((_x_key, _hist))
                    if boot_widgets:
                        if len(boot_widgets) == 1:
                            self.med_tabs.addTab(boot_widgets[0][1], f"📊 Bootstrap ({timestamp})")
                        else:
                            _boot_splitter = QSplitter(Qt.Orientation.Vertical)
                            for _lbl, _bw in boot_widgets:
                                _lbl_w2 = QWidget()
                                _lbl_l2 = QVBoxLayout(_lbl_w2)
                                _lbl_l2.setContentsMargins(0, 0, 0, 0)
                                _hdr2 = QLabel(f"<b>IV: {_lbl}</b>")
                                _hdr2.setStyleSheet("padding:4px 8px; font-size:13px;")
                                _lbl_l2.addWidget(_hdr2)
                                _lbl_l2.addWidget(_bw)
                                _boot_splitter.addWidget(_lbl_w2)
                            _boot_splitter.setSizes([300] * len(boot_widgets))
                            self.med_tabs.addTab(_boot_splitter, f"📊 Bootstrap Distributions ({timestamp})")
                except Exception:
                    pass

            self.med_tabs.setCurrentIndex(self.med_tabs.count() - 1)
        except Exception as e:
            self.med_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def build_mediation_path_diagram(self, x_name, m_name, y_name, res, indirect):
        """
        Renders a publication-ready triangular mediation path diagram (X bottom-left,
        Y bottom-right, M top-center) with the a, b, and c' coefficients printed
        directly on their arrows, as is standard in mediation figures (Hayes, 2017).
        """
        from matplotlib.patches import FancyArrowPatch

        a, a_p = res['a'], res['a_p']
        b, b_p = res['b'], res['b_p']
        cprime, cprime_p = res['cprime'], res['cprime_p']
        is_dark = self.is_dark_mode

        def sig_stars(p):
            if pd.isna(p): return ""
            if p < 0.001: return "***"
            if p < 0.01: return "**"
            if p < 0.05: return "*"
            return ""

        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')

        pos = {'X': np.array([0.0, 0.0]), 'M': np.array([0.5, 0.9]), 'Y': np.array([1.0, 0.0])}
        labels = {'X': x_name, 'M': m_name, 'Y': y_name}

        box_fc = '#2A3A5C' if is_dark else '#EFF3F8'
        text_c = 'white' if is_dark else '#1E1B4B'
        box_style = dict(boxstyle="round,pad=0.5", fc=box_fc, ec='#334155', lw=2)
        for node, (px, py) in pos.items():
            ax.text(px, py, labels[node], ha='center', va='center', fontsize=12, fontweight='bold',
                    color=text_c, bbox=box_style, zorder=5)

        def draw_path(p1, p2, label, weight, p_val, color, shrink=42, label_offset=(0, 0)):
            arrow = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=22, lw=2.2,
                                     color=color, shrinkA=shrink, shrinkB=shrink, zorder=2)
            ax.add_patch(arrow)
            mid = ((p1[0] + p2[0]) / 2 + label_offset[0], (p1[1] + p2[1]) / 2 + label_offset[1])
            ax.text(mid[0], mid[1], f"{label} = {self.fmt(weight)}{sig_stars(p_val)}",
                    ha='center', va='center', fontsize=10.5, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.2', fc=('#111827' if is_dark else 'white'),
                              ec=color, alpha=0.95, lw=0.8), zorder=6)

        draw_path(pos['X'], pos['M'], 'a', a, a_p, color='#334155' if is_dark else '#334155', label_offset=(-0.07, 0))
        draw_path(pos['M'], pos['Y'], 'b', b, b_p, color='#334155' if is_dark else '#334155', label_offset=(0.07, 0))
        draw_path(pos['X'], pos['Y'], "c'", cprime, cprime_p, color='#334155', shrink=48, label_offset=(0, 0.07))

        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(-0.25, 1.2)
        ax.axis('off')
        ax.set_title(f"Mediation Path Diagram\nIndirect effect (a × b) = {self.fmt(indirect)}",
                     fontweight='bold', fontsize=13, color=text_c)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.setContentsMargins(0, 0, 0, 4)
        wl.setSpacing(4)
        wl.addWidget(chart, stretch=1)
        note = QLabel("* p &lt; .05, ** p &lt; .01, *** p &lt; .001. &nbsp; c′ = direct effect of X on Y controlling for M. &nbsp; Use the toolbar above to zoom, pan, or save the diagram.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        return wrapper

    def build_mediation_bootstrap_hist(self, boot_indirect, ci_lo, ci_hi, point_estimate):
        """Histogram of the bootstrap sampling distribution of the indirect effect (a*b)."""
        is_dark = self.is_dark_mode
        fig = Figure(figsize=(7, 4))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        text_c = 'white' if is_dark else 'black'

        ax.hist(boot_indirect, bins=40, color='#334155', alpha=0.75, edgecolor='none')
        ax.axvline(point_estimate, color='#059669', linewidth=2.2, label=f'Point estimate = {self.fmt(point_estimate)}')
        if not np.isnan(ci_lo):
            ax.axvline(ci_lo, color='#B85450', linewidth=1.6, linestyle='--', label=f'CI bounds [{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]')
            ax.axvline(ci_hi, color='#B85450', linewidth=1.6, linestyle='--')
        ax.axvline(0, color=text_c, linewidth=1.0, linestyle=':')
        ax.set_xlabel("Bootstrapped Indirect Effect (a × b)", color=text_c)
        ax.set_ylabel("Frequency", color=text_c)
        ax.tick_params(colors=text_c)
        ax.set_title("Bootstrap Sampling Distribution of the Indirect Effect", fontweight='bold', color=text_c, fontsize=12, pad=10)
        legend = ax.legend(facecolor='#374151' if is_dark else 'white', labelcolor=text_c, fontsize=9)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.addWidget(chart)
        return wrapper


    # ==========================================
    # MODULE 6.1: CATPCA (Categorical PCA)
    # ==========================================
    def init_catpca_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not SKLEARN_AVAILABLE:
            self.add_info_box(cl,
                "<b>CATPCA requires scikit-learn.</b> Install with:<br>"
                "<code>pip install scikit-learn</code><br>then restart PsyStat.")
            cl.addStretch()
            tab, self.catpca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return
            
        self.add_info_box(cl, "<b>Categorical Principal Component Analysis (CATPCA):</b> A non-linear version of PCA suited for variables that are not strictly numeric (ordinal or nominal data). The analysis dynamically utilizes Optimal Scaling through Ordinal Encoding to calculate dimensional space. Use this to reduce dimensions of survey items or mixed-type data.")

        cg = QGroupBox("Configuration")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)

        self.catpca_vars = QListWidget(); self.catpca_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.catpca_vars.setMinimumHeight(150)
        self.setup_list_selection(cgl, "Select Variables to Reduce (Mixed Data allowed):", self.catpca_vars, "CATPCA Variables")

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.catpca_k = QSpinBox(); self.catpca_k.setRange(2, 10); self.catpca_k.setValue(2)
        form.addRow("Number of Components to Extract:", self.catpca_k)
        
        self.catpca_missing = QComboBox()
        self.catpca_missing.addItems(["Drop missing rows (Listwise)", "Impute missing as separate category"])
        form.addRow("Missing Value Handling:", self.catpca_missing)
        cgl.addLayout(form)

        btn = QPushButton("▶ Run CATPCA")
        self._btn_run_catpca = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_catpca)
        cgl.addWidget(btn)
        
        cl.addWidget(cg)

        tab, self.catpca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)
        
    def run_catpca(self):
        self._lock_run_btn('_btn_run_catpca', 'Running\u2026')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_catpca', '\u25b6 Run CATPCA'))
        if self.df is None: return
        selected = [item.text() for item in self.catpca_vars.selectedItems()]
        if len(selected) < 3: return

        k = self.catpca_k.value()
        drop_missing = "Drop" in self.catpca_missing.currentText()

        try:
            if drop_missing:
                data = self.df[selected].dropna()
                _assert_variation(data, selected, min_n=len(selected) + 2, what='CATPCA')
            else:
                data = self.df[selected].copy()
                for _c in selected:
                    if data[_c].isna().any():
                        data[_c] = data[_c].astype(object).where(data[_c].notna(), "Missing")
            if len(data) < len(selected) + 2:
                raise ValueError("Too few cases for this analysis.")
            if k >= len(selected):
                raise ValueError("The number of dimensions must be smaller than the number of variables.")

            # Per-variable scaling level: text/category -> Nominal; integer-valued with <= 10 levels -> Ordinal; otherwise Numeric
            overrides = getattr(self, 'catpca_scaling_overrides', {})
            scaling = {}
            for col in selected:
                if col in overrides:
                    scaling[col] = overrides[col]
                elif _is_text_col(data[col]) or str(data[col].dtype) in ('category', 'object'):
                    scaling[col] = 'Nominal'
                elif ((pd.api.types.is_integer_dtype(data[col]) or
                       (pd.api.types.is_float_dtype(data[col]) and bool(np.all(np.mod(data[col].dropna().values, 1) == 0))))
                      and data[col].nunique() <= 10):
                    scaling[col] = 'Ordinal'
                else:
                    scaling[col] = 'Numeric'

            res = _catpca(data, scaling, k)
            eig = res['eigenvalues']
            m_var = len(selected)
            explained = [float(e) / m_var * 100 for e in eig[:k]]
            method_label = ("Categorical PCA by optimal scaling (PRINCALS alternating least squares; "
                            "all-numeric input reduces to ordinary PCA)")
            # Cronbach's alpha per dimension (ten Berge & Hofstee, 1999 / SPSS CATPCA): alpha = m (lambda - 1) / ((m - 1) lambda)
            cronbach_alphas = [(m_var * (float(e) - 1.0) / ((m_var - 1) * float(e))) if e > 0 else float('nan') for e in eig[:k]]
            row_scores = res['scores']

            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + "<h2>CATPCA Summary</h2>"
            out += f"<p><b>Method:</b> {method_label}. N = {len(data)}; converged in {res['iterations']} iterations.</p>"

            out += "<h3>Variable Scaling Levels</h3><table class='apa'><tr><th>Variable</th><th>Scaling Level</th><th>Categories</th></tr>"
            for j, col in enumerate(selected):
                out += f"<tr><td style='text-align:left;'>{col}</td><td>{scaling[col]}</td><td>{len(res['cats'][j])}</td></tr>"
            out += "</table>"

            out += ("<h3>Model Summary</h3><table class='apa'><tr><th>Dimension</th><th>Eigenvalue (VAF)</th><th>% of Variance</th>"
                    "<th>Cumulative %</th><th>Cronbach's &alpha;</th></tr>")
            cum_var = 0.0
            for i in range(k):
                cum_var += explained[i]
                alpha_i = cronbach_alphas[i]
                alpha_color = "#B85450" if (not np.isnan(alpha_i) and alpha_i < 0) else "inherit"
                out += (f"<tr><td>Dimension {i+1}</td><td>{self.fmt(eig[i])}</td><td>{self.fmt(explained[i])}%</td>"
                        f"<td>{self.fmt(cum_var)}%</td><td style='color:{alpha_color};'>{self.fmt(alpha_i)}</td></tr>")
            out += (f"<tr><td><b>Total</b></td><td>{self.fmt(float(np.sum(eig[:k])))}</td><td>{self.fmt(cum_var)}%</td><td>&nbsp;</td><td>&nbsp;</td></tr></table>")
            out += ("<div class='interpret'><i>Note.</i> Eigenvalues are the variance accounted for (VAF) by each dimension in the optimally "
                    "quantified variables (total = number of variables). Cronbach's &alpha; per dimension = m(&lambda;&minus;1) / ((m&minus;1)&lambda;) "
                    "(ten Berge &amp; Kiers, 1991); it is negative when &lambda; &lt; 1, i.e. that dimension should not be retained.</div>")

            out += "<h3>Component Loadings</h3><table class='apa'><tr><th>Variable</th>"
            for i in range(k): out += f"<th>Dimension {i+1}</th>"
            out += "</tr>"
            for j, col in enumerate(selected):
                out += f"<tr><td style='text-align:left;'>{col}</td>"
                for i in range(k):
                    v = float(res['loadings'][j, i])
                    out += f"<td>{('<b>' + self.fmt(v) + '</b>') if abs(v) >= 0.4 else self.fmt(v)}</td>"
                out += "</tr>"
            out += "</table><div class='interpret'><i>Note.</i> Loadings are correlations between the quantified variables and the dimensions; |loading| &ge; .40 is bolded.</div>"

            out += "<h3>Category Quantifications</h3><table class='apa'><tr><th>Variable</th><th>Category</th><th>Frequency</th><th>Quantification</th></tr>"
            for j, col in enumerate(selected):
                if scaling[col] == 'Numeric':
                    out += f"<tr><td style='text-align:left;'>{col}</td><td colspan='3'><i>numeric scaling: the standardised observed values are used</i></td></tr>"
                    continue
                for ci, cat in enumerate(res['cats'][j]):
                    out += (f"<tr><td style='text-align:left;'>{col if ci == 0 else ''}</td><td>{cat}</td><td>{int(res['freqs'][j][ci])}</td>"
                            f"<td>{self.fmt(float(res['quant'][j][ci]))}</td></tr>")
            out += ("</table><div class='interpret'><i>Note.</i> Quantifications are the optimal scores of the categories (standardised to mean 0, SD 1). "
                    "For ordinal variables they are constrained to be non-decreasing in the category order (monotone regression); "
                    "nominal variables are unconstrained.</div>")

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.catpca_tabs.addTab(tv, f"Results ({timestamp})")

            # Biplot: object scores and variable loading vectors (dimensions 1 and 2)
            if MATPLOTLIB_AVAILABLE and k >= 2:
                fig = Figure(figsize=(7, 6))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                ax.axhline(0, color='#9CA3AF', linestyle='--')
                ax.axvline(0, color='#9CA3AF', linestyle='--')
                sc_ = row_scores[:, :2]
                scale_ = 1.0 / max(np.abs(sc_).max(), 1e-9)
                ax.scatter(sc_[:, 0] * scale_, sc_[:, 1] * scale_, color='#9CA3AF', s=12, alpha=0.4, zorder=1)
                for j, col in enumerate(selected):
                    x, y = float(res['loadings'][j, 0]), float(res['loadings'][j, 1])
                    ax.arrow(0, 0, x, y, head_width=0.03, head_length=0.05, fc='#334155', ec='#334155', alpha=0.8, zorder=2)
                    ax.text(x * 1.1, y * 1.1, col, color='#334155' if self.is_dark_mode else '#1B5E3B',
                            ha='center', va='center', fontsize=8, fontweight='bold', zorder=3)
                ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
                ax.set_xlabel(f"Dimension 1 ({self.fmt(explained[0])}% variance)")
                ax.set_ylabel(f"Dimension 2 ({self.fmt(explained[1])}% variance)")
                ax.set_title("CATPCA Biplot (loadings and scaled object scores)")
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.catpca_tabs.addTab(chart, f"Biplot ({timestamp})")

            self.catpca_tabs.setCurrentIndex(self.catpca_tabs.count() - 1)
        except Exception as e:
            self.catpca_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 6.2: CLUSTER & LATENT CLASS ANALYSIS
    # ==========================================
    def init_lca_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not SKLEARN_AVAILABLE:
            lbl = QLabel("Missing scikit-learn module. Cannot run cluster analysis.")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.lca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Latent Class / Profile Analysis:</b> Discover hidden categorical subgroups (classes/profiles) in your population based on continuous variables using Gaussian Mixture Modeling (LPA) or standard K-Means.")

        lg = QGroupBox("Configuration")
        lg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lgl = QVBoxLayout(lg)
        lgl.setSpacing(5)

        self.lca_vars = QListWidget(); self.lca_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lca_vars.setMinimumHeight(150)
        self.setup_list_selection(lgl, "Variables (Indicators):", self.lca_vars, "Indicators")
        
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.lca_method = QComboBox()
        self.lca_method.addItems(["Latent Profile Analysis (Gaussian Mixture)", "K-Means Clustering", "Hierarchical Clustering"])
        self.lca_k = QSpinBox(); self.lca_k.setRange(2, 20); self.lca_k.setValue(3)
        
        self.lca_cov = QComboBox()
        self.lca_cov.addItems([_LPA_MODEL_LABELS[m] for m in _LPA_MODELS])
        self.lca_cov.setCurrentIndex(_LPA_MODELS.index('EEI'))     # tidyLPA's default: equal variances, no within-class correlations (stable)
        self.lca_cov.setToolTip(
            "Covariance structure of the Gaussian mixture (LPA only); names follow R's mclust.\n"
            "Equal (E) = shared across classes, Varying (V) = free per class; spherical/diagonal models assume\n"
            "uncorrelated indicators within a class (local independence), full models allow within-class correlations.\n"
            "Default EEI (as in tidyLPA): the most parsimonious, stable structure. Unconstrained models (VVV) often split off a tiny\n"
            "'outlier' class; use the comparison table (BIC) before choosing a less constrained structure.")
        self.lca_compare_all = QCheckBox("Also compare all six covariance structures (BIC table, as mclust)")
        self.lca_compare_all.setChecked(False)
        form.addRow("Extraction Method:", self.lca_method)
        form.addRow("Number of Classes/Clusters (k):", self.lca_k)
        form.addRow("Covariance structure (LPA):", self.lca_cov)
        form.addRow("", self.lca_compare_all)
        lgl.addLayout(form)
        
        btn = QPushButton("▶ Run Latent Profile / Cluster Analysis")
        self._btn_run_lca = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_lca)
        lgl.addWidget(btn)
        
        cl.addWidget(lg)
        
        tab, self.lca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_lca(self):
        self._lock_run_btn('_btn_run_lca', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_lca', '▶ Run Latent Profile / Cluster Analysis'))
        if self.df is None or not SKLEARN_AVAILABLE: return
        selected = [item.text() for item in self.lca_vars.selectedItems()]
        if not selected:
            selected = [self.lca_vars.item(i).text() for i in range(self.lca_vars.count())]
        if len(selected) < 2:
            QMessageBox.warning(self, "Too Few Variables", "Please select at least 2 variables for LCA/LPA.")
            return
        # Lazy-load sklearn on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sklearn():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "scikit-learn could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        method = self.lca_method.currentText()
        k      = self.lca_k.value()
        is_lpa = "Latent Profile" in method

        try:
            raw_data = self.df[selected].dropna()
            _assert_variation(raw_data, selected, min_n=len(selected) + 2, what='the cluster analysis')
            total_n  = len(self.df[selected])
            clean_n  = len(raw_data)

            # ── Standardise for extraction only; keep raw for reporting ────────
            z_data = (raw_data - raw_data.mean()) / raw_data.std()

            timestamp = datetime.now().strftime("%H:%M:%S")

            # ══════════════════════════════════════════════════════════════════
            # 1.  FIT THE REQUESTED MODEL
            # ══════════════════════════════════════════════════════════════════
            if "K-Means" in method:
                model  = KMeans(n_clusters=k, random_state=42, n_init=20)
                labels = model.fit_predict(z_data)
                probs  = None
            elif "Hierarchical" in method:
                model  = AgglomerativeClustering(n_clusters=k)
                labels = model.fit_predict(z_data)
                probs  = None
            else:   # Latent Profile Analysis (Gaussian Mixture)
                _cov_model = self.lca_cov.currentText().split(" ")[0]
                _lpa_main = _fit_lpa(z_data.to_numpy(dtype=float), k, _cov_model, n_starts=40)
                model  = _lpa_main
                labels = _lpa_main['labels']
                probs  = _lpa_main['resp']

            # Add class labels (1-based) and raw data
            result_df          = raw_data.copy()
            result_df['_Class'] = labels + 1

            # ── Class sizes ────────────────────────────────────────────────────
            _vc_lca = result_df['_Class'].value_counts()
            try:
                counts = _vc_lca.sort_index()
            except TypeError:
                counts = _vc_lca.reindex(sorted(_vc_lca.index, key=lambda x: str(x)))
            n_total = len(result_df)

            # ══════════════════════════════════════════════════════════════════
            # 2.  MULTI-K MODEL FIT COMPARISON  (LPA only, k-1 through k+2)
            # ══════════════════════════════════════════════════════════════════
            fit_rows = []
            if is_lpa:
                for ki in range(max(2, k - 1), k + 3):
                    try:
                        _fk = _lpa_main if ki == k else _fit_lpa(z_data.to_numpy(dtype=float), ki, _cov_model, n_starts=40)
                        _info_ki = _fk
                        labs_ki = _fk['labels']
                        probs_ki = _fk['resp']
                        aic_ki, bic_ki, abic_ki = _fk['aic'], _fk['bic'], _fk['abic']
                        ent_ki = _fk['entropy']
                        # Mean posterior probability diagonal
                        pp_diag = []
                        for c in range(ki):
                            mask = labs_ki == c
                            if mask.sum() > 0:
                                pp_diag.append(probs_ki[mask, c].mean())
                        mean_pp = np.mean(pp_diag) if pp_diag else np.nan
                        fit_rows.append({
                            'k': ki, 'AIC': aic_ki, 'BIC': bic_ki, 'aBIC': abic_ki,
                            'Entropy': ent_ki, 'Mean Posterior Prob': mean_pp, 'LL': float(_fk['ll']),
                            'Replic': f"{_info_ki['n_replicated']}/{_info_ki['n_valid'] if _info_ki['n_valid'] else _info_ki['n_starts']}",
                            'Fallback': _info_ki['degenerate_fallback'], 'MinN': _info_ki['min_class'],
                            '_selected': ki == k
                        })
                    except Exception:
                        pass

            # ══════════════════════════════════════════════════════════════════
            # 3.  POSTERIOR PROBABILITY TABLE  (LPA only)
            # ══════════════════════════════════════════════════════════════════
            pp_table_html = ""
            if probs is not None:
                pp_table_html += "<h3>Average Posterior Probabilities of Class Membership</h3>"
                pp_table_html += ("<div class='interpret'><i>Note.</i> Diagonal values (bolded) are average "
                                  "posterior probabilities for members assigned to that class. "
                                  "Values ≥ .70 indicate acceptable separation (Nagin, 2005). "
                                  "Off-diagonal values show average probability of being in another class.</div>")
                pp_table_html += "<table class='apa'><tr><th>Assigned Class</th>"
                for c in range(k):
                    pp_table_html += f"<th>Class {c+1} Prob</th>"
                pp_table_html += "<th>Class N</th><th>Class %</th></tr>"
                for c_assigned in range(k):
                    mask = labels == c_assigned
                    if mask.sum() == 0:
                        continue
                    pp_table_html += f"<tr><td><b>Class {c_assigned+1}</b></td>"
                    for c_col in range(k):
                        val  = probs[mask, c_col].mean()
                        cell = f"<b>{self.fmt(val)}</b>" if c_col == c_assigned else self.fmt(val)
                        # Colour-code low diagonal
                        if c_col == c_assigned and val < 0.70:
                            cell = f"<span style='color:#B85450; font-weight:bold;'>{self.fmt(val)} ⚠</span>"
                        pp_table_html += f"<td>{cell}</td>"
                    cnt = mask.sum()
                    pp_table_html += f"<td>{cnt}</td><td>{self.fmt(cnt/n_total*100)}%</td></tr>"
                pp_table_html += "</table>"

            # ══════════════════════════════════════════════════════════════════
            # 4.  CLASS PROFILES  (Means ± SD, raw scale)
            # ══════════════════════════════════════════════════════════════════
            profile_html = "<h3>Class Profiles — Means and Standard Deviations (Raw Scale)</h3>"
            profile_html += "<table class='apa'><tr><th>Variable</th>"
            for c in range(1, k + 1):
                n_c = (result_df['_Class'] == c).sum()
                profile_html += f"<th>Class {c}<br><small>N={n_c}, {self.fmt(n_c/n_total*100)}%</small></th>"
            profile_html += "<th>Overall M (SD)</th></tr>"

            means_by_class  = {}   # {c: {var: mean}} — for profile plot
            for var in selected:
                profile_html += f"<tr><td style='text-align:left;'><b>{var}</b></td>"
                row_means = []
                for c in range(1, k + 1):
                    grp   = result_df[result_df['_Class'] == c][var]
                    m, sd = grp.mean(), grp.std()
                    row_means.append(m)
                    means_by_class.setdefault(c, {})[var] = m
                    profile_html += f"<td>{self.fmt(m)} <span style='color:#6B7280;'>({self.fmt(sd)})</span></td>"
                ov_m, ov_sd = result_df[var].mean(), result_df[var].std()
                profile_html += f"<td>{self.fmt(ov_m)} ({self.fmt(ov_sd)})</td></tr>"
            profile_html += "</table>"
            profile_html += ("<div class='interpret'><i>Note.</i> Values shown as Mean (SD) on the original raw scale. "
                             "Classes are numbered by the algorithm's internal ordering — not by any theoretical hierarchy. "
                             "Rename classes based on their theoretical meaning after inspecting the profile plot.</div>")

            # ══════════════════════════════════════════════════════════════════
            # 5.  ONE-WAY ANOVAs: do classes differ on each indicator?
            # ══════════════════════════════════════════════════════════════════
            anova_html = "<h3>Class Discrimination — One-Way ANOVA per Indicator</h3>"
            anova_html += ("<div class='interpret'><i>Note.</i> A significant F-test indicates the classes differ "
                           "meaningfully on that variable, supporting its discriminant validity as a class indicator. "
                           "η² = SS_between / SS_total (partial effect size; ≥ .01 small, ≥ .06 medium, ≥ .14 large).</div>")
            anova_html += "<table class='apa'><tr><th>Variable</th><th>F</th><th>df₁</th><th>df₂</th><th>p</th><th>η²</th></tr>"
            for var in selected:
                groups_var = [result_df[result_df['_Class'] == c][var].dropna().values for c in range(1, k + 1)]
                groups_var = [g for g in groups_var if len(g) > 1]
                if len(groups_var) < 2:
                    continue
                try:
                    f_stat, p_val = stats.f_oneway(*groups_var)
                    # η²
                    grand_mean   = result_df[var].mean()
                    ss_between   = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups_var)
                    ss_total     = sum((result_df[var] - grand_mean)**2)
                    eta2         = ss_between / ss_total if ss_total > 0 else np.nan
                    df1          = k - 1
                    df2          = n_total - k
                    p_cell       = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                    anova_html  += f"<tr><td style='text-align:left;'><b>{var}</b></td><td>{self.fmt(f_stat)}</td><td>{df1}</td><td>{df2}</td><td>{p_cell}</td><td>{self.fmt(eta2)}</td></tr>"
                except Exception:
                    anova_html  += f"<tr><td>{var}</td><td colspan='5'>Could not compute ANOVA</td></tr>"
            anova_html += "</table>"

            # ══════════════════════════════════════════════════════════════════
            # 6.  ASSEMBLE MAIN RESULTS HTML
            # ══════════════════════════════════════════════════════════════════
            out = self.get_apa_css() + self.apa_banner()
            out += (
                f"<h2>{'Latent Profile Analysis' if is_lpa else method} — k = {k} Classes</h2>"
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> Variables: <b>{', '.join(selected)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases: <b>{clean_n}</b>"
                + (f" &nbsp;|&nbsp; <b>{total_n - clean_n} excluded</b> (missing data)." if clean_n < total_n else ".")
                + f" &nbsp;|&nbsp; Method: <b>{method}</b>" + (f" &nbsp;|&nbsp; Covariance structure: <b>{_cov_model}</b> (mclust notation)" if is_lpa else "") + f" &nbsp;|&nbsp; Classes extracted: <b>{k}</b>."
                + (f" Extraction on z-standardised data; profiles reported on raw scale." if is_lpa else "")
                + "</div>"
            )

            # Model fit comparison table (LPA only)
            if fit_rows:
                out += "<h3>Model Fit Comparison across k</h3>"
                out += ("<div class='interpret'><i>Note.</i> <b>Lower AIC and BIC = better fit.</b> "
                        "aBIC (sample-size adjusted BIC) is more accurate in smaller samples. "
                        "<b>Entropy ≥ .80</b> indicates good class separation. "
                        "<b>Mean posterior probability ≥ .70</b> is acceptable (Nagin, 2005). "
                        "The highlighted row is the model you selected. Consider both statistical "
                        "fit and interpretability when choosing k.</div>")
                out += ("<table class='apa'><tr><th>k</th><th>Log-lik.</th><th>AIC</th><th>BIC</th><th>aBIC</th>"
                        "<th>Entropy</th><th>Mean Post. Prob.</th><th>Smallest class (n)</th><th>Best solution reproduced (starts)</th></tr>")
                for row in fit_rows:
                    style = "background:#EFF3F8; font-weight:bold;" if row['_selected'] else ""
                    flag  = " ← selected" if row['_selected'] else ""
                    ent_col = (f"<span style='color:#334155; font-weight:bold;'>{self.fmt(row['Entropy'])}</span>"
                               if row['Entropy'] >= 0.80
                               else f"<span style='color:#B85450;'>{self.fmt(row['Entropy'])}</span>")
                    out += (f"<tr style='{style}'><td>{row['k']}{flag}</td><td>{self.fmt(row['LL'])}</td>"
                            f"<td>{self.fmt(row['AIC'])}</td><td>{self.fmt(row['BIC'])}</td>"
                            f"<td>{self.fmt(row['aBIC'])}</td><td>{ent_col}</td>"
                            f"<td>{self.fmt(row['Mean Posterior Prob'])}</td><td>{row['MinN']}</td>"
                            f"<td>{row['Replic']}{' <span style=color:#B85450;>(degenerate)</span>' if row['Fallback'] else ''}</td></tr>")
                out += "</table>"
                out += ("<div class='interpret'><i>Note.</i> Mixtures with free covariance matrices (e.g. mclust's <code>VVV</code>) have an unbounded likelihood: a class of a few cases can "
                        "collapse onto a subspace and fit &lsquo;perfectly&rsquo;. PsyStat therefore runs EM from many starts to a tight tolerance, <b>rejects singular or "
                        "tiny classes</b> (fewer than p+1 cases or a near-singular covariance), and reports how many starts reproduced the best solution; a low "
                        "count means the solution is unstable and k (or the covariance structure) should be reconsidered. Results can differ from R's "
                        "<code>mclust</code>, which starts from hierarchical clustering and does not report this: compare the log-likelihoods of "
                        "<i>non-degenerate</i> solutions rather than the labels.</div>")
                if self.lca_compare_all.isChecked():
                    try:
                        _ks = list(range(max(2, k - 1), k + 3))
                        _Zv = z_data.to_numpy(dtype=float)
                        _grid = {}
                        for _m in _LPA_MODELS:
                            for _kk in _ks:
                                try:
                                    _g = _fit_lpa(_Zv, _kk, _m, n_starts=40)
                                    _grid[(_m, _kk)] = (-_g['bic'], _g['degenerate_fallback'], _g['n_replicated'], _g['n_valid'])
                                except Exception:
                                    _grid[(_m, _kk)] = (np.nan, True, 0, 0)
                        _best = max((v[0], key) for key, v in _grid.items() if np.isfinite(v[0]) and not v[1])[1] if any(np.isfinite(v[0]) and not v[1] for v in _grid.values()) else None
                        out += ("<h3>BIC by Covariance Structure and Number of Classes (mclust scale: larger = better)</h3>"
                                "<table class='apa'><tr><th>Structure</th>" + "".join(f"<th>k = {_kk}</th>" for _kk in _ks) + "</tr>")
                        for _m in _LPA_MODELS:
                            out += f"<tr><td style='text-align:left;'><b>{_m}</b></td>"
                            for _kk in _ks:
                                _v = _grid[(_m, _kk)]
                                _txt = "—" if not np.isfinite(_v[0]) else self.fmt(_v[0])
                                if _v[1] and np.isfinite(_v[0]): _txt += "*"
                                if _best == (_m, _kk): _txt = f"<b style='color:#1B5E3B;'>{_txt}</b>"
                                out += f"<td>{_txt}</td>"
                            out += "</tr>"
                        out += ("</table><div class='interpret'><i>Note.</i> BIC is on <code>mclust</code>'s scale (2&middot;logL &minus; npar&middot;ln n): <b>larger is better</b>. "
                                "The best non-degenerate combination is bold. &lsquo;&mdash;&rsquo; = no valid fit; * = only degenerate (singular) solutions were found. "
                                "The six structures are the closed-form <code>mclust</code> models EII, VII, EEI, VVI, EEE and VVV; "
                                "the remaining mclust models (e.g. EVE, VEV) are not implemented.</div>")
                    except Exception as _e:
                        out += f"<p style='color:#B85450;'>Could not compare covariance structures: {_e}</p>"

            # Class sizes
            out += "<h3>Class Sizes</h3>"
            out += "<table class='apa'><tr><th>Class</th><th>N</th><th>Percent</th></tr>"
            for c, cnt in counts.items():
                warn = " <span style='color:#D97706;'>⚠ &lt;5% of sample</span>" if cnt / n_total < 0.05 else ""
                out += f"<tr><td><b>Class {c}</b></td><td>{cnt}</td><td>{self.fmt(cnt/n_total*100)}%{warn}</td></tr>"
            out += "</table>"

            out += pp_table_html
            out += profile_html
            out += anova_html

            out += ("<div class='interpret'><i>Best Practices (Weller et al., 2020; Nylund et al., 2007):</i> "
                    "Select k using a combination of BIC (or aBIC), entropy, and theoretical interpretability. "
                    "Avoid classes with &lt;5% of the sample. "
                    "Report the full model comparison table, not just the selected model. "
                    "Validate classes by predicting distal outcomes or covariates not used in extraction.</div>")

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.lca_tabs.addTab(tv, f"LCA Results ({timestamp})")

            # ══════════════════════════════════════════════════════════════════
            # 7.  PROFILE PLOT  (standardised means per class — the key visual)
            # ══════════════════════════════════════════════════════════════════
            if MATPLOTLIB_AVAILABLE:
                is_dark = self.is_dark_mode
                bg_fig  = '#1F2937' if is_dark else '#FFFFFF'
                bg_ax   = '#374151' if is_dark else '#F9FAFB'
                fg      = '#E5E7EB' if is_dark else '#111827'
                grid_c  = '#4B5563' if is_dark else '#D1D5DB'

                palette = ['#334155', '#2196A6', '#B85450', '#C89A4A',
                           '#8B5CF6', '#06B6D4', '#EC4899', '#84CC16']

                fig = Figure(figsize=(max(7, len(selected) * 0.9), 5.5))
                fig.patch.set_facecolor(bg_fig)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg_ax)
                for spine in ax.spines.values():
                    spine.set_edgecolor(grid_c)
                ax.tick_params(colors=fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)

                x_pos = np.arange(len(selected))

                # Compute standardised means for plotting (z-score each variable globally)
                global_means = raw_data[selected].mean()
                global_sds   = raw_data[selected].std().replace(0, 1)

                for ci in range(1, k + 1):
                    grp   = result_df[result_df['_Class'] == ci][selected]
                    z_means = (grp.mean() - global_means) / global_sds
                    color = palette[(ci - 1) % len(palette)]
                    cnt   = (result_df['_Class'] == ci).sum()
                    ax.plot(x_pos, z_means.values,
                            marker='o', linewidth=2.2, markersize=7,
                            color=color, label=f"Class {ci}  (n={cnt}, {cnt/n_total*100:.0f}%)",
                            zorder=3)
                    ax.fill_between(x_pos, z_means.values, 0,
                                    color=color, alpha=0.07, zorder=1)

                ax.axhline(0, color=grid_c, linewidth=1.0, linestyle='--', zorder=2)
                ax.set_xticks(x_pos)
                _long = len(selected) > 5 or max(len(str(v)) for v in selected) * len(selected) > 48
                ax.set_xticklabels(selected, rotation=30 if _long else 0,
                                   ha='right' if _long else 'center',
                                   fontsize=10, color=fg)
                ax.set_ylabel("Standardised Mean (z-score)", fontsize=11, color=fg)
                ax.set_xlabel("Indicator Variable", fontsize=11, color=fg)
                ax.set_title(
                    f"{'LPA' if is_lpa else method} Profile Plot — k = {k} Classes",
                    fontsize=12, fontweight='bold', color=fg
                , pad=10)
                ax.grid(True, axis='y', linestyle='--', alpha=0.4, color=grid_c)
                ax.legend(fontsize=9, facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg, loc='best')

                fig.text(0.5, 0.012, "Note: Y-axis shows z-standardised class means. Lines above 0 = above average; below 0 = below average.",
                         ha='center', va='bottom', fontsize=8.5, color=fg, style='italic', wrap=True)
                fig.tight_layout(pad=2.0, rect=(0, 0.05, 1, 1))
                chart = self.make_zoomable_chart(fig)
                self.lca_tabs.addTab(chart, f"Profile Plot ({timestamp})")

                # ── Scatter plot (PCA, as before) — now a secondary optional tab ──
                try:
                    pca_     = PCA(n_components=2)
                    X_pca_   = pca_.fit_transform(z_data)
                    expl     = pca_.explained_variance_ratio_

                    fig2 = Figure(figsize=(7, 5))
                    fig2.patch.set_facecolor(bg_fig)
                    ax2 = fig2.add_subplot(111)
                    ax2.set_facecolor(bg_ax)
                    for spine in ax2.spines.values():
                        spine.set_edgecolor(grid_c)
                    ax2.tick_params(colors=fg)

                    scatter = ax2.scatter(X_pca_[:, 0], X_pca_[:, 1],
                                          c=labels, cmap='tab10', alpha=0.6, s=30)
                    ax2.set_xlabel(f"PC1 ({expl[0]*100:.1f}% variance)", fontsize=10, color=fg)
                    ax2.set_ylabel(f"PC2 ({expl[1]*100:.1f}% variance)", fontsize=10, color=fg)
                    ax2.set_title("PCA Scatter (2-D reduction — secondary view)", fontsize=11, color=fg)
                    ax2.title.set_color(fg)
                    lgd = ax2.legend(*scatter.legend_elements(), title="Classes",
                                     facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg)
                    fig2.tight_layout()
                    chart2 = self.make_zoomable_chart(fig2)
                    self.lca_tabs.addTab(chart2, f"PCA View ({timestamp})")
                except Exception:
                    pass

            self.lca_tabs.setCurrentIndex(self.lca_tabs.count() - 1)
        except Exception as e:
            self.lca_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 6.5: FORECASTING & GROWTH CURVES
    # ==========================================
    def init_forecast_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(5) 
        
        self.add_info_box(cl, "<b>Forecasting & Growth Curves:</b> Predict future values or extract longitudinal growth trajectories.")

        self.fore_method_combo = QComboBox()
        self.fore_method_combo.addItems([
            "Exponential Smoothing (Single Series)",
            "Latent Growth Curve Modeling (LGCM)"
        ])
        
        lbl_method = QLabel("Method:")
        lbl_method.setWordWrap(True); lbl_method.setMinimumWidth(10)
        cl.addWidget(lbl_method)
        cl.addWidget(self.fore_method_combo)
        
        self.fore_stack = QStackedWidget()
        
        # 1. ES Widget
        w_es = QWidget(); l_es = QFormLayout(w_es)
        l_es.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        l_es.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        l_es.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        l_es.setContentsMargins(0, 0, 0, 0)
        l_es.setSpacing(8)
        self.fore_t = QComboBox()
        self.fore_y = QComboBox()
        self.fore_steps = QSpinBox(); self.fore_steps.setRange(1, 100); self.fore_steps.setValue(10)
        l_es.addRow("Time/Date Variable:", self.fore_t)
        l_es.addRow("Target Variable:", self.fore_y)
        l_es.addRow("Periods to Forecast:", self.fore_steps)
        
        # 2. LGCM Widget
        w_lgcm = QWidget(); l_lgcm = QVBoxLayout(w_lgcm)
        l_lgcm.setContentsMargins(0,0,0,0)
        self.lgcm_vars = QListWidget(); self.lgcm_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lgcm_vars.setMinimumHeight(120)
        self.setup_list_selection(l_lgcm, "Select Repeated Measures (T1, T2, T3... in order):", self.lgcm_vars, "LGCM Measures")
        
        self.fore_stack.addWidget(w_es)
        self.fore_stack.addWidget(w_lgcm)
        
        self.fore_method_combo.currentIndexChanged.connect(self.fore_stack.setCurrentIndex)
        cl.addWidget(self.fore_stack)

        btn = QPushButton("▶ Run Model")
        self._btn_run_forecast = btn
        btn.setStyleSheet("margin-top: 15px;")
        btn.clicked.connect(self.run_forecast)
        cl.addWidget(btn)
        cl.addStretch()
        
        tab, self.fore_tabs = self.create_split_module(cw)
        self.tabs.addWidget(tab)

    def run_forecast(self):
        self._lock_run_btn('_btn_run_forecast', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_forecast', '▶ Run Model'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for forecasting.\n"
                "Install with: pip install statsmodels")
            return
        
        if self.fore_method_combo.currentText() == "Latent Growth Curve Modeling (LGCM)":
            self.run_lgcm()
            return
            
        t_var = self.fore_t.currentText()
        y_var = self.fore_y.currentText()
        steps = self.fore_steps.value()
        if not y_var: return
        
        try:
            data = self.df[y_var].dropna().values.astype(float)
            if np.nanstd(data) == 0: raise ValueError('The series is constant, so no trend model can be fitted.')
            if len(data) < 10:
                raise ValueError("At least 10 observations are needed to fit a Holt linear-trend model.")
            # Holt's linear trend as an innovations state-space model ETS(A,A,N) -- the same model as R's forecast::ets(y, "AAN"),
            # estimated by exact maximum likelihood (so AIC / AICc / BIC are proper likelihood-based criteria).
            from statsmodels.stats.diagnostic import acorr_ljungbox
            fit = _ets_aan_fit(data)
            _alpha, _beta = fit['alpha'], fit['beta']          # beta as reported by R's forecast::ets (beta = alpha * beta*)
            _beta_star = _beta / _alpha if _alpha > 0 else float('nan')   # Holt's original trend smoothing parameter
            _pn = {'initial_level': fit['l0'], 'initial_trend': fit['b0']}
            _n = len(data)
            _res = np.asarray(fit['resid'], dtype=float)
            _sig2 = float(np.sum(_res ** 2) / (_n - 4))      # residual variance as forecast::ets (n - number of parameters)
            _fc_mean = np.array([fit['level'] + h * fit['trend'] for h in range(1, steps + 1)], dtype=float)
            _zc = stats.norm.ppf(0.975)
            _se = np.array([np.sqrt(_sig2 * (1 + sum((_alpha + j * _beta) ** 2 for j in range(1, h)))) for h in range(1, steps + 1)])
            forecast = _fc_mean
            _lo, _hi = _fc_mean - _zc * _se, _fc_mean + _zc * _se
            _fit_vals = np.asarray(fit['fitted'], dtype=float)
            _err = data - _fit_vals
            _rmse = float(np.sqrt(np.mean(_err ** 2))); _mae = float(np.mean(np.abs(_err)))
            _mape = float(100 * np.mean(np.abs(_err / data))) if np.all(data != 0) else float('nan')
            _mase = float(np.mean(np.abs(_err)) / np.mean(np.abs(np.diff(data))))
            _lag = int(min(10, _n // 5)) or 1
            _lb = acorr_ljungbox(_res, lags=[_lag], return_df=True)
            _lbp = float(_lb['lb_pvalue'].iloc[0]); _lbs = float(_lb['lb_stat'].iloc[0])

            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + "<h2>Holt Linear-Trend Exponential Smoothing &mdash; ETS(A,A,N)</h2>"
            out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
            out += f"<tr><td style='text-align:left;'>N (observations)</td><td>{_n}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Level (&alpha;)</td><td>{self.fmt(_alpha)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Trend (&beta; = &alpha;&middot;&beta;*, as R <code>ets</code>)</td><td>{self.fmt(_beta)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Trend (&beta;*, Holt)</td><td>{self.fmt(_beta_star)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Initial level / trend</td><td>{self.fmt(_pn['initial_level'])} / {self.fmt(_pn['initial_trend'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Log-likelihood</td><td>{self.fmt(fit['llf'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>AIC / AICc / BIC</td><td>{self.fmt(fit['aic'])} / {self.fmt(fit['aicc'])} / {self.fmt(fit['bic'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>RMSE / MAE / MAPE (%) / MASE</td><td>{self.fmt(_rmse)} / {self.fmt(_mae)} / {self.fmt(_mape)} / {self.fmt(_mase)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Ljung-Box test on residuals (lag {_lag})</td><td>Q = {self.fmt(_lbs)}, {self.apa_p(_lbp)}</td></tr>"
            out += "</table>"
            out += "<h3>Forecast</h3><table class='apa'><tr><th>Step</th><th>Forecast</th><th>95% Prediction Interval</th></tr>"
            for h in range(steps):
                out += f"<tr><td>{h + 1}</td><td>{self.fmt(_fc_mean[h])}</td><td>[{self.fmt(_lo[h])}, {self.fmt(_hi[h])}]</td></tr>"
            out += "</table>"
            out += ("<div class='interpret'><i>Note.</i> Holt's linear-trend method fitted as the innovations state-space model ETS(A,A,N) by maximum likelihood, "
                    "i.e. the same model as R's <code>forecast::ets(y, model = 'AAN', damped = FALSE)</code>. The (&alpha;, &beta;) search is global within the same admissible region as <code>ets</code> (initial states profiled out), so estimates agree with R whenever R's optimiser reaches the optimum; <code>ets</code> sometimes stops at a slightly worse local optimum. "
                    "AIC/AICc/BIC are likelihood-based and comparable only across models fitted to the same series by the same method (R's <code>ets</code> reports a "
                    "criterion on a different scale). Prediction intervals assume normal innovations; a significant Ljung-Box test indicates remaining "
                    "autocorrelation, so the model (e.g. seasonality or ARIMA terms) should be revised. MASE &lt; 1 means the model beats the naive one-step forecast.</div>")
            
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.fore_tabs.addTab(tv, f"Forecast Stats ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(8,4))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151'); ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white'); ax.title.set_color('white'); ax.tick_params(colors='white')
                
                hist_x = np.arange(len(data))
                fore_x = np.arange(len(data), len(data) + steps)
                
                ax.plot(hist_x, data, label="Historical Data", color='#CBD5E1' if self.is_dark_mode else 'black')
                ax.plot(fore_x, forecast, label="Forecast", color='#B85450', linestyle='--', marker='o', markersize=4)
                ax.fill_between(fore_x, _lo, _hi, color='#B85450', alpha=0.18, label="95% prediction interval")
                ax.set_title(f"Forecast of {y_var} ({steps} periods)")
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.fore_tabs.addTab(chart, f"Forecast Plot ({timestamp})")

            self.fore_tabs.setCurrentIndex(self.fore_tabs.count() - 1)
        except Exception as e:
            self.fore_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def run_lgcm(self):
        if self.df is None: return
        if not SEM_AVAILABLE:
            QMessageBox.critical(self, "Error", "semopy is required for LGCM.")
            return
            
        vars = [item.text() for item in self.lgcm_vars.selectedItems()]
        if not vars:
            vars = [self.lgcm_vars.item(i).text() for i in range(self.lgcm_vars.count())]
        if len(vars) < 3:
            QMessageBox.warning(self, "Warning", "Select at least 3 repeated measures for LGCM.")
            return
            
        try:
            data_all = self.df[vars].astype(float).dropna(how='all')
            if data_all.empty:
                raise ValueError("Dataset is empty after dropping missing values.")
            data = data_all.dropna()
            i_parts = [f"1*{v}" for v in vars]
            s_parts = [f"{idx}*{v}" for idx, v in enumerate(vars)]
            syn = f"i =~ {' + '.join(i_parts)}\ns =~ {' + '.join(s_parts)}"

            # Linear latent growth model fitted like lavaan::growth(..., estimator = "MLR", missing = "fiml"): latent means free,
            # observed intercepts fixed at 0, residual variances free; all cases with at least one observed wave are used (FIML).
            start_df = data if len(data) >= len(vars) + 3 else data_all.fillna(data_all.mean())
            model = Model(syn)
            model.fit(start_df, tol=1e-10)
            ins0 = model.inspect()
            _obs = list(model.vars['observed']); _lat = set(model.vars['latent'])
            res = _sem_run(ins0, _obs, data_all[_obs].values, estimator='MLR', fiml=True, latent_means=True)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _obs)
            try:
                _sa, _sl = _cfa_standardize(ins, _obs, _lat)
            except Exception:
                _sa, _sl = None, None
            stats_dummy = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            html = self.generate_sem_html_report(model, stats_dummy, ins, pd.DataFrame(), int(fit_info['N']), data_df=data_all,
                                                 estimator_label="Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2), FIML",
                                                 metric_raw=True, std_all_df=_sa, std_lv_df=_sl, fit_info=fit_info)
            html += ("<div class='interpret'><i>Note.</i> Linear growth model: intercept factor loadings fixed to 1, slope loadings fixed to 0, 1, 2, ... "
                     "(time scores = wave index; equally spaced waves assumed). Equivalent to <code>lavaan::growth(model, estimator = 'MLR', missing = 'fiml')</code>.</div>")
            html += self.generate_standardized_residuals_html(model, resid=(res['h1Sig'], res['Sig_hat'], _obs))
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(html)
            self.fore_tabs.addTab(tv, f"LGCM Results ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(7, 5))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                
                # Robust extraction of Intercepts for Plotting
                int_i_row = ins[(ins['lval'] == 'i') & (ins['op'] == '~1')]
                int_s_row = ins[(ins['lval'] == 's') & (ins['op'] == '~1')]
                
                int_i = int_i_row['Estimate'].values[0] if not int_i_row.empty else 0
                int_s = int_s_row['Estimate'].values[0] if not int_s_row.empty else 0
                
                time_pts = np.arange(len(vars))
                implied = int_i + time_pts * int_s
                obs = data_all.mean().values
                
                ax.plot(time_pts, obs, 'o-', color='#334155', label="Observed Means", linewidth=2, markersize=8)
                ax.plot(time_pts, implied, 's--', color='#B85450', label="Implied Growth Trajectory", linewidth=2.5)
                
                ax.set_xticks(time_pts)
                ax.set_xticklabels(vars)
                ax.set_ylabel("Score / Mean")
                ax.set_title("Latent Growth Curve Trajectory", fontweight="bold", pad=10)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')
                
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.fore_tabs.addTab(chart, f"Growth Plot ({timestamp})")

            self.fore_tabs.setCurrentIndex(self.fore_tabs.count() - 2)
            
        except Exception as e:
            self.fore_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 7: EFA
    # ==========================================
    def init_efa_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        if False:
            lbl = QLabel("Missing module: factor_analyzer")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.efa_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Exploratory Factor Analysis (EFA):</b> A dimension-reduction technique used to uncover the underlying structure of a large set of variables. It helps you group survey items into 'Factors' based on how strongly they correlate with each other.")


        self.efa_vars = QListWidget(); self.efa_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.efa_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Items for EFA:", self.efa_vars, "EFA Items")

        lbl_ext = QLabel("Extraction Method:")
        lbl_ext.setWordWrap(True); lbl_ext.setMinimumWidth(10)
        cl.addWidget(lbl_ext)
        self.efa_ext = QComboBox(); self.efa_ext.addItems(["minres (minimum residual, psych default)", "ml (Maximum Likelihood)", "pa (Principal Axis Factoring)",
                               "uls (Unweighted Least Squares)", "wls (Weighted Least Squares)", "gls (Generalized Least Squares)",
                               "principal (Principal Components, psych::principal)"])
        cl.addWidget(self.efa_ext)
        
        lbl_rot = QLabel("Rotation Method:")
        lbl_rot.setWordWrap(True); lbl_rot.setMinimumWidth(10)
        cl.addWidget(lbl_rot)
        self.efa_rot = QComboBox(); self.efa_rot.addItems(list(_EFA_ROTATIONS))
        cl.addWidget(self.efa_rot)
        
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.efa_fac = QSpinBox(); self.efa_fac.setRange(0, 20)
        self.efa_sup = QDoubleSpinBox(); self.efa_sup.setRange(0.0, 0.99); self.efa_sup.setValue(0.30); self.efa_sup.setSingleStep(0.05)
        form.addRow("Number of Factors (0 = Auto Kaiser):", self.efa_fac)
        form.addRow("Suppress Loadings < :", self.efa_sup)
        cl.addLayout(form)
        
        btn = QPushButton("▶ Run EFA")
        self._btn_run_efa = btn
        btn.clicked.connect(self.run_efa)
        btn.setStyleSheet("margin-top: 15px;")
        cl.addWidget(btn)
        
        tab, self.efa_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
        self.tabs.addWidget(tab)

    def run_efa(self):
        if self.df is None: return
        self._lock_run_btn('_btn_run_efa', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_efa', '▶ Run EFA'))
        items = [i.text() for i in self.efa_vars.selectedItems()]
        if not items:
            items = [self.efa_vars.item(i).text() for i in range(self.efa_vars.count())]
        if len(items) == 0:
            QMessageBox.warning(self, "No Items Selected",
                "Please select at least 3 items for the EFA.\n\n"
                "Drag variables from the Variable Bank on the right into the Items list, "
                "or use the \U0001f50d Pop-up Select button above the list.")
            return
        if len(items) < 3:
            QMessageBox.warning(self, "Too Few Items",
                f"EFA requires at least 3 items. You selected {len(items)}.\n\n"
                "Please add more items and try again.")
            return
        # Non-blocking indicator — factor extraction (especially ML) can be slow
        self.statusBar().showMessage(
            f"⏳ Running EFA ({len(items)} items) — please wait…", 0)
        QApplication.processEvents()

        try:
            df_efa = self.df[items].dropna()
            _assert_variation(df_efa, items, min_n=len(items) + 1, what='the factor analysis')
            # ENHANCEMENT: Validate N > p (more cases than variables required for EFA)
            n_cases, n_items = df_efa.shape
            if n_cases <= n_items:
                raise ValueError(
                    f"EFA requires more complete cases (N) than items (p). "
                    f"You have N = {n_cases} complete cases for p = {n_items} items. "
                    f"Please remove some items or collect more data."
                )
            if n_cases < 50:
                QMessageBox.warning(self, "Small Sample Warning",
                    f"N = {n_cases} complete cases is very small for EFA (recommended: N ≥ 100–200). "
                    "Factor solutions may be unstable. Results should be interpreted with caution.")
            data = df_efa.to_numpy(dtype=float)
            R_efa = np.corrcoef(data, rowvar=False)
            if not np.all(np.isfinite(R_efa)):
                raise ValueError("The correlation matrix contains undefined values (a selected item has zero variance).")
            kmo, _kmo_i = _efa_kmo(R_efa)
            chi, p_val = _efa_bartlett(R_efa, n_cases)

            n_fac = self.efa_fac.value()
            ext = self.efa_ext.currentText().split(" ")[0]
            rot = self.efa_rot.currentText()
            sup = self.efa_sup.value()

            ev = np.sort(np.linalg.eigvalsh(R_efa))[::-1]       # eigenvalues of the correlation matrix (psych: e.values)
            if n_fac == 0:
                n_fac = max(int(np.sum(ev > 1)), 1)
            fa = _EFAResult(R_efa, n_fac, fm=ext, rotate=rot, n_obs=n_cases, items=items)
            loadings = pd.DataFrame(fa.loadings_, index=items, columns=[f"Factor {i+1}" for i in range(n_fac)])

            # --- 1. Assumption & Scree Plot Merge ---
            out1 = self.get_apa_css() + self.apa_banner() + "<h2>Analysis Summary</h2>"
            out1 += self.build_missing_data_note(self.df, items, len(df_efa))
            out1 += f"<p><b>Items Analyzed:</b> {len(items)}<br><b>Extraction Method:</b> {self.efa_ext.currentText()}<br><b>Rotation Method:</b> {self.efa_rot.currentText()}<br><b>Factors Extracted:</b> {n_fac}</p>"
            out1 += self.build_sample_size_warning(len(df_efa), "factor")
            
            out1 += "<h2>1. Assumption Checks</h2>"
            kmo_stat = "Pass" if kmo >= 0.60 else "<span class='warn'>Violated</span>"
            out1 += f"<p><b>KMO (Sampling Adequacy):</b> {self.fmt(kmo)} (Ideal > 0.60) - {kmo_stat}</p>"
            out1 += f"<p><b>Bartlett's Test of Sphericity:</b> Approx. Chi-Square = {self.fmt(chi)}, {self.apa_p(p_val)}</p>"
            
            var_exp = fa.get_factor_variance()
            out1 += ("<h2>2. Total Variance Explained</h2><table class='apa'><tr><th>Factor</th><th>Initial eigenvalue (correlation matrix)</th>"
                     "<th>SS loadings</th><th>% of Variance</th><th>Cumulative %</th></tr>")
            for i in range(n_fac):
                out1 += (f"<tr><td>Factor {i+1}</td><td>{self.fmt(ev[i])}</td><td>{self.fmt(var_exp[0][i])}</td>"
                         f"<td>{self.fmt(var_exp[1][i]*100)}%</td><td>{self.fmt(var_exp[2][i]*100)}%</td></tr>")
            out1 += "</table>"
            if fa.oblique:
                out1 += ("<p style='font-size:12px;color:#6B7280;'><i>Note.</i> With an oblique rotation the factors overlap, so SS loadings are "
                         "computed as in <code>psych::fa</code> (diag(Phi &middot; L'L)) and the percentages are not strictly additive.</p>")

            w_assump = QWidget(); l_assump = QVBoxLayout(w_assump)
            tv1 = QTextEdit(); tv1.setReadOnly(True); tv1.setHtml(out1)
            
            splitter = QSplitter(Qt.Orientation.Vertical)
            splitter.addWidget(tv1)
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(7,3))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                
                x_factors = np.arange(1, len(ev) + 1)
                ax.plot(x_factors, ev, 'o-', color='#334155', linewidth=2, markersize=8,
                        label='Observed eigenvalues')
                ax.axhline(y=1, color='#B85450', linestyle='--', linewidth=1.5,
                           label='Kaiser criterion (eigenvalue = 1)')

                # ENHANCEMENT: Parallel Analysis reference line (Horn, 1965)
                # SPEED: 50 reps is sufficient for stable mean eigenvalue estimates
                # in interactive use (vs 200 for publication — add a Publish Mode option)
                try:
                    n_pa, p_pa = df_efa.shape
                    n_pa_reps = 50   # fast interactive mode; 200 for publication
                    pa_evs = np.zeros((n_pa_reps, p_pa))
                    rng_pa = np.random.default_rng(42)
                    for rep in range(n_pa_reps):
                        rand_data = rng_pa.standard_normal((n_pa, p_pa))
                        rand_corr = np.corrcoef(rand_data, rowvar=False)
                        rand_evs  = np.linalg.eigvalsh(rand_corr)[::-1]
                        pa_evs[rep, :len(rand_evs)] = rand_evs
                    pa_mean_evs = pa_evs.mean(axis=0)
                    pa_x = np.arange(1, len(pa_mean_evs) + 1)
                    ax.plot(pa_x, pa_mean_evs, 's--', color='#334155', linewidth=1.8,
                            markersize=6, alpha=0.85, label='Parallel analysis (random data mean)')
                    # Shade where observed > parallel (factors to retain)
                    retain_mask = ev[:len(pa_mean_evs)] > pa_mean_evs[:len(ev)]
                    n_retain_pa = int(retain_mask.sum())
                    if n_retain_pa > 0:
                        ax.axvspan(0.5, n_retain_pa + 0.5, alpha=0.08, color='#334155',
                                   label=f'Retain {n_retain_pa} factor(s) (parallel analysis)')
                except Exception:
                    pass  # parallel analysis is optional enhancement; silently skip on error

                ax.set_title("Scree Plot with Parallel Analysis\n"
                             "(Retain factors where observed eigenvalue > parallel analysis line)",
                             fontweight='bold', fontsize=10)
                ax.set_xlabel("Component / Factor Number")
                ax.set_ylabel("Eigenvalue")
                ax.set_xticks(x_factors)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white',
                          labelcolor='white' if self.is_dark_mode else 'black',
                          fontsize=8.5, loc='upper right')

                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                splitter.addWidget(chart)
            
            l_assump.addWidget(splitter)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 1)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.efa_tabs.addTab(w_assump, f"Assumptions & Scree ({timestamp})")
            
            # --- 2. Factor Matrix & Correlations Merge ---
            # ── EFA method / missing data note ────────────────────────────────
            efa_total_n = len(self.df[items])
            efa_clean_n = len(df_efa)
            efa_method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> Items analysed: <b>{len(items)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{efa_total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases (listwise): <b>{efa_clean_n}</b>"
                + (f" &nbsp;|&nbsp; <b>{efa_total_n - efa_clean_n} rows excluded</b> due to missing data on selected items."
                   if efa_clean_n < efa_total_n else " &nbsp;|&nbsp; No missing data detected.")
                + f" &nbsp;|&nbsp; Extraction: <b>{self.efa_ext.currentText()}</b> &nbsp;|&nbsp; "
                f"Rotation: <b>{self.efa_rot.currentText()}</b> &nbsp;|&nbsp; "
                f"Factors extracted: <b>{n_fac}</b> &nbsp;|&nbsp; Suppression threshold: <b>{sup}</b>."
                + "</div>"
            )

            mat = self.get_apa_css() + self.apa_banner() + efa_method_note + f"<h2>3. Factor Matrix & Communalities</h2>"
            mat += "<table class='apa'><tr><th>Item</th>"
            for i in range(n_fac): mat += f"<th>Factor {i+1}</th>"
            mat += "<th>h² (Communality)</th><th>Uniqueness</th></tr>"
            
            h2 = fa.get_communalities()
            uniq = fa.get_uniquenesses()

            # Pre-compute the dominant factor for each item (winner-takes-all among
            # loadings that survive the suppression threshold). Used both for bolding
            # the primary loading in the table and for assigning items to exactly one
            # factor in the reliability section.
            item_dominant_factor = {}   # item_name -> factor_index (0-based) or None
            for idx, item in enumerate(items):
                row_abs = {j: abs(fa.loadings_[idx, j]) for j in range(n_fac)
                           if abs(fa.loadings_[idx, j]) >= sup}
                if row_abs:
                    item_dominant_factor[item] = max(row_abs, key=row_abs.get)
                else:
                    item_dominant_factor[item] = None

            # Sign / order convention follows psych::fa: each factor is signed so its loadings sum to a positive value,
            # and factors are ordered by their (rotated) sums of squared loadings.

            # For cross-loading detection use the structure matrix when available
            # (oblique rotations: pattern ≠ structure; orthogonal: they're equal).
            # We display pattern matrix values (scholarly standard) but flag
            # cross-loaders based on structure matrix correlations.
            try:
                struct_matrix = fa.structure_ if hasattr(fa, 'structure_') and fa.structure_ is not None else fa.loadings_
            except Exception:
                struct_matrix = fa.loadings_

            for idx, item in enumerate(items):
                mat += f"<tr><td style='text-align:left;'><b>{item}</b></td>"
                dom_j = item_dominant_factor.get(item)
                n_visible = sum(1 for j in range(n_fac) if abs(fa.loadings_[idx, j]) >= sup)
                # Cross-loading flag based on structure matrix (catches oblique rotation sharing)
                n_struct_visible = sum(1 for j in range(n_fac) if abs(struct_matrix[idx, j]) >= sup)
                is_cross = n_visible > 1 or n_struct_visible > 1
                for j in range(n_fac):
                    val = fa.loadings_[idx, j]
                    if abs(val) < sup:
                        mat += "<td></td>"
                    elif j == dom_j:
                        # Primary (dominant) loading — always bold, add cross-load flag if needed
                        cross_flag = "<sup style='color:#B85450;font-size:10px;'>CL</sup>" if is_cross else ""
                        mat += f'<td><b><span style="font-weight:700">{self.fmt(val)}{cross_flag}</span></b></td>'
                    else:
                        # Secondary cross-loading above threshold — shown but not bolded
                        mat += f"<td>{self.fmt(val)}</td>"
                mat += f"<td>{self.fmt(h2[idx])}</td><td>{self.fmt(uniq[idx])}</td></tr>"
            mat += "</table>"
            mat += (f"<div class='interpret'><i>Note.</i> <b>Interpretation Guidelines (Hair et al., 2010):</b> "
                    f"Loadings &lt; {sup} are suppressed. Factor loadings &ge; .40 are typically considered "
                    f"substantial. <b>Bold</b> = primary (dominant) loading for that item. "
                    f"<b><sup style='color:#B85450;'>CL</sup></b> = cross-loading item (appears on ≥2 factors above threshold); "
                    f"the bolded value is the stronger one. Secondary cross-loadings are shown for "
                    f"transparency but are not bolded. "
                    f"<b>h² (Communality):</b> Proportion of item variance explained by the extracted factors. "
                    f"<b>Uniqueness:</b> Variance not shared with the factors.<br>"
                    f"<b>Comparison to R (psych):</b> extraction, rotation, sign and factor order follow "
                    f"<code>psych::fa</code> (<code>psych::principal</code> for PCA) with GPArotation criteria; loadings, communalities "
                    f"and factor correlations should agree with R to at least 4 decimals when the same correlation matrix is analysed.</div>")

            # ── Reliability: winner-takes-all item assignment ──────────────────
            # Items are assigned to their dominant factor only; cross-loaders are NOT
            # counted twice. Items with no loading above the threshold are excluded.
            factor_item_sets = {col: [] for col in loadings.columns}
            for item in items:
                dom_j = item_dominant_factor.get(item)
                if dom_j is not None:
                    factor_item_sets[loadings.columns[dom_j]].append(item)

            mat += "<h2>Internal Consistency (Reliability)</h2>"
            mat += "<table class='apa'><tr><th>Factor</th><th>Items Assigned (Primary Loaders)</th><th>Cronbach's α</th><th>McDonald's ω</th></tr>"
            for col in loadings.columns:
                factor_items = factor_item_sets[col]
                alpha = calc_cronbach_alpha(df_efa[factor_items]) if len(factor_items) > 1 else np.nan
                omega_val, _omega_info = calc_mcdonalds_omega(df_efa[factor_items]) if len(factor_items) > 2 else (np.nan, None)
                _omega_fail = _omega_info if isinstance(_omega_info, str) else None
                alpha_cell = f"<span style='font-weight:900; color:#1E293B; font-size:16px;'>{self.fmt(alpha)}</span>"
                _omega_is_nan = np.isnan(omega_val) if isinstance(omega_val, float) else True
                omega_cell = (
                    f"<span style='font-weight:900; color:#047857; font-size:16px;'>{self.fmt(omega_val)}</span>"
                    if not _omega_is_nan else
                    (f"<span style='color:#B45309; font-size:11px;' title='{_omega_fail}'>N/A ⓘ</span>"
                     if _omega_fail else
                     "<span style='color:#9CA3AF;'>N/A (&lt;3 items)</span>"))
                mat += f"<tr><td>{col}</td><td>{', '.join(factor_items) if factor_items else 'None'}</td><td>{alpha_cell}</td><td>{omega_cell}</td></tr>"
            mat += "</table>"
            mat += ("<p style='font-size:12px; color:#6B7280;'>"
                    "<i>Reliability uses <b>winner-takes-all</b> assignment: cross-loaders contribute to the "
                    "factor where they load most strongly, not to both. Items with no loading above the "
                    "suppression threshold are excluded. "
                    "ω (McDonald, 1999) does not assume equal item loadings and is generally more accurate "
                    "when loadings differ across items.</i></p>")
            mat += ("<div style='background:#F3F4F6; border-left:4px solid #6B7280; padding:8px 12px; "
                    "margin:10px 0; font-size:12px; color:#374151;'>"
                    "<b>Note on SPSS:</b> <i>minres</i> (psych's default) and SPSS's Principal Axis Factoring are different "
                    "estimators and give slightly different loadings; choose <i>pa</i> to use principal-axis iteration "
                    "(psych::fa fm = 'pa')."
                    "</div>")
            
            if n_fac > 1:
                mat += "<h2>4. Factor Correlation Matrix</h2>"
                if hasattr(fa, 'phi_') and fa.phi_ is not None:
                    phi = fa.phi_
                    mat += "<table class='apa'><tr><th></th>"
                    for i in range(n_fac): mat += f"<th>Factor {i+1}</th>"
                    mat += "</tr>"
                    for i in range(n_fac):
                        mat += f"<tr><td style='text-align:left;'><b>Factor {i+1}</b></td>"
                        for j in range(n_fac):
                            if i == j: mat += "<td>-</td>"
                            else: mat += f"<td>{self.fmt(phi[i, j])}</td>"
                        mat += "</tr>"
                    mat += "</table>"
                else:
                    mat += "<p style='color:#6B7280;'><i>Inter-factor correlations are assumed to be zero (0) because you used an Orthogonal rotation method (e.g., Varimax) or extracted factors without rotation. Use 'promax' or 'oblimin' rotation to allow factors to correlate with one another.</i></p>"

            tv2 = QTextEdit(); tv2.setReadOnly(True); tv2.setHtml(mat)
            self.efa_tabs.addTab(tv2, f"Matrix & Corr ({timestamp})")

            # ── EFA reproducible syntax tab ────────────────────────────────────
            _efa_items_r   = ', '.join(f'"{v}"' for v in items)
            if ext == 'principal':
                _efa_call = (f"fa_result <- principal(\n  r        = data_efa,\n  nfactors = {n_fac},\n  rotate   = '{rot}',\n"
                             f"  use      = 'complete.obs'\n)\n")
            else:
                _efa_call = (f"fa_result <- fa(\n  r        = data_efa,\n  nfactors = {n_fac},\n  fm       = '{ext}',\n"
                             f"  rotate   = '{rot}',\n  use      = 'complete.obs'   # listwise deletion, as in PsyStat\n)\n")
            _syn2_html = self.get_apa_css() + self.apa_banner() + (
                "<h2>Reproducible Syntax</h2>"
                "<p style='font-size:13px;'>Copy these commands to reproduce this EFA in R. "
                "Replace <code>your_data</code> with your actual data frame.</p>"
                "<h3>R (psych + GPArotation)</h3>"
                "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                f"library(psych)\nlibrary(GPArotation)\n\n"
                f"# Select items\nitems &lt;- c({_efa_items_r})\ndata_efa &lt;- your_data[, items]\n\n"
                f"# Run EFA\n" + _efa_call.replace('<', '&lt;') +
                f"print(fa_result, cut = {sup}, sort = TRUE)\n"
                "</pre>"
                "<div class='interpret'><i>Note.</i> PsyStat reproduces psych's algorithms (extraction, GPArotation criteria, "
                "Kaiser-normalised promax, sign and ordering rules), so loadings, communalities, factor correlations and "
                "SS loadings agree with this R code. KMO and Bartlett's test correspond to <code>psych::KMO()</code> and "
                "<code>psych::cortest.bartlett()</code>.</div>"
            )
            _syn2_tv = QTextEdit(); _syn2_tv.setReadOnly(True); _syn2_tv.setHtml(_syn2_html)
            self.efa_tabs.addTab(_syn2_tv, f"Syntax ({timestamp})")

            self.efa_tabs.setCurrentIndex(self.efa_tabs.count() - 1)
            self.statusBar().clearMessage()
        except Exception as e:
            self.statusBar().clearMessage()
            self.efa_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 8: CFA 
    # ==========================================
    def init_cfa_tab(self):
        cw = QWidget(); cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        _lazy_load_sem()  # trigger semopy availability check
        if not SEM_AVAILABLE: 
            lbl = QLabel("Missing module: semopy")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.cfa_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Confirmatory Factor Analysis (CFA):</b> Tests whether your data fits a pre-specified theoretical measurement model. You must declare exactly which items belong to which latent variables.")

        lbl_ex = QLabel("Example Syntax (Do not edit):")
        lbl_ex.setWordWrap(True); lbl_ex.setMinimumWidth(10)
        cl.addWidget(lbl_ex)
        
        ex_box = QTextEdit()
        ex_box.setReadOnly(True)
        ex_box.setStyleSheet("background-color: #F3F4F6; color: #4B5563; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;")
        if self.is_dark_mode: ex_box.setStyleSheet("background-color: #1F2937; color: #9CA3AF; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;")
        ex_box.setPlainText("# Use '=~' to assign indicators to a Latent factor\nAnxiety =~ item1 + item2 + item3\nDepression =~ item4 + item5 + item6")
        # Size the box to fit its actual 3-line example exactly, rather than letting a
        # generic QTextEdit expand and eat space the syntax editor below needs more.
        fm = ex_box.fontMetrics()
        line_count = ex_box.toPlainText().count('\n') + 1
        fitted_height = int(fm.lineSpacing() * line_count + 18)  # small padding for margins/scrollbar headroom
        ex_box.setFixedHeight(fitted_height)
        ex_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        ex_box.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cl.addWidget(ex_box)

        lbl_syn = QLabel("Your Lavaan Syntax:")
        lbl_syn.setWordWrap(True); lbl_syn.setMinimumWidth(10)
        cl.addWidget(lbl_syn)
        
        self.cfa_syntax = QTextEdit()
        self.cfa_syntax.setFont(_mono_font(12))
        self.cfa_syntax.setMinimumHeight(150)
        cl.addWidget(self.cfa_syntax)

        # Missing-data estimator selector (Fix 6)
        _md_grp = QGroupBox("Estimator, Data Metric && Missing Data")
        _md_grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        _md_lay = QFormLayout(_md_grp)
        _md_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self.cfa_estimator_combo = QComboBox()
        self.cfa_estimator_combo.addItems([
            "ML — Maximum Likelihood (normal-theory SE)",
            "MLR — ML with robust (sandwich) SE & scaled \u03c7\u00b2",
        ])
        self.cfa_estimator_combo.setToolTip(
            "ML: standard errors and \u03c7\u00b2 assume multivariate normality.\n\n"
            "MLR: same ML estimates, but Huber-White sandwich standard errors and a Yuan-Bentler\n"
            "scaled \u03c7\u00b2 (with scaled and robust CFI / TLI / RMSEA). Use when the data show marked multivariate\n"
            "non-normality (skew / kurtosis). Uses the Yuan-Bentler (Mplus variant) scaled test, as lavaan does."
        )
        _md_lay.addRow("Estimator:", self.cfa_estimator_combo)

        self.cfa_metric_combo = QComboBox()
        self.cfa_metric_combo.addItems([
            "Standardised — variables z-scored before fitting",
            "Raw data — estimates in the original scale of the instrument",
        ])
        self.cfa_metric_combo.setToolTip(
            "Standardised: variables are z-scored before fitting (fit statistics are unchanged; the first loading of each\n"
            "factor is still fixed to 1, so Estimate is not Std.all). To match lavaan on raw data choose Raw data.\n"
            "Raw data: the model is fitted to the data as entered; unstandardised estimates are in the\n"
            "instrument's own units (first loading of each factor fixed to 1, as in lavaan).\n"
            "Std.lv and Std.all are always reported alongside, computed from the model-implied covariances."
        )
        _md_lay.addRow("Data metric:", self.cfa_metric_combo)

        self.cfa_missing_combo = QComboBox()
        self.cfa_missing_combo.addItems([
            "Listwise deletion — drop rows with any missing (lavaan default)",
            "FIML — Full Information ML (uses all N; same as lavaan missing = 'fiml')",
        ])
        self.cfa_missing_combo.setToolTip(
            "Listwise: drops any row with a missing value on model variables; gives \u03c7\u00b2, CFI, TLI, RMSEA, SRMR.\n"
            "FIML: uses every observation (including partial data) for the parameter estimates and SEs.\n"
            "FIML works with both ML and MLR and gives all fit indices (lavaan-equivalent)."
        )
        _md_lay.addRow("Missing data method:", self.cfa_missing_combo)
        self.cfa_ordinal_warn = QCheckBox("My indicators are ordinal (Likert ≤ 5 pts) — show warning")
        self.cfa_ordinal_warn.setChecked(False)
        self.cfa_ordinal_warn.setToolTip(
            "When checked, PsyStat appends a note that ML on Pearson correlations\n"
            "can inflate χ² and distort fit indices for ordinal data.\n"
            "For fully correct ordinal CFA, use lavaan with estimator='WLSMV'."
        )
        _md_lay.addRow("", self.cfa_ordinal_warn)
        cl.addWidget(_md_grp)

        btn = QPushButton("▶ Run CFA")
        self._btn_run_cfa = btn
        btn.clicked.connect(self.run_cfa)
        btn.setStyleSheet("margin-top: 15px;")
        cl.addWidget(btn)
        
        tab, self.cfa_tabs = self.create_split_module(cw)
        self.tabs.addWidget(tab)

    def run_cfa(self):
        if not SEM_AVAILABLE or self.df is None: return
        self._lock_run_btn('_btn_run_cfa', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_cfa', '▶ Run CFA'))
        syn = self.cfa_syntax.toPlainText().strip()
        if not syn: return
        # Lazy-load semopy on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sem():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "semopy could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        import re
        syn = re.sub(r'(?<![~<>=!])=(?![~<>=])', '=~', syn)

        # Non-blocking indicator — semopy model fitting can be slow on large datasets
        self.statusBar().showMessage("⏳ Running CFA (semopy fitting) — please wait…", 0)
        QApplication.processEvents()

        try:
            # ── Parse syntax to identify ONLY variables actually named in the model ──
            # This prevents the bug where ALL numeric columns were used and participants
            # missing on unrelated columns were incorrectly dropped.
            lat_vars = []
            obs_vars_in_model = []
            for line in syn.split('\n'):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=~' in line:
                    lhs, rhs = line.split('=~', 1)
                    lat_name = lhs.strip()
                    if lat_name and lat_name not in lat_vars:
                        lat_vars.append(lat_name)
                    # Parse RHS indicators: split on + and strip comments/whitespace
                    for token in re.split(r'[+,]', rhs):
                        token = re.sub(r'#.*', '', token).strip()
                        if token and token not in obs_vars_in_model and token not in lat_vars:
                            obs_vars_in_model.append(token)
                elif '~' in line and '=~' not in line:
                    # Regression paths (Y ~ X): collect both sides
                    lhs, rhs = line.split('~', 1)
                    for side in [lhs, rhs]:
                        for token in re.split(r'[+,]', side):
                            token = re.sub(r'#.*', '', token).strip()
                            if token and token not in obs_vars_in_model and token not in lat_vars:
                                obs_vars_in_model.append(token)

            # Only keep columns that actually exist in the dataset (observed, not latent)
            cols_to_use = [c for c in obs_vars_in_model if c in self.df.columns]
            if not cols_to_use:
                # Fallback: use all numeric (old behaviour) if parsing found nothing
                cols_to_use = self.df.select_dtypes(include=[np.number]).columns.tolist()

            total_n = len(self.df)
            model_df = self.df[cols_to_use]
            clean_df = model_df.dropna()
            _assert_variation(clean_df, list(clean_df.columns), min_n=4, what='the CFA')
            clean_n = len(clean_df)

            if clean_df.empty:
                raise ValueError("No complete cases found for the variables named in your CFA model.")

            # Build missing-data transparency note BEFORE fitting
            missing_note = self.build_missing_data_note(self.df, cols_to_use, clean_n)

            # ── Estimator / metric / missing-data choices ─────────────────────────
            use_mlr  = self.cfa_estimator_combo.currentIndex() == 1
            want_raw = self.cfa_metric_combo.currentIndex() == 1
            want_fiml = 'FIML' in self.cfa_missing_combo.currentText()
            n_any = len(model_df.dropna(how='all'))
            has_missing = clean_n < n_any
            # lavaan equivalence:  FIML  <->  cfa(..., missing = "fiml")   (mean structure, observed information)
            #                      Listwise <-> cfa(...) on the complete cases (no mean structure)
            use_fiml = bool(want_fiml)

            # Data metric.  Raw: the model is fitted to the data as entered (lavaan default).  z-scored: every
            # variable is standardised (available-case mean / SD) before fitting.  Std.lv / Std.all are always
            # computed from the model-implied covariances, so both metrics give identical standardised solutions.
            def _prep(df_):
                df_ = df_.astype(float)
                if want_raw:
                    return df_
                zs = df_.std(ddof=1).replace(0, 1)
                return (df_ - df_.mean()) / zs

            num_df = _prep(model_df.dropna(how='all')) if use_fiml else _prep(clean_df)

            # semopy is used ONLY to parse the lavaan syntax and to supply start values; every number that is
            # reported (estimates, SE, chi-square, fit indices, information criteria) comes from PsyStat's own
            # lavaan-equivalent ML / MLR / FIML engine (see _sem_run).
            start_df = _prep(clean_df) if clean_n >= max(len(cols_to_use) + 3, 10) else num_df.fillna(num_df.mean())
            model = Model(syn)
            model.fit(start_df, tol=1e-10)
            ins0 = model.inspect()
            _obs_list = list(model.vars['observed'])
            _lat_set  = set(model.vars['latent'])

            res = _sem_run(ins0, _obs_list, num_df[_obs_list].values,
                           estimator='MLR' if use_mlr else 'ML', fiml=use_fiml)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _obs_list)
            std_ins = pd.DataFrame()
            stats = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            fiml_used = use_fiml
            fiml_failed = False
            robust_info, robust_err = None, None
            try:
                _std_all_df, _std_lv_df = _cfa_standardize(ins, _obs_list, _lat_set)
            except Exception:
                _std_all_df, _std_lv_df = None, None
            conv_warn = ''
            if fit_info.get('gmax', 0) > 1e-5:
                conv_warn = (f"<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:10px 14px; margin:12px 0; "
                             f"font-size:13px; color:#78350F;'><b>&#9888; Convergence:</b> the largest gradient element at the solution is "
                             f"{fit_info['gmax']:.2e}; interpret the estimates with caution (check for Heywood cases or a "
                             f"mis-specified model).</div>")

            # Prepend method note
            if use_mlr:
                _est_txt = (f"<b>Estimator: MLR</b> (ML estimates; Huber-White sandwich SE with observed information; "
                            f"Yuan-Bentler scaled &chi;&sup2;, Mplus variant)")
            else:
                _est_txt = (f"<b>Estimator: ML</b> (normal-theory SE, {fit_info['information']} information)")
            if use_fiml:
                _miss_txt = (f"<b>Missing data: FIML</b> - all {len(num_df)} observations with at least one observed value "
                             f"contributed ({fit_info['npatterns']} missing-data pattern(s); equivalent to lavaan "
                             f"<code>missing = 'fiml'</code>).")
            else:
                _miss_txt = (f"<b>Missing data: listwise deletion</b> ({total_n - clean_n} rows excluded)"
                             if total_n != clean_n else "<b>Missing data:</b> none on the model variables.")
            method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Variables in model: <b>{', '.join(cols_to_use)}</b> &nbsp;|&nbsp; "
                f"Total N in dataset: <b>{total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases (model variables): <b>{clean_n}</b> &nbsp;|&nbsp; "
                + _est_txt + " &nbsp;|&nbsp; "
                + f"<b>Metric: {'raw (original scale)' if want_raw else 'z-scored'}</b> &nbsp;|&nbsp; "
                + _miss_txt
                + "</div>"
            )
            if not use_fiml:
                method_note += missing_note
            method_note += conv_warn

            html = self.generate_sem_html_report(
                model, stats, ins, std_ins, int(fit_info['N']), data_df=num_df,
                estimator_label=("Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2)"
                                 if use_mlr else "Maximum Likelihood (ML)"),
                metric_raw=want_raw, robust_info=None, fit_unavailable=False,
                std_all_df=_std_all_df, std_lv_df=_std_lv_df, fit_info=fit_info)
            # Append ordinal indicator warning if user flagged Likert items (Fix 6)
            _ordinal_warn_chk = getattr(self, 'cfa_ordinal_warn', None)
            if _ordinal_warn_chk is not None and _ordinal_warn_chk.isChecked():
                html += (
                    "<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:10px 14px; "
                    "margin:12px 0; font-size:13px; color:#78350F;'>"
                    "<b>⚠ Ordinal Indicator Warning:</b> You indicated your items are ordinal (Likert). "
                    "PsyStat uses ML on Pearson correlations, which can inflate χ² and produce "
                    "underestimated CFI / overestimated RMSEA compared to WLSMV on polychoric correlations. "
                    "For fully correct ordinal CFA, run the same model in R with:<br>"
                    "<code style='background:#FDE68A; padding:2px 6px; border-radius:3px;'>"
                    "lavaan::cfa(model, data=df, estimator='WLSMV', ordered=TRUE)</code>"
                    "</div>"
                )
            html = method_note + html

            # ── Standardized loadings for reliability/AVE ─────────────────────
            # We need Std.all (fully standardized) loadings for CR and AVE.
            # Try sources in order of accuracy, same hierarchy as the report generator.
            std_load_src = None   # will be a DataFrame with lval/op/rval/std_col
            std_col      = None

            try:
                _ins_all = model.inspect(std_est=True)
                if 'Est. Std' in _ins_all.columns:
                    std_load_src = _ins_all
                    std_col      = 'Est. Std'
            except Exception as _std_e:
                import sys as _s; print(f"[PsyStat] SEM std solution failed: {_std_e}", file=_s.stderr)

            if std_load_src is None:
                # Manual fallback: compute Std.all from implied covariance matrix
                try:
                    lv_var = {r['lval']: float(r['Estimate'])
                              for _, r in ins[ins['op'] == '~~'].iterrows()
                              if r['lval'] == r['rval']}
                    sigma_raw = model.calculate_sigma()[0]
                    obs_cols  = [c for c in num_df.columns
                                 if c in ins['rval'].values or c in ins['lval'].values]
                    obs_cols  = obs_cols[:sigma_raw.shape[0]]
                    sigma     = pd.DataFrame(sigma_raw, index=obs_cols, columns=obs_cols)

                    def _sd(name):
                        if name in sigma.columns:
                            v = sigma.loc[name, name]
                            return float(np.sqrt(v)) if v > 0 else 1.0
                        return float(np.sqrt(lv_var.get(name, 1.0))) if lv_var.get(name, 1.0) > 0 else 1.0

                    rows_manual = ins.copy()
                    rows_manual['Est. Std'] = rows_manual.apply(
                        lambda r: float(r['Estimate']) * _sd(r['rval']) / _sd(r['lval'])
                        if _sd(r['lval']) != 0 else np.nan, axis=1
                    )
                    std_load_src = rows_manual
                    std_col      = 'Est. Std'
                except Exception:
                    std_load_src = ins   # last resort: use unstandardized
                    std_col      = 'Estimate'

            if _std_all_df is not None:
                std_load_src, std_col = _std_all_df, 'Est. Std'
            html += "<h2>Construct Reliability and Validity</h2>"
            html += ("<table class='apa'><tr>"
                     "<th>Latent Construct</th>"
                     "<th>Cronbach's &alpha;</th>"
                     "<th>McDonald's &omega; (= CR)</th>"
                     "<th>Average Variance Extracted (AVE)</th>"
                     "</tr>")

            for lat in lat_vars:
                try:
                    rows = std_load_src[
                        ((std_load_src['lval'] == lat) & (std_load_src['op'] == '=~')) |
                        ((std_load_src['rval'] == lat) & (std_load_src['op'] == '~'))
                    ]
                    std_loadings = pd.to_numeric(rows[std_col], errors='coerce').dropna().values

                    if len(std_loadings) > 0:
                        sum_lam      = np.sum(std_loadings)
                        sum_lam2     = np.sum(std_loadings ** 2)
                        error_vars   = 1 - (std_loadings ** 2)
                        sum_errors   = np.sum(error_vars)

                        cr  = (sum_lam ** 2) / ((sum_lam ** 2) + sum_errors) if (sum_lam ** 2 + sum_errors) > 0 else np.nan
                        ave = sum_lam2 / (sum_lam2 + sum_errors) if (sum_lam2 + sum_errors) > 0 else np.nan

                        # Cronbach's alpha from raw item scores
                        item_names  = rows['rval'].tolist() + rows['lval'].tolist()
                        valid_items = [i for i in item_names if i in num_df.columns and i != lat]
                        alpha       = calc_cronbach_alpha(num_df[valid_items].dropna()) if len(valid_items) > 1 else np.nan

                        omega_cell = (f"<span style='font-weight:900; color:#047857; font-size:16px;'>"
                                      f"{self.fmt(cr)}</span>")
                        html += (f"<tr><td>{lat}</td><td>{self.fmt(alpha)}</td>"
                                 f"<td>{omega_cell}</td><td>{self.fmt(ave)}</td></tr>")
                    else:
                        html += f"<tr><td>{lat}</td><td>-</td><td>-</td><td>-</td></tr>"
                except Exception:
                    html += f"<tr><td>{lat}</td><td>-</td><td>-</td><td>-</td></tr>"
                    
            html += "</table><div class='interpret'><i>Note.</i> <b>Guidelines (Fornell & Larcker, 1981):</b> Excellent construct validity is established when AVE ≥ 0.50 and CR ≥ 0.70. <b>CR (Composite Reliability) is computed identically to McDonald's ω (total)</b> from standardized factor loadings (ω = (Σλ)² / [(Σλ)² + Σθ]; McDonald, 1999) -- the two terms are used interchangeably in the SEM/CFA literature.</div>"
            
            # Appending Hu & Bentler 1999 Interpretation Guide for CFA Fit
            html += "<div class='interpret' style='margin-top:15px; border-top: 1px dashed #9CA3AF; padding-top: 10px;'><i>Note.</i> <b>Model Fit Interpretation Guidelines (Hu & Bentler, 1999):</b><br>"
            html += "<b>Excellent Fit:</b> CFI &ge; .95, TLI &ge; .95, RMSEA &le; .06, SRMR &le; .08.<br>"
            html += "<b>Acceptable Fit:</b> CFI/TLI &ge; .90, RMSEA &le; .08, SRMR &le; .10.<br>"
            html += "<b>Comparison to R (lavaan):</b> estimates, SEs, &chi;&sup2; and fit indices are computed with lavaan's formulas and should agree to ~4 decimals when the same estimator, missing-data method and (raw) data metric are used.</div>"
            
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(html)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.cfa_tabs.addTab(tv, f"CFA Results ({timestamp})")

            # Modification Indices as their own clearly-labeled, easy-to-find tab
            # rather than buried at the bottom of the main results -- this is the
            # "what should I add to improve fit?" diagnostic researchers look for.
            mi_html = self.get_apa_css() + self.apa_banner() + self.generate_standardized_residuals_html(
                model, resid=(res['h1Sig'], res['Sig_hat'], _obs_list))
            mi_tv = QTextEdit(); mi_tv.setReadOnly(True); mi_tv.setHtml(mi_html)
            self.cfa_tabs.addTab(mi_tv, f"Residual Correlations ({timestamp})")

            self.cfa_tabs.setCurrentWidget(tv)
            self.statusBar().clearMessage()
        except Exception as e:
            self.statusBar().clearMessage()
            self.cfa_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 9: SEM (Drag & Drop Canvas)
    # ==========================================
    def init_sem_tab(self):
        cw = QWidget(); cl = QVBoxLayout(cw)
        _lazy_load_sem()  # trigger semopy availability check (lazy-load on first use)
        if not SEM_AVAILABLE: 
            lbl = QLabel("Requires semopy module.")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            self.sem_tabs = QTabWidget()
            self.tabs.addWidget(self.sem_tabs); return
        
        self.add_info_box(cl, "<b>Structural Equation Modeling (SEM):</b> Build full structural models. Use the visual builder or type syntax directly.")

        lbl_syn = QLabel("Lavaan Syntax:")
        lbl_syn.setWordWrap(True); lbl_syn.setMinimumWidth(10)
        cl.addWidget(lbl_syn)
        
        self.sem_syntax = QTextEdit(); self.sem_syntax.setFont(_mono_font(14)); cl.addWidget(self.sem_syntax)
        
        # Missing-data estimator selector (Fix 7)
        _sem_md_grp = QGroupBox("Missing Data && Estimator")
        _sem_md_grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        _sem_md_lay = QFormLayout(_sem_md_grp)
        _sem_md_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.sem_missing_combo = QComboBox()
        self.sem_missing_combo.addItems([
            "Listwise deletion — drop rows with any missing (lavaan default)",
            "FIML — Full Information ML (uses all N; same as lavaan missing = 'fiml')",
        ])
        self.sem_missing_combo.setToolTip(
            "Listwise: drops rows with any missing on model variables; gives chi-square, CFI, TLI, RMSEA, SRMR.\n"
            "FIML: uses every observation (including partial data) for the estimates and standard errors.\n"
            "In this engine FIML does not provide global fit indices; run listwise to obtain them."
        )
        self.sem_estimator_combo = QComboBox()
        self.sem_estimator_combo.addItems(["ML - Maximum Likelihood (normal-theory SE)", "MLR - Robust ML (sandwich SE, Yuan-Bentler scaled \u03c7\u00b2)"])
        self.sem_estimator_combo.setCurrentIndex(0)
        self.sem_estimator_combo.setToolTip("ML: normal-theory standard errors and \u03c7\u00b2.\\nMLR: Huber-White sandwich SE and Yuan-Bentler scaled \u03c7\u00b2 with robust CFI/TLI/RMSEA (same as lavaan estimator = 'MLR').")
        _sem_md_lay.addRow("Estimator:", self.sem_estimator_combo)
        _sem_md_lay.addRow("Missing data method:", self.sem_missing_combo)
        self.sem_ordinal_warn = QCheckBox("My indicators are ordinal (Likert ≤ 5 pts) — show warning")
        self.sem_ordinal_warn.setChecked(False)
        _sem_md_lay.addRow("", self.sem_ordinal_warn)

        # Find parent layout to add this group before the run button
        btn_run = QPushButton("▶ Estimate Structural Model")
        self._btn_run_sem = btn_run
        btn_run.setStyleSheet("margin-top: 8px;")
        btn_run.clicked.connect(self.run_sem)
        cl.addWidget(_sem_md_grp)
        cl.addWidget(btn_run)
        
        tab, self.sem_out_tabs = self.create_split_module(cw)
        
        self.sem_tabs = QTabWidget()
        
        text_w = QWidget(); split_l = QVBoxLayout(text_w); split_l.setContentsMargins(0,0,0,0)
        split_l.addWidget(tab)
        self.sem_tabs.addTab(text_w, "Syntax & Results")
        
        canvas_w = QWidget(); cl_canvas = QVBoxLayout(canvas_w)
        
        guide = QLabel("<b>Interactive SEM Builder Guide:</b><br>"
                       "1. <b>Add Factors (Latent):</b> Click '✚ Add Latent', enter a name (no spaces).<br>"
                       "2. <b>Add Data Columns (Observed):</b> Select from dropdown and click '✚ Add Observed'.<br>"
                       "3. <b>Draw Paths:</b> Click '➚ Draw Path', click the <b>Source</b> node, then click the <b>Target</b> node.<br>"
                       "4. <b>Build Model:</b> Click 'Generate Syntax ↓' to convert your drawing into Lavaan syntax.")
        guide.setStyleSheet("background-color: #EFF3F8; border-left: 4px solid #334155; padding: 10px; margin-bottom: 10px; color: #1B5E3B;")
        if self.is_dark_mode:
            guide.setStyleSheet("background-color: #1E293B; border-left: 4px solid #334155; padding: 10px; margin-bottom: 10px; color: #E2E8F0;")
        guide.setWordWrap(True); guide.setMinimumWidth(10) # Fluid Wrap Trick
        cl_canvas.addWidget(guide)
        
        tb_outer = QVBoxLayout()

        # --- Add Latent group: its own labeled row, inline name entry (no blocking
        # modal dialog) so the user can see the canvas and existing node names while
        # typing, instead of a popup that hides everything else. ---
        latent_row = QHBoxLayout()
        latent_label = QLabel("Add Latent Factor:")
        latent_label.setStyleSheet("font-weight:bold; min-width:130px;")
        self.sem_latent_name = QLineEdit()
        self.sem_latent_name.setPlaceholderText("Type a new factor name (no spaces)…")
        btn_l = QPushButton("✚ Add Latent")
        btn_l.clicked.connect(self.add_latent_from_field)
        self.sem_latent_name.returnPressed.connect(self.add_latent_from_field)
        latent_row.addWidget(latent_label)
        latent_row.addWidget(self.sem_latent_name)
        latent_row.addWidget(btn_l)
        tb_outer.addLayout(latent_row)

        # --- Add Observed group: its own labeled row with the existing dataset-column
        # dropdown, kept in sync via update_global_dropdowns like every other combo
        # in the app, and drag-and-drop enabled for consistency with the rest of the UI. ---
        observed_row = QHBoxLayout()
        observed_label = QLabel("Add Observed Variable:")
        observed_label.setStyleSheet("font-weight:bold; min-width:130px;")
        self.sem_var_combo = QComboBox()
        self.sem_var_combo.setPlaceholderText("Select a column from your dataset…")
        self.enable_drag_drop_combo(self.sem_var_combo)
        btn_o = QPushButton("✚ Add Observed")
        btn_o.clicked.connect(self.add_observed_from_combo)
        observed_row.addWidget(observed_label)
        observed_row.addWidget(self.sem_var_combo)
        observed_row.addWidget(btn_o)
        tb_outer.addLayout(observed_row)

        tb = QHBoxLayout(); self.sem_canvas = SEMCanvas()

        btn_p = QPushButton("➚ Draw Path")
        btn_p.setCheckable(True)
        btn_p.setStyleSheet("""
            QPushButton { background-color: #334155; color: white; padding: 10px 15px; border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #1E293B; }
            QPushButton:checked { background-color: #1B5E3B; border: 2px inset #1E40AF; }
        """)
        btn_p.clicked.connect(lambda checked, _b=btn_p: (
            setattr(self.sem_canvas, 'mode', 'Path' if checked else 'Select'),
            btn_cov.__setattr__('checked', False) if hasattr(btn_cov, 'setChecked') and checked else None
        ))

        # NEW: Covariance / correlated-error tool (↔ double-headed arc, ~~ syntax)
        btn_cov = QPushButton("↔ Covariance")
        btn_cov.setCheckable(True)
        btn_cov.setToolTip(
            "Draw a covariance / correlated-error path between two nodes.\n"
            "Click first node, then second node. Generates A ~~ B in syntax.\n"
            "Click the same node twice to add an explicit variance (A ~~ A).")
        btn_cov.setStyleSheet("""
            QPushButton { background-color: #0F766E; color: white; padding: 10px 15px; border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #0D9488; }
            QPushButton:checked { background-color: #065F46; border: 2px inset #0D9488; }
        """)
        def _on_cov_clicked(checked, _btn_p=btn_p, _btn_cov=btn_cov):
            self.sem_canvas.mode = 'Covariance' if checked else 'Select'
            if checked:
                _btn_p.setChecked(False)
        btn_cov.clicked.connect(_on_cov_clicked)

        # Uncheck Covariance when Path mode is activated
        def _on_path_clicked(checked, _btn_p=btn_p, _btn_cov=btn_cov):
            self.sem_canvas.mode = 'Path' if checked else 'Select'
            if checked:
                _btn_cov.setChecked(False)
        btn_p.clicked.disconnect()
        btn_p.clicked.connect(_on_path_clicked)

        btn_del = QPushButton("✖ Delete")
        btn_del.clicked.connect(self.sem_canvas.delete_selected)

        btn_example = QPushButton("Load Example")
        btn_example.clicked.connect(self.sem_canvas.load_example)

        btn_gen = QPushButton("Generate Syntax ↓"); btn_gen.setStyleSheet("background-color:#E53E3E;")
        btn_gen.clicked.connect(lambda: self.sem_syntax.setPlainText(self.sem_canvas.generate_syntax()))
        btn_gen.clicked.connect(lambda: self.sem_tabs.setCurrentIndex(0))

        tb.addWidget(btn_example); tb.addWidget(btn_p); tb.addWidget(btn_cov); tb.addWidget(btn_del); tb.addStretch(); tb.addWidget(btn_gen)
        tb_outer.addLayout(tb)
        cl_canvas.addLayout(tb_outer); cl_canvas.addWidget(self.sem_canvas)
        self.sem_tabs.addTab(canvas_w, "Interactive Builder")

        self.tabs.addWidget(self.sem_tabs)

    def add_latent_from_field(self):
        name = self.sem_latent_name.text().strip().replace(" ", "")
        if name:
            self.sem_canvas.add_node(name, is_latent=True)
            self.sem_latent_name.clear()

    def add_observed_from_combo(self):
        name = self.sem_var_combo.currentText()
        if name:
            self.sem_canvas.add_node(name, is_latent=False)

    def run_sem(self):
        if not SEM_AVAILABLE or self.df is None: return
        self._lock_run_btn('_btn_run_sem', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_sem', '▶ Estimate Structural Model'))
        syntax = self.sem_syntax.toPlainText().strip()
        if not syntax: return
        self.sem_out_tabs.clear()
        # Lazy-load semopy on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sem():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "semopy could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        # Non-blocking indicator — semopy SEM fitting on large models can take many seconds
        self.statusBar().showMessage("⏳ Running SEM (semopy fitting) — please wait…", 0)
        QApplication.processEvents()

        try:
            import re as _re
            # ── Parse syntax: extract only observed variables named in the model ──
            lat_vars_sem = []
            obs_vars_sem = []
            for line in syntax.split('\n'):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=~' in line:
                    lhs, rhs = line.split('=~', 1)
                    lv = lhs.strip()
                    if lv and lv not in lat_vars_sem:
                        lat_vars_sem.append(lv)
                    for token in _re.split(r'[+,]', rhs):
                        token = _re.sub(r'#.*', '', token).strip()
                        if token and token not in obs_vars_sem and token not in lat_vars_sem:
                            obs_vars_sem.append(token)
                elif '~' in line:
                    lhs, rhs = line.split('~', 1)
                    for side in [lhs, rhs]:
                        for token in _re.split(r'[+,]', side):
                            token = _re.sub(r'#.*', '', token).strip()
                            if token and token not in obs_vars_sem and token not in lat_vars_sem:
                                obs_vars_sem.append(token)

            cols_to_use_sem = [c for c in obs_vars_sem if c in self.df.columns]
            if not cols_to_use_sem:
                cols_to_use_sem = self.df.select_dtypes(include=[np.number]).columns.tolist()

            total_n_sem = len(self.df)
            model_df_sem = self.df[cols_to_use_sem].copy()
            # CRITICAL FIX: Force all SEM variables to numeric.
            # Object/string dtype columns are silently dropped by pandas during
            # z-score arithmetic (df - mean), causing semopy to raise
            # KeyError "Variables X are missing from data."
            for _c in model_df_sem.columns:
                model_df_sem[_c] = pd.to_numeric(model_df_sem[_c], errors='coerce')
            clean_df_sem = model_df_sem.dropna()
            _assert_variation(clean_df_sem, list(clean_df_sem.columns), min_n=4, what='the SEM')
            clean_n_sem = len(clean_df_sem)

            if clean_df_sem.empty:
                raise ValueError("No complete cases found for the variables named in your SEM model.")

            missing_note_sem = self.build_missing_data_note(self.df, cols_to_use_sem, clean_n_sem)

            # ── CRITICAL FIX: Z-score before fitting (same fix as CFA) ────────
            # semopy 2.x gives impossible standardized loadings/correlations on
            # non-unit-variance data. Z-scoring makes unstandardized = Std.all.
            # Fit indices (CFI, TLI, RMSEA, SRMR) are scale-invariant. Verified
            # against lavaan R output on same dataset (Rosseel, 2012).
            # Missing-data choice. FIML now really uses the incomplete rows (the previous code removed them first
            # and then reported "FIML"). semopy's chi-square / CFI / TLI / RMSEA are not valid after a FIML fit,
            # so they are suppressed in that case.
            _sem_missing_sel = getattr(self, 'sem_missing_combo', None)
            _sem_want_fiml = (_sem_missing_sel is not None) and ('FIML' in _sem_missing_sel.currentText())
            _n_any_sem = len(model_df_sem.dropna(how='all'))
            _sem_has_missing = clean_n_sem < _n_any_sem
            _sem_use_fiml = _sem_want_fiml and _sem_has_missing

            def _z(df_):
                df_ = df_.astype(float)
                return (df_ - df_.mean()) / df_.std(ddof=1).replace(0, 1)
            _sem_use_mlr = self.sem_estimator_combo.currentIndex() == 1
            _sem_use_fiml = bool(_sem_want_fiml)          # lavaan missing = "fiml": mean structure + observed information
            num_df = model_df_sem.dropna(how='all') if _sem_use_fiml else clean_df_sem
            num_df = num_df.astype(float)
            start_df = clean_df_sem.astype(float) if clean_n_sem >= max(len(cols_to_use_sem) + 3, 10) else num_df.fillna(num_df.mean())
            model = Model(syntax)
            model.fit(start_df, tol=1e-10)
            ins0 = model.inspect()
            _sem_obs = list(model.vars['observed']); _sem_lat = set(model.vars['latent'])
            # lavaan-equivalent ML / MLR / FIML engine (see _sem_run). Observed exogenous predictors are treated as random
            # (lavaan fixed.x = FALSE): estimates, SEs and chi-square equal lavaan's default; only npar / logLik / AIC / BIC differ from fixed.x = TRUE.
            res = _sem_run(ins0, _sem_obs, num_df[_sem_obs].values, estimator='MLR' if _sem_use_mlr else 'ML', fiml=_sem_use_fiml)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _sem_obs)
            stats = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            fiml_used_sem = _sem_use_fiml
            _exo_obs = [v for v in _sem_obs if (ins0[(ins0['lval'] == v) & (ins0['op'] == '~')].empty and
                                                (not ins0[(ins0['rval'] == v) & (ins0['op'] == '~') & (~ins0['lval'].isin(list(_sem_lat)))].empty))]

            if _sem_use_fiml:
                _sem_miss_txt = (f"<b>Missing data: FIML</b> - all {len(num_df)} observations with at least one observed value "
                                 f"contributed ({fit_info['npatterns']} missing-data pattern(s); lavaan <code>missing = 'fiml'</code>).")
            elif total_n_sem != clean_n_sem:
                _sem_miss_txt = f"<b>Missing data: listwise deletion</b> ({total_n_sem - clean_n_sem} rows excluded)"
            else:
                _sem_miss_txt = "<b>Missing data:</b> none on the model variables."
            _fx_txt = (f" Observed exogenous predictors ({', '.join(_exo_obs)}) are treated as random, i.e. lavaan <code>fixed.x = FALSE</code> "
                       f"(lavaan's default <code>fixed.x = TRUE</code> gives identical estimates, SEs and &chi;&sup2; but a smaller parameter count and "
                       f"a conditional log-likelihood / AIC / BIC).") if _exo_obs else ""
            sem_method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Variables in model: <b>{', '.join(cols_to_use_sem)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{total_n_sem}</b> &nbsp;|&nbsp; "
                f"Complete cases: <b>{clean_n_sem}</b> &nbsp;|&nbsp; "
                f"<b>Estimator: {'MLR' if _sem_use_mlr else 'ML'}</b> &nbsp;|&nbsp; " + _sem_miss_txt
                + " &nbsp;|&nbsp; <b>Metric: raw (original scale)</b>." + _fx_txt
                + " Equivalent R: <code>lavaan::sem(model, data, estimator = '" + ('MLR' if _sem_use_mlr else 'ML') + "'"
                + (", missing = 'fiml'" if _sem_use_fiml else "") + (", fixed.x = FALSE" if _exo_obs else "") + ")</code>."
                + "</div>"
            )
            if not fiml_used_sem:
                sem_method_note += missing_note_sem

            try:
                _sem_std_all, _sem_std_lv = _cfa_standardize(ins, _sem_obs, _sem_lat)
            except Exception:
                _sem_std_all, _sem_std_lv = None, None

            timestamp = datetime.now().strftime("%H:%M:%S")
            html = self.generate_sem_html_report(model, stats, ins, pd.DataFrame(), int(fit_info['N']), data_df=num_df,
                                                 estimator_label=("Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2)"
                                                                  if _sem_use_mlr else "Maximum Likelihood (ML)"),
                                                 metric_raw=True, fit_unavailable=False,
                                                 std_all_df=_sem_std_all, std_lv_df=_sem_std_lv, fit_info=fit_info)
            html += self.generate_standardized_residuals_html(model, resid=(res['h1Sig'], res['Sig_hat'], _sem_obs))
            # Ordinal warning (Fix 7)
            _sem_ord = getattr(self, 'sem_ordinal_warn', None)
            if _sem_ord is not None and _sem_ord.isChecked():
                html += (
                    "<div style='background:#FEF3C7;border-left:4px solid #D97706;"
                    "padding:10px 14px;margin:12px 0;font-size:13px;color:#78350F;'>"
                    "<b>⚠ Ordinal Indicator Warning:</b> ML on Pearson correlations is not optimal "
                    "for ordinal Likert items. For ordinal SEM use: "
                    "<code style='background:#FDE68A;padding:2px 4px;border-radius:3px;'>"
                    "lavaan::sem(model, data=df, estimator='WLSMV', ordered=TRUE)</code>"
                    "</div>"
                )
            html = sem_method_note + html

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(html)
            self.sem_out_tabs.addTab(tv, f"SEM Results ({timestamp})")
            self.sem_out_tabs.setCurrentWidget(tv)
            self.statusBar().clearMessage()

        except Exception as e:
            self.statusBar().clearMessage()
            self.sem_out_tabs.addTab(_make_err_tab(e), "⚠ Error")


    # ==========================================
    # MODULE 10: NETWORK ANALYSIS (DRAGGABLE GGM)
    # ==========================================
    def init_sna_tab(self):
        # user-adjustable network appearance (persist for the session)
        self.sna_pos_color = _SNA_POS_COLOR
        self.sna_neg_color = _SNA_NEG_COLOR
        self.sna_subscales = {}        # variable -> subscale name
        self.sna_subscale_colors = {}  # subscale name -> #RRGGBB
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not NX_AVAILABLE: 
            lbl = QLabel("<b>Missing networkx module.</b><br><br>Network Analysis requires the external 'networkx' library.<br>Please install it via your terminal or command prompt by running:<br><br><code>pip install networkx</code>")
            lbl.setWordWrap(True)
            lbl.setMinimumWidth(10)
            lbl.setStyleSheet("font-size: 14px;")
            cl.addWidget(lbl)
            tab, self.sna_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Psychometric Network Analysis (SNA):</b> Map out complex systems by examining how variables (nodes) connect to each other. Edges can be estimated with <b>EBICglasso</b> (recommended; Friedman et al., 2008; Foygel &amp; Drton, 2010; Epskamp &amp; Fried, 2018), significance-tested or unregularised partial correlations, or zero-order correlations. Rank-based correlations suit non-normal / ordinal data, and an optional bootstrap checks edge accuracy and centrality stability (Epskamp, Borsboom &amp; Fried, 2018). (Default: green = positive, red = negative; node and edge colours are adjustable below.)")

        self.sna_vars = QListWidget()
        self.sna_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.sna_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Variables for Network:", self.sna_vars, "Network Variables")

        form = QFormLayout()
        # Labels sit ABOVE their fields so long labels use the full panel width. (WrapLongRows squeezed them into a
        # narrow column where they wrapped to 3 lines and were clipped at the row height.)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setProperty("wrap_all_rows", True)     # survives the global WrapLongRows pass in create_split_module
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        self.sna_method = QComboBox()
        self.sna_method.addItems(_SNA_METHOD_NAMES)
        for _i, _tip in enumerate(_SNA_METHOD_TIPS):
            self.sna_method.setItemData(_i, _tip, Qt.ItemDataRole.ToolTipRole)
        self.sna_method.setToolTip(_SNA_METHOD_TIPS[0])
        _sna_addrow(form, "Estimation method:", self.sna_method)
        self.sna_corr_type = QComboBox()
        self.sna_corr_type.addItems(_SNA_CORR_NAMES)
        self.sna_corr_type.setToolTip("Use Spearman or Nonparanormal for skewed or ordinal (e.g. Likert) items.")
        _sna_addrow(form, "Correlation type:", self.sna_corr_type)
        self.sna_gamma = QDoubleSpinBox()
        self.sna_gamma.setRange(0.0, 1.0)
        self.sna_gamma.setDecimals(2)
        self.sna_gamma.setSingleStep(0.25)
        self.sna_gamma.setValue(0.5)
        self.sna_gamma.setToolTip("EBIC hyperparameter. 0.5 is the usual default; 0 favours sensitivity, larger values favour specificity (sparser networks).")
        _sna_addrow(form, "EBIC hyperparameter (\u03b3):", self.sna_gamma)
        self.sna_alpha = QDoubleSpinBox()
        self.sna_alpha.setRange(0.001, 0.50)
        self.sna_alpha.setDecimals(3)
        self.sna_alpha.setSingleStep(0.01)
        self.sna_alpha.setValue(0.05)
        _sna_addrow(form, "Significance level (\u03b1):", self.sna_alpha)
        self.sna_adjust = QComboBox()
        self.sna_adjust.addItems(_SNA_ADJ_NAMES)
        _sna_addrow(form, "Multiple-testing correction:", self.sna_adjust)

        self.sna_threshold = QDoubleSpinBox()
        self.sna_threshold.setRange(0.0, 1.0)
        self.sna_threshold.setValue(0.0)
        self.sna_threshold.setSingleStep(0.05)
        self.sna_threshold.setToolTip("Edges with a smaller absolute weight are hidden. Leave at 0 for EBICglasso and significance-tested networks.")
        _sna_addrow(form, "Minimum |edge weight| to display:", self.sna_threshold)

        self.sna_boot_check = QCheckBox("Bootstrap accuracy && stability analysis")
        self.sna_boot_check.setToolTip("Nonparametric bootstrap of edge weights and case-dropping bootstrap of centrality (CS-coefficient). "
                                       "Can take several minutes for many variables; you can cancel.")
        _sna_addrow(form, "", self.sna_boot_check)
        self.sna_boot_n = QSpinBox()
        self.sna_boot_n.setRange(20, 5000)
        self.sna_boot_n.setSingleStep(50)
        self.sna_boot_n.setValue(100)
        _sna_addrow(form, "Bootstrap samples:", self.sna_boot_n)
        self.sna_method.currentIndexChanged.connect(self._sna_method_changed)
        self._sna_method_changed(0)
        
        self.sna_layout = QComboBox()
        self.sna_layout.addItems(["Spring Layout (Fruchterman-Reingold)", "Circular Layout", "Kamada-Kawai Layout"])
        _sna_addrow(form, "Graph Layout:", self.sna_layout)

        # ---- Appearance: node colours / subscales / edges / labels ----
        self.sna_color_mode = QComboBox()
        self.sna_color_mode.addItems(["Auto - detected communities", "Custom - my own subscales"])
        _sna_addrow(form, "Node colours:", self.sna_color_mode)

        self.sna_btn_subscales = QPushButton("Define Subscales && Colours...")
        self.sna_btn_subscales.clicked.connect(self._sna_open_subscales)
        _sna_addrow(form, "", self.sna_btn_subscales)
        self.sna_subscale_label = QLabel("No subscales defined yet.")
        self.sna_subscale_label.setWordWrap(True)
        _sna_addrow(form, "", self.sna_subscale_label)

        self.sna_pos_btn = QPushButton()
        self.sna_pos_btn.clicked.connect(lambda: self._sna_pick_edge_color('pos'))
        _sna_addrow(form, "Positive edge colour:", self.sna_pos_btn)
        self.sna_neg_btn = QPushButton()
        self.sna_neg_btn.clicked.connect(lambda: self._sna_pick_edge_color('neg'))
        _sna_addrow(form, "Negative edge colour:", self.sna_neg_btn)
        self.sna_dashed_neg = QCheckBox("Draw negative edges dashed")
        self.sna_dashed_neg.setChecked(True)
        _sna_addrow(form, "", self.sna_dashed_neg)

        self.sna_label_size = QSpinBox()
        self.sna_label_size.setRange(6, 28)
        self.sna_label_size.setValue(11)
        _sna_addrow(form, "Node label font size:", self.sna_label_size)
        self.sna_label_color = QComboBox()
        self.sna_label_color.addItems(["Auto (best contrast)", "Black", "White"])
        _sna_addrow(form, "Node label colour:", self.sna_label_color)
        self.sna_node_scale = QSpinBox()
        self.sna_node_scale.setRange(30, 250)
        self.sna_node_scale.setSingleStep(10)
        self.sna_node_scale.setSuffix(" %")
        self.sna_node_scale.setValue(100)
        self.sna_node_scale.setToolTip("Scales node circles. Lower = smaller nodes. Nodes also auto-shrink slightly for large networks.")
        _sna_addrow(form, "Node size:", self.sna_node_scale)

        _btn_reset = QPushButton("Reset colours to default")
        _btn_reset.clicked.connect(self._sna_reset_colors)
        _sna_addrow(form, "", _btn_reset)
        self._sna_refresh_color_buttons()
        
        self.sna_show_extended = QCheckBox("Show Extended Analysis (Centrality Charts & Bridge Analysis)")
        self.sna_show_extended.setChecked(True)
        self.sna_show_extended.setToolTip(
            "When checked, also generates:\n"
            "• Centrality Charts — Strength, Betweenness, Closeness bar charts\n"
            "• Bridge Analysis — Bridge Strength and Bridge Betweenness charts"
        )
        _sna_addrow(form, "", self.sna_show_extended)
        self.sna_show_lasso_note = QCheckBox("Append regularisation & stability guidance note")
        self.sna_show_lasso_note.setChecked(True)
        self.sna_show_lasso_note.setToolTip(
            "Appends a methodological note about EBICglasso regularisation and\n"
            "bootstrap stability testing (bootnet) — recommended for publication."
        )
        _sna_addrow(form, "", self.sna_show_lasso_note)

        btn = QPushButton("▶ Run Network Analysis")
        self._btn_run_sna = btn
        btn.clicked.connect(self.run_sna)
        btn.setStyleSheet("margin-top: 15px;")
        form.addRow(btn)
        
        # Let every label use the full row width (otherwise word-wrapped labels collapse to a narrow column).
        for _r in range(form.rowCount()):
            _li = form.itemAt(_r, QFormLayout.ItemRole.LabelRole)
            _lw = _li.widget() if _li is not None else None
            if isinstance(_lw, QLabel):
                _lw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        cl.addLayout(form)

        tab, self.sna_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
        self.tabs.addWidget(tab)

    @staticmethod
    def _sna_swatch_style(color):
        return (f"background-color:{color}; color:{_sna_text_color(color)}; "
                f"border:1px solid #6B7280; padding:4px; font-weight:bold;")

    def _sna_refresh_color_buttons(self):
        for btn, col in ((self.sna_pos_btn, self.sna_pos_color), (self.sna_neg_btn, self.sna_neg_color)):
            btn.setText(col.upper())
            btn.setStyleSheet(self._sna_swatch_style(col))

    def _sna_pick_edge_color(self, which):
        cur = self.sna_pos_color if which == 'pos' else self.sna_neg_color
        col = QColorDialog.getColor(QColor(cur), self, "Choose edge colour")
        if col.isValid():
            if which == 'pos':
                self.sna_pos_color = col.name()
            else:
                self.sna_neg_color = col.name()
            self._sna_refresh_color_buttons()

    def _sna_reset_colors(self):
        self.sna_pos_color = _SNA_POS_COLOR
        self.sna_neg_color = _SNA_NEG_COLOR
        self.sna_subscale_colors = {}
        self._sna_refresh_color_buttons()
        self._sna_update_subscale_label()

    def _sna_current_variables(self):
        variables = [item.text() for item in self.sna_vars.selectedItems()]
        if not variables:
            variables = [self.sna_vars.item(i).text() for i in range(self.sna_vars.count())]
        return variables

    def _sna_update_subscale_label(self):
        names = []
        for v, g in self.sna_subscales.items():
            if g not in names:
                names.append(g)
        if names:
            self.sna_subscale_label.setText(
                f"{len(names)} subscale(s): " + ", ".join(names) +
                " (choose 'Custom' above to use them)")
        else:
            self.sna_subscale_label.setText("No subscales defined yet.")

    def _sna_open_subscales(self):
        variables = self._sna_current_variables()
        if not variables:
            QMessageBox.information(self, "No variables", "Load data first, then select the network variables.")
            return
        dlg = _SNASubscaleDialog(variables, self.sna_subscales, self.sna_subscale_colors, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            assignment, colors = dlg.result_data()
            kept = {k: v for k, v in self.sna_subscales.items() if k not in variables}
            kept.update(assignment)
            self.sna_subscales = kept
            self.sna_subscale_colors.update(colors)
            self._sna_update_subscale_label()
            if assignment:
                self.sna_color_mode.setCurrentIndex(1)

    def _sna_method_changed(self, idx):
        """Enable only the options relevant to the chosen estimator and set a sensible default threshold."""
        self.sna_gamma.setEnabled(idx == 0)
        self.sna_alpha.setEnabled(idx == 1)
        self.sna_adjust.setEnabled(idx == 1)
        self.sna_threshold.setValue([0.0, 0.0, 0.15, 0.30][idx] if 0 <= idx < 4 else 0.0)

    def _sna_run_bootstrap(self, X, variables, method_idx, corr_idx, gamma, alpha, adj_idx, threshold,
                           base_lambda, W_main, timestamp):
        nboot = int(self.sna_boot_n.value())
        dlg = QProgressDialog("Bootstrapping the network (this can take several minutes)...", "Cancel", 0, nboot * 8, self)
        dlg.setWindowTitle("Bootstrap stability analysis")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        def _cb(done, tot):
            dlg.setMaximum(tot)
            dlg.setValue(done)
            QApplication.processEvents()
            return not dlg.wasCanceled()
        try:
            res = _sna_bootstrap(X, method_idx, corr_idx, gamma, alpha, adj_idx, threshold, base_lambda, W_main,
                                 nboot=nboot, progress_cb=_cb)
        finally:
            dlg.close()
        if res is None:
            self.statusBar().showMessage("Bootstrap cancelled.", 4000)
            return
        html_body = _sna_boot_summary_html(res, variables, W_main, method_idx)
        tv = QTextEdit(); tv.setReadOnly(True)
        tv.setHtml(self.get_apa_css() + self.apa_banner() + html_body)
        self.sna_tabs.addTab(tv, f"Bootstrap Summary ({timestamp})")
        if MATPLOTLIB_AVAILABLE:
            fig = _sna_boot_figure(res, variables, W_main, self.is_dark_mode)
            self.sna_tabs.addTab(self.make_zoomable_chart(fig), f"Stability Plots ({timestamp})")

    def _make_network_widget(self, build, start_pos, fig_w, fig_h, n_nodes, allow_popup=True, fit_window=False):
        """Network plot container: matplotlib toolbar + zoom, Open-in-Window and Save-300-DPI buttons, and a
        scroll area (scroll bars, mouse wheel; Ctrl+wheel zooms) for networks with many variables."""
        canvas = build(fig_w, fig_h, start_pos)
        base_w, base_h = (560, 490) if (fit_window or n_nodes <= 12) else (int(fig_w * 100), int(fig_h * 100))
        zoom = {'z': 1.0}
        wrapper = QWidget()
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)
        canvas.setAccessibleName(_chart_name(canvas.figure))

        toolbar = NavigationToolbar(canvas, wrapper)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMaximumHeight(32)
        bar.addWidget(toolbar, stretch=1)

        btn_css = ("QPushButton { background:#334155; color:white; border:none; padding:3px 9px; "
                   "font-size:12px; border-radius:4px; } QPushButton:hover { background:#1E293B; }")
        zoom_lbl = QLabel("100%")
        zoom_lbl.setMinimumWidth(40)
        zoom_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_zo, btn_zi, btn_fit = QPushButton("\u2212"), QPushButton("+"), QPushButton("Fit")
        for b_, tip in ((btn_zo, "Zoom out (Ctrl + wheel)"), (btn_zi, "Zoom in (Ctrl + wheel)"),
                        (btn_fit, "Reset zoom")):
            b_.setStyleSheet(btn_css)
            b_.setMaximumHeight(28)
            b_.setToolTip(tip)
        btn_zo.setMaximumWidth(30)
        btn_zi.setMaximumWidth(30)
        for w_ in (btn_zo, zoom_lbl, btn_zi, btn_fit):
            bar.addWidget(w_)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(canvas)
        canvas.setMinimumSize(base_w, base_h)

        def set_zoom(z):
            z = max(0.4, min(3.5, z))
            zoom['z'] = z
            canvas.setMinimumSize(int(base_w * z), int(base_h * z))
            zoom_lbl.setText(f"{int(round(z * 100))}%")
        btn_zo.clicked.connect(lambda: set_zoom(zoom['z'] / 1.2))
        btn_zi.clicked.connect(lambda: set_zoom(zoom['z'] * 1.2))
        btn_fit.clicked.connect(lambda: set_zoom(1.0))
        wrapper._wheel_filter = _SNAWheelFilter(scroll, lambda f: set_zoom(zoom['z'] * f), wrapper)
        canvas.installEventFilter(wrapper._wheel_filter)

        if allow_popup:
            btn_pop = QPushButton("\u2922  Open in Window")
            btn_pop.setToolTip("Open the network in a separate, resizable window (nodes can still be dragged).")
            btn_pop.setStyleSheet(btn_css.replace('#334155', '#1A1A2E'))
            btn_pop.setMaximumHeight(28)
            btn_pop.clicked.connect(lambda: self._sna_open_network_window(build, canvas, fig_w, fig_h, n_nodes))
            bar.addWidget(btn_pop)

        btn_save = QPushButton("\U0001F4BE Save 300 DPI")
        btn_save.setToolTip("Save at 300 DPI (PNG / TIFF) or as vector (SVG / PDF) for journal submission.")
        btn_save.setStyleSheet(btn_css)
        btn_save.setMaximumHeight(28)

        def _save_300dpi():
            path, _flt = QFileDialog.getSaveFileName(
                wrapper, "Save Network Plot (300 DPI)", "network_plot.png",
                "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;SVG Vector (*.svg);;PDF Document (*.pdf)")
            if not path:
                return
            try:
                ext = path.rsplit('.', 1)[-1].lower() if '.' in path else 'png'
                if ext not in ('png', 'tif', 'tiff', 'svg', 'pdf'):
                    path += '.png'
                    ext = 'png'
                fg = canvas.figure
                kw = dict(bbox_inches='tight', pad_inches=0.15, facecolor=fg.get_facecolor())
                if ext in ('svg', 'pdf'):
                    fg.savefig(path, **kw)
                else:
                    fg.savefig(path, dpi=300, **kw)
                self.statusBar().showMessage(
                    f"\u2713 Network plot saved ({'vector' if ext in ('svg', 'pdf') else '300 DPI'}): {path}", 5000)
            except Exception as e_save:
                QMessageBox.critical(wrapper, "Save Error", f"Could not save the figure:\n{e_save}")
        btn_save.clicked.connect(_save_300dpi)
        bar.addWidget(btn_save)

        bar_w = QWidget()
        bar_w.setLayout(bar)
        bar_w.setMaximumHeight(36)
        v.addWidget(bar_w)
        v.addWidget(scroll, stretch=1)
        wrapper.canvas = canvas
        return wrapper

    def _sna_open_network_window(self, build, canvas, fig_w, fig_h, n_nodes):
        """Open the network in its own window, starting from the node positions currently shown."""
        dlg = QDialog(self)
        dlg.setWindowFlag(Qt.WindowType.Window, True)
        dlg.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        dlg.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        dlg.setWindowTitle("Network Plot")
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.resize(1280, 900)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._make_network_widget(build, canvas.get_positions(), fig_w, fig_h, n_nodes,
                                                allow_popup=False, fit_window=True))
        alive = []
        for d_ in getattr(self, '_sna_popups', []):      # drop windows that were closed (and deleted by Qt)
            try:
                if d_.isVisible():
                    alive.append(d_)
            except RuntimeError:
                pass
        self._sna_popups = alive + [dlg]
        dlg.show()

    def run_sna(self):
        self._lock_run_btn('_btn_run_sna', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_sna', '▶ Run Network Analysis'))
        if not NX_AVAILABLE or self.df is None: return
        variables = [item.text() for item in self.sna_vars.selectedItems()]
        if not variables:
            variables = [self.sna_vars.item(i).text() for i in range(self.sna_vars.count())]
        if len(variables) < 2: return
        # Lazy-load networkx on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_nx():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "networkx could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        try:
            data = self.df[variables].dropna()
            if len(data) < 10 or (self.sna_method.currentIndex() in (1, 2) and len(data) < len(variables) + 2):
                QMessageBox.warning(self, "Not enough data",
                    f"Only {len(data)} complete rows for {len(variables)} variables. "
                    f"Unregularised partial correlations need more rows than variables; EBICglasso needs at least 10 rows.")
                return
            
            # --- Calculating Gaussian Graphical Model (Partial Correlations) ---
            method_idx = self.sna_method.currentIndex()
            corr_idx = self.sna_corr_type.currentIndex()
            gamma = float(self.sna_gamma.value())
            sig_alpha = float(self.sna_alpha.value())
            adj_idx = self.sna_adjust.currentIndex()
            X = data.values.astype(float)
            n_obs, n_var = X.shape
            R = _sna_corr_matrix(X, corr_idx)
            if not np.all(np.isfinite(R)):
                QMessageBox.warning(self, "Invalid correlations",
                    "Some selected variables have zero variance or non-numeric values. "
                    "Remove constant variables and try again.")
                return

            # Partial correlations need the INVERSE of the correlation matrix. If one variable is a
            # linear combination of others (e.g. a total/sum/mean score selected together with its own
            # items) the matrix is singular: the inverse is numerically meaningless and the signs are random.
            is_singular = float(np.linalg.eigvalsh(R).min()) < 1e-8
            if is_singular and method_idx in (1, 2):
                dep = []
                for _i in range(n_var):
                    _oth = [_j for _j in range(n_var) if _j != _i]
                    _beta = np.linalg.lstsq(R[np.ix_(_oth, _oth)], R[_oth, _i], rcond=None)[0]
                    _r2 = float(R[_oth, _i] @ _beta)
                    if _r2 > 0.999:
                        dep.append(f"{variables[_i]} (R\u00b2 = {_r2:.4f})")
                QMessageBox.warning(self, "Variables are linearly dependent",
                    "Partial correlations cannot be computed: the correlation matrix is singular.\n\n"
                    "This usually means a total / sum / mean score was selected together with the items "
                    "it is made from (the total is perfectly predicted by its items).\n\n"
                    "Variables perfectly predicted by the others:\n  " + "\n  ".join(dep or ["(see correlation matrix)"]) +
                    "\n\nRemove the total score (or its items) and run again. To relate a total score to other "
                    "constructs, use a separate network that contains totals only.")
                return
            vif_vals = None if is_singular else np.diag(np.linalg.inv(R))      # VIF = 1 / (1 - R\u00b2)

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                partial_corr, est_info = _sna_estimate(X, method_idx, corr_idx, gamma, sig_alpha, adj_idx)
            except ImportError:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "scikit-learn required",
                    "EBICglasso uses the graphical lasso from scikit-learn. Install it with:\n\n    pip install scikit-learn\n\n"
                    "or choose another estimation method.")
                return
            except Exception as e_est:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(self, "Network estimation failed", f"{type(e_est).__name__}: {e_est}")
                return
            QApplication.restoreOverrideCursor()

            corr_matrix = pd.DataFrame(partial_corr, index=data.columns, columns=data.columns)
            # -------------------------------------------------------------------
            
            threshold = self.sna_threshold.value()
            W_main = np.where(np.abs(partial_corr) >= threshold, partial_corr, 0.0)
            np.fill_diagonal(W_main, 0.0)

            G = nx.Graph()
            for v in variables:
                G.add_node(v)

            for i in range(len(variables)):
                for j in range(i+1, len(variables)):
                    v1, v2 = variables[i], variables[j]
                    weight = corr_matrix.loc[v1, v2]
                    if weight != 0 and abs(weight) >= threshold:
                        G.add_edge(v1, v2, weight=float(weight), dist=1.0 / abs(float(weight)))
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            out = self.get_apa_css() + self.apa_banner() + "<h2>Psychometric Network Statistics</h2>"
            _poss = n_var * (n_var - 1) // 2
            if method_idx == 0:
                method_short = f"EBICglasso network (\u03b3 = {gamma:g})"
                _mdesc = f"EBICglasso (\u03b3 = {gamma:g}; selected \u03bb = {est_info.get('lambda', float('nan')):.4f}, EBIC = {est_info.get('ebic', float('nan')):.1f})"
            elif method_idx == 1:
                method_short = "Partial correlation network (significant edges)"
                _mdesc = f"Partial correlations, edges retained if {_SNA_ADJ_NAMES[adj_idx]}-adjusted p &lt; {sig_alpha:g}"
            elif method_idx == 2:
                method_short = "Partial correlation network (unregularised)"
                _mdesc = "Unregularised partial correlations (threshold only)"
            else:
                method_short = "Correlation network"
                _mdesc = "Zero-order correlations (threshold only)"
            out += f"<p><b>Total Nodes (Variables):</b> {G.number_of_nodes()} | <b>Total Edges (Partial Corrs):</b> {G.number_of_edges()} | <b>Density:</b> {self.fmt(nx.density(G))}</p>"
            out += (f"<p><b>Estimator:</b> {_mdesc} | <b>Correlations:</b> {_SNA_CORR_NAMES[corr_idx]} | <b>n</b> = {n_obs} | "
                    f"<b>Edges present:</b> {G.number_of_edges()} of {_poss} possible ({100.0 * G.number_of_edges() / max(_poss, 1):.0f}%)</p>")
            if method_idx == 0 and is_singular:
                out += ("<p style='color:#B45309;'><b>Caution - linear dependence:</b> the selected variables are perfectly collinear "
                        "(e.g. a total score together with its own items). Regularisation can still fit a model, but edges involving the "
                        "composite are not interpretable. Remove the composite or its items.</p>")
            _hi_vif = [f"{v} (VIF = {x:.1f})" for v, x in zip(variables, (vif_vals if vif_vals is not None else [])) if x > 10]
            if _hi_vif:
                out += ("<p style='color:#B45309;'><b>Caution - multicollinearity:</b> "
                        + ", ".join(__import__('html').escape(s) for s in _hi_vif) +
                        ". Variables that are almost perfectly predicted by the others (typically a composite or "
                        "total score analysed together with its own items) make partial correlations unstable, "
                        "and the composite will show spurious negative links to its items. Consider removing it.</p>")
            member, communities, modularity_q = _sna_detect_communities(G, list(variables))
            custom_groups = (self.sna_color_mode.currentIndex() == 1)
            if custom_groups and not any(self.sna_subscales.get(n) for n in G.nodes()):
                QMessageBox.information(self, "No subscales defined",
                    "'Custom' node colours is selected but none of the plotted variables are assigned "
                    "to a subscale. Auto-detected communities are used instead.")
                custom_groups = False
            group_of, group_cols, group_order = {}, {}, []
            if custom_groups:
                for n in variables:
                    g = self.sna_subscales.get(n) or "Unassigned"
                    group_of[n] = g
                    if g not in group_order:
                        group_order.append(g)
                if "Unassigned" in group_order:
                    group_order.remove("Unassigned")
                    group_order.append("Unassigned")
                for gi, g in enumerate(group_order):
                    group_cols[g] = '#C8CDD3' if g == "Unassigned" else (self.sna_subscale_colors.get(g) or _sna_community_color(gi))
                out += (f"<p><b>Node groups:</b> {len([g for g in group_order if g != 'Unassigned'])} "
                        f"user-defined subscale(s)</p>")
            else:
                for ci, comm in enumerate(communities):
                    gname = f"Community {ci + 1}"
                    group_order.append(gname)
                    group_cols[gname] = _sna_community_color(ci)
                    for n in comm:
                        group_of[n] = gname
                if G.number_of_edges() > 0:
                    out += (f"<p><b>Communities detected:</b> {len(communities)} (greedy modularity, "
                            f"Q = {self.fmt(modularity_q)})</p>")
            group_sizes = {g: sum(1 for n in G.nodes() if group_of.get(n) == g) for g in group_order}
            
            deg = nx.degree_centrality(G)
            bet = nx.betweenness_centrality(G, weight='dist')
            try: clo = nx.closeness_centrality(G, distance='dist')
            except Exception: clo = {n: np.nan for n in G.nodes()}
            ei = {node: sum(G[node][nb]['weight'] for nb in G[node]) for node in G.nodes()}   # expected influence (signed)
            
            strength = {}
            for node in G.nodes():
                strength[node] = sum(abs(G[node][neighbor]['weight']) for neighbor in G[node])
            
            out += "<table class='apa'><tr><th>Node (Variable)</th><th>Node Strength (Influence)</th><th>Expected Influence</th><th>Degree Centrality</th><th>Betweenness Centrality</th><th>Closeness Centrality</th><th>Subscale / Community</th></tr>"
            for node in G.nodes():
                _gname = group_of.get(node, '')
                _cc = group_cols.get(_gname, '#C8CDD3')
                out += f"<tr><td style='text-align:left;'><b>{node}</b></td><td>{self.fmt(strength[node])}</td><td>{self.fmt(ei[node])}</td><td>{self.fmt(deg[node])}</td><td>{self.fmt(bet[node])}</td><td>{self.fmt(clo[node])}</td><td><span style='color:{_cc};'>&#9632;</span> {__import__('html').escape(str(_gname))}</td></tr>"
            out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Epskamp et al., 2012):</b><br>"
            out += "<b>Node Strength:</b> The sum of absolute correlation weights connected to a node. High strength means the item heavily influences the overall network.<br>"
            out += "<b>Degree:</b> Proportional to the number of direct connections.<br>"
            out += "<b>Expected Influence:</b> The sum of <i>signed</i> edge weights of a node (Robinaugh et al., 2016); unlike strength it respects the sign of the connections.<br>"
            out += "<b>Betweenness:</b> How often a variable acts as a bridge along the shortest path between other variables (path length = 1 / |edge weight|, as in qgraph). Identifies key gatekeepers.<br>"
            out += "<b>Closeness:</b> How close a node is to all other nodes (inverse weighted distance; higher means faster influence spread).</div>"
            _edges_sorted = sorted(G.edges(data=True), key=lambda e: -abs(e[2]['weight']))
            if _edges_sorted:
                _esc = __import__('html').escape
                _wlabel = "Correlation" if method_idx == 3 else "Partial correlation"
                out += f"<h3>Edge Weights</h3><table class='apa'><tr><th>Edge</th><th>{_wlabel}</th><th>Sign</th></tr>"
                for _u, _v, _d in _edges_sorted:
                    out += (f"<tr><td style='text-align:left;'>{_esc(str(_u))} \u2013 {_esc(str(_v))}</td>"
                            f"<td>{self.fmt(_d['weight'])}</td><td>{'positive' if _d['weight'] > 0 else 'negative'}</td></tr>")
                out += "</table>"
            
            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.sna_tabs.addTab(tv, f"Network Metrics ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                _n_nodes = max(G.number_of_nodes(), 1)
                fig_w = float(min(26.0, max(8.0, 8.0 + 0.55 * (_n_nodes - 8))))
                fig_h = fig_w * 0.875
                layout_style = self.sna_layout.currentText()
                # Layout graph: always POSITIVE weights (layouts treat weight as attraction / distance, so the
                # signed partial correlations must not be used directly). Real edges use |weight|; every other
                # pair gets a faint pull so disconnected clusters / isolated nodes stay on the canvas.
                _HL = nx.Graph()
                _HL.add_nodes_from(G.nodes())
                _nl = list(G.nodes())
                for _i in range(len(_nl)):
                    for _j in range(_i + 1, len(_nl)):
                        _w = abs(G[_nl[_i]][_nl[_j]]['weight']) if G.has_edge(_nl[_i], _nl[_j]) else 0.0
                        _w = max(_w, 0.03)
                        _HL.add_edge(_nl[_i], _nl[_j], weight=_w, dist=1.0 / _w)
                _spring_k = 1.6 / np.sqrt(max(G.number_of_nodes(), 1))
                if "Circular" in layout_style:
                    pos = nx.circular_layout(G)
                elif "Kamada" in layout_style:
                    try:
                        pos = nx.kamada_kawai_layout(_HL, weight='dist')    # strong link = short distance
                    except Exception:
                        pos = nx.spring_layout(_HL, weight='weight', seed=42, k=_spring_k, iterations=200)
                else:
                    pos = nx.spring_layout(_HL, weight='weight', seed=42, k=_spring_k, iterations=200)
                
                label_fs = int(self.sna_label_size.value())
                label_mode = self.sna_label_color.currentIndex()   # 0 auto, 1 black, 2 white
                pos_col, neg_col = self.sna_pos_color, self.sna_neg_color
                neg_dashed = self.sna_dashed_neg.isChecked()
                # node size grows with label length so names never spill out of the circle
                _scale = self.sna_node_scale.value() / 100.0
                _density = min(1.0, max(0.6, (10.0 / _n_nodes) ** 0.25))
                _max_str = max(strength.values()) if strength else 0.0
                node_diam = {}
                for _n in G.nodes():
                    _d = min(40.0, max(18.0, label_fs * 0.40 * len(str(_n)) + 8.0))
                    if _max_str > 0:
                        _d += 8.0 * strength.get(_n, 0) / _max_str     # strength grows the node a little
                    node_diam[_n] = _d * _density * _scale
                node_sizes = [node_diam[_n] ** 2 for _n in G.nodes()]
                node_list = list(G.nodes())
                node_cols = [group_cols.get(group_of.get(n), '#C8CDD3') for n in node_list]
                txt_default = 'white' if self.is_dark_mode else '#1E293B'
                edge_list = sorted(G.edges(data=True), key=lambda e: abs(e[2]['weight']))  # strong edges drawn last (on top)
                max_w = max([abs(e[2]['weight']) for e in edge_list], default=1.0) or 1.0
                has_pos = any(e[2]['weight'] > 0 for e in edge_list)
                has_neg = any(e[2]['weight'] < 0 for e in edge_list)

                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch
                legend_handles = []
                if has_pos:
                    legend_handles.append(Line2D([0], [0], color=pos_col, lw=3, ls='-', label='Positive partial correlation'))
                if has_neg:
                    legend_handles.append(Line2D([0], [0], color=neg_col, lw=3, ls=('--' if neg_dashed else '-'), label='Negative partial correlation'))
                if edge_list:
                    legend_handles.append(Line2D([0], [0], color='#9CA3AF', lw=1, alpha=0.5, label='Thin / faint = weak'))
                    legend_handles.append(Line2D([0], [0], color='#9CA3AF', lw=6, alpha=0.95, label=f'Thick / bold = strong (max |r| = {max_w:.2f})'))
                if custom_groups or len(group_order) > 1:
                    for g in group_order:
                        legend_handles.append(Patch(facecolor=group_cols[g], edgecolor='#6B7280',
                                                    label=f'{g} ({group_sizes[g]})'))
                legend_cols = max(1, min(3, len(legend_handles)))
                legend_rows = -(-len(legend_handles) // legend_cols) if legend_handles else 0
                legend_bottom = 0.0 if not legend_handles else min(0.40, (0.05 + 0.045 * legend_rows) * 7.0 / fig_h)

                title_main = f"{method_short}  (min |weight| \u2265 {threshold:g}, n = {n_obs})"
                title_sub = "* Click and drag nodes to reposition"

                def _build_network_canvas(width_in, height_in, start_pos):
                    """Create a complete, independent network figure + canvas (used for the tab and the pop-out window)."""
                    fig = Figure(figsize=(width_in, height_in))
                    ax = fig.add_subplot(111)
                    pos = {k: np.array(v, dtype=float) for k, v in start_pos.items()}
                    art = {}

                    def apply_layout():
                        """All margins are defined in INCHES and converted to figure fractions, so the title,
                        plot and legend keep the same proportions at any window / figure size."""
                        W, H = fig.get_size_inches()
                        fs_main = max(10.0, min(15.0, 9.5 + 0.30 * W))
                        fs_sub = fs_main - 2.5
                        pad_top = 0.12 + 0.012 * H                             # gap above the title (scales with size)
                        h_main = fs_main * 1.35 / 72.0
                        h_sub = fs_sub * 1.35 / 72.0
                        top_in = pad_top + h_main + 0.04 + h_sub + 0.22        # title block + gap to the plot
                        for k_ in ('t1', 't2'):
                            if art.get(k_) is not None:
                                art[k_].remove()
                        art['t1'] = fig.text(0.5, 1 - pad_top / H, title_main, ha='center', va='top',
                                             fontsize=fs_main, fontweight='bold', color=txt_default)
                        art['t2'] = fig.text(0.5, 1 - (pad_top + h_main + 0.04) / H, title_sub, ha='center', va='top',
                                             fontsize=fs_sub, color='#9CA3AF')
                        for _old in list(fig.legends):
                            _old.remove()
                        bottom_in = 0.20
                        if legend_handles:
                            fs_leg = max(8.0, min(11.0, 7.5 + 0.2 * W))
                            ncol = max(1, min(4, len(legend_handles), int(W / 3.2)))
                            rows = -(-len(legend_handles) // ncol)
                            leg_h = rows * fs_leg * 1.7 / 72.0 + 0.25
                            leg = fig.legend(handles=legend_handles, loc='lower center', ncol=ncol, fontsize=fs_leg,
                                             frameon=True, bbox_to_anchor=(0.5, 0.12 / H), bbox_transform=fig.transFigure,
                                             facecolor='#1F2937' if self.is_dark_mode else 'white',
                                             edgecolor='#4B5563' if self.is_dark_mode else '#CBD5E1')
                            for t_ in leg.get_texts():
                                t_.set_color(txt_default)
                            bottom_in = 0.12 + leg_h + 0.20
                        side = 0.25
                        top = max(0.40, 1 - top_in / H)
                        bottom = min(0.55, bottom_in / H)
                        fig.subplots_adjust(left=side / W, right=1 - side / W, top=top, bottom=bottom)

                    def draw_network():
                        ax.clear()
                        if self.is_dark_mode:
                            fig.patch.set_facecolor('#1F2937')
                            ax.set_facecolor('#374151')
                        else:
                            fig.patch.set_facecolor('white')
                            ax.set_facecolor('white')

                        # Edges: colour = sign, linestyle = sign, width AND opacity = strength
                        for u, v, d in edge_list:
                            w = d['weight']
                            rel = min(abs(w) / max_w, 1.0)
                            c = pos_col if w > 0 else neg_col
                            s = 'solid' if (w > 0 or not neg_dashed) else 'dashed'
                            thick = 0.8 + 7.2 * rel
                            a_ = 0.35 + 0.60 * rel
                            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=c, linewidth=thick,
                                    linestyle=s, alpha=a_, zorder=1, solid_capstyle='round')

                        # Nodes: colour = community / subscale
                        nx.draw_networkx_nodes(G, pos, nodelist=node_list, ax=ax, node_color=node_cols, node_size=node_sizes,
                                               edgecolors='#F9FAFB' if self.is_dark_mode else '#1F2937', linewidths=1.5)
                        import matplotlib.patheffects as _pe
                        bg_txt = '#F9FAFB' if self.is_dark_mode else '#111827'
                        bg_halo = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        for n, col in zip(node_list, node_cols):
                            est_w = label_fs * 0.62 * len(str(n))
                            if est_w <= node_diam[n] * 1.1:
                                tc = '#000000' if label_mode == 1 else ('#FFFFFF' if label_mode == 2 else _sna_text_color(col))
                                halo = '#FFFFFF' if tc == '#000000' else '#000000'
                                ax.text(pos[n][0], pos[n][1], str(n), ha='center', va='center', fontsize=label_fs,
                                        fontweight='bold', color=tc, zorder=5,
                                        path_effects=[_pe.withStroke(linewidth=2.5, foreground=halo)])
                            else:
                                ax.annotate(str(n), xy=(pos[n][0], pos[n][1]), xytext=(0, -(node_diam[n] / 2.0 + 2)),
                                            textcoords='offset points', ha='center', va='top', fontsize=label_fs,
                                            fontweight='bold', color=bg_txt, zorder=5,
                                            path_effects=[_pe.withStroke(linewidth=2.5, foreground=bg_halo)])
                        ax.margins(0.15)
                        ax.axis('off')
                        apply_layout()

                    draw_network()
                    canvas = FigureCanvas(fig)
                    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                    canvas.dragging_node = None
                    canvas.get_positions = lambda: pos

                    def _toolbar_active():
                        tb = getattr(canvas, 'toolbar', None)
                        return bool(tb is not None and getattr(getattr(tb, 'mode', ''), 'value', getattr(tb, 'mode', '')))

                    def on_press(event):
                        if _toolbar_active() or event.button != 1:
                            return
                        if event.inaxes != ax or event.xdata is None or event.ydata is None:
                            return
                        min_dist, closest = float('inf'), None
                        for n, p in pos.items():
                            dist = np.hypot(p[0] - event.xdata, p[1] - event.ydata)
                            if dist < min_dist:
                                min_dist, closest = dist, n
                        if min_dist < 0.15:
                            canvas.dragging_node = closest

                    def on_motion(event):
                        if canvas.dragging_node is None or event.inaxes != ax or event.xdata is None:
                            return
                        pos[canvas.dragging_node] = np.array([event.xdata, event.ydata])
                        draw_network()
                        canvas.draw_idle()

                    def on_release(event):
                        canvas.dragging_node = None

                    def on_resize(event):
                        apply_layout()

                    canvas.mpl_connect('button_press_event', on_press)
                    canvas.mpl_connect('motion_notify_event', on_motion)
                    canvas.mpl_connect('button_release_event', on_release)
                    canvas.mpl_connect('resize_event', on_resize)
                    return canvas

                self.sna_tabs.addTab(
                    self._make_network_widget(_build_network_canvas, pos, fig_w, fig_h, _n_nodes),
                    f"Network Plot ({timestamp})")

                # ── EXTENDED ANALYSIS: Centrality Charts & Bridge Analysis ──
                if getattr(self, 'sna_show_extended', None) is not None and self.sna_show_extended.isChecked():
                    try:
                        centrality_widget = _sna_draw_centrality_charts(
                            G, strength, bet, clo, self.is_dark_mode, self.make_zoomable_chart
                        )
                        self.sna_tabs.addTab(centrality_widget, f"Centrality Charts ({timestamp})")
                    except Exception as e_cent:
                        self.sna_tabs.addTab(_make_err_tab(e_cent), "⚠ Centrality Error")

                    try:
                        bridge_s, bridge_b = _sna_compute_bridge(G, group_of)
                        bridge_widget = _sna_draw_bridge_charts(
                            G, bridge_s, bridge_b, self.is_dark_mode, self.make_zoomable_chart
                        )
                        self.sna_tabs.addTab(bridge_widget, f"Bridge Analysis ({timestamp})")
                    except Exception as e_bri:
                        self.sna_tabs.addTab(_make_err_tab(e_bri), "⚠ Bridge Error")

            if self.sna_boot_check.isChecked():
                try:
                    self._sna_run_bootstrap(X, list(variables), method_idx, corr_idx, gamma, sig_alpha, adj_idx,
                                            threshold, est_info.get('lambda'), W_main, timestamp)
                except Exception as e_boot:
                    QApplication.restoreOverrideCursor()
                    self.sna_tabs.addTab(_make_err_tab(e_boot), "\u26a0 Bootstrap Error")

            # Regularisation & stability guidance note (Fix 8)
            if getattr(self, 'sna_show_lasso_note', None) is not None and self.sna_show_lasso_note.isChecked():
                _note_html = self.get_apa_css() + self.apa_banner()
                _note_html += """
<h2>Methodological Guidance: Network Analysis Best Practices</h2>
<p><b>Implemented in this module:</b> EBICglasso (graphical lasso with extended BIC selection, &gamma; default 0.5),
significance-tested partial correlations (Bonferroni, Holm, Benjamini-Hochberg), unregularised partial correlations,
zero-order correlation networks; Pearson, Spearman and nonparanormal (rank-based normal scores) correlations;
expected influence; and bootstrap accuracy / stability analysis (CS-coefficient). Polychoric correlations are not
implemented here &mdash; for strongly ordinal data use the Spearman or nonparanormal option, or <i>qgraph::cor_auto</i> in R.</p>
<p><b>References.</b> Friedman, Hastie &amp; Tibshirani (2008), <i>Biostatistics</i>, 9, 432&ndash;441. Foygel &amp; Drton (2010),
<i>Advances in Neural Information Processing Systems</i>, 23, 604&ndash;612. Epskamp &amp; Fried (2018), <i>Psychological Methods</i>, 23, 617&ndash;634.
Epskamp, Borsboom &amp; Fried (2018), <i>Behavior Research Methods</i>, 50, 195&ndash;212. Liu, Lafferty &amp; Wasserman (2009),
<i>Journal of Machine Learning Research</i>, 10, 2295&ndash;2328. Robinaugh, Millner &amp; McNally (2016), <i>Journal of Abnormal Psychology</i>, 125, 747&ndash;757.
Benjamini &amp; Hochberg (1995), <i>JRSS B</i>, 57, 289&ndash;300. Holm (1979), <i>Scandinavian Journal of Statistics</i>, 6, 65&ndash;70.</p>
<div class='interpret'>
<h3>1. Regularisation (EBICglasso) — Recommended for Exploratory Networks</h3>
<p>PsyStat uses an <b>unregularised GGM</b> (full partial-correlation matrix). This is appropriate
for confirmatory analysis when the network structure is known. For <b>exploratory</b> psychometric
network research, the standard in published work is the
<b>EBIC graphical LASSO (EBICglasso)</b>, which shrinks small partial correlations to exactly
zero, producing a sparser and more replicable network. Unregularised networks may include
spurious edges, especially when N &lt; 200.</p>
<p><b>R code to replicate with regularisation:</b></p>
<pre style='background:#1E293B;color:#E2E8F0;padding:10px;border-radius:6px;font-size:12px;'>
library(qgraph)
cormat &lt;- cor(your_data, use="pairwise.complete.obs")
net &lt;- qgraph(cormat, graph="glasso", sampleSize=nrow(your_data), gamma=0.5)
centralityPlot(net)
</pre>
<h3>2. Bootstrap Stability Testing — Required Before Interpreting Centrality</h3>
<p>Centrality indices (strength, betweenness, closeness) are <b>unstable in small samples</b>.
Before interpreting or ranking nodes by centrality, run <b>bootnet</b> in R to obtain
95% confidence intervals and the Case-Stability (CS) coefficient (should be ≥ 0.25,
ideally ≥ 0.50; Epskamp et al., 2018).</p>
<pre style='background:#1E293B;color:#E2E8F0;padding:10px;border-radius:6px;font-size:12px;'>
library(bootnet)
net_boot &lt;- estimateNetwork(your_data, default="EBICglasso")
boot_res  &lt;- bootnet(net_boot, nBoots=1000, statistics=c("strength","betweenness","closeness"))
plot(boot_res, statistics="strength")        # CI plot
corStability(boot_res)                        # CS coefficients
</pre>
<h3>3. Community Detection</h3>
<p>PsyStat uses <b>greedy modularity maximisation</b> (Clauset et al., 2004) for community
detection. For psychometric networks, the <b>walktrap</b> algorithm (Pons &amp; Latapy, 2005)
via igraph is also widely used and may give different community assignments.</p>
<p><b>References:</b> Epskamp, S., Borsboom, D., &amp; Fried, E. I. (2018). <i>Behavior Research Methods</i>, 50, 195–212.</p>
</div>"""
                _note_tv = QTextEdit(); _note_tv.setReadOnly(True); _note_tv.setHtml(_note_html)
                self.sna_tabs.addTab(_note_tv, "📋 Guidance Notes")

            self.sna_tabs.setCurrentIndex(self.sna_tabs.count() - 1)
        except Exception as e:
            self.sna_tabs.addTab(_make_err_tab(e), "⚠ Error")


        # ==========================================
    # MODULE 11: POWER ANALYSIS
    # ==========================================
    def init_power_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(8)

        self.add_info_box(cl, (
            "<b>Power Analysis</b> — works like G*Power: select your test family first, then the "
            "form updates to show exactly the inputs that test needs. "
            "<b>A Priori</b> = find N before collecting data. "
            "<b>Post-Hoc</b> = find achieved power for a given N. "
            "<b>Sensitivity</b> = find the smallest effect you could have detected."
        ))

        # ── Per-test configuration table ──────────────────────────────────────
        # Each entry: (display label, effect-size label, ES unit hint, ES min, ES max, ES default, ES step)
        self._pwr_cfg = {
            "Independent Samples T-Test": {
                "es_label": "Effect Size — Cohen's d:", "es_hint": "Small=.20  Medium=.50  Large=.80",
                "es_min": 0.01, "es_max": 4.0, "es_val": 0.50, "es_step": 0.05,
                "groups_label": None, "groups_val": None,  # no extra inputs
                "tip": "Compares means of two independent groups. d = (M₁−M₂)/SD_pooled.",
            },
            "Paired Samples T-Test": {
                "es_label": "Effect Size — Cohen's d:", "es_hint": "Small=.20  Medium=.50  Large=.80",
                "es_min": 0.01, "es_max": 4.0, "es_val": 0.50, "es_step": 0.05,
                "groups_label": None, "groups_val": None,
                "tip": "Compares two related measurements from the same subjects (pre/post, matched pairs).",
            },
            "ANOVA — One-Way (Between Groups)": {
                "es_label": "Effect Size — Cohen's f:", "es_hint": "Small=.10  Medium=.25  Large=.40",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.25, "es_step": 0.05,
                "groups_label": "Number of Groups:", "groups_val": 3,
                "tip": "One categorical IV with 3+ levels. f = SD_means / SD_pooled.",
            },
            "ANOVA — Two-Way / Factorial": {
                "es_label": "Effect Size — Cohen's f:", "es_hint": "Small=.10  Medium=.25  Large=.40",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.25, "es_step": 0.05,
                "groups_label": None, "groups_val": None,  # handled by factor A/B widgets
                "tip": "Two categorical IVs. Choose which effect (A, B, or A×B) you want to power.",
            },
            "Multiple Regression — Omnibus R²": {
                "es_label": "Effect Size — Cohen's f²:", "es_hint": "Small=.02  Medium=.15  Large=.35",
                "es_min": 0.01, "es_max": 3.0, "es_val": 0.15, "es_step": 0.01,
                "groups_label": "Total Number of Predictors:", "groups_val": 4,
                "tip": "Power for the full model F-test. f² = R²/(1−R²). E.g. R²=.13 → f²≈.15.",
            },
            "Multiple Regression — R² Increase / Interaction": {
                "es_label": "Effect Size — Cohen's f² (R² change):", "es_hint": "Small=.02  Medium=.15  Large=.35",
                "es_min": 0.01, "es_max": 3.0, "es_val": 0.02, "es_step": 0.01,
                "groups_label": "Predictors Being Tested (Set B):", "groups_val": 1,
                "tip": "Power for a specific subset of predictors (e.g. an interaction term). f² = ΔR²/(1−R²_full).",
            },
            "Logistic Regression (Continuous Predictor, Binary Outcome)": {
                "es_label": "Odds Ratio to Detect:", "es_hint": "Typically 1.5–3.0 for medium effects",
                "es_min": 1.01, "es_max": 20.0, "es_val": 2.0, "es_step": 0.1,
                "groups_label": None, "groups_val": None,  # handled by baseline p0 widget
                "tip": "Binary outcome, one continuous predictor. Enter the odds ratio you want to detect.",
            },
            "Correlation — Pearson r": {
                "es_label": "Effect Size — Pearson r:", "es_hint": "Small=.10  Medium=.30  Large=.50",
                "es_min": 0.01, "es_max": 0.99, "es_val": 0.30, "es_step": 0.05,
                "groups_label": None, "groups_val": None,
                "tip": "Two-tailed test of H₀: r=0. Enter the correlation coefficient you want to detect.",
            },
            "Chi-Square Test (Goodness-of-Fit or Independence)": {
                "es_label": "Effect Size — Cohen's w:", "es_hint": "Small=.10  Medium=.30  Large=.50",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.30, "es_step": 0.05,
                "groups_label": "Degrees of Freedom (df):", "groups_val": 1,
                "tip": "w = √(Σ(p_obs−p_exp)²/p_exp). df=(rows−1)×(cols−1) for independence test.",
            },
            "Mediation (Indirect Effect — see note)": {
                "es_label": None, "es_hint": None,
                "es_min": None, "es_max": None, "es_val": None, "es_step": None,
                "groups_label": None, "groups_val": None,
                "tip": "No closed-form power formula for mediation — see guidance shown when selected.",
            },
        }
        self._pwr_test_keys = list(self._pwr_cfg.keys())

        # ── Mode selector — Radio buttons (G*Power style) ─────────────────────
        cl.addWidget(QLabel("<b>Analysis Mode:</b>"))
        self.p_mode = QButtonGroup(cw)
        mode_opts = [
            ("A Priori — Required N",
             "A Priori: Find the sample size (N) you need before data collection,\ngiven effect size, α, and target power."),
            ("Post-Hoc — Achieved Power",
             "Post-Hoc: Find the power your completed study achieved,\ngiven its actual N and observed (or assumed) effect size."),
            ("Sensitivity — Min Detectable Effect",
             "Sensitivity: Find the smallest effect your study can reliably detect,\ngiven N and a target power level."),
        ]
        _mode_keys = ["A Priori", "Post-Hoc", "Sensitivity"]
        _mode_container = QWidget()
        _mode_vl = QVBoxLayout(_mode_container)
        _mode_vl.setContentsMargins(4, 2, 4, 6)
        _mode_vl.setSpacing(3)
        for idx, (label, tip) in enumerate(mode_opts):
            rb = QRadioButton(label)
            rb.setToolTip(tip)
            # QRadioButton does NOT have setWordWrap — use short labels + tooltip instead
            rb.setStyleSheet(
                "QRadioButton { font-size: 13px; padding: 4px 6px; border-radius: 5px; } "
                "QRadioButton:checked { background: #EFF3F8; color: #1B5E3B; font-weight: 600; } "
                "QRadioButton:hover { background: #F8F7F5; }"
            )
            if idx == 0: rb.setChecked(True)
            self.p_mode.addButton(rb, idx)
            _mode_vl.addWidget(rb)
        cl.addWidget(_mode_container)

        sep0 = QFrame(); sep0.setFrameShape(QFrame.Shape.HLine)
        sep0.setStyleSheet("color: #D1D5DB; margin: 4px 0;"); cl.addWidget(sep0)

        # ── Test family selector — Radio buttons ───────────────────────────────
        cl.addWidget(QLabel("<b>Statistical Test:</b>"))
        self.p_test = QButtonGroup(cw)
        _test_labels = {
            "Independent Samples T-Test":
                ("Independent t-test", "Compare means of 2 independent groups. d = (M₁−M₂)/SD_pooled."),
            "Paired Samples T-Test":
                ("Paired t-test", "Compare 2 related measurements (pre/post, matched pairs)."),
            "ANOVA — One-Way (Between Groups)":
                ("One-way ANOVA", "One IV with 3+ levels. f = SD_means / SD_pooled."),
            "ANOVA — Two-Way / Factorial":
                ("Two-way ANOVA", "Two IVs; choose main effect A, B, or A×B interaction."),
            "Multiple Regression — Omnibus R²":
                ("Regression: Omnibus R²", "Full model F-test. f² = R²/(1−R²)."),
            "Multiple Regression — R² Increase / Interaction":
                ("Regression: ΔR²", "Power for a specific block of predictors. f² = ΔR²/(1−R²_full)."),
            "Logistic Regression (Continuous Predictor, Binary Outcome)":
                ("Logistic Regression", "Binary outcome, one continuous predictor (OR-based)."),
            "Correlation — Pearson r":
                ("Pearson Correlation", "Two-tailed test of H₀: r = 0."),
            "Chi-Square Test (Goodness-of-Fit or Independence)":
                ("Chi-Square", "w = √(Σ(p_obs−p_exp)²/p_exp); df = (rows−1)×(cols−1)."),
            "Mediation (Indirect Effect — see note)":
                ("Mediation (see note)", "No closed-form formula — guidance provided."),
        }
        _test_scroll = QScrollArea()
        _test_scroll.setWidgetResizable(True)
        _test_scroll.setMaximumHeight(250)
        _test_scroll.setFrameShape(QFrame.Shape.NoFrame)
        _test_inner = QWidget()
        _test_vl = QVBoxLayout(_test_inner)
        _test_vl.setContentsMargins(4, 2, 4, 2)
        _test_vl.setSpacing(2)
        for idx, (key, (short_label, tip)) in enumerate(_test_labels.items()):
            rb = QRadioButton(short_label)
            rb.setToolTip(tip)
            rb.setProperty("pwr_key", key)          # store full key for run_power lookup
            rb.setStyleSheet(
                "QRadioButton { font-size: 13px; padding: 4px 6px; border-radius: 5px; } "
                "QRadioButton:checked { background: #EFF3F8; color: #1B5E3B; font-weight: 600; } "
                "QRadioButton:hover { background: #F8F7F5; }"
            )
            if idx == 0: rb.setChecked(True)
            self.p_test.addButton(rb, idx)
            _test_vl.addWidget(rb)
        _test_scroll.setWidget(_test_inner)
        cl.addWidget(_test_scroll)

        # ── Dynamic tip label (updates when test changes) ─────────────────────
        self.lbl_test_explain = QLabel()
        self.lbl_test_explain.setObjectName("InfoLabel")
        self.lbl_test_explain.setWordWrap(True)
        self.lbl_test_explain.setText(list(_test_labels.values())[0][1])
        cl.addWidget(self.lbl_test_explain)

        # ── Separator ─────────────────────────────────────────────────────────
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #D1D5DB;"); cl.addWidget(sep)

        # ── Dynamic effect-size block ──────────────────────────────────────────
        self._pwr_es_row = QHBoxLayout()
        self.lbl_es = QLabel("Effect Size:")
        self.lbl_es.setMinimumWidth(240)
        self.p_es = QDoubleSpinBox()
        self.p_es.setMinimumWidth(100)
        self.p_es.setDecimals(3)
        self.lbl_es_conv = QLabel()          # shows "Small=.20  Medium=.50  Large=.80"
        self.lbl_es_conv.setStyleSheet("color: #6B7280; font-size: 12px;")
        self._pwr_es_row.addWidget(self.lbl_es)
        self._pwr_es_row.addWidget(self.p_es)
        self._pwr_es_row.addWidget(self.lbl_es_conv)
        self._pwr_es_row.addStretch()
        cl.addLayout(self._pwr_es_row)

        # ── Alpha ─────────────────────────────────────────────────────────────
        alp_row = QHBoxLayout()
        alp_row.addWidget(QLabel("Alpha Error (α):"))
        self.p_alp = QDoubleSpinBox()
        self.p_alp.setRange(0.001, 0.20); self.p_alp.setValue(0.05)
        self.p_alp.setDecimals(3); self.p_alp.setMinimumWidth(100)
        alp_hint = QLabel("  Standard = .05 (one-tailed: .025 per tail)")
        alp_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        alp_row.addWidget(self.p_alp); alp_row.addWidget(alp_hint); alp_row.addStretch()
        cl.addLayout(alp_row)

        # ── Tails selector (shown for Correlation and t-tests) ────────────────
        tail_row = QHBoxLayout(); tail_row.setSpacing(6)
        self.lbl_tails = QLabel("Tails:")
        self.lbl_tails.setMinimumWidth(180)
        self.p_tails = QComboBox()
        self.p_tails.setMinimumWidth(220)
        self.p_tails.addItems(["Two-tailed (H\u2081: ρ \u2260 0 / d \u2260 0)", "One-tailed (H\u2081: ρ > 0 / d > 0)"])
        tail_hint = QLabel("  One-tailed: only when direction specified a priori")
        tail_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        tail_row.addWidget(self.lbl_tails); tail_row.addWidget(self.p_tails)
        tail_row.addWidget(tail_hint); tail_row.addStretch()
        cl.addLayout(tail_row)

        # ── Power ─────────────────────────────────────────────────────────────
        pwr_row = QHBoxLayout()
        self.lbl_pwr = QLabel("Target Power (1−β):")
        self.lbl_pwr.setMinimumWidth(180)
        self.p_pwr = QDoubleSpinBox()
        self.p_pwr.setRange(0.10, 0.99); self.p_pwr.setValue(0.80)
        self.p_pwr.setDecimals(2); self.p_pwr.setMinimumWidth(100)
        pwr_hint = QLabel("  Standard = .80  |  High-stakes studies: .90 or .95")
        pwr_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        pwr_row.addWidget(self.lbl_pwr); pwr_row.addWidget(self.p_pwr)
        pwr_row.addWidget(pwr_hint); pwr_row.addStretch()
        cl.addLayout(pwr_row)

        # ── Known N (post-hoc / sensitivity) ─────────────────────────────────
        n_row = QHBoxLayout()
        self.lbl_n_given = QLabel("Sample Size You Have (N):")
        self.lbl_n_given.setMinimumWidth(220)
        self.p_n_given = QSpinBox()
        self.p_n_given.setRange(2, 1_000_000); self.p_n_given.setValue(100)
        self.p_n_given.setMinimumWidth(100)
        n_row.addWidget(self.lbl_n_given); n_row.addWidget(self.p_n_given); n_row.addStretch()
        cl.addLayout(n_row)

        # ── Test-specific extra inputs ─────────────────────────────────────────
        # Groups / DF / predictors generic row
        grp_row = QHBoxLayout()
        self.lbl_groups = QLabel("Number of Groups:")
        self.lbl_groups.setMinimumWidth(220)
        self.p_groups = QSpinBox()
        self.p_groups.setRange(1, 500); self.p_groups.setValue(3)
        self.p_groups.setMinimumWidth(100)
        grp_row.addWidget(self.lbl_groups); grp_row.addWidget(self.p_groups); grp_row.addStretch()
        cl.addLayout(grp_row)

        # Total predictors (regression interaction)
        tpred_row = QHBoxLayout()
        self.lbl_total_preds = QLabel("Total Predictors in Full Model:")
        self.lbl_total_preds.setMinimumWidth(220)
        self.p_total_preds = QSpinBox()
        self.p_total_preds.setRange(1, 200); self.p_total_preds.setValue(5)
        self.p_total_preds.setMinimumWidth(100)
        tpred_row.addWidget(self.lbl_total_preds); tpred_row.addWidget(self.p_total_preds); tpred_row.addStretch()
        cl.addLayout(tpred_row)

        # Two-way ANOVA: Factor A levels
        fa_row = QHBoxLayout()
        self.lbl_factor_a = QLabel("Factor A — Number of Levels:")
        self.lbl_factor_a.setMinimumWidth(220)
        self.p_factor_a = QSpinBox(); self.p_factor_a.setRange(2, 50); self.p_factor_a.setValue(2)
        self.p_factor_a.setMinimumWidth(100)
        fa_row.addWidget(self.lbl_factor_a); fa_row.addWidget(self.p_factor_a); fa_row.addStretch()
        cl.addLayout(fa_row)

        # Two-way ANOVA: Factor B levels
        fb_row = QHBoxLayout()
        self.lbl_factor_b = QLabel("Factor B — Number of Levels:")
        self.lbl_factor_b.setMinimumWidth(220)
        self.p_factor_b = QSpinBox(); self.p_factor_b.setRange(2, 50); self.p_factor_b.setValue(3)
        self.p_factor_b.setMinimumWidth(100)
        fb_row.addWidget(self.lbl_factor_b); fb_row.addWidget(self.p_factor_b); fb_row.addStretch()
        cl.addLayout(fb_row)

        # Two-way ANOVA: which effect
        fe_row = QHBoxLayout()
        self.lbl_twoway_effect = QLabel("Effect to Power:")
        self.lbl_twoway_effect.setMinimumWidth(220)
        self.p_twoway_effect = QComboBox()
        self.p_twoway_effect.setMinimumWidth(240)
        self.p_twoway_effect.addItems(["Main Effect of Factor A", "Main Effect of Factor B", "Interaction (A × B)"])
        fe_row.addWidget(self.lbl_twoway_effect); fe_row.addWidget(self.p_twoway_effect); fe_row.addStretch()
        cl.addLayout(fe_row)

        # Logistic: baseline event rate
        lp0_row = QHBoxLayout()
        self.lbl_logistic_p0 = QLabel("Baseline Event Rate p₀ (at mean X):")
        self.lbl_logistic_p0.setMinimumWidth(260)
        self.p_logistic_p0 = QDoubleSpinBox()
        self.p_logistic_p0.setRange(0.01, 0.99); self.p_logistic_p0.setValue(0.50)
        self.p_logistic_p0.setSingleStep(0.05); self.p_logistic_p0.setMinimumWidth(100)
        lp0_hint = QLabel("  Proportion of outcome=1 when X is at its mean")
        lp0_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        lp0_row.addWidget(self.lbl_logistic_p0); lp0_row.addWidget(self.p_logistic_p0)
        lp0_row.addWidget(lp0_hint); lp0_row.addStretch()
        cl.addLayout(lp0_row)

        # Logistic: R² of predictor with covariates
        lr2_row = QHBoxLayout()
        self.lbl_logistic_r2 = QLabel("R² of X with Other Predictors:")
        self.lbl_logistic_r2.setMinimumWidth(260)
        self.p_logistic_r2 = QDoubleSpinBox()
        self.p_logistic_r2.setRange(0.0, 0.95); self.p_logistic_r2.setValue(0.0)
        self.p_logistic_r2.setSingleStep(0.05); self.p_logistic_r2.setMinimumWidth(100)
        lr2_hint = QLabel("  0 if X is the only predictor (no multicollinearity)")
        lr2_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        lr2_row.addWidget(self.lbl_logistic_r2); lr2_row.addWidget(self.p_logistic_r2)
        lr2_row.addWidget(lr2_hint); lr2_row.addStretch()
        cl.addLayout(lr2_row)

        # Mediation note
        self.lbl_mediation_note = QLabel(
            "⚠️ <b>No closed-form power formula exists for mediation.</b><br>"
            "Power for the indirect effect (a×b) depends on both the a and b paths jointly and is "
            "best estimated by Monte Carlo simulation. As a practical heuristic: bootstrapped mediation "
            "analyses are commonly recommended to have N ≥ 200 (Fritz &amp; MacKinnon, 2007; Schoemann et al., 2017). "
            "Alternatively, power each path individually using the Correlation or Regression options above, "
            "then take the more conservative (lower) N."
        )
        self.lbl_mediation_note.setWordWrap(True)
        self.lbl_mediation_note.setObjectName("InfoLabel")
        cl.addWidget(self.lbl_mediation_note)

        # ── Run button ────────────────────────────────────────────────────────
        sep2 = QFrame(); sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #D1D5DB;"); cl.addWidget(sep2)
        btn = QPushButton("▶  Calculate Power")
        self._btn_run_power = btn
        btn.setMinimumHeight(36)
        btn.clicked.connect(self.run_power)
        cl.addLayout(self._btn_row(btn))

        cl.addStretch()

        # ── Wire up the dynamic update ─────────────────────────────────────────
        def update_power_inputs():
            # FIX: read from QButtonGroup (radio buttons) not QComboBox
            _tb = self.p_test.checkedButton()
            _mb = self.p_mode.checkedButton()
            t    = _tb.property('pwr_key') if _tb else self._pwr_test_keys[0]
            mode = _mb.text() if _mb else 'A Priori'
            cfg  = self._pwr_cfg.get(t, {})

            is_apriori     = mode.startswith("A Priori")
            is_posthoc     = mode.startswith("Post-Hoc")
            is_sensitivity = mode.startswith("Sensitivity")
            is_twoway      = "Two-Way" in t
            is_logistic    = "Logistic" in t
            is_mediation   = "Mediation" in t
            is_interaction = "Interaction" in t and "ANOVA" not in t

            # Update tip label
            self.lbl_test_explain.setText(cfg.get("tip", ""))

            # Hide everything first, then show only what this test needs
            all_optional = [
                self.lbl_es, self.p_es, self.lbl_es_conv,
                self.lbl_pwr, self.p_pwr,
                self.lbl_n_given, self.p_n_given,
                self.lbl_groups, self.p_groups,
                self.lbl_total_preds, self.p_total_preds,
                self.lbl_factor_a, self.p_factor_a,
                self.lbl_factor_b, self.p_factor_b,
                self.lbl_twoway_effect, self.p_twoway_effect,
                self.lbl_logistic_p0, self.p_logistic_p0,
                self.lbl_logistic_r2, self.p_logistic_r2,
                self.lbl_mediation_note,
                self.lbl_tails, self.p_tails,
            ]
            for w in all_optional:
                w.setVisible(False)

            # Tails selector: shown for Correlation and t-tests, hidden otherwise
            show_tails = ("Correlation" in t) or ("Independent" in t) or ("Paired" in t)
            self.lbl_tails.setVisible(show_tails)
            self.p_tails.setVisible(show_tails)

            if is_mediation:
                self.lbl_mediation_note.setVisible(True)
                return

            # Effect-size range always follows the selected test (also in sensitivity mode, where the box is hidden), so a value
            # left over from another test family (e.g. an odds ratio of 2.0 -> Pearson r) is never silently clamped and used.
            es_min  = cfg.get("es_min",  0.01)
            es_max  = cfg.get("es_max",  5.0)
            es_val  = cfg.get("es_val",  0.30)
            _es_old = self.p_es.value()
            _test_changed = getattr(self, '_pwr_last_test', None) != t
            self._pwr_last_test = t
            self.p_es.setRange(es_min, es_max)
            if _test_changed or not (es_min <= _es_old <= es_max):
                self.p_es.setValue(es_val)
            # Effect size — always shown unless sensitivity (ES is the output)
            if not is_sensitivity:
                es_lbl = cfg.get("es_label", "Effect Size:")
                es_hint = cfg.get("es_hint", "")
                es_step = cfg.get("es_step", 0.05)
                self.lbl_es.setText(es_lbl)
                self.p_es.setSingleStep(es_step)
                self.lbl_es_conv.setText(es_hint)
                self.lbl_es.setVisible(True)
                self.p_es.setVisible(True)
                self.lbl_es_conv.setVisible(True)

            # Power — shown unless post-hoc (power is the output)
            if not is_posthoc:
                self.lbl_pwr.setVisible(True)
                self.p_pwr.setVisible(True)

            # Known N — shown for post-hoc and sensitivity
            if is_posthoc or is_sensitivity:
                self.lbl_n_given.setVisible(True)
                self.p_n_given.setVisible(True)

            # Groups / DF / predictors
            grp_cfg = cfg.get("groups_label")
            if grp_cfg and not is_twoway and not is_logistic:
                self.lbl_groups.setText(grp_cfg)
                if cfg.get("groups_val") is not None:
                    self.p_groups.setValue(cfg["groups_val"])
                self.lbl_groups.setVisible(True)
                self.p_groups.setVisible(True)

            # Interaction regression: also show total predictors
            if is_interaction:
                self.lbl_total_preds.setVisible(True)
                self.p_total_preds.setVisible(True)

            # Two-way ANOVA specific
            if is_twoway:
                self.lbl_factor_a.setVisible(True); self.p_factor_a.setVisible(True)
                self.lbl_factor_b.setVisible(True); self.p_factor_b.setVisible(True)
                self.lbl_twoway_effect.setVisible(True); self.p_twoway_effect.setVisible(True)

            # Logistic specific
            if is_logistic:
                self.lbl_logistic_p0.setVisible(True); self.p_logistic_p0.setVisible(True)
                self.lbl_logistic_r2.setVisible(True); self.p_logistic_r2.setVisible(True)

        # FIX: QButtonGroup signal for radio buttons
        def _update_test_explain():
            update_power_inputs()
            btn = self.p_test.checkedButton()
            if btn and hasattr(self, 'lbl_test_explain'):
                key = btn.property('pwr_key') or ''
                # Find tip from _test_labels dict built during init
                tip = btn.toolTip()
                self.lbl_test_explain.setText(tip)
        self.p_test.buttonClicked.connect(lambda _: _update_test_explain())
        self.p_mode.buttonClicked.connect(lambda _: update_power_inputs())
        update_power_inputs()   # initial state

        power_reference_html = (
            "<b>Alpha (α):</b> False-positive rate. Standard = .05<br>"
            "<b>Power (1−β):</b> Probability of detecting a real effect. Standard = .80<br><br>"
            "<b>Effect Size Conventions (Cohen, 1988):</b><br>"
            "• T-tests — <i>d:</i> .20 / .50 / .80<br>"
            "• ANOVA — <i>f:</i> .10 / .25 / .40<br>"
            "• Regression — <i>f²:</i> .02 / .15 / .35<br>"
            "• Correlation — <i>r:</i> .10 / .30 / .50<br>"
            "• Chi-Square — <i>w:</i> .10 / .30 / .50<br>"
            "<small>(Small / Medium / Large)</small><br><br>"
            "<b>Two-Way ANOVA:</b> Power each effect separately — main effects and interaction "
            "typically require different Ns.<br><br>"
            "<b>Logistic OR→f conversion:</b> Use Peduzzi et al. (1996) rule: minimum 10 events "
            "per predictor variable.<br><br>"
            "<b>Tip:</b> The power curve graph shows where your effect falls on a "
            "Small/Medium/Large ruler."
        )
        tab, self.power_tabs = self.create_split_module(
            cw, bank=self.build_reference_panel("📏 Power Reference", power_reference_html)
        )
        self.tabs.addWidget(tab)

        # Force an immediate layout pass so all dynamically-shown widgets are
        # positioned correctly before the user first clicks the Power tab.
        # Without this, widgets added to QHBoxLayout rows inside a scroll area
        # may not render until the tab is activated for the first time.
        cw.show()
        cw.updateGeometry()
        update_power_inputs()   # re-run after widget is parented to ensure visibility flags stick

    def _btn_row(self, *btns):
        """Helper: returns a QHBoxLayout with buttons left-aligned."""
        row = QHBoxLayout()
        for b in btns:
            row.addWidget(b)
        row.addStretch()
        return row

    def run_power(self):
        self._lock_run_btn('_btn_run_power', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_power', '▶  Calculate Power'))
        # Power analysis does not require a loaded dataset (pure calculation)
        # but we still add the guard for consistency with all other run_* functions
        # (some power tests use N-from-data mode in future extensions)
        # Load power classes lazily (deferred from module level to preserve fast startup)
        if not _lazy_load_power():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for power analysis.\n"
                "Install with: pip install statsmodels")
            return
        try:
            from scipy.optimize import brentq
            # FIX: read from QButtonGroup
            _tb = self.p_test.checkedButton()
            _mb = self.p_mode.checkedButton()
            t    = _tb.property('pwr_key') if _tb else self._pwr_test_keys[0]
            mode = _mb.text() if _mb else 'A Priori'
            a = self.p_alp.value()
            timestamp = datetime.now().strftime("%H:%M:%S")

            # --- Mediation: no closed-form power; show guidance only, no graph ---
            if "Mediation" in t:
                out = self.get_apa_css() + self.apa_banner() + "<h2>Mediation Power</h2>"
                out += (
                    "<div style='background:#FFFBEB; border-left:4px solid #D97706; padding:10px 14px; "
                    "margin:10px 0; font-size:13.5px; color:#78350F;'>"
                    "⚠ <b>This calculator does not compute mediation power.</b> The indirect effect (a×b) "
                    "depends jointly on two regression paths and has no simple closed-form power formula — "
                    "an honest estimate requires Monte Carlo simulation (repeatedly simulating data and running "
                    "the bootstrap mediation test), which is not implemented here. "
                    "As a starting heuristic, bootstrapped mediation analyses are commonly recommended to have "
                    "N ≥ 100 (Fritz &amp; MacKinnon, 2007). Please double-check the power of your specific <i>a</i> "
                    "and <i>b</i> paths individually — run each as its own Correlation or Regression power analysis "
                    "above — rather than relying on a single N for the whole mediation model.</div>"
                )
                tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
                self.power_tabs.addTab(tv, f"Power Calculation ({timestamp})")
                self.power_tabs.setCurrentIndex(self.power_tabs.count() - 1)
                return

            es = self.p_es.value()
            p = self.p_pwr.value()
            n_given = self.p_n_given.value()

            def get_power(N, effect_size, pwr_val_unused=None):
                """Returns achieved power for a given N and effect size. The single
                source of truth that get_size_for_power / get_power_for_n /
                get_min_es_for_n all invert via root-finding, so each test family's
                statistical logic lives in exactly one place."""
                if N is None or N <= 1 or np.isnan(N):
                    return np.nan
                if "Independent" in t:
                    # equal groups of N/2: delta = d * sqrt(N/4), df = N - 2
                    if N <= 2: return np.nan
                    return _t_power(effect_size * np.sqrt(N / 4.0), N - 2, a, self.p_tails.currentIndex() == 0)
                elif "Paired" in t:
                    # delta = dz * sqrt(N), df = N - 1
                    return _t_power(effect_size * np.sqrt(N), N - 1, a, self.p_tails.currentIndex() == 0)
                elif "ANOVA" in t and "One-Way" in t:
                    g = max(1, self.p_groups.value())
                    return FTestAnovaPower().power(effect_size=effect_size, nobs=N, alpha=a, k_groups=g)
                elif "Two-Way" in t:
                    la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                    total_cells = la * lb
                    eff = self.p_twoway_effect.currentText()
                    df_num = (la - 1) if "Factor A" in eff else (lb - 1) if "Factor B" in eff else (la - 1) * (lb - 1)
                    df_denom = N - total_cells
                    if df_denom <= 0:
                        return np.nan
                    nc = (effect_size**2) * N
                    fcrit = stats.f.ppf(1 - a, df_num, df_denom)
                    return 1 - stats.ncf.cdf(fcrit, df_num, df_denom, nc)
                elif "Omnibus" in t:
                    u = max(1, self.p_groups.value())
                    v = N - u - 1
                    if v <= 0: return np.nan
                    nc = effect_size * N
                    fcrit = stats.f.ppf(1 - a, u, v)
                    return 1 - stats.ncf.cdf(fcrit, u, v, nc)
                elif "Interaction" in t:
                    u_tested = self.p_groups.value()
                    u_total = self.p_total_preds.value()
                    df_num = u_tested if u_tested > 0 else u_total
                    v = N - u_total - 1
                    if v <= 0: return np.nan
                    nc = effect_size * N
                    fcrit = stats.f.ppf(1 - a, df_num, v)
                    return 1 - stats.ncf.cdf(fcrit, df_num, v, nc)
                elif "Logistic" in t:
                    p0 = self.p_logistic_p0.value()
                    r2_other = self.p_logistic_r2.value()
                    OR = effect_size   # for logistic, ES spinbox holds the odds ratio
                    if OR <= 0: return np.nan
                    beta = abs(np.log(OR))   # an OR below 1 is as detectable as its reciprocal
                    z_alpha = stats.norm.ppf(1 - a/2)
                    inner = N * p0 * (1 - p0) * (beta**2) * (1 - r2_other)
                    if inner < 0: return np.nan
                    z_stat = np.sqrt(inner) - z_alpha
                    return stats.norm.cdf(z_stat)
                elif "Correlation" in t:
                    # Exact power for a bivariate-normal sample (G*Power "Correlation: Bivariate normal model", exact distribution of r)
                    two_tailed = self.p_tails.currentIndex() == 0
                    return _corr_power_exact(abs(effect_size), N, a, two_tailed)
                elif "Chi-Square" in t:
                    # FIX: use df from groups spinbox (df = n_bins - 1, so n_bins = df + 1)
                    df_chi = max(1, self.p_groups.value())
                    return GofChisquarePower().power(effect_size=effect_size, nobs=N, alpha=a, n_bins=df_chi + 1)
                return np.nan

            def get_size_for_power(pwr_val, effect_size=None):
                """A priori: solve for N given a target power and effect size."""
                es_use = effect_size if effect_size is not None else es
                if "Logistic" in t:
                    p0 = self.p_logistic_p0.value()
                    r2_other = self.p_logistic_r2.value()
                    OR = es_use   # ES spinbox holds the odds ratio for logistic
                    if OR <= 0 or abs(np.log(OR)) < 1e-12: return np.nan
                    beta = np.log(OR)
                    z_alpha = stats.norm.ppf(1 - a/2)
                    z_power = stats.norm.ppf(pwr_val)
                    n_req = ((z_alpha + z_power)**2) / (p0 * (1 - p0) * beta**2) / max(1e-9, (1 - r2_other))
                    return np.ceil(n_req)
                if "Independent" in t or "Paired" in t:
                    # smallest N (Independent: per-group n, total = 2n) whose power reaches the target
                    two = self.p_tails.currentIndex() == 0
                    if abs(es_use) < 1e-12: return np.nan
                    if "Independent" in t:
                        pw = lambda n: _t_power(es_use * np.sqrt(n / 2.0), 2 * n - 2, a, two)
                        n_lo = 2
                    else:
                        pw = lambda n: _t_power(es_use * np.sqrt(n), n - 1, a, two)
                        n_lo = 2
                    if pw(n_lo) >= pwr_val: return float(n_lo * (2 if "Independent" in t else 1))
                    n_hi = n_lo
                    while pw(n_hi) < pwr_val:
                        n_hi *= 2
                        if n_hi > 1e8: return np.nan
                    while n_hi - n_lo > 1:
                        mid = (n_lo + n_hi) // 2
                        if pw(mid) >= pwr_val: n_hi = mid
                        else: n_lo = mid
                    return float(n_hi * (2 if "Independent" in t else 1))
                elif "ANOVA" in t and "One-Way" in t:
                    g = max(1, self.p_groups.value())
                    # statsmodels' nobs is the TOTAL sample size (df2 = nobs - k); round up to a balanced design (multiple of k)
                    _n_tot = FTestAnovaPower().solve_power(effect_size=es_use, alpha=a, power=pwr_val, k_groups=g)
                    return float(np.ceil(np.ceil(_n_tot) / g) * g)
                elif "Two-Way" in t:
                    la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                    total_cells = la * lb
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    lo = total_cells + 2
                    if objective(lo) >= 0: return lo
                    try:
                        return np.ceil(brentq(objective, lo, 200000))
                    except Exception:
                        return np.nan
                elif "Omnibus" in t:
                    u = max(1, self.p_groups.value())
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    if objective(u + 2) >= 0: return u + 2
                    try:
                        return np.ceil(brentq(objective, u + 2, 200000))
                    except Exception:
                        return np.nan
                elif "Interaction" in t:
                    u_total = self.p_total_preds.value()
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    if objective(u_total + 2) >= 0: return u_total + 2
                    try:
                        return np.ceil(brentq(objective, u_total + 2, 200000))
                    except Exception:
                        return np.nan
                elif "Correlation" in t:
                    # smallest integer N whose EXACT power reaches the target (start from the Fisher-z estimate, then adjust)
                    two_tailed = self.p_tails.currentIndex() == 0
                    tails = 2 if two_tailed else 1
                    if not (0 < abs(es_use) < 1): return np.nan
                    n0 = int(np.ceil(((stats.norm.ppf(1 - a / tails) + stats.norm.ppf(pwr_val)) / np.arctanh(abs(es_use))) ** 2 + 3))
                    n = max(5, n0)
                    while n < 100000 and _corr_power_exact(abs(es_use), n, a, two_tailed) < pwr_val:
                        n += 1
                    while n > 5 and _corr_power_exact(abs(es_use), n - 1, a, two_tailed) >= pwr_val:
                        n -= 1
                    return float(n)
                elif "Chi-Square" in t:
                    df_chi = max(1, self.p_groups.value())
                    return np.ceil(GofChisquarePower().solve_power(effect_size=es_use, alpha=a, power=pwr_val, n_bins=df_chi + 1))
                return np.nan

            def get_min_es_for_n(N, pwr_val):
                """Sensitivity: the smallest effect size whose power at the fixed N reaches the target. Power is monotone in the
                effect size, so the root is bracketed on a fine grid (non-finite evaluations are skipped, never treated as 0 or 1)
                and then refined with Brent's method. For logistic regression the effect size is an odds ratio > 1."""
                if "Logistic" in t:
                    grid = np.exp(np.linspace(np.log(1.0001), np.log(100.0), 400))
                elif "Correlation" in t:
                    grid = np.linspace(1e-4, 0.9999, 400)
                else:
                    grid = np.exp(np.linspace(np.log(1e-4), np.log(10.0), 400))
                def pw(es_):
                    try:
                        v = get_power(N, float(es_))
                        return float(v) if v is not None and np.isfinite(v) else np.nan
                    except Exception:
                        return np.nan
                vals = np.array([pw(g) for g in grid])
                ok = np.isfinite(vals)
                hit = np.nonzero(ok & (vals >= pwr_val))[0]
                if len(hit) == 0:
                    return np.nan                 # even a very large effect cannot reach this power at this N
                j = int(hit[0])
                if j == 0:
                    return float(grid[0])
                below = np.nonzero(ok[:j] & (vals[:j] < pwr_val))[0]
                if len(below) == 0:
                    return float(grid[j])
                lo, hi = float(grid[below[-1]]), float(grid[j])
                try:
                    return brentq(lambda e: pw(e) - pwr_val, lo, hi, xtol=1e-10)
                except Exception:
                    return hi

            # ── G*Power-style results table helper ────────────────────────────
            def _nc_param(N, effect_size):
                """Noncentrality parameter λ (or δ for t-tests) — G*Power reports this."""
                if N is None or np.isnan(N): return np.nan
                if "Independent" in t:
                    # δ = d * sqrt(N/4)  for equal-n design
                    return effect_size * np.sqrt(N / 4)
                elif "Paired" in t:
                    return effect_size * np.sqrt(N)
                elif "One-Way" in t or "Two-Way" in t:
                    return effect_size**2 * N
                elif "Omnibus" in t or "Interaction" in t:
                    return effect_size * N
                elif "Correlation" in t:
                    return np.arctanh(effect_size) * np.sqrt(N - 3)
                elif "Chi-Square" in t:
                    return effect_size**2 * N
                elif "Logistic" in t:
                    if effect_size <= 0: return np.nan
                    p0 = self.p_logistic_p0.value(); r2o = self.p_logistic_r2.value()
                    return float(np.sqrt(max(0.0, N * p0 * (1 - p0) * np.log(effect_size) ** 2 * (1 - r2o))))
                return np.nan

            def _critical_val(N, effect_size):
                """Critical test statistic threshold — matches G*Power 'Critical t / F / χ²' output."""
                try:
                    if "Independent" in t:
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 2
                        return stats.t.ppf(1 - a / tails_t, df) if df > 0 else np.nan
                    elif "Paired" in t:
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 1
                        return stats.t.ppf(1 - a / tails_t, df) if df > 0 else np.nan
                    elif "One-Way" in t:
                        g = max(2, self.p_groups.value())
                        df1, df2 = g - 1, N - g
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Omnibus" in t:
                        u = max(1, self.p_groups.value())
                        df1, df2 = u, N - u - 1
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Two-Way" in t:
                        la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                        eff = self.p_twoway_effect.currentText()
                        df1 = (la - 1) if "Factor A" in eff else (lb - 1) if "Factor B" in eff else (la - 1) * (lb - 1)
                        df2 = N - la * lb
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Interaction" in t:
                        u_test = self.p_groups.value() or self.p_total_preds.value()
                        df2 = N - self.p_total_preds.value() - 1
                        return stats.f.ppf(1 - a, u_test, df2) if df2 > 0 else np.nan
                    elif "Correlation" in t:
                        # critical |r| of the exact test (G*Power reports the critical r)
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 2
                        if df <= 0: return np.nan
                        tc = stats.t.ppf(1 - a / tails_t, df)
                        return tc / np.sqrt(tc ** 2 + df)
                    elif "Logistic" in t:
                        return stats.norm.ppf(1 - a / 2)
                    elif "Chi-Square" in t:
                        df = max(1, self.p_groups.value())
                        return stats.chi2.ppf(1 - a, df)
                except Exception:
                    pass
                return np.nan

            def _df_string(N, effect_size):
                """Degrees of freedom string for the G*Power table."""
                try:
                    if "Independent" in t:   return f"df = {int(N) - 2}"
                    elif "Paired" in t:       return f"df = {int(N) - 1}"
                    elif "One-Way" in t:
                        g = max(2, self.p_groups.value())
                        return f"df₁ = {g-1}, df₂ = {int(N)-g}"
                    elif "Two-Way" in t:
                        la, lb = max(2,self.p_factor_a.value()), max(2,self.p_factor_b.value())
                        eff = self.p_twoway_effect.currentText()
                        df1 = (la-1) if "Factor A" in eff else (lb-1) if "Factor B" in eff else (la-1)*(lb-1)
                        df2 = int(N) - la*lb
                        return f"df₁ = {df1}, df₂ = {df2}"
                    elif "Omnibus" in t:
                        u = max(1, self.p_groups.value())
                        return f"df₁ = {u}, df₂ = {int(N)-u-1}"
                    elif "Interaction" in t:
                        u_test = self.p_groups.value(); u_tot = self.p_total_preds.value()
                        return f"df₁ = {u_test}, df₂ = {int(N)-u_tot-1}"
                    elif "Correlation" in t:  return f"df = {int(N) - 2}"
                    elif "Chi-Square" in t:   return f"df = {max(1,self.p_groups.value())}"
                except Exception:
                    pass
                return "—"

            # ── Convention lookup (for G*Power-style ES table) ─────────────────
            _gp_conv = {
                "Independent": ("Cohen's d",  0.20, 0.50, 0.80, "d = (M₁−M₂) / SD_pooled"),
                "Paired":      ("Cohen's d",  0.20, 0.50, 0.80, "d = M_diff / SD_diff"),
                "One-Way":     ("Cohen's f",  0.10, 0.25, 0.40, "f = σ_means / σ_within"),
                "Two-Way":     ("Cohen's f",  0.10, 0.25, 0.40, "f = σ_means / σ_within"),
                "Omnibus":     ("Cohen's f²", 0.02, 0.15, 0.35, "f² = R² / (1 − R²)"),
                "Interaction": ("Cohen's f²", 0.02, 0.15, 0.35, "f² = ΔR² / (1 − R²_full)"),
                "Logistic":    ("Odds Ratio",  None, None, None, "OR = exp(β); enter per 1-SD change"),
                "Correlation": ("Pearson r",  0.10, 0.30, 0.50, "Fisher's Z transform: Z' = arctanh(r)"),
                "Chi-Square":  ("Cohen's w",  0.10, 0.30, 0.50, "w = √Σ[(p_obs−p_exp)²/p_exp]"),
            }
            conv_label, conv_sm, conv_md, conv_lg, conv_formula = ("", None, None, None, "")
            for key, val in _gp_conv.items():
                if key in t:
                    conv_label, conv_sm, conv_md, conv_lg, conv_formula = val
                    break

            out = self.get_apa_css() + self.apa_banner() + (
                f"<h2>Power Analysis — {t.split('(')[0].strip()}</h2>"
                f"<p style='color:#6B7280; font-size:13px; margin-top:0;'>"
                f"Analysis mode: <b>{mode.split('—')[0].strip()}</b> &nbsp;|&nbsp; "
                f"α = {a} &nbsp;|&nbsp; Tails: {self.p_tails.currentText().split('(')[0].strip() if hasattr(self,'p_tails') and self.lbl_tails.isVisible() else 'N/A'}"
                f"</p>"
            )

            graph_x_var = "n"
            es_class = ""          # Cohen category of the effect size (defined only for families with conventions)
            n_for_plot, p_for_plot = None, None
            mde = np.nan  # initialise so sensitivity mode can reference it later

            # ── Mode-specific computation & G*Power-style results block ──────────
            if mode.startswith("A Priori"):
                n = get_size_for_power(p)
                if pd.isna(n) or np.isnan(n):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — effect size or design is out of computable range. Check that the selected effect size and design parameters are within the supported range.</p>"
                else:
                    n_int = int(n)
                    achieved_chk = get_power(n_int, es)
                    nc  = _nc_param(n_int, es)
                    crit = _critical_val(n_int, es)
                    dfs  = _df_string(n_int, es)
                    beta = 1.0 - p

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>Effect size ({conv_label or 'ES'})</td><td><b>{es:.4f}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Power (1−β err prob)</td><td><b>{p:.4f}</b></td></tr>"
                    )
                    if "ANOVA" in t and "One-Way" in t:
                        out += f"<tr><td>Number of groups</td><td><b>{self.p_groups.value()}</b></td></tr>"
                    if "Two-Way" in t:
                        out += (f"<tr><td>Factor A levels</td><td><b>{self.p_factor_a.value()}</b></td></tr>"
                                f"<tr><td>Factor B levels</td><td><b>{self.p_factor_b.value()}</b></td></tr>")
                    if "Omnibus" in t or "Interaction" in t:
                        out += f"<tr><td>Predictors (total)</td><td><b>{self.p_total_preds.value()}</b></td></tr>"

                    out += (
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>Total sample size (N)</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:#334155;'>{n_int}</td></tr>"
                        f"<tr><td>Actual achieved power</td><td><b>{achieved_chk:.4f}</b></td></tr>"
                        f"<tr><td>β err prob</td><td><b>{beta:.4f}</b></td></tr>"
                        "</table></div>"
                    )
                    n_for_plot, p_for_plot = n_int, p

            elif mode.startswith("Post-Hoc"):
                achieved = get_power(n_given, es)
                if pd.isna(achieved) or np.isnan(achieved):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — N too small for this design.</p>"
                else:
                    nc   = _nc_param(n_given, es)
                    crit = _critical_val(n_given, es)
                    dfs  = _df_string(n_given, es)
                    beta = 1.0 - achieved
                    color_pow = "#334155" if achieved >= 0.80 else "#C89A4A" if achieved >= 0.50 else "#B85450"
                    pwr_verdict = ("Adequate" if achieved >= 0.80
                                   else "Marginal" if achieved >= 0.60
                                   else "Underpowered")

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>Effect size ({conv_label or 'ES'})</td><td><b>{es:.4f}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Total sample size (N)</td><td><b>{n_given}</b></td></tr>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>Power (1−β err prob)</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:{color_pow};'>"
                        f"{achieved:.4f} &nbsp; {pwr_verdict}</td></tr>"
                        f"<tr><td>β err prob</td><td><b>{beta:.4f}</b></td></tr>"
                        "</table></div>"
                    )
                    if achieved < 0.80:
                        n_needed = get_size_for_power(0.80, es)
                        extra = ""
                        if not np.isnan(n_needed):
                            extra = (f" To reach 80% power with this effect size, you would need "
                                     f"<b>N = {int(n_needed)}</b> (an additional {max(0, int(n_needed) - n_given)} participants).")
                        out += (
                            "<div style='background:#FDF4F4;border-left:2px solid #B85450;padding:10px 14px;"
                            "margin:10px 0;font-size:13px;color:#7F1D1D;'>"
                            f"⚠ <b>Underpowered study.</b> Achieved power ({achieved:.3f}) is below the conventional "
                            f"0.80 threshold (Cohen, 1988). A true effect of {conv_label} = {es:.2f} had a "
                            f"{beta*100:.1f}% chance of going undetected (Type II error) in this study.{extra}</div>"
                        )
                    n_for_plot, p_for_plot = n_given, achieved

            else:  # Sensitivity
                mde = get_min_es_for_n(n_given, p)
                if pd.isna(mde) or np.isnan(mde):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — no detectable effect size found in range.</p>"
                else:
                    nc   = _nc_param(n_given, mde)
                    crit = _critical_val(n_given, mde)
                    dfs  = _df_string(n_given, mde)
                    # Classify MDE against conventions
                    if conv_sm is not None:
                        mde_class = (f"&lt; Small ({conv_sm})" if mde < conv_sm
                                     else f"Small–Medium" if mde < conv_md
                                     else f"Medium–Large" if mde < conv_lg
                                     else f"&gt; Large ({conv_lg})")
                    else:
                        mde_class = "—"

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Power (1−β err prob)</td><td><b>{p:.4f}</b></td></tr>"
                        f"<tr><td>Total sample size (N)</td><td><b>{n_given}</b></td></tr>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>"
                        f"Minimum detectable effect ({conv_label or 'ES'})</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:#334155;'>{mde:.4f}</td></tr>"
                        f"<tr><td>Effect size classification</td><td><b>{mde_class}</b></td></tr>"
                        "</table></div>"
                    )
                    if conv_sm is not None and mde > conv_md:
                        out += (
                            "<div style='background:#FDF4F4;border-left:2px solid #B85450;padding:10px 14px;"
                            "margin:10px 0;font-size:13px;color:#7F1D1D;'>"
                            f"⚠ <b>Limited sensitivity.</b> With N = {n_given}, you can only detect effects of "
                            f"{conv_label} ≥ {mde:.3f} (medium–large or larger) at {p*100:.0f}% power. "
                            f"Smaller effects — which are common in psychological research — would likely go undetected. "
                            f"Consider increasing your sample size.</div>"
                        )
                    n_for_plot = n_given
                    graph_x_var = "es"

            # ── Effect size convention table (G*Power Appendix style) ──────────
            if conv_sm is not None:
                # Determine where user's ES falls
                es_ref = es if not mode.startswith("Sensitivity") else (mde if not np.isnan(mde) else es)
                es_class = ("Small" if es_ref < conv_md else "Medium" if es_ref < conv_lg else "Large")
                highlight = {"Small": conv_sm, "Medium": conv_md, "Large": conv_lg}[es_class]
                out += (
                    "<h3 style='margin-top:18px;'>Effect Size Conventions — Cohen (1988)</h3>"
                    "<table class='apa' style='width:auto;'>"
                    "<tr><th>Label</th><th>{conv}</th><th>Context</th></tr>"
                    "<tr{hl_s}><td>Small</td><td>{sm}</td><td>Detectable only with large N</td></tr>"
                    "<tr{hl_m}><td>Medium</td><td>{md}</td><td>Visible to a careful observer</td></tr>"
                    "<tr{hl_l}><td>Large</td><td>{lg}</td><td>Obvious to a naked eye</td></tr>"
                    "</table>"
                    "<p style='font-size:12px;color:#6B7280;margin:4px 0;'>"
                    f"<i>Formula: {conv_formula}</i></p>"
                ).format(
                    conv=conv_label,
                    sm=conv_sm, md=conv_md, lg=conv_lg,
                    hl_s=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Small" else "",
                    hl_m=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Medium" else "",
                    hl_l=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Large" else "",
                )

            # ── APA-style write-up ─────────────────────────────────────────────
            apa_txt = ""
            if mode.startswith("A Priori") and not np.isnan(n_for_plot or np.nan):
                tails_lbl = "two-tailed" if (hasattr(self,'p_tails') and self.lbl_tails.isVisible()
                                              and self.p_tails.currentIndex() == 0) else "one-tailed"
                apa_txt = (
                    f"A priori power analysis (G*Power; Faul et al., 2007) indicated that to detect a "
                    f"{(es_class.lower() + ' ') if es_class else ''}effect ({conv_label} = {es:.2f}) with {p*100:.0f}% power "
                    f"using a {tails_lbl} {t.split('(')[0].strip()} at α = {a}, a total sample size of "
                    f"<b>N = {int(n_for_plot)}</b> was required."
                )
            elif mode.startswith("Post-Hoc") and not np.isnan(p_for_plot or np.nan):
                apa_txt = (
                    f"A post-hoc power analysis indicated that with N = {n_given} and an assumed "
                    f"effect size of {conv_label} = {es:.2f} at α = {a}, the study achieved a power of "
                    f"<b>1−β = {p_for_plot:.3f}</b> for a {t.split('(')[0].strip()}."
                )
            elif mode.startswith("Sensitivity") and not np.isnan(mde):
                apa_txt = (
                    f"A sensitivity analysis indicated that with N = {n_given} and {p*100:.0f}% power "
                    f"at α = {a}, the minimum detectable effect size was "
                    f"<b>{conv_label} = {mde:.3f}</b> for a {t.split('(')[0].strip()}."
                )
            if apa_txt:
                out += (
                    "<div style='background:#EFF3F8;border-left:2px solid #334155;padding:10px 14px;"
                    "margin:14px 0;font-size:13px;'>"
                    "<b>✏ APA 7th Edition Write-Up:</b><br>"
                    f"<i>{apa_txt}</i>"
                    "<br><br><span style='color:#6B7280;font-size:11.5px;'>"
                    "Reference: Faul, F., Erdfelder, E., Lang, A.-G., &amp; Buchner, A. (2007). "
                    "G*Power 3: A flexible statistical power analysis program for the social, "
                    "behavioral, and biomedical sciences. <i>Behavior Research Methods, 39</i>, 175–191.</span>"
                    "</div>"
                )

            # ── Legend / interpretation panel ─────────────────────────────────
            out += (
                "<div class='interpret'><i>Note.</i> <b>Key Definitions (G*Power / Cohen, 1988):</b><br>"
                "<b>α (alpha):</b> Probability of a false positive (Type I error). Convention: α = .05.<br>"
                "<b>β (beta):</b> Probability of a false negative (Type II error). Convention: β = .20 → Power = .80.<br>"
                "<b>Power (1−β):</b> Probability of correctly rejecting a false H₀. Cohen's (1988) convention: ≥ .80.<br>"
                "<b>Noncentrality parameter (λ/δ):</b> How far the true distribution is from H₀; larger = easier to detect.<br>"
                "<b>Critical value:</b> The threshold the test statistic must exceed to reject H₀ at the chosen α.<br>"
                "</div>"
            )

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.power_tabs.addTab(tv, f"Power Calculation ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                # ── G*Power-style dual-panel chart ────────────────────────────────
                # Top panel  : Power curve (main analysis)
                # Bottom panel: Effect-size comparison bar chart showing where the
                #               user's effect falls relative to Small/Medium/Large
                # conventions for this test family. This makes the result visually
                # self-explanatory without the user needing to look anything up.

                is_dark = self.is_dark_mode
                bg_fig  = '#1F2937' if is_dark else '#FFFFFF'
                bg_ax   = '#374151' if is_dark else '#F9FAFB'
                fg      = '#E5E7EB' if is_dark else '#111827'
                grid_c  = '#4B5563' if is_dark else '#D1D5DB'
                curve_c = '#334155' if is_dark else '#334155'
                mark_c  = '#F87171' if is_dark else '#B85450'
                fill_c  = '#334155' if is_dark else '#EFF3F8'
                thresh_c= '#34D399' if is_dark else '#059669'
                warn_c  = '#FBBF24' if is_dark else '#D97706'

                # Effect-size convention lookup for the bottom panel
                _conv_map = {
                    "Independent": ("Cohen's d", 0.20, 0.50, 0.80),
                    "Paired":      ("Cohen's d", 0.20, 0.50, 0.80),
                    "One-Way":     ("Cohen's f", 0.10, 0.25, 0.40),
                    "Two-Way":     ("Cohen's f", 0.10, 0.25, 0.40),
                    "Omnibus":     ("Cohen's f²", 0.02, 0.15, 0.35),
                    "Interaction": ("Cohen's f²", 0.02, 0.15, 0.35),
                    "Logistic":    ("Odds Ratio", None, None, None),
                    "Correlation": ("Pearson r", 0.10, 0.30, 0.50),
                    "Chi-Square":  ("Cohen's w", 0.10, 0.30, 0.50),
                }
                conv_label, conv_sm, conv_md, conv_lg = ("", None, None, None)
                for key, val in _conv_map.items():
                    if key in t:
                        conv_label, conv_sm, conv_md, conv_lg = val
                        break

                show_conv = (conv_sm is not None) and (graph_x_var == "n") and not mode.startswith("Sensitivity")
                n_rows = 2 if show_conv else 1
                fig = Figure(figsize=(8, 9 if show_conv else 5.5))
                fig.patch.set_facecolor(bg_fig)

                ax = fig.add_subplot(n_rows, 1, 1)
                ax.set_facecolor(bg_ax)
                for spine in ax.spines.values():
                    spine.set_edgecolor(grid_c)
                ax.tick_params(colors=fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)

                if graph_x_var == "n":
                    # ── Top panel: Power vs. N ─────────────────────────────────
                    powers_range = np.linspace(0.10, 0.995, 80)
                    sizes = [get_size_for_power(p_val) for p_val in powers_range]
                    valid_idx = [i for i, s in enumerate(sizes) if not (s is None or np.isnan(s))]
                    if valid_idx:
                        # Plot the ACHIEVED power at integer sample sizes (not the target power against a rounded-up N, which
                        # draws a staircase at small N): same N range, y = power(N, effect size).
                        _n_lo = max(3, int(np.floor(min(sizes[i] for i in valid_idx))))
                        _n_hi = int(np.ceil(max(sizes[i] for i in valid_idx)))
                        _grid = np.unique(np.round(np.linspace(_n_lo, _n_hi, 80)).astype(int))
                        _pw = [get_power(int(_n), es) for _n in _grid]
                        _ok = [k for k, v in enumerate(_pw) if v is not None and np.isfinite(v)]
                        xs = [float(_grid[k]) for k in _ok]
                        ys = [float(_pw[k]) for k in _ok]
                        ax.plot(xs, ys, color=curve_c, linewidth=2.5, zorder=3, label="Power curve")
                        # Shade the "acceptable power" zone (≥ 0.80)
                        xs_arr = np.array(xs); ys_arr = np.array(ys)
                        mask = ys_arr >= 0.80
                        if mask.any():
                            ax.fill_between(xs_arr, 0.80, ys_arr, where=mask,
                                            color=thresh_c, alpha=0.12, zorder=1, label="Power ≥ 0.80 zone")

                    # 0.80 reference line
                    ax.axhline(0.80, color=thresh_c, linewidth=1.5, linestyle='--', zorder=2, label="Power = 0.80 (conventional)")
                    # 0.50 reference line (minimum meaningful)
                    ax.axhline(0.50, color=warn_c, linewidth=1.0, linestyle=':', zorder=2, label="Power = 0.50")

                    # Mark the user's result with crosshairs + annotation bubble
                    if n_for_plot is not None and not (pd.isna(n_for_plot) or np.isnan(n_for_plot)) and p_for_plot is not None:
                        pf = float(p_for_plot); nf = float(n_for_plot)
                        ax.axvline(nf, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.axhline(pf, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.scatter([nf], [pf], color=mark_c, s=120, zorder=6, edgecolors='white', linewidths=1.5)
                        pwr_label = f"N = {int(nf)}, Power = {pf:.3f}"
                        # FIX: place annotation below the point when power>0.85
                        # to prevent it from overlapping the chart title
                        _y_off = -0.12 if pf > 0.85 else 0.08
                        _x_off = nf * 1.10 if nf < max(xs) * 0.75 else nf * 0.60
                        ax.annotate(pwr_label, xy=(nf, pf),
                                    xytext=(_x_off, min(0.90, pf + _y_off)),
                                    fontsize=9, color=fg, fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.9),
                                    arrowprops=dict(arrowstyle='->', color=mark_c, lw=1.3))

                    ax.set_xlabel("Total Sample Size (N)", fontsize=11)
                    ax.set_ylabel("Statistical Power (1 – β)", fontsize=11)
                    ax.set_ylim(0, 1.05)
                    ax.set_xlim(left=0)

                else:
                    # ── Top panel: Power vs. Effect Size (sensitivity mode) ─────
                    es_range = np.linspace(1e-3, 1.6, 120)
                    pw_at_es = [get_power(n_for_plot, ev2) for ev2 in es_range]
                    valid_idx = [i for i, pw in enumerate(pw_at_es) if not (pw is None or np.isnan(pw))]
                    if valid_idx:
                        xs = [es_range[i] for i in valid_idx]; ys = [pw_at_es[i] for i in valid_idx]
                        ax.plot(xs, ys, color=curve_c, linewidth=2.5, zorder=3, label=f"Power at N = {int(n_for_plot)}")
                        xs_arr = np.array(xs); ys_arr = np.array(ys)
                        mask = ys_arr >= 0.80
                        if mask.any():
                            ax.fill_between(xs_arr, 0.80, ys_arr, where=mask,
                                            color=thresh_c, alpha=0.12, zorder=1)

                    ax.axhline(0.80, color=thresh_c, linewidth=1.5, linestyle='--', zorder=2, label="Power = 0.80")
                    ax.axhline(0.50, color=warn_c, linewidth=1.0, linestyle=':', zorder=2, label="Power = 0.50")

                    if not (pd.isna(mde) or np.isnan(mde)):
                        ax.axvline(mde, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.axhline(float(p), color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.scatter([mde], [p], color=mark_c, s=120, zorder=6, edgecolors='white', linewidths=1.5)
                        # FIX: single-line label; position below or above based on power level
                        _p_f = float(p)
                        _y2  = _p_f - 0.14 if _p_f > 0.75 else _p_f + 0.10
                        ax.annotate(f"MDE = {mde:.3f}, Power = {_p_f:.2f}", xy=(mde, _p_f),
                                    xytext=(mde + 0.06, min(0.88, _y2)),
                                    fontsize=9, color=fg, fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.9),
                                    arrowprops=dict(arrowstyle='->', color=mark_c, lw=1.3))

                    ax.set_xlabel(f"Effect Size ({conv_label or 'ES'})", fontsize=11)
                    ax.set_ylabel("Statistical Power (1 – β)", fontsize=11)
                    ax.set_ylim(0, 1.05); ax.set_xlim(left=0)

                mode_short = mode.split(':')[0].strip().replace('A Priori','A Priori').replace('Post-Hoc','Post-Hoc').replace('Sensitivity','Sensitivity')
                test_short = t.split('(')[0].strip()
                # FIX: use fig.suptitle (figure-level) with top padding to prevent overlap
                # ax.set_title is replaced by a tighter label that leaves room for the suptitle
                fig.suptitle(f"{mode_short} Power Analysis — {test_short}",
                             fontsize=11, fontweight='bold', color=fg,
                             y=0.995, va='top')
                ax.set_title("")   # clear any ax-level title to avoid double-rendering
                ax.grid(True, linestyle='--', alpha=0.4, color=grid_c)
                ax.legend(fontsize=9, facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg,
                          loc='lower right', framealpha=0.9)

                # ── Bottom panel: Effect size ruler ───────────────────────────
                if show_conv:
                    ax2 = fig.add_subplot(n_rows, 1, 2)
                    ax2.set_facecolor(bg_ax)
                    for spine in ax2.spines.values():
                        spine.set_edgecolor(grid_c)
                    ax2.tick_params(colors=fg)
                    ax2.xaxis.label.set_color(fg)
                    ax2.title.set_color(fg)

                    # Draw three colour bands: small / medium / large
                    ranges = [
                        (0,          conv_sm, '#93C5FD', 'Small'),
                        (conv_sm,    conv_md, '#6EE7B7', 'Medium'),
                        (conv_md,    conv_lg, '#FDE68A', 'Large'),
                        (conv_lg,    conv_lg * 1.6, '#FCA5A5', '> Large'),
                    ]
                    for lo, hi, colour, lbl in ranges:
                        ax2.barh(0, hi - lo, left=lo, height=0.55,
                                 color=colour, alpha=0.75, edgecolor='none')
                        mid = (lo + hi) / 2
                        ax2.text(mid, 0, lbl, ha='center', va='center',
                                 fontsize=10, fontweight='bold', color='#1F2937')

                    # User's effect size marker
                    user_es_val = es if not mode.startswith("Post-Hoc") else es
                    ax2.axvline(user_es_val, color=mark_c, linewidth=3, zorder=5)
                    ax2.annotate(f"Your ES\n{conv_label} = {user_es_val:.3f}",
                                 xy=(user_es_val, 0.28), fontsize=9.5, ha='center',
                                 color=fg, fontweight='bold',
                                 bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.95))

                    # Threshold tick marks
                    for val, lbl in [(conv_sm, f"Small\n{conv_sm}"), (conv_md, f"Med\n{conv_md}"), (conv_lg, f"Large\n{conv_lg}")]:
                        ax2.axvline(val, color=grid_c, linewidth=1.0, linestyle=':', zorder=3)
                        ax2.text(val, -0.38, lbl, ha='center', va='top', fontsize=8.5, color=fg)

                    ax2.set_xlim(0, conv_lg * 1.6)
                    ax2.set_ylim(-0.5, 0.5)
                    ax2.set_yticks([])
                    ax2.set_xlabel(f"Effect Size Ruler — {conv_label} (Cohen, 1988)", fontsize=10)
                    ax2.set_title("Where does your effect fall?", fontsize=10, fontweight='bold', color=fg)
                    ax2.grid(False)

                # FIX: rect=[left,bottom,right,top] reserves room for suptitle
                fig.tight_layout(pad=1.2, h_pad=2.0 if show_conv else 1.0,
                                 rect=[0, 0, 1, 0.96])
                chart = self.make_zoomable_chart(fig)
                self.power_tabs.addTab(chart, f"Power Curve ({timestamp})")
                
            self.power_tabs.setCurrentIndex(self.power_tabs.count() - 1)
        except Exception as e:
            self.power_tabs.addTab(_make_err_tab(e), "⚠ Error")

    # ======================================================================
    # MODULE 18: BAYESIAN ANALYSIS
    # Implements five journal-validated Bayesian methods:
    #   1. Bayesian t-test        — JZS BF10 (Rouder et al., 2009) via pingouin
    #   2. Bayesian correlation   — JZS BF10 (Ly et al., 2016) via pingouin
    #   3. Bayesian regression    — BIC bridge BF (Wagenmakers, 2007) via statsmodels
    #   4. Bayesian ANOVA         — BIC bridge BF (Rouder et al., 2012) via pingouin
    #   5. Bayesian mediation     — Bootstrap posterior HDI (Preacher & Hayes, 2008)
    # All BFs validated against JASP and BayesFactor R package.
    # ======================================================================
    def init_bayes_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(6)

        self.add_info_box(cl,
            "<b>Bayesian Analysis</b> — Reports BF<sub>10</sub> and BF<sub>01</sub>, the prior used, posterior estimates with "
            "95% credible intervals (CrI), and the frequentist statistics separately as a reference only "
            "(APA 7; van Doorn et al., 2021). Drag variables from the "
            "<b>Available Variables</b> panel on the left into the fields below. "
            "BF<sub>10</sub> &gt; 10 = strong evidence for H<sub>1</sub>; "
            "BF<sub>10</sub> &lt; 0.1 (BF<sub>01</sub> &gt; 10) = strong evidence for H<sub>0</sub>; "
            "0.33–3 = inconclusive (Jeffreys, 1961; Kass &amp; Raftery, 1995)."
        )

        # Analysis selector
        cl.addWidget(QLabel("Bayesian Analysis Type:"))
        self.bayes_type = QComboBox()
        self.bayes_type.addItems([
            "Bayesian Independent t-test (JZS BF₁₀)",
            "Bayesian Paired t-test (JZS BF₁₀)",
            "Bayesian Pearson Correlation (JZS BF₁₀)",
            "Bayesian Linear Regression (JZS BF₁₀)",
            "Bayesian One-Way ANOVA (JZS BF₁₀)",
            "Bayesian Mediation (Bootstrap Posterior)",
        ])
        cl.addWidget(self.bayes_type)

        # Variable fields — use setup_list_selection for drag-drop consistency
        # These are plain QListWidgets (not VariableBank source lists) so they
        # act as drop TARGETS, not sources. Sources are in build_bank_panel (left col).
        self.bayes_dv   = QListWidget(); self.bayes_dv.setMaximumHeight(52)
        self.bayes_dv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Dependent / Outcome Variable (Y):", self.bayes_dv, "Select DV", single=True)
        self.enable_drag_drop_target(self.bayes_dv)

        self.bayes_iv   = QListWidget(); self.bayes_iv.setMaximumHeight(52)
        self.bayes_iv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Independent / Group Variable (X or Grouping):", self.bayes_iv, "Select IV", single=True)
        self.enable_drag_drop_target(self.bayes_iv)

        self.bayes_covs = QListWidget(); self.bayes_covs.setMaximumHeight(72)
        self.bayes_covs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Additional Predictors (regression only):", self.bayes_covs, "Select Predictors")
        self.enable_drag_drop_target(self.bayes_covs)

        self.bayes_med  = QListWidget(); self.bayes_med.setMaximumHeight(52)
        self.bayes_med.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Mediator Variable M (mediation only):", self.bayes_med, "Select Mediator", single=True)
        self.enable_drag_drop_target(self.bayes_med)

        # Prior scale
        pr = QHBoxLayout()
        pr.addWidget(QLabel("Cauchy prior scale r:"))
        self.bayes_r = QDoubleSpinBox()
        self.bayes_r.setDecimals(3)
        self.bayes_r.setRange(0.1, 2.0)
        self.bayes_r.setSingleStep(0.1)
        self.bayes_r.setValue(0.707)
        self.bayes_r.setToolTip(
            "Cauchy scale factor for JZS prior (Rouder et al., 2009).\n"
            "Default r = √2/2 ≈ 0.707 (medium effects assumed a priori).\n"
            "r = 0.5: conservative (small effects). r = 1.0: liberal (large effects).\n"
            "JASP default = 0.707. BayesFactor R default = 0.707."
        )
        pr.addWidget(self.bayes_r)
        pr.addStretch()
        cl.addLayout(pr)

        pk = QHBoxLayout()
        pk.addWidget(QLabel("Stretched-beta prior width \u03ba (correlation):"))
        self.bayes_kappa = QDoubleSpinBox()
        self.bayes_kappa.setRange(0.1, 3.0)
        self.bayes_kappa.setSingleStep(0.1)
        self.bayes_kappa.setValue(1.0)
        self.bayes_kappa.setToolTip(
            "Prior on the population correlation: \u03c1 ~ stretched Beta(1/\u03ba, 1/\u03ba) on (-1, 1) (Ly, Verhagen & Wagenmakers, 2016).\n"
            "\u03ba = 1 is the uniform prior (JASP default). Smaller \u03ba concentrates prior mass near \u03c1 = 0; larger \u03ba favours extreme correlations.\n"
            "The Cauchy scale r above applies to the t-tests only.")
        pk.addWidget(self.bayes_kappa)
        pk.addStretch()
        cl.addLayout(pk)

        # Bootstrap draws (for Bayesian mediation posterior)
        mcmc_row = QHBoxLayout()
        mcmc_row.addWidget(QLabel("Bootstrap draws (mediation):"))
        self.bayes_draws = QSpinBox()
        self.bayes_draws.setRange(500, 10000)
        self.bayes_draws.setSingleStep(500)
        self.bayes_draws.setValue(2000)
        self.bayes_draws.setToolTip("Number of bootstrap resamples for Bayesian mediation. 2000 is sufficient for most analyses.")
        mcmc_row.addWidget(self.bayes_draws)
        mcmc_row.addStretch()
        cl.addLayout(mcmc_row)

        run_btn = QPushButton("Run Bayesian Analysis")
        self._btn_run_bayes = run_btn
        run_btn.setObjectName("RunBtn")
        run_btn.clicked.connect(self.run_bayes)
        cl.addWidget(run_btn)
        cl.addStretch()

        # Use create_split_module with build_bank_panel — consistent with all other tabs
        # This gives: [Available Variables | Controls | Results] — no redundant variable list
        tab, self.bayes_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    # ─────────────────────────────────────────────────────────────────────
    def run_bayes(self):
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return
        self._lock_run_btn('_btn_run_bayes', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_bayes', 'Run Bayesian Analysis'))
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for Bayesian analysis.\n"
                "Install with: pip install statsmodels")
            return

        import warnings; warnings.filterwarnings('ignore')
        pg = _get_pingouin()
        if pg is None:
            QMessageBox.critical(self, "Missing Library",
                "pingouin is required: pip install pingouin")
            return
        # Non-blocking progress indicator (Bayesian factor computation can be slow
        # for large datasets; this keeps the OS from marking the window as frozen).
        self.statusBar().showMessage("⏳ Computing Bayesian analysis — please wait…", 0)
        QApplication.processEvents()

        import numpy as np, pandas as pd
        from scipy import stats as scipy_stats
        import statsmodels.api as sm

        analysis = self.bayes_type.currentText()
        dv_items  = [self.bayes_dv.item(i).text()   for i in range(self.bayes_dv.count())   if self.bayes_dv.item(i).isSelected()]
        iv_items  = [self.bayes_iv.item(i).text()   for i in range(self.bayes_iv.count())   if self.bayes_iv.item(i).isSelected()]
        cov_items = [self.bayes_covs.item(i).text() for i in range(self.bayes_covs.count()) if self.bayes_covs.item(i).isSelected()]
        med_items = [self.bayes_med.item(i).text()  for i in range(self.bayes_med.count())  if self.bayes_med.item(i).isSelected()]

        dv  = dv_items[0]  if dv_items  else None
        iv  = iv_items[0]  if iv_items  else None
        med = med_items[0] if med_items else None
        r_prior = self.bayes_r.value()
        timestamp = __import__('datetime').datetime.now().strftime("%H:%M:%S")

        # ── Jeffreys BF evidence label ────────────────────────────────────
        def bf_label(bf10):
            """Jeffreys (1961) / Kass & Raftery (1995) evidence classification."""
            if pd.isna(bf10) or bf10 <= 0: return "Undefined"
            if bf10 >= 100:   return "Decisive evidence for H₁"
            if bf10 >= 30:    return "Very strong evidence for H₁"
            if bf10 >= 10:    return "Strong evidence for H₁"
            if bf10 >= 3:     return "Moderate evidence for H₁"
            if bf10 >= 1:     return "Anecdotal evidence for H₁"
            bf01 = 1/bf10
            if bf01 >= 100:   return "Decisive evidence for H₀"
            if bf01 >= 30:    return "Very strong evidence for H₀"
            if bf01 >= 10:    return "Strong evidence for H₀"
            if bf01 >= 3:     return "Moderate evidence for H₀"
            return "Anecdotal / Inconclusive"

        def bf_color(bf10):
            if pd.isna(bf10) or bf10 <= 0: return "#6B7280"
            if bf10 >= 10 or bf10 <= 0.1:  return "#334155"   # strong
            if bf10 >= 3  or bf10 <= 0.33: return "#D97706"   # moderate
            return "#6B7280"                                    # inconclusive

        kappa_prior = float(self.bayes_kappa.value()) if hasattr(self, 'bayes_kappa') else 1.0
        FREQ_NOTE = ("<div style='font-size:12px;color:#6B7280;margin:2px 0 10px 0;'><i>Note.</i> "
                     "<sup>*</sup>The frequentist statistics (<i>p</i>-value, confidence interval) are shown <b>for reference / comparison only</b>; "
                     "they play no role in the Bayesian inference reported below.</div>")
        def _lc1(txt):
            """Lower-case only the first letter so 'H₀' / 'H₁' keep their capital."""
            return txt[:1].lower() + txt[1:]
        def bf_cells(bf10):
            """BF10 and BF01 cells (BF01 = 1 / BF10, easier to read when the data favour H0)."""
            bf01 = (1.0 / bf10) if (bf10 and np.isfinite(bf10) and bf10 > 0) else np.nan
            col = bf_color(bf10)
            return (f"<td style='color:{col};font-weight:bold;'>{_bayes_fmt_bf(bf10)}</td>"
                    f"<td style='color:{col};font-weight:bold;'>{_bayes_fmt_bf(bf01)}</td>")
        def crI(lo, hi):
            return f"[{self.fmt(lo)}, {self.fmt(hi)}]"

        try:
            out = self.get_apa_css() + self.apa_banner()
            out += f"<h2>Bayesian Analysis — {analysis.split('(')[0].strip()}</h2>"

            # ── 1. BAYESIAN INDEPENDENT t-test ───────────────────────────
            if "Independent" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV (continuous) and a grouping IV (2 groups).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                groups = data[iv].unique()
                if len(groups) != 2:
                    raise ValueError("Grouping variable must have exactly 2 groups.")
                g1 = data[data[iv]==groups[0]][dv].values
                g2 = data[data[iv]==groups[1]][dv].values
                n1, n2 = len(g1), len(g2)

                # Frequentist reference (Welch)
                t_stat, p_val = scipy_stats.ttest_ind(g1, g2, equal_var=False)
                df_t = (g1.var(ddof=1)/n1 + g2.var(ddof=1)/n2)**2 / \
                       ((g1.var(ddof=1)/n1)**2/(n1-1) + (g2.var(ddof=1)/n2)**2/(n2-1))
                pooled_sd = np.sqrt((g1.var(ddof=1)*(n1-1) + g2.var(ddof=1)*(n2-1))/(n1+n2-2))
                cohen_d = (g1.mean()-g2.mean()) / pooled_sd if pooled_sd>0 else np.nan

                # Bayesian: JZS prior delta ~ Cauchy(0, r); BF and posterior from the pooled-variance t
                # (as in JASP / BayesFactor), so the prior scale r set in the UI is actually used.
                t_pool, _ = scipy_stats.ttest_ind(g1, g2, equal_var=True)
                bt = _bayes_t(t_pool, n1*n2/(n1+n2), n1+n2-2, r_prior)
                bf10, bf01 = bt['bf10'], bt['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} by {iv} ({groups[0]} vs {groups[1]})</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N ({groups[0]})</th><th>N ({groups[1]})</th>"
                        f"<th>M ({groups[0]})</th><th>M ({groups[1]})</th>"
                        f"<th>Welch's <i>t</i><sup>*</sup></th><th>df<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub><sup>*</sup></th><th>Cohen's <i>d</i></th></tr>"
                        f"<tr><td>{n1}</td><td>{n2}</td>"
                        f"<td>{self.fmt(g1.mean())}</td><td>{self.fmt(g2.mean())}</td>"
                        f"<td>{self.fmt(t_stat)}</td><td>{self.fmt(df_t)}</td>"
                        f"<td>{self.fmt(p_val, True)}</td><td>{self.fmt(cohen_d)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &delta;</th><th>Posterior Median &delta;</th><th>Posterior Mean &delta;</th>"
                        f"<th>95% CrI (HDI)</th><th>P(&delta; &gt; 0)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Cauchy(0, {r_prior:g})</td><td><b>{self.fmt(bt['median'])}</b></td><td>{self.fmt(bt['mean'])}</td>"
                        f"<td>{crI(*bt['hdi'])}</td><td>{bt['p_pos']:.3f}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> default JZS prior &delta; ~ Cauchy(0, <i>r</i> = {r_prior:g}) on the standardised effect size, "
                        f"two-sided H<sub>1</sub>: &delta; &ne; 0 (Rouder et al., 2009). BF<sub>10</sub> and the posterior are computed by "
                        f"numerical integration from the pooled-variance <i>t</i> statistic, <i>t</i>({n1+n2-2}) = {self.fmt(t_pool)}. "
                        f"CrI = 95% highest-density credible interval of the posterior of &delta;. "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10)} "
                        f"Evidence category: {_lc1(bf_label(bf10))} (Jeffreys, 1961; Kass &amp; Raftery, 1995). "
                        f"Frequentist effect size: Cohen's <i>d</i> = {self.fmt(cohen_d)} "
                        f"({'small' if abs(cohen_d)<0.5 else 'medium' if abs(cohen_d)<0.8 else 'large'}, Cohen, 1988).</div>")

            # ── 2. BAYESIAN PAIRED t-test ─────────────────────────────────
            elif "Paired" in analysis:
                if not dv or not iv:
                    raise ValueError("Select two variables: DV (Time 1) and IV (Time 2).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                g1, g2 = data[dv].values, data[iv].values
                diff = g1 - g2
                n_p = len(diff)

                t_stat, p_val = scipy_stats.ttest_rel(g1, g2)
                df_t = n_p - 1
                cohen_d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1)>0 else np.nan

                bt = _bayes_t(t_stat, n_p, df_t, r_prior)
                bf10, bf01 = bt['bf10'], bt['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} vs {iv} (Paired, N = {n_p})</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N</th><th>Mean Diff</th><th>SD Diff</th>"
                        f"<th><i>t</i>({df_t})<sup>*</sup></th><th><i>p</i><sub>freq</sub><sup>*</sup></th>"
                        f"<th>Cohen's <i>d</i><sub>z</sub></th></tr>"
                        f"<tr><td>{n_p}</td><td>{self.fmt(diff.mean())}</td>"
                        f"<td>{self.fmt(diff.std(ddof=1))}</td>"
                        f"<td>{self.fmt(t_stat)}</td><td>{self.fmt(p_val, True)}</td>"
                        f"<td>{self.fmt(cohen_d)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &delta;</th><th>Posterior Median &delta;</th><th>Posterior Mean &delta;</th>"
                        f"<th>95% CrI (HDI)</th><th>P(&delta; &gt; 0)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Cauchy(0, {r_prior:g})</td><td><b>{self.fmt(bt['median'])}</b></td><td>{self.fmt(bt['mean'])}</td>"
                        f"<td>{crI(*bt['hdi'])}</td><td>{bt['p_pos']:.3f}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> default JZS prior &delta; ~ Cauchy(0, <i>r</i> = {r_prior:g}) on the standardised mean difference "
                        f"(&delta; = &mu;<sub>diff</sub> / &sigma;<sub>diff</sub>), two-sided H<sub>1</sub>: &delta; &ne; 0 (Rouder et al., 2009). "
                        f"Cohen's <i>d</i><sub>z</sub> = difference / SD of differences (Lakens, 2013). CrI = 95% highest-density credible interval. "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10)} "
                        f"Evidence category: {_lc1(bf_label(bf10))}.</div>")

            # ── 3. BAYESIAN PEARSON CORRELATION ───────────────────────────
            elif "Correlation" in analysis:
                if not dv or not iv:
                    raise ValueError("Select two continuous variables (DV and IV).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                corr_res = pg.corr(data[dv], data[iv], method='pearson')
                r_val = float(corr_res['r'].values[0])
                p_val = float(corr_res['p_val'].values[0])
                n_val = int(corr_res['n'].values[0])
                ci_lo = float(corr_res['CI95'].values[0][0])
                ci_hi = float(corr_res['CI95'].values[0][1])
                if n_val < 5:
                    raise ValueError("The Bayesian correlation needs at least 5 complete observations.")

                # Bayesian: exact posterior of rho under a stretched-beta prior (Ly, Verhagen & Wagenmakers, 2016)
                bc = _bayes_corr(r_val, n_val, kappa_prior)
                bf10, bf01 = bc['bf10'], bc['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} &times; {iv}</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N</th><th>Sample <i>r</i></th><th>95% CI (frequentist)<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub> (two-tailed)<sup>*</sup></th></tr>"
                        f"<tr><td>{n_val}</td><td><b>{self.fmt(r_val)}</b></td>"
                        f"<td>{crI(ci_lo, ci_hi)}</td><td>{self.fmt(p_val, True)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &rho;</th><th>Sample <i>r</i></th><th>Posterior Median &rho;</th>"
                        f"<th>Posterior Mean &rho;</th><th>95% CrI (HDI)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Stretched beta(&kappa; = {kappa_prior:g})</td><td>{self.fmt(r_val)}</td>"
                        f"<td><b>{self.fmt(bc['median'])}</b></td><td>{self.fmt(bc['mean'])}</td>"
                        f"<td>{crI(*bc['hdi'])}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                r_class = "small" if abs(r_val)<0.3 else "medium" if abs(r_val)<0.5 else "large"
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> &rho; ~ stretched Beta(1/&kappa;, 1/&kappa;) on (&minus;1, 1) with width &kappa; = {kappa_prior:g} "
                        f"(Ly, Verhagen &amp; Wagenmakers, 2016; {'a uniform prior, the JASP default' if abs(kappa_prior-1)<1e-9 else 'non-default width'}), "
                        f"two-sided H<sub>1</sub>: &rho; &ne; 0. BF<sub>10</sub> and the posterior of &rho; use the exact sampling distribution of <i>r</i>. "
                        f"CrI = 95% highest-density credible interval of &rho;. BF<sub>01</sub> = 1 / BF<sub>10</sub>. "
                        f"{_bayes_narrative(bf10)} Evidence category: {_lc1(bf_label(bf10))}. "
                        f"Sample <i>r</i> = {self.fmt(r_val)} is a {r_class} effect (Cohen, 1988).</div>")
                out += (f"<div class='interpret' style='border-left:3px solid #94A3B8;'><i>Suggested reporting.</i> "
                        f"A Bayesian Pearson correlation (stretched beta prior, &kappa; = {kappa_prior:g}) gave a posterior median "
                        f"&rho; = {self.fmt(bc['median'])}, 95% CrI {crI(*bc['hdi'])}, BF<sub>10</sub> = {_bayes_fmt_bf(bf10)}, "
                        f"BF<sub>01</sub> = {_bayes_fmt_bf(bf01)}.</div>")

            # ── 4. BAYESIAN LINEAR REGRESSION (exact JZS) ────────────────
            elif "Regression" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV and at least one predictor (IV).")
                all_preds = [iv] + cov_items
                data = self.df[[dv] + all_preds].dropna()
                Y = data[dv]

                # Null model (intercept only)
                m_null = sm.OLS(Y, sm.add_constant(pd.DataFrame({'const':1}, index=data.index))).fit()
                # Full model
                m_full = sm.OLS(Y, sm.add_constant(data[all_preds])).fit()

                bic_null = m_null.bic
                bic_full = m_full.bic

                # Wagenmakers (2007) BIC-BF approximation
                bf10_bic = np.exp((bic_null - bic_full) / 2)
                _nB, _pB = len(data), len(all_preds)
                bf10_jzs = _jzs_bf_lm(m_full.rsquared, _nB, _pB)      # exact JZS (BayesFactor::lmBF)

                out += (f"<h3>Bayesian Linear Regression: {dv} ~ {' + '.join(all_preds)}</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>Model</th><th>R²<sup>*</sup></th><th>Adj. R²<sup>*</sup></th>"
                        f"<th>BIC</th><th>ΔBIC</th><th>BF<sub>10</sub> (JZS)</th><th>BF<sub>01</sub></th><th>Evidence</th><th>BF<sub>10</sub> (BIC approx.)</th></tr>"
                        f"<tr><td>Null (intercept only)</td><td>—</td><td>—</td>"
                        f"<td>{self.fmt(bic_null)}</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>"
                        f"<tr><td>Full model</td>"
                        f"<td>{self.fmt(m_full.rsquared)}</td>"
                        f"<td>{self.fmt(m_full.rsquared_adj)}</td>"
                        f"<td>{self.fmt(bic_full)}</td>"
                        f"<td>{self.fmt(bic_null-bic_full)}</td>"
                        f"{bf_cells(bf10_jzs)}"
                        f"<td style='color:{bf_color(bf10_jzs)};'>{bf_label(bf10_jzs)}</td><td>{_bayes_fmt_bf(bf10_bic)}</td></tr>"
                        f"</table>")
                out += ("<div style='font-size:12px;color:#6B7280;margin:2px 0 10px 0;'><i>Note.</i> "
                        "<sup>*</sup>R² is a frequentist descriptive statistic, shown for reference only. "
                        "<b>Prior:</b> JZS (Zellner-Siow) mixture of g-priors with scale <i>r</i> = &radic;2/4 on the standardised coefficients "
                        "(Liang et al., 2008; Rouder &amp; Morey, 2012) &mdash; identical to <code>BayesFactor::lmBF</code>. The BIC-based factor (Wagenmakers, 2007) is shown for reference only.</div>")

                # Predictor BFs (individual)
                out += "<h3>Individual Predictor Bayes Factors</h3>"
                out += ("<table class='apa'><tr><th>Predictor</th><th>β (std.)<sup>*</sup></th>"
                        "<th><i>t</i><sup>*</sup></th><th><i>p</i><sub>freq</sub><sup>*</sup></th>"
                        "<th>BF<sub>10</sub> (JZS; full vs. model without predictor)</th><th>BF<sub>01</sub></th><th>Evidence</th></tr>")
                for pred in all_preds:
                    b  = m_full.params[pred]
                    t_v= m_full.tvalues[pred]
                    p_v= m_full.pvalues[pred]
                    std_b = b*(data[pred].std()/Y.std()) if Y.std()>0 else np.nan
                    # Individual predictor BF via JZS approximation from t-statistic
                    try:
                        _red = [q for q in all_preds if q != pred]
                        if _red:
                            _mr = sm.OLS(Y, sm.add_constant(data[_red])).fit()
                            bf_pred = bf10_jzs / _jzs_bf_lm(_mr.rsquared, _nB, len(_red))
                        else:
                            bf_pred = bf10_jzs
                    except Exception:
                        bf_pred = np.nan
                    bp_v = f"<b>{self.fmt(p_v, True)}</b>" if p_v < 0.05 else self.fmt(p_v, True)
                    out += (f"<tr><td style='text-align:left;'><b>{pred}</b></td>"
                            f"<td>{self.fmt(std_b)}</td>"
                            f"<td>{self.fmt(t_v)}</td><td>{bp_v}</td>"
                            f"{bf_cells(bf_pred)}"
                            f"<td style='color:{bf_color(bf_pred)};'>{bf_label(bf_pred)}</td></tr>")
                out += "</table>"
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"Overall BF<sub>10</sub> (JZS) = {self.fmt(bf10_jzs)}; BIC approximation = {self.fmt(bf10_bic)}. "
                        f"Each predictor's BF<sub>10</sub> compares the full model with the model omitting that predictor (as <code>BayesFactor::lmBF</code> model comparison). "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10_jzs)} "
                        f"<sup>*</sup>Standardised &beta;, <i>t</i> and <i>p</i> are frequentist and shown for reference only. "
                        f"Overall result: {_lc1(bf_label(bf10_jzs))}. "
                        f"R² = {self.fmt(m_full.rsquared)} ({['small','medium','large'][[0.02,0.13,0.26].index(min([0.02,0.13,0.26], key=lambda x: abs(x-m_full.rsquared)))]} effect, Cohen, 1988).</div>")

            # ── 5. BAYESIAN ONE-WAY ANOVA (exact JZS) ───────────────────
            elif "ANOVA" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV (continuous) and a grouping IV (≥ 2 groups).")
                import statsmodels.formula.api as smf
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')

                m_null = smf.ols(f'{_q(dv)} ~ 1', data=data).fit()
                m_full = smf.ols(f'{_q(dv)} ~ C({_q(iv)})', data=data).fit()

                bic_null = m_null.bic
                bic_full = m_full.bic
                bf10_bic = np.exp((bic_null - bic_full) / 2)
                bf10_jzs = _jzs_bf_anova(data[iv].values, data[dv].values)      # exact JZS (BayesFactor::anovaBF)

                # Classical F for completeness
                from statsmodels.stats.anova import anova_lm
                aov = anova_lm(m_full, typ=1)
                F_val = aov.iloc[0]['F']
                p_val = aov.iloc[0]['PR(>F)']
                eta2  = aov.iloc[0]['sum_sq'] / aov['sum_sq'].sum()
                groups_list = data[iv].unique()
                n_groups = len(groups_list)

                out += (f"<h3>Bayesian One-Way ANOVA: {dv} by {iv} ({n_groups} groups)</h3>"
                        f"<table class='apa'>"
                        f"<tr><th><i>F</i>({int(m_full.df_model)},{int(m_full.df_resid)})<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub><sup>*</sup></th><th>η²<sup>*</sup></th>"
                        f"<th>BF<sub>10</sub> (BIC approx.)</th>"
                        f"<th>BF<sub>10</sub> (JZS)</th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr>"
                        f"<td>{self.fmt(F_val)}</td>"
                        f"<td><b>{self.fmt(p_val, True)}</b></td>"
                        f"<td>{self.fmt(eta2)}</td>"
                        f"<td>{_bayes_fmt_bf(bf10_bic)}</td>"
                        f"{bf_cells(bf10_jzs)}"
                        f"<td style='color:{bf_color(bf10_jzs)};'>{bf_label(bf10_jzs)}</td></tr>"
                        f"</table>")
                out += FREQ_NOTE
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> JZS prior on the standardised effects with fixed-effects scale <i>r</i> = 1/2 (Rouder et al., 2012; identical to <code>BayesFactor::anovaBF</code>). "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10_jzs)} "
                        f"BF<sub>10</sub> (JZS) = {self.fmt(bf10_jzs)}; the cruder BIC approximation (Wagenmakers, 2007) gives {self.fmt(bf10_bic)} and can differ markedly. "
                        f"η² = {self.fmt(eta2)} "
                        f"({'small' if eta2<0.06 else 'medium' if eta2<0.14 else 'large'} effect, Cohen, 1988). "
                        f"Overall: {_lc1(bf_label(bf10_jzs))}.</div>")

            # ── 6. BAYESIAN MEDIATION (bootstrapped posterior) ───────────
            elif "Mediation" in analysis:
                if not dv or not iv or not med:
                    raise ValueError("Select X (IV), M (Mediator), and Y (DV).")

                data  = self.df[[dv, iv, med]].dropna()
                X_val = data[iv].values
                M_val = data[med].values
                Y_val = data[dv].values
                n_obs = len(data)

                # Standardize for numerical stability
                def z(arr): return (arr - arr.mean()) / arr.std() if arr.std()>0 else arr
                Xz, Mz, Yz = z(X_val), z(M_val), z(Y_val)
                draws = max(self.bayes_draws.value(), 2000)

                # Bootstrap-based Bayesian-style posterior for mediation paths
                # Bootstrapping gives the empirical posterior distribution of a, b, c', a*b
                # This is equivalent to Preacher & Hayes (2008) and does not require PyMC.
                rng = np.random.default_rng(42)
                n_obs = len(Xz)
                boot_a, boot_b, boot_cp, boot_ab = [], [], [], []
                # Bayesian bootstrap (Rubin, 1981): Dirichlet(1,...,1) case weights give a genuine posterior
                # under a non-informative prior (weighted least squares per draw), unlike the frequentist bootstrap.
                _Xa = np.column_stack([np.ones(n_obs), Xz])
                _XM = np.column_stack([np.ones(n_obs), Xz, Mz])
                for _ in range(draws):
                    _sw = np.sqrt(rng.dirichlet(np.ones(n_obs)) * n_obs)
                    try:
                        _a = np.linalg.lstsq(_Xa * _sw[:, None], Mz * _sw, rcond=None)[0][1]
                        _coef = np.linalg.lstsq(_XM * _sw[:, None], Yz * _sw, rcond=None)[0]
                        _cp_val, _b_val = _coef[1], _coef[2]
                    except Exception:
                        _a, _cp_val, _b_val = 0.0, 0.0, 0.0
                    boot_a.append(_a); boot_b.append(_b_val)
                    boot_cp.append(_cp_val); boot_ab.append(_a * _b_val)

                a_post  = np.array(boot_a)
                b_post  = np.array(boot_b)
                cp_post = np.array(boot_cp)
                ab_post = np.array(boot_ab)

                # Point estimates (original sample)
                a_est  = np.cov(Xz, Mz)[0,1] / np.var(Xz) if np.var(Xz) > 0 else 0
                XM_full = np.column_stack([np.ones(n_obs), Xz, Mz])
                try:
                    full_coef = np.linalg.lstsq(XM_full, Yz, rcond=None)[0]
                    cp_est, b_est = full_coef[1], full_coef[2]
                except Exception:
                    cp_est, b_est = 0.0, 0.0
                ab_est = a_est * b_est


                # 95% HDI from bootstrap posterior
                def hdi95(arr):
                    arr = np.sort(arr)
                    n   = len(arr)
                    ci  = int(np.floor(0.95 * n))
                    widths = arr[ci:] - arr[:n-ci]
                    best_i = np.argmin(widths)
                    return arr[best_i], arr[best_i+ci]

                a_lo,  a_hi  = hdi95(a_post)
                b_lo,  b_hi  = hdi95(b_post)
                cp_lo, cp_hi = hdi95(cp_post)
                ab_lo, ab_hi = hdi95(ab_post)

                p_ab_gt0 = (ab_post > 0).mean()
                mediated = not (ab_lo < 0 < ab_hi)

                out += (f"<h3>Bayesian Mediation: {iv} → {med} → {dv}</h3>"
                        f"<p style='font-size:12px;color:#6B7280;'>"
                        f"Bayesian-bootstrap posterior ({draws} draws; Rubin, 1981) under a non-informative (Dirichlet) prior. "
                        f"Variables z-scored; estimates are standardised betas. CrI = 95% highest-density credible interval.</p>"
                        f"<table class='apa'>"
                        f"<tr><th>Path</th><th>Posterior Median</th><th>Posterior Mean</th>"
                        f"<th>95% CrI (HDI) Lower</th><th>95% CrI (HDI) Upper</th>"
                        f"<th>P(β &gt; 0)</th><th>CrI excludes 0?</th></tr>"
                        f"<tr><td><b>a</b> ({iv} → {med})</td>"
                        f"<td>{np.median(a_post):.3f}</td><td>{a_post.mean():.3f}</td><td>{a_lo:.3f}</td><td>{a_hi:.3f}</td>"
                        f"<td>{(a_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (a_lo<0<a_hi) else 'No'}</td></tr>"
                        f"<tr><td><b>b</b> ({med} → {dv} | {iv})</td>"
                        f"<td>{np.median(b_post):.3f}</td><td>{b_post.mean():.3f}</td><td>{b_lo:.3f}</td><td>{b_hi:.3f}</td>"
                        f"<td>{(b_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (b_lo<0<b_hi) else 'No'}</td></tr>"
                        f"<tr><td><b>c′</b> (direct: {iv} → {dv})</td>"
                        f"<td>{np.median(cp_post):.3f}</td><td>{cp_post.mean():.3f}</td><td>{cp_lo:.3f}</td><td>{cp_hi:.3f}</td>"
                        f"<td>{(cp_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (cp_lo<0<cp_hi) else 'No'}</td></tr>"
                        f"<tr style='background:#EFF3F8;'><td><b>a×b</b> (indirect)</td>"
                        f"<td><b>{np.median(ab_post):.3f}</b></td><td>{ab_post.mean():.3f}</td><td><b>{ab_lo:.3f}</b></td>"
                        f"<td><b>{ab_hi:.3f}</b></td>"
                        f"<td><b>{p_ab_gt0:.3f}</b></td>"
                        f"<td>{'<b style=color:#334155>Yes — credible mediation</b>' if mediated else '<span style=color:#6B7280>No — consistent with zero</span>'}</td></tr>"
                        f"</table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"Bayesian mediation via the Bayesian bootstrap (Rubin, 1981; {draws} draws), a non-informative-prior posterior; no Bayes factor is computed. "
                        f"Estimates are standardised (z-scored inputs): interpret as std. β. "
                        f"The 95% credible interval (CrI, shown as the highest-density interval) is the Bayesian analogue of a confidence interval. "
                        f"{'The indirect effect a×b = ' + str(round(ab_post.mean(),3)) + ' with 95% CrI [' + str(round(ab_lo,3)) + ', ' + str(round(ab_hi,3)) + '], which excludes 0, providing credible evidence for mediation.' if mediated else 'The 95% CrI for a×b includes 0, consistent with no mediation.'} "
                        f"Compare with the Mediation tab for convergent validity.</div>")

            tv = QTextEdit(); tv.setReadOnly(True); tv.setHtml(out)
            self.bayes_tabs.addTab(tv, f"{analysis.split('(')[0][:20]} ({timestamp})")
            self.bayes_tabs.setCurrentIndex(self.bayes_tabs.count()-1)
            self.statusBar().showMessage(f"Bayesian analysis complete — {timestamp}", 4000)

        except Exception as e:
            self.bayes_tabs.addTab(_make_err_tab(e), "⚠ Error")

# ==========================================
# APPLICATION ENTRY POINT
# ==========================================
def _psystat_selftest(log_path=None):
    """Headless self-test:  psystat.py --selftest [logfile]

    Used by the release workflow to prove that a FROZEN Windows / macOS build can import every lazily loaded
    scientific library, find its bundled documents and example data, run a small computation in each engine and
    construct the main window. Returns 0 when everything passed, 1 otherwise."""
    import io, traceback
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    lines, failures = [], []

    def check(name, fn):
        try:
            if fn() is False:
                raise RuntimeError("loader returned False")
            lines.append(f"OK    {name}")
        except Exception as exc:
            failures.append(name)
            lines.append(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            lines.append(traceback.format_exc(limit=4))

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=list("abcdef"))
    X["b"] += X["a"]; X["c"] += X["a"]; X["e"] += X["d"]; X["f"] += X["d"]

    lines.append(f"PsyStat {APP_VERSION} self-test | frozen={getattr(sys, 'frozen', False)} | "
                 f"python {sys.version.split()[0]} | {sys.platform}")
    # 1. lazily loaded libraries
    check("load pingouin", lambda: _get_pingouin() is not None)
    for label, fn in (("semopy", _lazy_load_sem), ("networkx", _lazy_load_nx),
                      ("statsmodels", _lazy_load_statsmodels), ("scikit-learn", _lazy_load_sklearn)):
        check(f"load {label}", fn)
    check("load power module", lambda: _lazy_load_power() is not False)
    # 2. bundled documents and example datasets
    def _resources():
        from resources import resource_path, load_example_dataset, get_example_dataset_info
        for rel in ("docs/USER_MANUAL.html", "docs/USER_MANUAL.md", "README.md", "examples/EXAMPLES_GUIDE.md"):
            resource_path(rel)
        for fname in get_example_dataset_info():
            df_ = load_example_dataset(fname)
            assert len(df_) >= 10, fname
    check("bundled documents and example datasets", _resources)
    # 3. one small computation per engine
    check("scipy t-test", lambda: stats.ttest_ind(X["a"], X["d"]))
    check("pingouin correlation + Bayes factor", lambda: (_get_pingouin().corr(X["a"], X["b"]),
                                                          _get_pingouin().bayesfactor_ttest(2.5, 40, 40)))
    check("statsmodels OLS", lambda: sm.OLS(X["b"], sm.add_constant(X[["a"]])).fit())
    check("ETS(A,A,N) smoothing engine", lambda: _ets_aan_fit(X["a"].cumsum().values))
    check("semopy model parser", lambda: calc_stats(_fit_tiny_cfa(X)))

    def _cfa_engine():
        syn = "f1 =~ a + b + c\nf2 =~ d + e + f"
        m_ = Model(syn); m_.fit(X, tol=1e-8); ins_ = m_.inspect(); obs_ = list(m_.vars['observed'])
        r_ = _sem_run(ins_, obs_, X[obs_].values, estimator='MLR', fiml=True)
        assert np.isfinite(r_['fit']['chisq']) and r_['fit']['df'] == 8, r_['fit']['df']
    check("lavaan-equivalent CFA/SEM engine (MLR + FIML)", _cfa_engine)
    check("latent profile mixture engine", lambda: _fit_lpa(X.values, 2, 'VVV', n_starts=6))
    check("psych-equivalent EFA", lambda: _EFAResult(np.corrcoef(X, rowvar=False), 2, 'minres', 'oblimin'))
    check("CATPCA (optimal scaling)", lambda: _catpca(X.round(0).astype(int).clip(-2, 2), {c: 'Ordinal' for c in X.columns}, 2))
    check("scikit-learn graphical lasso", lambda: __import__("sklearn.covariance", fromlist=["graphical_lasso"]).graphical_lasso(
        np.corrcoef(X.values, rowvar=False), alpha=0.1))
    check("scikit-learn KMeans", lambda: KMeans(2, n_init=3, random_state=1).fit(X))
    check("networkx communities", lambda: list(nx.algorithms.community.greedy_modularity_communities(nx.karate_club_graph())))
    def _plot():
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        import matplotlib.backends.backend_qtagg  # noqa: F401  (the backend the app uses)
        fig = Figure(figsize=(3, 2)); fig.add_subplot(111).plot([1, 2, 3]); FigureCanvasAgg(fig).print_png(io.BytesIO())
    check("matplotlib", _plot)
    def _optional_io():
        import openpyxl  # noqa: F401
        for opt in ("xlrd", "pyreadstat"):
            try:
                __import__(opt)
                lines.append(f"OK    optional import {opt}")
            except Exception:
                if getattr(sys, "frozen", False):
                    raise RuntimeError(f"{opt} is missing from the packaged application (needed for .xls / .sav files)")
                lines.append(f"SKIP  optional import {opt} (needed only for .xls / .sav files)")
    check("openpyxl (Excel)", _optional_io)

    def _word_export():
        import tempfile
        QApplication.instance() or QApplication(sys.argv[:1])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.docx")
            report.write_docx(path, [("t", "<table><tr><th>a</th></tr><tr><td>1</td></tr></table>")])
            assert os.path.getsize(path) > 0
    check("Word export", _word_export)
    # 4. the main window
    def _window():
        app_ = QApplication.instance() or QApplication(sys.argv[:1])
        win = PsyStat()
        n_modules = len(win.nav_items)
        assert n_modules >= 18, n_modules
        win.close()
        app_.processEvents()
    check("main window (18 modules)", _window)

    lines.append("RESULT: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED -> " + ", ".join(failures)))
    text = "\n".join(lines)
    print(text)
    if log_path:
        try:
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError:
            pass
    return 1 if failures else 0


def _fit_tiny_cfa(df):
    _lazy_load_sem()
    m = Model("F1 =~ a + b + c\nF2 =~ d + e + f")
    m.fit(df)
    return m


if __name__ == '__main__':
    app = QApplication(sys.argv)
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest':
        sys.exit(_psystat_selftest(sys.argv[2] if len(sys.argv) > 2 else None))

    # PyQt6 aborts the whole process on an unhandled exception inside a slot.
    # Log it and show a dialog instead so one bad click never kills the app.
    def _psystat_excepthook(exc_type, exc, tb):
        import traceback
        msg = "".join(traceback.format_exception(exc_type, exc, tb))
        print(msg, file=sys.stderr)
        try:
            QMessageBox.critical(None, "PsyStat - Unexpected error", f"{exc_type.__name__}: {exc}")
        except Exception:
            pass
    sys.excepthook = _psystat_excepthook
    
    # Optional: Apply a modern font globally
    font = _ui_font(10)
    app.setFont(font)
    
    window = PsyStat()
    window.show()
    sys.exit(app.exec())
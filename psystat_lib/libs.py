"""Scientific libraries that are loaded on first use, to keep the start of the program fast. Use them as libs.sm, libs.nx, ... after calling
the matching _lazy_load function."""
import importlib.util as _ilu
import warnings


# statsmodels submodules deferred — loaded on first analysis run (saves ~1.5s startup)
sm = None; smf = None
sm = None; smf = None
ExponentialSmoothing = None
het_breuschpagan = None; variance_inflation_factor = None; durbin_watson = None
het_breuschpagan = None; variance_inflation_factor = None; durbin_watson = None
het_breuschpagan = None; variance_inflation_factor = None; durbin_watson = None
AnovaRM = None; MANOVA = None  # loaded lazily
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


try:
    PRINCE_AVAILABLE = _ilu.find_spec("prince") is not None
except Exception:
    PRINCE_AVAILABLE = False
prince = None  # prince lazy-loaded on first CATPCA use
pairwise_tukeyhsd = None  # lazy
multipletests = None      # lazy
# --- CRITICAL FIX: Sklearn Incompatibility Patch ---
# Defined as a callable so it can be applied at first use rather than at startup.

# PERFORMANCE: Lazy import registry — heavy libraries loaded on first use only.
# Startup time drops from ~10s to ~1.5s by deferring statsmodels, semopy,
# pingouin, and pymc until the user first runs an analysis that needs them.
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

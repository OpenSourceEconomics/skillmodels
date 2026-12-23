"""CHS-specific estimation options."""

from dataclasses import field
from typing import Any, Literal

from pydantic.dataclasses import dataclass

from skillmodels._input_validation import (
    STRICT_CONFIG,
    ConfigFloat,
    FrozenMapping,
    PositiveInt,
    translate_validation_errors,
)
from skillmodels.exceptions import OptionsInitializationError


@translate_validation_errors(OptionsInitializationError)
@dataclass(frozen=True, config=STRICT_CONFIG)
class CHSEstimationOptions:
    """Tuning parameters for the CHS Kalman-MLE estimator."""

    robust_bounds: bool = True
    """Whether to use robust bounds."""
    bounds_distance: ConfigFloat = 1e-3
    """Distance for bounds. Zeroed out if `robust_bounds` is False."""
    sigma_points_scale: ConfigFloat = 2.0
    """Scaling factor for sigma points in unscented transform."""
    split_dataset: PositiveInt = 1
    """Number of slices of the individuals for the gradient and the scores.

    More slices lower the peak memory; the result is the same. The scores that give
    the standard errors need more memory than the gradient (1.4 times in a large
    translog model)."""
    clipping_lower_bound: ConfigFloat = -1e30
    """Lower bound for soft clipping."""
    clipping_upper_bound: ConfigFloat | None = None
    """Upper bound for soft clipping (None for no upper bound)."""
    clipping_lower_hardness: ConfigFloat = 1.0
    """Hardness of lower clipping."""
    clipping_upper_hardness: ConfigFloat = 1.0
    """Hardness of upper clipping."""
    start_params_strategy: Literal["none", "constant", "spearman", "amn"] = "amn"
    """How to populate the `value` column of the `params_template`.

    Canonical name shared with `AFEstimationOptions`; the literal set is
    unified across the two likelihood estimators.

    `"amn"` (default) runs the full Attanasio-Meghir-Nix (2020)
    three-stage estimator and uses its parameter estimates as starting
    values for the downstream MLE. `"spearman"` seeds free entries
    from Spearman cross-covariance / Bartlett-OLS moments only (fast
    but less accurate on non-Gaussian factor distributions). `"none"`
    leaves free entries as `NaN` so the caller can fill them.
    `"constant"` is accepted for cross-estimator symmetry and, for the
    Kalman template, behaves identically to `"none"` (no moment seeding;
    the template's default values stand).
    """

    optimizer_algorithm: str = "scipy_lbfgsb"
    """`optimagic` algorithm name for the maximisation.

    `estimate_chs` forwards it to `optimagic.maximize` (e.g. `"scipy_lbfgsb"`,
    `"fides"`). Algorithms that are not installed or that need a
    least-squares or likelihood structure, such as `"bhhh"`, are rejected."""

    optimizer_options: FrozenMapping[str, Any] = field(default_factory=frozendict)  # noqa: PAN002 - options of optimagic and estimagic
    """Algorithm-specific options.

    `estimate_chs` forwards them to `optimagic.maximize` (e.g. convergence
    tolerances, trust-region settings for `fides`)."""

    error_handling: Literal["raise", "continue"] = "raise"
    """What `optimagic` does when the criterion raises.

    The criterion raises whenever the log-likelihood or its gradient is
    non-finite. `"raise"` aborts the estimation. `"continue"` replaces that
    point by a penalty worse than the start value, so a trust-region step into
    a numerically explosive region is rejected and the radius shrinks."""

    estimate_ml_options: FrozenMapping[str, Any] = field(default_factory=frozendict)  # noqa: PAN002 - options of optimagic and estimagic
    """Extra keyword arguments forwarded to `estimagic.estimate_ml`.

    `logging` and `log_options` go to `optimagic.maximize`.

    The generic estimagic pass-through for everything beyond the optimiser
    knobs above — e.g. `logging` (an `optimagic` log-options object),
    `hessian`, `jacobian`, `design_info`. `estimate_chs` defaults
    `hessian=False` (OPG/jacobian-based standard errors, since the numerical
    Hessian is prohibitively expensive); override it here for the sandwich
    covariance. The Jacobian is the exact `scores`, so `jacobian_numdiff_options`
    has no effect unless `jacobian=None` asks for a numerical one. `estimate_chs`
    manages `loglike`, `params`, `bounds`, `constraints`, and `optimize_options`
    itself, so do not set those here."""

    def __post_init__(self) -> None:  # noqa: D105
        if not self.robust_bounds:
            object.__setattr__(self, "bounds_distance", 0.0)

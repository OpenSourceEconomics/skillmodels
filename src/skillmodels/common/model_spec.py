"""Strongly-typed model specification dataclasses.

This module provides frozen dataclasses for defining model specifications
in a type-safe, immutable manner. All collections use immutable types
(tuples, MappingProxyType) to ensure the specification cannot be accidentally
modified.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, Self

from skillmodels._beartype_conf import MODEL_SPEC_CONF, beartype_init
from skillmodels.common.measurement_models import (
    GaussianMeasurement,
    MeasurementModel,
    OrderedProbitMeasurement,
    ProbitMeasurement,
    TobitMeasurement,
)
from skillmodels.common.types import (
    Normalizations,
    ensure_containers_are_immutable,
)
from skillmodels.exceptions import ModelSpecInitializationError

_ALLOWED_MODEL_SPEC_KEYS = frozenset(
    {
        "factors",
        "observed_factors",
        "controls",
        "stagemap",
        "anchoring",
        "n_mixtures",
        "measurement_models",
        "missing_observed_factor_moments",
    }
)


def _parse_measurement_models(
    spec: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, MeasurementModel]:
    """Build `MeasurementModel` instances from a `from_dict` measurement_models map.

    Each entry is `{family: "gaussian" | "probit" | "tobit" | "ordered_probit",
    lower?, upper?, interval_columns?, n_categories?}`; `n_categories` is required
    for `"ordered_probit"`.
    """
    if not spec:
        return {}
    models: dict[str, MeasurementModel] = {}
    for name, cfg in spec.items():
        family = cfg.get("family", "gaussian")
        if family == "gaussian":
            models[name] = GaussianMeasurement()
        elif family == "probit":
            models[name] = ProbitMeasurement()
        elif family == "tobit":
            columns = cfg.get("interval_columns")
            models[name] = TobitMeasurement(
                lower=cfg.get("lower", 0.0),
                upper=cfg.get("upper"),
                interval_columns=None if columns is None else tuple(columns),
            )
        elif family == "ordered_probit":
            if "n_categories" not in cfg:
                msg = (
                    f"measurement_models['{name}'] has family 'ordered_probit' and "
                    "needs 'n_categories'."
                )
                raise ValueError(msg)
            models[name] = OrderedProbitMeasurement(n_categories=cfg["n_categories"])
        else:
            msg = (
                f"measurement_models['{name}'] has unknown family '{family}'; "
                "expected 'gaussian', 'probit', 'tobit', or 'ordered_probit'."
            )
            raise ValueError(msg)
    return models


@beartype_init(MODEL_SPEC_CONF)
@dataclass(frozen=True)
class CorrectionSpec:
    """Control-function correction for an endogenous investment factor.

    Declared on the endogenous investment `FactorSpec`. It makes the library
    own the AF Section 3.5 / AMN eq. 7-8 control function: a contemporaneous
    first-stage equation predicts the investment factor from the present state
    factors and excluded observed instruments, and its residual `cf` enters
    each target factor's production equation as an additive `kappa * cf` term.

    The same specification is read by both the CHS (Kalman-MLE) and AMN
    (simulate-and-regress) estimators, so the control function is configured in
    exactly one place regardless of which estimator runs.
    """

    instruments: tuple[str, ...]
    """Excluded observed factors entering the first-stage equation only and never
    the production of a state factor, target or not, identifying `kappa`.
    Required (at least one); auto-registered as observed factors by
    `ModelSpec.with_correction`."""
    state_predictors: tuple[str, ...] = ()
    """State factors entering the first-stage investment equation. Empty means
    all state factors; per-period presence is then handled downstream."""
    targets: tuple[str, ...] = ()
    """State factors whose production equation receives the additive `kappa *
    cf` term. Empty means all state factors."""
    kappa_degree: int | None = None
    """Degree of the `cf`-interaction polynomial applied to every target (1 =
    linear `cf`, 2 = the translog basis). `None` resolves to degree 1. Mutually
    exclusive with `kappa_terms`."""
    kappa_terms: Mapping[str, tuple[str, ...]] | None = None
    """Expert per-target override of the `cf` regressor names (e.g. `("cf",)` or
    `("cf", "cf ** 2", "cf * health_mom")`). Mutually exclusive with
    `kappa_degree`; `None` means expand `kappa_degree`."""

    def __post_init__(self) -> None:  # noqa: D105
        if not self.instruments:
            msg = (
                "CorrectionSpec needs at least one excluded observed instrument; "
                "otherwise the control-function residual is collinear with the "
                "production inputs and kappa is unidentified."
            )
            raise ValueError(msg)
        if self.kappa_degree is not None and self.kappa_terms is not None:
            msg = "kappa_degree and kappa_terms are mutually exclusive; set one."
            raise ValueError(msg)
        if self.kappa_terms is not None:
            object.__setattr__(
                self, "kappa_terms", ensure_containers_are_immutable(self.kappa_terms)
            )


@beartype_init(MODEL_SPEC_CONF)
@dataclass(frozen=True)
class FactorSpec:
    """Specification for a single latent factor."""

    measurements: tuple[tuple[str, ...], ...]
    """Per-period measurement variables. Each element is a tuple of variable names."""
    normalizations: Normalizations | None = None
    """Identification normalizations for this factor."""
    is_endogenous: bool = False
    """Whether this factor is endogenous."""
    correction: CorrectionSpec | None = None
    """Control-function correction declared on an endogenous investment factor.

    When set (and the factor is endogenous), the library forms the deterministic
    control-function residual `cf` and injects `kappa * cf` into each target
    factor's production equation. `None` means no correction."""
    transition_function: str | Callable | None = None
    """Transition function name (e.g. `"linear"`, `"log_ces"`) or a callable."""
    has_production_shock: bool = True
    """Whether transitions add a stochastic shock for this factor.

    When `False`, the AF transition integrates the factor deterministically:
    no shock SD parameter, no shock dimension in the joint Halton draw, and
    the transition output is used as-is. Set this to `False` for
    time-invariant factors (combined with an identity transition pinned via
    `fixed_params`) to cut integration dimensionality.
    """
    has_initial_distribution: bool = True
    """Whether this factor is drawn from the AF period-0 mixture distribution.

    When `False`, the factor is not included in the initial joint mixture
    (no mean / Cholesky entries for it) and is instead reconstructed
    deterministically per Halton draw. Currently only supported in
    conjunction with `is_endogenous=True`: the factor's period-0 value is
    computed from its investment equation at period 0 plus an investment
    shock, with investment-equation and shock parameters estimated as part
    of the initial step. The transition function must not depend on the
    factor's own lag.
    """
    af_state_role: Literal["dynamic", "static_persistent"] = "dynamic"
    """AF calendar role of a non-endogenous state factor.

    `"static_persistent"` marks a time-invariant factor (e.g. MC/MN) whose
    period-0 measurement density is re-applied as an AF importance factor at
    every transition step, because the same latent value re-enters the
    investment/production equations at every period. Declared explicitly
    rather than inferred from an identity transition (which may be pinned via
    `fixed_params`). Ignored by CHS/AMN and for endogenous factors.
    """

    def with_transition_function(self, func: str | Callable) -> Self:
        """Return a new FactorSpec with the given transition function."""
        return replace(self, transition_function=func)

    def with_normalizations(self, normalizations: Normalizations) -> Self:
        """Return a new FactorSpec with the given normalizations."""
        return replace(self, normalizations=normalizations)


@beartype_init(MODEL_SPEC_CONF)
@dataclass(frozen=True)
class AnchoringSpec:
    """Specification for anchoring latent factors to outcomes."""

    outcomes: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    """Mapping from factor names to outcome variable names."""
    free_controls: bool = False
    """Whether control coefficients are free in anchoring equations."""
    free_constant: bool = False
    """Whether the constant is free in anchoring equations."""
    free_loadings: bool = False
    """Whether loadings are free in anchoring equations."""
    ignore_constant_when_anchoring: bool = False
    """Whether to ignore constant when anchoring."""

    def __post_init__(self) -> None:  # noqa: D105
        object.__setattr__(
            self, "outcomes", ensure_containers_are_immutable(self.outcomes)
        )


@beartype_init(MODEL_SPEC_CONF)
@dataclass(frozen=True, init=False)
class ModelSpec:
    """Complete model specification.

    All fields are immutable to prevent accidental modifications.
    """

    _factors: MappingProxyType[str, FactorSpec]
    observed_factors: tuple[str, ...] = ()
    """Observed factor variable names."""
    controls: tuple[str, ...] = ()
    """Control variable names."""
    stagemap: tuple[int, ...] | None = None
    """Stage mapping for transition functions."""
    anchoring: AnchoringSpec | None = None
    """Anchoring specification."""
    n_mixtures: int = 1
    """Number of Gaussian-mixture components in the latent-factor distribution."""
    measurement_models: MappingProxyType[str, MeasurementModel] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Per-variable observation model (probit / Tobit / Gaussian). A measurement
    omitted from this mapping is Gaussian, so existing specs are unchanged."""
    missing_observed_factor_moments: MappingProxyType[str, tuple[str, str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Map an observed factor that may be missing to its `(mean, variance)` columns.

    Where the factor is missing for a person-period, the CHS filter treats it as
    `N(mean, variance)`, independent of the latent states, with both moments read from
    that person-period's row of the data, and integrates it out in the predict step.
    Where the factor is observed, the moment columns are ignored. An observed factor not
    listed here must never be missing. Only the CHS likelihood (and the filtered states
    built on it) integrates missing values out. Transition plots use the person-periods
    with all factors observed, and simulation requires complete observed factors. Fills
    are independent across periods, also those of a persistent factor. In CHS models
    with endogenous factors, positive-variance missing inputs in a physical period with
    an outgoing transition are not yet supported: both half-steps would need to carry
    the same missing input's joint posterior. Such inputs raise `NotImplementedError`;
    zero-variance fills, complete inputs, and terminal-only missing inputs remain
    supported.

    The unscented predict step allocates extra sigma points for all persons
    and periods. Only positive-variance inputs at that person and source period
    affect the weights and spread. A zero-variance fill is a direct substitution.
    """

    def __init__(
        self,
        factors: Mapping[str, FactorSpec],
        observed_factors: tuple[str, ...] = (),
        controls: tuple[str, ...] = (),
        stagemap: tuple[int, ...] | None = None,
        anchoring: AnchoringSpec | None = None,
        n_mixtures: int = 1,
        measurement_models: Mapping[str, MeasurementModel] | None = None,
        missing_observed_factor_moments: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        """Create ModelSpec, wrapping factors dict in MappingProxyType."""
        object.__setattr__(self, "_factors", ensure_containers_are_immutable(factors))
        object.__setattr__(self, "observed_factors", observed_factors)
        object.__setattr__(self, "controls", controls)
        object.__setattr__(self, "stagemap", stagemap)
        object.__setattr__(self, "anchoring", anchoring)
        object.__setattr__(self, "n_mixtures", n_mixtures)
        self._set_measurement_models(measurement_models)
        moments = dict(missing_observed_factor_moments or {})
        unknown = sorted(name for name in moments if name not in observed_factors)
        if unknown:
            msg = (
                f"missing_observed_factor_moments references {unknown}, which is not "
                f"an observed factor. Observed factors: {list(observed_factors)}."
            )
            raise ValueError(msg)
        object.__setattr__(
            self, "missing_observed_factor_moments", MappingProxyType(moments)
        )

    def _set_measurement_models(
        self, measurement_models: Mapping[str, MeasurementModel] | None
    ) -> None:
        """Validate measurement-model keys against the model's measures and store."""
        models = dict(measurement_models or {})
        known = self._measurement_names()
        unknown = sorted(name for name in models if name not in known)
        if unknown:
            msg = (
                f"measurement_models references {unknown}, which is not a measurement "
                f"variable in the model. Known measurements: {sorted(known)}."
            )
            raise ValueError(msg)
        object.__setattr__(
            self, "measurement_models", ensure_containers_are_immutable(models)
        )

    def _measurement_names(self) -> set[str]:
        """Return every measurement-variable name across all factors and periods."""
        return {
            meas
            for spec in self._factors.values()
            for period in spec.measurements
            for meas in period
        }

    def measurement_model(self, name: str) -> MeasurementModel:
        """Return the observation model for a measurement (Gaussian if unlisted)."""
        return self.measurement_models.get(name, GaussianMeasurement())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Create a ModelSpec from a dictionary (e.g. loaded from YAML).

        Args:
            d: A dictionary with keys like "factors", "observed_factors",
                "controls", "stagemap", "anchoring", "n_mixtures".

        Returns:
            A ModelSpec instance.

        Raises:
            ModelSpecInitializationError: If `d` contains an unrecognized top-level
                key. Silently dropping unknown keys hides typos and stale config
                blocks (e.g. an `estimation_options` mapping whose settings never
                take effect).

        """
        unknown = set(d) - _ALLOWED_MODEL_SPEC_KEYS
        if unknown:
            msg = (
                f"Unrecognized ModelSpec keys: {sorted(unknown)}. "
                f"Allowed keys: {sorted(_ALLOWED_MODEL_SPEC_KEYS)}."
            )
            raise ModelSpecInitializationError(msg)

        factors = {}
        auto_instruments: list[str] = []
        for name, spec in d["factors"].items():
            correction = None
            if "correction" in spec:
                cd = spec["correction"]
                kt = cd.get("kappa_terms")
                correction = CorrectionSpec(
                    instruments=tuple(cd["instruments"]),
                    state_predictors=tuple(cd.get("state_predictors", ())),
                    targets=tuple(cd.get("targets", ())),
                    kappa_degree=cd.get("kappa_degree"),
                    kappa_terms=(
                        {t: tuple(v) for t, v in kt.items()} if kt is not None else None
                    ),
                )
                auto_instruments.extend(
                    i for i in correction.instruments if i not in auto_instruments
                )
            normalizations = None
            if "normalizations" in spec:
                nd = spec["normalizations"]
                if "intercepts" not in nd:
                    n_periods = len(nd.get("loadings", []))
                    nd["intercepts"] = [{} for _ in range(n_periods)]
                normalizations = Normalizations(
                    loadings=tuple(nd["loadings"]),
                    intercepts=tuple(nd["intercepts"]),
                )
            factors[name] = FactorSpec(
                measurements=tuple(tuple(m) for m in spec["measurements"]),
                normalizations=normalizations,
                is_endogenous=spec.get("is_endogenous", False),
                transition_function=spec.get("transition_function"),
                has_production_shock=spec.get("has_production_shock", True),
                has_initial_distribution=spec.get("has_initial_distribution", True),
                af_state_role=spec.get("af_state_role", "dynamic"),
                correction=correction,
            )

        anchoring = None
        if "anchoring" in d:
            anchoring = AnchoringSpec(**d["anchoring"])

        stagemap = d.get("stagemap")

        # Auto-register control-function instruments as observed factors (deduped).
        observed = tuple(d.get("observed_factors", []))
        observed += tuple(i for i in auto_instruments if i not in observed)

        measurement_models = _parse_measurement_models(d.get("measurement_models"))
        moments = {
            name: (mean_col, var_col)
            for name, (mean_col, var_col) in d.get(
                "missing_observed_factor_moments", {}
            ).items()
        }

        return cls(
            factors=factors,
            observed_factors=observed,
            controls=tuple(d.get("controls", [])),
            stagemap=tuple(stagemap) if stagemap is not None else None,
            anchoring=anchoring,
            n_mixtures=d.get("n_mixtures", 1),
            measurement_models=measurement_models,
            missing_observed_factor_moments=moments,
        )

    @property
    def factors(self) -> MappingProxyType[str, FactorSpec]:
        """Immutable mapping of factor names to specifications."""
        return self._factors

    def _replace(self, **changes: Any) -> Self:  # noqa: ANN401
        """Return a new ModelSpec with the specified fields replaced."""
        return type(self)(
            factors=changes.get("factors", self.factors),
            observed_factors=changes.get("observed_factors", self.observed_factors),
            controls=changes.get("controls", self.controls),
            stagemap=changes.get("stagemap", self.stagemap),
            anchoring=changes.get("anchoring", self.anchoring),
            n_mixtures=changes.get("n_mixtures", self.n_mixtures),
            measurement_models=changes.get(
                "measurement_models", self.measurement_models
            ),
            missing_observed_factor_moments=changes.get(
                "missing_observed_factor_moments",
                self.missing_observed_factor_moments,
            ),
        )

    def with_transition_functions(
        self,
        transition_functions: dict[str, str | Callable],
    ) -> Self:
        """Return a new ModelSpec with transition functions added to factors.

        Args:
            transition_functions: Mapping from factor name to transition function.
                Can be strings (referencing built-in functions) or callables.

        Returns:
            New ModelSpec with transition functions set on factors.

        Raises:
            ValueError: If transition_functions keys don't match factor names.

        """
        if set(transition_functions.keys()) != set(self.factors.keys()):
            msg = (
                f"Transition function keys {set(transition_functions.keys())} "
                f"do not match factor keys {set(self.factors.keys())}"
            )
            raise ValueError(msg)

        new_factors = {
            name: spec.with_transition_function(transition_functions[name])
            for name, spec in self.factors.items()
        }
        return self._replace(factors=new_factors)

    def with_added_factor(
        self,
        name: str,
        spec: FactorSpec,
    ) -> Self:
        """Return a new ModelSpec with an additional factor.

        Args:
            name: Name of the new factor.
            spec: Specification for the new factor.

        Returns:
            New ModelSpec with the additional factor.

        """
        new_factors = dict(self.factors)
        new_factors[name] = spec
        return self._replace(factors=new_factors)

    def with_added_observed_factors(
        self,
        *names: str,
    ) -> Self:
        """Return a new ModelSpec with additional observed factors.

        Args:
            *names: Names of additional observed factors.

        Returns:
            New ModelSpec with the additional observed factors.

        """
        return self._replace(
            observed_factors=self.observed_factors + names,
        )

    def without_correction(self) -> Self:
        """Return a new ModelSpec with every `FactorSpec.correction` removed.

        Useful to run an estimator that does not implement the control-function
        correction (e.g. AF) on a spec authored for CHS.

        Returns:
            New ModelSpec with no control-function corrections.

        """
        new_factors = {
            name: replace(spec, correction=None)
            if spec.correction is not None
            else spec
            for name, spec in self.factors.items()
        }
        return self._replace(factors=new_factors)

    def with_correction(
        self,
        factor_name: str,
        correction: CorrectionSpec,
    ) -> Self:
        """Return a new ModelSpec attaching a control-function correction.

        Attaches `correction` to `factor_name` and auto-registers its instruments
        as observed factors (deduped against existing ones), so instruments are
        declared exactly once.

        Args:
            factor_name: The endogenous investment factor to correct.
            correction: The control-function specification.

        Returns:
            New ModelSpec with the correction attached and instruments registered.

        """
        corrected = replace(self.factors[factor_name], correction=correction)
        new_factors = {**self.factors, factor_name: corrected}
        new_observed = self.observed_factors + tuple(
            i for i in correction.instruments if i not in self.observed_factors
        )
        return self._replace(factors=new_factors, observed_factors=new_observed)

    def with_anchoring(
        self,
        anchoring: AnchoringSpec,
    ) -> Self:
        """Return a new ModelSpec with the given anchoring specification.

        Args:
            anchoring: New anchoring specification.

        Returns:
            New ModelSpec with the updated anchoring.

        """
        return self._replace(anchoring=anchoring)

    def with_controls(
        self,
        controls: tuple[str, ...],
    ) -> Self:
        """Return a new ModelSpec with the given controls.

        Args:
            controls: New control variable names.

        Returns:
            New ModelSpec with the updated controls.

        """
        return self._replace(controls=controls)

    def with_stagemap(
        self,
        stagemap: tuple[int, ...],
    ) -> Self:
        """Return a new ModelSpec with the given stagemap.

        Args:
            stagemap: New stage mapping.

        Returns:
            New ModelSpec with the updated stagemap.

        """
        return self._replace(stagemap=stagemap)

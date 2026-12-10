# Changes

This is a record of all past skillmodels releases and what went into them in reverse
chronological order. We follow [semantic versioning](https://semver.org/) and all
releases are available on [PyPI](https://pypi.org/project/skillmodels/).

## Unreleased

- Support probit and Tobit measurements (`ModelSpec.measurement_models`) in the CHS
  estimator in every period, via an exact half-line update under the Gaussian
  predicted state with moment-matched filtered states.
- Support ordered-probit measurements (`OrderedProbitMeasurement`) in the CHS
  estimator, the shared measurement kernel and `simulate_dataset`, with per-period
  cutpoint parameters.
- The shared measurement kernel evaluates the log probability of an ordered-probit
  category with `skillmodels.common.normal_terms.log_normal_interval_mass`, which keeps
  the finite mass and derivatives of arbitrarily narrow categories.
- `TobitMeasurement(interval_columns=(lo, hi))` observes a person either exactly or
  only by an interval of the latent response read from two data columns, with shared
  intercept, loadings and error SD (CHS; AF raises `NotImplementedError`).
- The configuration records (`ModelSpec`, `FactorSpec`, `CorrectionSpec`,
  `AnchoringSpec`, `Normalizations`, the measurement models and the three estimation
  options classes) are Pydantic dataclasses that validate every field and every
  container entry on construction and store one type per field: an `int` passed to a
  float field is stored as a `float`, a `list` as a `tuple`, a mapping as a frozen
  `MappingProxyType`. Booleans, strings and NumPy scalars are refused for numeric
  fields, and integer fields (counts, `stagemap`, `n_categories`) accept a Python
  `int` only. Invalid field data raises `ModelSpecInitializationError` or
  `OptionsInitializationError`, naming each failing field; domain checks keep raising
  `ValueError`.
- Behaviour changes: `ModelSpec(measurement_models=None)` and
  `ModelSpec(missing_observed_factor_moments=None)` are refused (pass `{}` or omit);
  `AFEstimationOptions(optimizer_options=None)` and
  `AMNEstimationOptions(optimizer_options=None)` likewise. `ModelSpec.factors` is a
  field rather than a property.
- Public functions convert a Python `int` passed to a `float` parameter to a `float`
  (`skillmodels._beartype_conf.entry_point`). The test suite checks internal code
  without the numeric tower, so internal code receives exactly the annotated type.

## 0.1.1

- Drop the unused `jaxopt` dependency.
- Migrate the deprecated pixi `[system-requirements]` CUDA tables to named
  per-platform virtual packages (`linux-64-cuda12`/`linux-64-cuda13`), and refresh the
  CI toolchain (pixi 0.71.2, updated GitHub Actions and pre-commit hooks).

## 0.1

- Add the Antweiler–Freyberger (AF) sequential MLE and the Attanasio–Meghir–Nix (AMN)
  estimators alongside the existing CHS Kalman filter, with a shared control-function
  correction, a public measurement-family interface on `ModelSpec`, and the AF
  source/destination calendar adapter.
- Add a GitHub Action to build and publish the package to PyPI on tagged releases.

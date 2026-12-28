# Changes

This is a record of all past skillmodels releases and what went into them in reverse
chronological order. We follow [semantic versioning](https://semver.org/) and all
releases are available on [PyPI](https://pypi.org/project/skillmodels/).

## Unreleased

- A custom transition function with the name of a built-in one, e.g. `linear` or
  `constant`, was treated like the built-in function. This gave wrong likelihoods, in
  part without a message. Its name is now recorded with the prefix `custom_`.
- AMN: parameters of custom transition functions can be negative also if one parameter is
  called `phi`, `rho`, `sigma` or `tfp`.
- **Breaking:** a parameter of a custom transition function cannot be called `cf` in a
  model with a `correction`. AMN overwrote it with the coefficient of the control
  function.
- **Breaking:** NaN is refused as argument of public functions and as fixed value; strings
  and booleans are refused in `fixed_params`; `fit_mixture_em` needs positive counts.
- **Breaking:** a policy cannot have both `period` and `aug_period`. Before, `period` was
  ignored.
- Require Python 3.15 and JAX 0.11.2. Older JAX versions do not accept a `frozendict` as
  argument of compiled functions, so estimation raised a `TypeError`.
- Exclude JAX 0.12.2. On CPUs, its compiler returned wrong `scores` for some persons, and
  hence wrong standard errors, without a message. Estimates were not affected in our
  checks. The versions 0.11.2 to 0.12.1 are correct.
- **Breaking:** public functions return `frozendict` and `tuple` where they returned
  `dict` and `list`, and model specifications store `frozendict` in place of
  `MappingProxyType`. A `frozendict` is not an instance of `dict`; copy it with
  `dict(...)` to change it. The `constraints` of `get_maximization_inputs` are still a
  list, as optimagic requires. `register_params` stores a tuple of names.
- Public functions take any mapping or sequence where they took only a `dict`, `list` or
  `tuple`.
- Constraints whose `loc` is a list or tuple of parameter names now also apply to the
  start values, to the constraints within an AF step, and to the checks of the
  normalizations. All such equality constraints, and probability constraints with a
  tuple, were skipped without a message.
- A selector that lists parameters as a tuple of tuples selects these parameters. pandas
  read it as one label per index level, which raised an error in anchored CHS models.
- **Breaking:** the arrays in estimation results are read-only.
- **Breaking:** CHS individual states for endogenous models now have one row per
  person and represented calendar period. Each factor uses its own measurement
  half. Investment is missing when the last period has no investment step.
- The figures of `get_transition_plots` hold their points as arrays. Plotly returned
  them in an encoded form.
- New functions return the data behind the figures as a DataFrame:
  `get_transition_plot_data`, `get_univariate_density_data` and
  `get_bivariate_density_data`.
- The grids of the density plots extend three bandwidths beyond the data and end at
  round numbers. They ended at the smallest and largest value of a person, which data
  providers may not allow to be published, and cut off the tails.
- `get_transition_plots` draws one line per quantile, told apart by dashes, if several
  periods and quantiles are shown. One line connected the points of all quantiles.
- `univariate_densities` draws its figures itself: Plotly 7 removed
  `create_distplot`, which left every figure empty with only a warning.
- Update the tooling to the current boilerplate: new pre-commit hooks (codespell, dead
  code, precise annotations, immutability, stale lock file on push), pixi 0.87, a fresh
  `pixi.lock`; ty resolves imports from `tests-cpu`, and the `type-checking`
  environment is gone.
- Fix AMN start values and estimates of models with a control function: the transition
  estimates of the skill factors were assigned to the wrong parameters when the
  transition was not `linear` or a member of the `log_ces` family.
- Pin `log_ces_general`'s exponents of the excluded instruments, which were free
  although their shares are zero.
- **Breaking:** in models with endogenous factors, factors with a transition function
  of the `log_ces` family are carried forward unchanged between the two halves of a
  period, as with all other functions. They went through a second CES function
  with free parameters, in which excluded instruments had an effect too.
- Models with a control function: fix the first-stage coefficients of the half-periods
  in which they have no effect. They were free, which made the information matrix
  singular.
- **Breaking:** with a control function, CHS keeps the excluded instruments out of the
  production of all state factors, as AMN does, not only of the `targets`.
- AMN: a registered transition function of the investment factor may take an instrument.
  It was fitted to the values of another factor. Transitions that take a factor without
  measurements in the period are left out of the estimates, with a warning.
- The `log_ces` family has finite derivatives at zero weights, and factors with a zero
  weight have no effect, however large their values are.
- CHS integrates missing observed factors out of the likelihood: name the columns with
  the mean and variance of each factor in `ModelSpec.missing_observed_factor_moments`.
  AF raises an error if such a factor has missing values.
- CHS: a missing control removes the measurements of that period, but no longer the
  observed factors that enter the transition.
- CHS applies the transition out of periods in which no measurement is declared. It was
  skipped, so the likelihood of models with such periods before the last measurement
  was wrong. Filtered states are labelled with their true period in these models, and
  include the predicted states of the periods without measurements.
- CHS start values: equality groups are pooled within the bounds of all members, and the
  projection onto linear constraints does not depend on how these are scaled.
- **Breaking:** `split_dataset` moved from `get_maximization_inputs` to
  `CHSEstimationOptions`, and `chs_options` is now required there and in the functions
  that return individual states.
- **Breaking:** in anchored CHS models with only linear or constant transitions, the
  shock SDs are in the scale of the factor, as in all other models and in
  `simulate_dataset`. They were in the scale of the anchoring outcome. To get the
  same likelihood with saved parameters, divide `shock_sds` by the loading of the
  outcome in the next period.
- **Breaking:** `ModelSpec.from_dict` rejects unknown top-level keys.
- **Breaking:** a non-finite likelihood or gradient raises an error. Set
  `CHSEstimationOptions(error_handling="continue")` to let the optimizer continue.
- `estimate_chs` accepts `lower_bounds` and `upper_bounds`, and moves the start values
  onto linear equality constraints. Fixed parameters and equality groups stay as they
  are; an error is raised if the bounds do not allow it.
- CHS freezes each filter after its last observed measurement or anchoring outcome.
  This preserves the likelihood and protects its gradient from predictions on
  inactive inputs. Transitions used for later observations still need finite
  values and derivatives. Subsequent filtered states are missing, so state
  ranges and variance decompositions can change.
- Transition plots use the person-periods in which all factors are observed.
- Support probit and Tobit measurements (`ModelSpec.measurement_models`) in the CHS
  estimator in every period, via an exact half-line update under the Gaussian
  predicted state with moment-matched filtered states.
- CHS processes the Gaussian measurements of a period before its probit and Tobit
  measurements, because only the update for the latter is an approximation. The
  likelihood does not depend on the position of the Gaussian measurements among the
  limited ones, but it depends on the order of the limited ones.
  The rows of the parameter index follow this order, so match saved parameters by
  index, not by position.
- Support ordered-probit measurements (`OrderedProbitMeasurement`) in the CHS
  estimator and `simulate_dataset`, with per-period
  cutpoint parameters. Neighbouring cutpoints keep a distance of at least
  `CHSEstimationOptions.bounds_distance` (or 1e-6, if larger). `estimate_chs` raises an error if
  the data do not determine the cutpoints of a category without observations, or the
  intercept of a probit that is constant in a period or of a Tobit with all
  observations at the same bound.
- Tobit values that are stored in 32 bit and equal to the rounded bound are censored.
- **Breaking:** Tobit values beyond a bound raise an error. They were censored without a
  message. CHS also refuses a Tobit measurement with one uncensored value and no
  censoring in a period. AF also refuses probit values other than 0 and 1.
- **Breaking:** `decompose_measurement_variance` leaves out probit and Tobit measurements
  with a warning.
- CHS start values: free cutpoints move if fixed or tied cutpoints would put them in the
  wrong order.
- User constraints in `estimate_chs` cannot fix the error SD of a probit or the first
  cutpoint to another value than the normalization.
- CHS scores anchoring outcomes after all measurements of a period, also after limited
  ones.
- `simulate_dataset` also returns the simulated measurements (`"aug_observed_data"`).
- `simulate_dataset` returns missing values of (ordered) probit measurements if a
  control is missing. It returned a category.
- `estimate_chs` maximizes with `optimagic.maximize` and then computes the inference
  with `estimagic.estimate_ml`. An estimate at the bound of a `LinearConstraint` no
  longer raises an error because of rounding.
- `TobitMeasurement(interval_columns=(lo, hi))` observes a person either exactly or
  only by an interval of the latent response read from two data columns, with shared
  intercept, loadings and error SD (CHS; AF raises `NotImplementedError`). Start values
  take the mean of the finite ends.
- `get_maximization_inputs` returns `scores`, the derivatives of the per-observation
  log-likelihoods. `estimate_chs` uses them for the standard errors in place of
  numerical derivatives. Set `estimate_ml_options={"jacobian": None}` for the latter.
- `estimate_chs` raises an error for optimizers that need a least-squares or likelihood
  structure or are not installed, before it computes start values.
- The configuration records (`ModelSpec`, `FactorSpec`, `CorrectionSpec`,
  `AnchoringSpec`, `Normalizations`, the measurement models and the three estimation
  options classes) are Pydantic dataclasses that validate every field and every
  container entry on construction and store one type per field: an `int` passed to a
  float field is stored as a `float`, a `list` as a `tuple`, a mapping as a frozen
  `MappingProxyType`. Booleans, strings and NumPy scalars are refused for numeric
  fields, and integer fields (counts, `stagemap`, `n_categories`) accept a Python
  `int` only. NaN and counts below one are refused. Invalid field data raises `ModelSpecInitializationError` or
  `OptionsInitializationError`, naming each failing field; domain checks keep raising
  `ValueError`.
- Behaviour changes: `ModelSpec(measurement_models=None)` and
  `ModelSpec(missing_observed_factor_moments=None)` are refused (pass `{}` or omit);
  `AFEstimationOptions(optimizer_options=None)` and
  `AMNEstimationOptions(optimizer_options=None)` likewise. `ModelSpec.factors` is a
  field rather than a property.
- Policies of `simulate_dataset` and `simulate_policy_effect` accept only the documented
  keys, with numbers (also NumPy scalars) for `effect_size` and `standard_deviation`.
- **Breaking:** a policy with `"period"` on an endogenous factor shifts the value of the
  factor in that period. It shifted the value carried over from the previous period, so
  the effect was scaled by the coefficient of the lag. Policies in the last period are
  applied; they were ignored. An unknown factor, or a period in which the factor has no
  value, raises `SimulationCallError`.
- **Breaking:** in models with a `CorrectionSpec`, policies do not change the unexplained
  part of investment in any period. A policy on investment counted as unexplained, so
  its simulated effect was the sum of the production coefficient and the `kappa` terms.
  Estimates do not change. Simulate policies in such models again.
- `simulate_policy_effect` compares simulations with the same shocks also without a
  `seed` and for policies with a positive `standard_deviation`.
- **Breaking:** if `AnchoringSpec.outcomes` lists the factors in another order than the
  model, each factor gets the loading and the constant of its own outcome. They were
  interchanged, so the likelihood changes and such models must be estimated again. An
  unknown factor in `outcomes` raises an error.
- `ModelSpec.from_dict` also refuses unknown keys of factors, normalizations and
  measurement models. A misspelled key was ignored.
- The likelihood functions accept an integer `value` column in the params and refuse
  strings and booleans.
- Pickled `ModelSpec` objects of version 0.1.1 and later can still be loaded. If they contain
  NumPy scalars, build them again from Python numbers.
- Public functions convert a Python `int` passed to a `float` parameter to a `float`,
  also inside tuples and lists, and refuse booleans for numbers (`skillmodels._beartype_conf.entry_point`). The test suite checks internal code
  without the numeric tower, so internal code receives exactly the annotated type.
- Errors of the CHS estimator about invalid values of limited measurements name the
  measurement and the period.
- CHS start values of models with limited measurements: a period without any observation
  of a measurement is treated like a period in which it is constant.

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

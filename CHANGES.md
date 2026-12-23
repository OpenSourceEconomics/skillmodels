# Changes

This is a record of all past skillmodels releases and what went into them in reverse
chronological order. We follow [semantic versioning](https://semver.org/) and all
releases are available on [PyPI](https://pypi.org/project/skillmodels/).

## Unreleased

- Require Python 3.15.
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

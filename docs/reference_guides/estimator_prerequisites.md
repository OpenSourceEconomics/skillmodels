# Estimator Prerequisites — When to Use Which

skillmodels ships three estimators for the same family of nonlinear dynamic latent
factor models — CHS, AF, and AMN. They accept the same structural `ModelSpec`, but they
differ in what data features and model constructs they actually support. Pick an
estimator by checking your model against the prerequisites below **before** estimating;
a feature one estimator handles natively may be rejected, ignored, or silently
restricted by another.

A statement that a model uses, say, `ModelSpec.measurement_models` does **not** imply
uniform support: measurement-family handling in particular differs sharply across the
three estimators.

## Prerequisites matrix

| Dimension             | CHS                                                                                                                                                                                                                                                                                                                                      | AF                                                                                                                                                                                           | AMN                                                                                                                                                                                       |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Estimator             | Joint maximum likelihood with square-root Gaussian-component filtering.                                                                                                                                                                                                                                                                  | Sequential period-by-period likelihood with Halton integration.                                                                                                                              | Three stages: Gaussian-mixture EM → minimum distance → simulate-and-regress.                                                                                                              |
| Latent distribution   | Finite mixture of Gaussian initial states via `ModelSpec.n_mixtures`; Gaussian component filtering thereafter.                                                                                                                                                                                                                           | Initial finite mixture plus sequentially carried distributions; Halton nodes approximate the integrals.                                                                                      | Stage-1 Gaussian mixture over the augmented measurement vector; `n_mixtures` sets the component count.                                                                                    |
| Measurement families  | **Gaussian, probit, ordered probit and Tobit in every period**: a probit, ordered-probit or censored Tobit observation contributes its exact probability under the Gaussian predicted state and updates the state to its exact posterior mean and covariance (assumed-density filtering). Limited outcomes cannot be anchoring outcomes. | **Initial period only**: probit/Tobit measurement families are honoured at the period-0 measurement system; transition periods ($t \geq 1$) fall back to an all-Gaussian measurement kernel. | **Gaussian only**: `estimate_amn` raises `NotImplementedError` if `ModelSpec.measurement_models` declares any probit/Tobit measurement.                                                   |
| Missing data          | Gaussian measurement updates skip individually missing measurements. Missing observed factors are integrated out if `ModelSpec.missing_observed_factor_moments` names their mean and variance columns.                                                                                                                                   | Measurement masks skip missing rows in the per-step likelihood contributions.                                                                                                                | `mixture_em_method="complete_case"` (default) or `"missing_data"` (marginalises over missing entries under MAR); never-observed columns require `allow_never_observed_measurements=True`. |
| Endogenous investment | Reconstructed endogenous factors plus a full `CorrectionSpec` control-function basis.                                                                                                                                                                                                                                                    | Reconstructed endogenous investment with independent shocks (source/destination calendar adapter); rejects `CorrectionSpec` / nonzero `kappa`.                                               | Endogenous investment in Stage 3; correction support is a linearised control-function term, narrower than CHS.                                                                            |
| Corrections           | Full `CorrectionSpec` / `kappa` polynomial basis in the processed transition DAG.                                                                                                                                                                                                                                                        | Not implemented — the validator raises if a `CorrectionSpec` is attached.                                                                                                                    | Linear `cf` term only; a higher-order `kappa_terms` request raises.                                                                                                                       |
| Custom transitions    | Built-ins and `@register_params` callables.                                                                                                                                                                                                                                                                                              | Built-ins and `@register_params` callables.                                                                                                                                                  | Built-ins and `@register_params` callables via the Stage-3 generic NLS path, but `log_ces` / `log_ces_with_constant` reject fixed parameters there.                                       |
| `fixed_params`        | Honoured through the shared parameter index.                                                                                                                                                                                                                                                                                             | Honoured (with public `constraints=` limited to `select_by_loc` equality groups).                                                                                                            | Honoured only for the categories each stage estimates (Stage-2 loadings/intercepts/SDs, Stage-3 `transition`); other categories raise. `start_params` and `constraints` raise.            |
| Normalization         | Shared `Normalizations` / `fixed_params` / equality constraints. The checker is a precheck, not an identification proof.                                                                                                                                                                                                                 | Same public `ModelSpec`, with the AF-specific source/destination calendar and `af_state_role` metadata.                                                                                      | Stage-2 imposes its own structural moment restrictions and a mean-zero mixture convention.                                                                                                |
| Anchoring             | Supported through `get_maximization_inputs` / the CHS path.                                                                                                                                                                                                                                                                              | Not part of the AF likelihood; downstream visualization only.                                                                                                                                | Not wired through the AMN stages (the result reports unanchored scales).                                                                                                                  |
| Cost / scaling        | Potentially expensive joint ML; the JAX square-root filter helps numerical stability.                                                                                                                                                                                                                                                    | Sequential but quadrature-heavy; cost grows with node count and state dimension.                                                                                                             | Fast when the stages are well behaved; the cluster bootstrap is expensive because it re-estimates every stage.                                                                            |
| Use it for            | Likelihood benchmark, anchoring, correction-heavy models, Gaussian measurement systems.                                                                                                                                                                                                                                                  | Sequential AF-style models, initial-period limited measurements, period-by-period diagnostics.                                                                                               | Mixture-heavy Gaussian-measurement models, fast start values for CHS, Stage-1/2 structural diagnostics.                                                                                   |

## Reading the matrix

- **Measurement families** are the sharpest divide. If any measurement is probit or
  Tobit, AMN rejects the model outright, AF honours it only at the initial period, and
  CHS honours it in every period. CHS evaluates each probit/Tobit observation exactly
  given the Gaussian predicted state, then approximates the filtered state by the
  Gaussian with the exact posterior mean and covariance, so its likelihood is an
  approximation once later measurements depend on that state. Within a period, CHS
  therefore processes all Gaussian measurements first, whatever order the factors list
  them in. The rows of the parameter index follow the same order. A probit measurement's
  `meas_sds` entry stays in the parameter index, fixed to 1; a Tobit measurement keeps a
  free `meas_sds`. CHS start values (`"amn"`, `"spearman"`) come from a Gaussian working
  copy of the model.
- **Size of the approximation.** The maximizer of the CHS likelihood is not a consistent
  estimator if limited measurements carry most of the information on a factor, and it
  depends on the order in which the factors list the limited measurements. In
  simulations of one factor with six probit measurements and no other information, we
  compared it with the exact maximum likelihood estimates (quadrature). The loadings
  differed by up to 7% if the measurements were listed with increasing loadings. With
  decreasing loadings, the loading of the first measurement was 16% too large and the
  others were up to 10% too small. The differences are small if Gaussian measurements
  carry much of the information. The default standard errors use the outer product of
  the gradients, which assumes a correct likelihood. For sandwich standard errors,
  estimate the Hessian (`estimate_ml_options={"hessian": None}`) and use
  `likelihood_result.se(method="robust")`.
- **Tobit with intervals** (`TobitMeasurement(interval_columns=(lo, hi))`): an
  observation without a value can have an interval of the latent response, read from two
  data columns. CHS supports this in every period; AF and AMN estimation reject it. The
  docstring of the class states the assumptions. `simulate_dataset` draws values and no
  intervals, so add the two columns before you estimate with simulated data.
- **Ordered probit** (`OrderedProbitMeasurement(n_categories=K)`, integer codes
  `0..K-1`) is supported by CHS in every period: the first and last categories are
  probit half-line events, an interior category conditions the state on the interval
  between two cutpoints. Its `meas_sds` is fixed to 1; the cutpoints are parameters
  `("cutpoints", period, measure, "cutpoint_k")`, `k = 1..K-1`, with `cutpoint_1` fixed
  to 0 and neighbouring cutpoints of a period at least
  `CHSEstimationOptions.bounds_distance` (or 1e-6, if larger) apart. Tie cutpoints
  across periods with equality constraints. If you tie a cutpoint, tie all lower
  cutpoints of the same periods, too, because optimagic limits the number of linear
  constraints. `estimate_chs` raises an error if a category has no observations in a
  period and its cutpoints are neither fixed nor tied to a period in which the category
  is observed. The same holds for the intercept of a probit that is constant in a period
  and of a Tobit with all observations at the same bound. AF and AMN estimation reject
  ordered measures.
- **Endogeneity corrections** flow through `FactorSpec.correction` (a `CorrectionSpec`).
  CHS reads the full polynomial `kappa` basis; AMN keeps only the linear term; AF
  rejects the correction entirely (its endogenous-investment handling is the
  reconstructed-factor calendar adapter, not a control function).
- **`start_params` / `constraints`** are CHS/AF concepts; AMN raises on both.

See [How to compare estimators](../how_to_guides/how_to_compare_estimators.md) for an
overlay of all three on the same data with confidence intervals, and
[Endogeneity Corrections](endogeneity_corrections.md) for the `CorrectionSpec`
interface.

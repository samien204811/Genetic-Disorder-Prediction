# Genetic Disorder Prediction

## Comprehensive Technical Project Overview

> **Project:** Genetic Disorder Prediction\
> **System:** Genetic Disorder Diagnostic Suite\
> **Primary approaches:** GA-optimized classical ensemble and
> uncertainty-aware TabularResNet\
> **Artifact formats:** Joblib model bundles and standalone evaluation
> reports\
> **Project status:** Experimental machine-learning research and
> benchmarking framework

---

## 1. Project at a Glance

Genetic Disorder Prediction is an experimental machine-learning project
that investigates how structured genetic, pedigree, demographic, and
laboratory information can be used to classify genetic-disorder
categories.

The project is built around a practical challenge: a prediction system
should not be judged only by how often it predicts the correct class. It
should also be evaluated on whether its probabilities are meaningful,
how it behaves when important measurements are missing, how uncertain it
is about individual predictions, and when a case should be escalated for
human review.

To investigate these questions, the project compares two complementary
model families:

- **GA-v2 --- Genetic Algorithm-optimized ensemble:** a classical
  machine-learning ensemble that combines calibrated estimators using
  optimized non-negative weights, optional meta-stacking, temperature
  scaling, and confidence-based triage.
- **TabularResNet v2 --- uncertainty-aware neural ensemble:** a
  PyTorch residual network designed for structured data, with gated
  residual blocks, explicit missingness indicators, multiple
  independently trained members, probability calibration, uncertainty
  decomposition, and Integrated Gradients explanations.

The evaluation framework compares the models on common held-out data and
examines predictive performance, calibration, class balance, triage
behaviour, robustness to missing critical laboratory measurements, and
inference latency. It also provides graphical and written reports
intended to make the results understandable to both technical and
non-technical readers.

### 1.1 What the project investigates

---

Research question How the project investigates it

---

Can an ensemble classify disorder GA-optimized combination of
categories from structured calibrated classical estimators
features?

Can a neural model learn useful Gated residual architecture for
non-linear feature interactions? tabular data

Are predicted probabilities Temperature scaling, log loss,
reliable? Brier score, and expected
calibration error

Does the model behave differently Controlled missing-lab stress
when important labs are testing
unavailable?

Can uncertainty help identify cases Confidence and margin gates, plus
that need review? neural ensemble entropy

Are observed model differences Paired bootstrap confidence
meaningful? intervals on shared test-set
resamples

Can model behaviour be inspected? Parameter inspection,
computation-graph tracing,
heatmaps, and Integrated Gradients

---

### 1.2 Scope and safety

This is a research and benchmarking framework. It is **not** a
clinically validated medical device, diagnostic assay, or substitute for
professional medical judgement. Model outputs are experimental
predictions, not medical diagnoses. No threshold, routing policy, or
prediction should be used for patient care without appropriate clinical,
regulatory, privacy, fairness, and prospective validation.

---

## 2. Problem Definition

### 2.1 Prediction task

The system is designed around a supervised multi-class classification
task. Given a structured feature vector describing a case, a model
estimates a probability distribution over the disorder classes
represented in the training data.

For an input feature vector

\[ x = \[x_1, x_2, `\ldots`{=tex}, x_d\], \]

the model produces a probability vector

\[ `\hat{p}`{=tex}(y `\mid `{=tex}x) =
\[`\hat{p}`{=tex}(y=0`\mid `{=tex}x),`\ldots`{=tex},`\hat{p}`{=tex}(y=C-1`\mid `{=tex}x)\],
\]

where (C) is the number of target classes. The predicted class is
normally the class with the highest estimated probability:

\[ `\hat{y}`{=tex} = `\arg`{=tex}`\max`{=tex}\_c
`\hat{p}`{=tex}(y=c`\mid `{=tex}x). \]

The probability vector contains more information than the predicted
label alone. For example, a prediction with one dominant class is
different from a prediction where several classes have similar
probabilities. The project therefore evaluates both class predictions
and probability quality.

### 2.2 Why this is more than ordinary classification

A useful experimental prediction system needs to consider several
dimensions:

1.  **Predictive discrimination:** Does it distinguish the target
    classes?
2.  **Class-wise performance:** Does it perform reasonably across
    classes rather than favouring frequent classes?
3.  **Calibration:** Do probability estimates correspond reasonably to
    observed correctness frequencies?
4.  **Missing-data behaviour:** Does performance or confidence change
    when important measurements are unavailable?
5.  **Uncertainty:** Can the system identify predictions for which the
    model has limited confidence or substantial model disagreement?
6.  **Operational cost:** How much time does inference require?
7.  **Interpretability:** Can an analyst inspect which input features
    influenced a neural prediction?

These dimensions are evaluated separately. A strong result on one metric
does not automatically imply strength on the others.

---

## 3. Input Data and Feature Schema

The evaluation and neural-network modules resolve feature names from
`FEATURES` in the active environment and use an eight-column fallback
schema when that definition is unavailable.

### 3.1 Expected feature schema

---

Feature Domain Meaning in the Processing /
project evaluation role

---

`age` Demographic Age-related context Numeric
preprocessing;
missingness
indicator when
applicable

`maternal_gene` Genetic Maternal genetic Numeric
indicator or encoded preprocessing;
signal missingness
indicator when
applicable

`paternal_gene` Genetic Paternal genetic Numeric
indicator or encoded preprocessing;
signal missingness
indicator when
applicable

`family_history` Pedigree Familial or Numeric
inherited-history preprocessing;
signal missingness
indicator when
applicable

`mito_dysfunction_score` Biomarker Mitochondrial Numeric
dysfunction-related preprocessing;
score missingness
indicator when
applicable

`hemoglobin_g_dl` Laboratory Hemoglobin Numeric
measurement in g/dL preprocessing;
missingness
indicator when
applicable

`sweat_chloride_mmol_l` Critical Sweat chloride Explicitly
laboratory measurement in mmol/L eligible for
missing-lab
stress testing

`brca1_expr` Critical BRCA1 Explicitly
laboratory / expression-related eligible for
expression measurement missing-lab
stress testing

---

The names describe the expected input schema; they do not establish that
the values are clinically validated biomarkers, that they are measured
consistently across institutions, or that a model has learned a causal
genetic relationship.

### 3.2 Data characteristics considered

The framework is intended to accommodate tabular cohorts that may
contain:

- Multiple disorder classes and unequal class frequencies.
- Numeric genetic or pedigree indicators.
- Continuous biomarker and laboratory measurements.
- Missing values in selected columns.
- Non-finite values such as positive or negative infinity.
- Outliers and heavy-tailed laboratory measurements.
- Non-linear relationships and interactions between features.

The project overview describes synthetic and semi-synthetic
data-generation considerations for controlled experiments. These include
class-conditional feature profiles, non-linear interactions, injected
outliers, and different missingness mechanisms. These are design
considerations for testing the pipeline; they should not be interpreted
as proof that every listed mechanism is present in a particular dataset.

### 3.3 Missingness: natural and simulated

Missing data is treated as an explicit modelling concern rather than
simply an inconvenience.

Three common missingness concepts are relevant:

- **MCAR --- Missing Completely At Random:** missingness is unrelated
  to observed or unobserved values.
- **MAR --- Missing At Random:** missingness can be explained by other
  observed variables.
- **MNAR --- Missing Not At Random:** the probability of missingness
  depends on the missing value itself or another unobserved factor.

The framework preserves natural missingness patterns in the
training/validation data and can apply controlled masking to selected
laboratory features during evaluation. This makes it possible to inspect
how model outputs change when part of the input information is
unavailable.

### 3.4 Preprocessing and data hygiene

The neural classifier applies a consistent preprocessing pipeline:

1.  **Feature-order control:** DataFrame columns are aligned with the
    feature order recorded during fitting. Missing required columns
    cause an error rather than silently changing the input
    representation.
2.  **Non-finite handling:** Positive and negative infinity are
    converted to missing values.
3.  **Median imputation:** Per-feature medians are calculated from the
    training data. All-missing columns fall back to `0.0`.
4.  **Standardization:** Imputed values are transformed using
    training-set means and scales. Very small scales are clamped to
    avoid division by zero.
5.  **Outlier clipping:** Standardized values are clipped using the
    configured `clip_value` (described as `6.0` in the project
    configuration).
6.  **Missingness indicators:** Selected features receive binary mask
    indicators, allowing the network to distinguish an observed value
    from an imputed value.

The stored preprocessing state includes `median_`, `mean_`, `scale_`,
`fill_scaled_`, `mask_cols_`, and `critical_idx_`. Inference should
reuse these training-time values rather than recalculating statistics
from incoming test or production data.

---

## 4. System Architecture

The project follows a comparative architecture: two different model
families are trained and evaluated through a shared reporting framework.

```mermaid
flowchart TD
    A["Structured genetic, pedigree, demographic and lab data"]
    B["Input validation and feature alignment"]
    C["Preprocessing: imputation, scaling, clipping and masks"]
    D["Training / validation / held-out test data"]
    E["GA-v2 classical ensemble"]
    F["TabularResNet v2 neural ensemble"]
    G["Probability calibration and class alignment"]
    H["Prediction and uncertainty evaluation"]
    I["Paired comparison and missing-lab stress tests"]
    J["Metrics, figures and HTML report"]

    A --> B --> C --> D
    D --> E
    D --> F
    E --> G
    F --> G
    G --> H --> I --> J
```

### 4.1 Shared evaluation principle

Both models are evaluated using the same held-out split and a consistent
class ordering. This is important because comparing models on different
test examples can confound the effect of the model with the effect of
the sample composition.

The evaluation layer aligns probability columns and labels to a common
`target_names` ordering before calculating metrics. Class alignment
should be checked whenever the label encoding or set of classes changes.

### 4.2 Main components

---

Component Responsibility

---

Data and preprocessing layer Feature schema, input validation,
missingness handling, imputation
and scaling

GA-v2 model layer Classical estimator ensemble and
optimized combination weights

TabularResNet v2 layer Neural ensemble training,
calibration and uncertainty
estimation

Inspection utilities Model parameters, graph tracing and
weight visualizations

Evaluation layer Predictive, calibration, triage,
robustness and latency metrics

Reporting layer Executive summaries, comparison
tables, figures and HTML reports

Artifact layer Persisted model bundles and
portable neural checkpoints

---

---

## 5. Model A --- GA-v2 Genetic Algorithm-Optimized Ensemble

### 5.1 Purpose

GA-v2 combines multiple classical estimators into a single
probability-producing classifier. Instead of relying on one estimator,
the ensemble combines the probability outputs of its members using
non-negative weights optimized through a Genetic Algorithm.

The wrapper is described as `GAEnsembleWrapper` and is serialized within
`best_disorder_model.joblib`.

### 5.2 Ensemble composition

The project design supports calibrated classical estimators such as:

- Gradient-boosted tree models.
- Random forest and extra-trees models.
- Linear classifiers.
- Support-vector-machine-based classifiers.
- Calibrated voting or other probability-producing members.

The actual members and their order are represented by the saved model
bundle; the list above describes supported model families rather than a
guarantee that every family appears in every trained artifact.

### 5.3 Weighted probability aggregation

Conceptually, if member (i) produces a probability vector
(p_i(y`\mid `{=tex}x)) and has a non-negative weight (w_i), the ensemble
combines member outputs as:

\[ p\_{`\text{ensemble}`{=tex}}(y`\mid `{=tex}x) =
`\frac{\sum_{i=1}^{K} w_i p_i(y\mid x)}`{=tex}
{`\sum`{=tex}\_{i=1}\^{K}w_i}. \]

The exact implementation may also incorporate an optional
meta-classifier. The wrapper metadata includes:

- `calibrated_models`
- `model_order`
- `weights`
- `meta_clf`
- `stack_blend`
- `temperature`
- `classes_`

### 5.4 Meta-stacking and temperature scaling

When enabled, the meta-classifier provides an additional learned
combination of model outputs. `stack_blend` controls the blend between
the weighted ensemble and the stacking component.

A post-hoc temperature parameter adjusts the sharpness of the final
probability distribution. For logits (z), temperature scaling can be
expressed as:

\[ p_i = `\frac{\exp(z_i/T)}`{=tex} {`\sum`{=tex}\_j
`\exp`{=tex}(z_j/T)}. \]

A higher temperature generally softens the probability distribution; a
lower temperature makes it sharper. Temperature scaling changes
confidence values, not the underlying ordering of logits for a fixed
example.

### 5.5 Confidence and margin triage

The GA-v2 bundle can include a `triage_gate` containing:

- `min_confidence`: minimum top-class confidence.
- `min_margin`: minimum difference between the largest and
  second-largest class probabilities.
- `class_confidence_multipliers`: optional class-specific confidence
  adjustments.

Cases that fail the configured acceptance conditions can be marked for
review rather than automatically accepted by the experimental routing
logic.

The gate is a routing mechanism, not a guarantee that accepted
predictions are correct or that rejected predictions are incorrect.
Thresholds require independent validation.

### 5.6 Persisted artifact

**`best_disorder_model.joblib`**

The bundle is described as containing the model wrapper and may also
contain:

- `model_name`
- `label_encoder`
- `triage_gate`

Because Joblib uses Python object serialization, loading a bundle that
references custom classes requires those class definitions to be
importable in the loading environment. A stable Python module is
preferable to defining a serialized class only inside a notebook or a
script's `__main__` namespace.

---

## 6. Model B --- TabularResNet v2

### 6.1 Purpose

TabularResNet v2 is a PyTorch neural model designed for structured
clinical/genetic feature vectors. It uses residual learning to build a
deeper representation while gating each residual update. It also
conditions the network on missingness indicators so that an imputed
value is not treated as though it had been directly observed.

The scikit-learn-compatible wrapper is `DisorderResNetClassifier`; the
underlying neural architecture is `TabularDisorderResNet`.

### 6.2 Architecture

The network contains three principal stages:

1.  **Input projection:** maps the input feature vector into a hidden
    representation using a linear layer, normalization, and SiLU
    activation.
2.  **Gated residual stack:** applies a sequence of residual blocks.
3.  **Classification head:** maps the final hidden representation to
    class logits.

Each residual block contains:

- A main branch:
  `LayerNorm → Linear(dim, 2 × dim) → SiLU → Dropout → Linear(2 × dim, dim) → Dropout`.
- A gating branch: `LayerNorm → Linear(dim, dim) → Sigmoid`.
- A gated residual update:

\[ h\_{`\text{out}`{=tex}} = h + g(h)`\odot `{=tex}F(h), \]

where (F(h)) is the learned residual transformation, (g(h)) is the
sigmoid gate, and (`\odot`{=tex}) denotes element-wise multiplication.

The final linear layer of the residual branch is zero-initialized. This
makes a residual block begin as an identity mapping, helping stabilize
the initial behaviour of the residual stack.

### 6.3 Training strategy

The training process includes several mechanisms intended to improve
optimization stability:

---

Mechanism Role

---

Stratified validation split Preserves class representation in
member-specific validation data

AdamW Optimizer with parameter-group
weight decay

Linear warmup Gradually increases the learning
rate at the start of training

Cosine schedule Decays the learning rate after
warmup

Class weighting Optionally compensates for class
imbalance

Label smoothing Softens hard training targets

Input noise Adds Gaussian noise to scaled
numeric features

Mask augmentation Simulates missing observations
during training

EMA weights Maintains a smoothed set of model
parameters

Gradient checks Detects non-finite gradients and
unstable updates

Backtracking Restores a prior best state and
reduces the learning-rate scale
after instability

---

Weight decay is applied to weight tensors while normalization parameters
and biases are assigned a zero weight-decay value.

### 6.4 Missingness-aware training

The network can augment training examples by randomly masking selected
features. For a masked feature, the scaled input is replaced by the
stored imputation value and the corresponding missingness flag is set.

Critical features can use a separate augmentation probability from other
features. This allows the training process to expose the network to
incomplete input patterns rather than relying exclusively on complete
rows.

### 6.5 Ensemble members

TabularResNet v2 trains multiple members using different deterministic
seeds. Their calibrated probability outputs are averaged to obtain the
ensemble prediction.

The wrapper exposes a scikit-learn-style interface, including:

- `fit`
- `predict`
- `predict_proba`
- `predict_proba_members`
- `predict_with_uncertainty`
- `explain`
- `save_portable`
- `load_portable`

The `net_` property provides backward-compatible access to the first
network member.

### 6.6 Per-member temperature calibration

Each member fits a scalar temperature on validation logits using L-BFGS.
The temperature is constrained to the interval (\[0.5, 3.0\]) and is
retained only when it improves validation cross-entropy relative to the
unscaled temperature (T=1).

The calibrated member probabilities are calculated in `float64`, then
averaged across members.

### 6.7 Uncertainty decomposition

The neural ensemble estimates total, aleatoric, and epistemic
uncertainty using entropy.

Let (p_m) be the probability vector from member (m), and let
(`\bar `{=tex}p) be the mean probability vector:

\[ `\bar `{=tex}p = `\frac{1}{M}`{=tex}`\sum`{=tex}\_{m=1}\^{M}p_m. \]

The project uses:

\[ H\_{`\text{total}`{=tex}} = H(`\bar `{=tex}p), \]

\[ H\_{`\text{aleatoric}`{=tex}} =
`\frac{1}{M}`{=tex}`\sum`{=tex}\_{m=1}\^{M}H(p_m), \]

\[ H\_{`\text{epistemic}`{=tex}} =
`\max`{=tex}(H\_{`\text{total}`{=tex}}-H\_{`\text{aleatoric}`{=tex}},0).
\]

Interpretation:

- **Total entropy** measures the uncertainty in the ensemble's average
  predictive distribution.
- **Aleatoric entropy** represents uncertainty that remains within
  individual member predictions.
- **Epistemic entropy** estimates uncertainty associated with
  disagreement between ensemble members.

These quantities are model-derived indicators. They are not
automatically calibrated probabilities of error, and they should not be
interpreted as clinical risk scores.

### 6.8 Integrated Gradients explanations

The `explain()` method uses Integrated Gradients to estimate how input
features contribute to a selected class score.

The implementation integrates gradients along multiple midpoint steps
from a baseline consisting of zeroed standardized values and
no-missingness flags to the observed feature representation.
Numeric-feature and missingness-flag attributions are then combined into
one attribution per original feature.

Attributions describe the behaviour of the trained model relative to the
selected baseline. They do not establish causality, biological
mechanism, or clinical significance.

---

## 7. Training, Evaluation and Reporting Workflow

The project is organized as a repeatable workflow from input preparation
through model comparison and report generation.

### 7.1 End-to-end stages

---

Stage Activity Main output

---

01 --- Prepare Resolve feature Consistent
columns, labels, train/validation/test
missing values and data inputs
splits

02 --- Train Fit GA-v2 and Trained model objects
TabularResNet v2

03 --- Calibrate Apply probability Calibrated probability
calibration using outputs
validation data

04 --- Inspect Examine network Parameter summaries and
parameters, graph optional visualizations
structure and weights

05 --- Evaluate Compute predictive, Model scorecards
calibration and  
 operational metrics

06 --- Stress-test Mask selected critical Degraded-input
laboratory measurements comparison

07 --- Compare Use shared test Confidence intervals
examples and paired and comparative
bootstrap resampling verdicts

08 --- Report Generate plots, PNG and HTML reports
executive summaries and
HTML output

---

### 7.2 Model inspection

The project includes utilities for inspecting neural-network internals:

- Named parameter tables, including per-member and total parameter
  counts.
- `torch.fx.symbolic_trace` inspection of the tabular network.
- Optional Graphviz rendering of the symbolic graph.
- Weight-matrix heatmaps with guards for zero-range matrices.

These tools support engineering inspection and debugging. They do not
independently establish that a model is correct, fair, robust, or
clinically meaningful.

---

## 8. Evaluation Methodology

The evaluation framework is designed to compare both models across
several complementary dimensions.

### 8.1 Predictive performance

---

Metric What it measures Why it matters

---

Accuracy Fraction of all Overall classification
predictions that are performance
correct

Macro F1 Unweighted average of Gives each class equal
per-class F1 scores importance in the
aggregate

Balanced Accuracy Average recall across Reduces the influence
classes of class-frequency
imbalance

Per-class F1 Precision/recall Reveals classes hidden
balance for an by aggregate metrics
individual class

---

Accuracy alone can be misleading when class frequencies are unequal.
Macro F1 and balanced accuracy provide complementary views of class-wise
behaviour.

### 8.2 Probability quality and calibration

---

Metric Interpretation

---

Log Loss Penalizes incorrect predictions
more heavily when the model assigns
them high probability

Brier Score Measures squared error between
predicted class probabilities and
one-hot targets

Expected Calibration Error (ECE) Summarizes the difference between
confidence and empirical accuracy
across confidence bins

Reliability Curve Visualizes confidence against
observed accuracy

---

A model can have good accuracy but poorly calibrated probabilities.
Calibration metrics are therefore reported separately from
classification metrics.

### 8.3 Triage and selective prediction

The evaluation includes metrics related to the model's acceptance or
review decision:

- **Coverage:** fraction of cases accepted by the configured gate.
- **Accepted accuracy:** accuracy among accepted cases.
- **Estimated auto-errors per 100 cases:** an operationally
  interpretable estimate based on accepted predictions.
- **Review rate:** fraction of cases routed to review.
- **Fraction of mistakes caught by review:** proportion of test-set
  mistakes that fall into the review group.

Coverage and accepted accuracy should always be read together. A system
can increase accepted accuracy simply by rejecting more cases. This
trade-off does not necessarily mean the model itself has improved.

### 8.4 Missing-laboratory stress testing

The current stress-test design targets:

- `sweat_chloride_mmol_l`
- `brca1_expr`

The evaluation creates a degraded copy of the input and sets eligible
critical-lab columns to `NaN`. It then examines changes in predictions
and routing behaviour.

---

Stress metric Meaning

---

Masked accuracy Classification accuracy after
selected lab values are hidden

Accuracy drop Difference between complete-input
and masked-input accuracy

Review rate Fraction of masked cases sent to
review

Review-rate lift Change in review rate after masking

Prediction flips Number of cases whose predicted
class changes after masking

Epistemic escalation Change in the neural model's
epistemic uncertainty under
degraded input

---

A prediction flip is not necessarily an error: it indicates a changed
predicted class. Likewise, a higher review rate is not automatically
evidence of better uncertainty detection. These measures must be
interpreted alongside correctness and review outcomes.

**Evaluation-scope note:** the stress-test implementation described in
the project materials may operate on a limited evaluation slice rather
than the entire held-out test set. Any report should disclose the number
of rows actually stressed. A full-cohort, repeated missingness sweep is
a recommended extension.

### 8.5 Inference latency

The evaluation records inference timing and can report latency in
milliseconds per row. Latency should be interpreted in the context of
hardware, batch size, warm-up, data conversion, and the number of
ensemble members. Comparisons are meaningful only when the measurement
conditions are consistent.

### 8.6 Paired bootstrap comparison

The project describes paired bootstrap evaluation with `N_BOOT = 1000`.

For each bootstrap iteration, the same sampled test indices are used to
evaluate both models. This preserves pairing and allows the comparison
to focus on differences across identical resampled examples.

The framework describes 95% confidence intervals for:

- Accuracy
- Macro F1
- Balanced Accuracy
- Log Loss
- Accepted Accuracy

Pairwise outcomes can be summarized as model A, model B, or a tie,
according to the comparison rule used by the evaluation implementation.

Confidence intervals quantify uncertainty under the resampling
procedure. They do not replace external validation, and they do not
account for every source of uncertainty such as dataset shift, label
noise, or collection bias.

---

## 9. Reports and Visual Outputs

The reporting layer combines technical evaluation with a plain-language
explanation of the results.

### 9.1 HTML report

**`model_comparison_report.html`**

The standalone HTML report is intended to provide a readable overview
of:

- Project and model descriptions.
- Executive KPI summaries.
- Comparative metric tables.
- Calibration and reliability results.
- Missing-lab stress-test outcomes.
- Triage and review behaviour.
- Plain-language interpretation and glossary material.

### 9.2 PNG comparison figure

**`model_comparison_report.png`**

The six-panel comparison figure is described as covering selected areas
such as confidence intervals, calibration, class-wise F1, stress-test
behaviour, and model agreement. The exact panels should reflect the
current evaluation script.

### 9.3 Optional network graph

**`resnet_fx_graph.png`**

An optional computation-graph image can be produced from `torch.fx`
tracing and Graphviz rendering.

### 9.4 Audience-oriented reporting

The reporting approach separates two levels of interpretation:

**Technical view** - Exact metric values and confidence intervals. -
Calibration and per-class performance. - Latency and stress-test
measurements. - Model-specific uncertainty outputs.

**Plain-language view** - What the metric means. - Which model performed
better on a particular measure. - Whether the difference is uncertain or
small. - How missing inputs affected the predictions. - Why a case may
be routed for review.

A narrative summary should never claim a model is the overall winner
unless the evaluation evidence and the stated comparison rule support
that conclusion.

---

## 10. Model Persistence and Reproducibility

### 10.1 GA-v2 bundle

`best_disorder_model.joblib` stores the classical ensemble wrapper and
associated metadata. Since Joblib relies on Python serialization, custom
classes must be available under compatible import paths when the
artifact is loaded.

**Recommended engineering practice:** keep serializable classes in
stable importable modules rather than defining them only in notebook
cells or under `__main__`. Record the Python and dependency versions
used to create each artifact.

### 10.2 TabularResNet v2 portable checkpoint

`disorder_resnet_v2.joblib` is described as a format-v2 payload
containing:

- `format_version`
- `params`
- `classes_`
- `temperatures_`
- `n_features_in_`
- `feature_names_in_`
- `features`
- Preprocessing arrays (`median_`, `mean_`, `scale_`, `fill_scaled_`)
- Missingness metadata (`mask_cols_`, `critical_idx_`, `aug_probs_`)
- CPU-resident PyTorch `state_dicts`, one per ensemble member

The portable loader checks the format version and rejects unsupported
checkpoint formats.

### 10.3 Reproducibility checklist

For each experiment, record:

- Dataset version or immutable dataset identifier.
- Feature list and feature order.
- Target-label mapping.
- Train/validation/test split strategy and random seeds.
- Model hyperparameters and ensemble size.
- Preprocessing statistics.
- Calibration parameters.
- Triage thresholds and class multipliers.
- Python, PyTorch, scikit-learn, NumPy and Joblib versions.
- Hardware and inference benchmark conditions.
- Evaluation script version and report-generation timestamp.

Reproducibility requires more than saving model weights: the data
definition, label mapping, preprocessing state, and evaluation
configuration must also be recoverable.

---

## 11. Known Limitations and Responsible Interpretation

The project is experimental. The following limitations should be
considered when interpreting its outputs.

### 11.1 Dataset representativeness

Performance on one dataset or one held-out split does not establish
performance on other populations, institutions, measurement platforms,
or clinical settings. Synthetic or semi-synthetic data can be useful for
controlled experiments but cannot substitute for representative external
cohorts.

### 11.2 Label quality and class definition

The meaning and quality of the target labels determine what the
classifier learns. Label noise, inconsistent diagnostic criteria, class
overlap, and incomplete labels can limit performance even when the
modelling pipeline is technically sound.

### 11.3 Feature validity

The presence of a feature in the schema does not establish its clinical
validity, causal relationship to a disorder, or suitability for
individual-level prediction. Feature definitions, units, measurement
protocols, and provenance need to be documented.

### 11.4 Calibration and triage thresholds

Calibration on a validation split may not persist under distribution
shift. Confidence and margin thresholds should not be selected using the
final test set and then presented as independently validated operating
points.

### 11.5 Missing-data realism

Masking selected laboratory columns is a controlled stress test. It does
not reproduce every real-world missingness mechanism, measurement
failure, or workflow-related source of missingness.

### 11.6 Explanations are not causal evidence

Integrated Gradients describes model sensitivity relative to a baseline.
It does not prove that a feature causes a disorder or that changing the
feature would change a patient's outcome.

### 11.7 Uncertainty is not a guarantee

Ensemble disagreement and entropy can be useful warning signals, but low
estimated uncertainty does not guarantee correctness. Uncertainty
outputs need their own empirical evaluation.

### 11.8 Privacy, fairness and governance

Any future work with real patient data must address lawful data access,
consent and governance requirements, minimization, secure storage,
access controls, retention, de-identification limitations, and
appropriate fairness analyses. Sensitive genetic information requires
particular care.

---

## 12. Recommended Development Roadmap

The following items are proposed extensions, not claims about completed
functionality.

### Priority 1 --- Strengthen evaluation

- Implement a multi-level missingness sweep, for example 10%, 25%,
  50%, and 100% masking.
- Repeat stress tests across multiple random masks and report
  variability.
- Run stress tests over the full held-out cohort, not only a small
  slice.
- Add confusion matrices and class-wise precision/recall reporting.
- Add ROC and precision-recall curves where the class setup and sample
  counts make them meaningful.
- Verify class alignment and probability normalization before every
  metric calculation.

### Priority 2 --- Improve experimental reproducibility

- Centralize configuration in versioned YAML or JSON files.
- Save split indices and random seeds with each experiment.
- Record dependency versions and hardware information.
- Add automated tests for preprocessing, class alignment,
  serialization, and prediction consistency.
- Move custom serialized classes into stable Python modules.

### Priority 3 --- Improve robustness and uncertainty analysis

- Evaluate calibration under missingness and distribution shift.
- Compare uncertainty against actual prediction errors.
- Measure selective-risk curves across multiple coverage levels.
- Examine subgroup performance where data volume and governance
  permit.
- Validate thresholds on a dedicated validation cohort and freeze them
  before final testing.

### Priority 4 --- Improve performance profiling

- Record wall-clock training time and peak memory.
- Benchmark CPU and GPU inference separately.
- Measure latency across multiple batch sizes.
- Separate preprocessing time from model inference time.
- Compare single-model and ensemble inference costs.

### Priority 5 --- Improve reporting

- Add dataset and experiment metadata to each report.
- Show sample counts and class distributions beside headline metrics.
- Include uncertainty intervals for stress-test outcomes.
- Make the HTML report exportable and accessible.
- Ensure all narrative conclusions are generated from the actual
  measured values.

### Priority 6 --- External validation

- Evaluate on independent cohorts collected under different
  conditions.
- Assess temporal and institution-level generalization where possible.
- Document changes in feature availability, class definitions, and
  measurement protocols.
- Seek domain and clinical review before considering any real-world
  workflow.

---

## 13. Glossary

---

Term Explanation

---

**Genetic Algorithm (GA)** An optimization approach inspired
by evolutionary search, used here
to optimize ensemble combination
weights.

**Ensemble** A group of models whose outputs are
combined to produce a prediction.

**Tabular data** Data organized into rows and
columns, where each row represents
an example and each column a
feature.

**Residual block** A neural-network component that
adds a learned transformation to
its input.

**Gating** A learned mechanism that controls
how much of a residual update is
applied.

**Temperature scaling** A post-hoc calibration method that
adjusts the sharpness of predicted
probabilities.

**Calibration** Agreement between predicted
confidence and observed correctness
frequency.

**Macro F1** The average F1 score across
classes, weighting each class
equally.

**Balanced Accuracy** The average recall across classes.

**ECE** Expected Calibration Error, a
summary of
confidence-versus-accuracy
differences across bins.

**Aleatoric uncertainty** Uncertainty represented within
individual model predictions.

**Epistemic uncertainty** Uncertainty estimated from
disagreement across model members.

**Integrated Gradients** A gradient-based method that
attributes a model output to input
features relative to a baseline.

**Coverage** The fraction of cases accepted by a
selective prediction or triage
gate.

**Paired bootstrap** A resampling method that compares
systems on the same resampled
observations.

**Distribution shift** A change between the data used to
train a model and the data on which
it is evaluated or used.

---

---

## 14. Project Summary

Genetic Disorder Prediction is an experimental framework for studying
structured-data classification through two complementary approaches: a
Genetic Algorithm-optimized classical ensemble and an uncertainty-aware
neural residual ensemble.

Its central contribution is not simply the production of a predicted
disorder label. It is the broader evaluation workflow around that
prediction: probability calibration, class-balanced metrics, selective
triage, missing-laboratory stress testing, ensemble uncertainty,
feature-attribution inspection, paired statistical comparison, and
audience-oriented reporting.

By combining classical machine learning, deep learning, uncertainty
analysis, and systematic evaluation, the project provides a foundation
for investigating the strengths and limitations of different predictive
approaches on structured genetic and clinical-style data.

> **Final reminder:** all outputs are experimental. Strong benchmark
> performance is not evidence of clinical readiness. Independent
> validation, data governance, fairness assessment, and domain review
> would be essential before any real-world use.

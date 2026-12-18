# Genetic Disorder Diagnostic Suite

**Webpage:** https://samien204811.github.io/Genetic-Disorder-Prediction/ <br>
**Detailed Description:** PROJECT_OVERVIEW.md

### GA-Optimized Ensemble vs. Uncertainty-Aware TabularResNet v2

An experimental machine-learning research suite for genetic disorder classification using clinical attributes, family-history information, genetic indicators, and laboratory biomarkers.

This project investigates two complementary approaches to tabular classification:

- **GA-v2 Ensemble:** A Genetic Algorithm-optimized ensemble of calibrated machine-learning classifiers.
- **TabularResNet v2:** A seed-ensemble residual neural network designed for tabular clinical data, with explicit uncertainty estimation and missing-data awareness.

Beyond predictive performance, the suite evaluates probability calibration, class-level performance, computational efficiency, prediction confidence, and robustness when critical laboratory measurements are unavailable.

> **Research Disclaimer:** This project is intended for academic research, experimentation, and diagnostic-triage methodology development. It is not a validated medical device, does not provide medical diagnoses, and must not be used to make clinical decisions.

---

## 1. Project Overview

Clinical and genetic datasets present several challenges for machine-learning systems:

- Multiple disorder categories may have imbalanced representation.
- Clinical measurements can be incomplete or unavailable.
- High classification accuracy does not necessarily imply reliable probability estimates.
- Models may behave differently when important biomarkers are missing.
- A model's confidence should be evaluated alongside its predictive performance.

This project explores these challenges through two independently developed classification approaches and a common evaluation framework.

### The two competing architectures

| Component              | GA-v2 Ensemble                      | TabularResNet v2                        |
| ---------------------- | ----------------------------------- | --------------------------------------- |
| Architecture           | Ensemble of classical ML estimators | Residual neural network                 |
| Optimization           | Genetic Algorithm                   | Gradient-based optimization             |
| Ensemble strategy      | Optimized weighted aggregation      | Multiple independently trained seeds    |
| Calibration            | Temperature scaling                 | Per-member temperature scaling          |
| Uncertainty estimation | Confidence and triage gating        | Aleatoric and epistemic uncertainty     |
| Missing-data handling  | Estimator-dependent preprocessing   | Imputation and missingness conditioning |
| Explainability         | Model-dependent                     | Integrated Gradients                    |
| Persistence            | Joblib artifact                     | Portable Joblib checkpoint              |

The objective is not simply to identify the model with the highest accuracy, but to understand the trade-offs between predictive quality, reliability, uncertainty, and operational efficiency.

---

## 2. System Architecture

The project is organized around three major stages:

1. Model development and artifact generation.
2. Independent model inspection and uncertainty analysis.
3. Comparative evaluation and reporting.

```mermaid
flowchart TD
    A["Clinical & Genetic Dataset"] --> B["Data Preprocessing"]

    B --> C["GA-v2 Ensemble"]
    B --> D["TabularResNet v2"]

    C --> E["Calibrated Ensemble"]
    D --> F["Seed Ensemble"]

    E --> G["Model Evaluation"]
    F --> G

    G --> H["Predictive Performance"]
    G --> I["Calibration & Uncertainty"]
    G --> J["Missing-Data Stress Testing"]
    G --> K["Computational Profiling"]

    H --> L["Comparative Analysis"]
    I --> L
    J --> L
    K --> L

    L --> M["Executive Summary"]
    L --> N["Visual Reports"]
    L --> O["Statistical Scorecards"]
```

---

## 3. Core Components

### 3.1 GA-v2 — Genetic Algorithm Optimized Ensemble

**Artifact:** `best_disorder_model.joblib`

The GA-v2 architecture combines multiple calibrated machine-learning estimators into a unified classification system.

Its ensemble configuration includes:

- Genetic Algorithm-optimized estimator weights.
- Probability-level aggregation.
- Optional meta-classifier stacking.
- Post-hoc temperature scaling.
- Confidence-based prediction acceptance.
- Prediction-margin thresholds.
- Optional class-specific confidence multipliers.

The ensemble exposes class probabilities through `predict_proba()` and predictions through `predict()`.

Its triage mechanism evaluates whether a prediction satisfies the configured confidence and margin requirements.

This allows the system to distinguish between predictions that meet its acceptance criteria and those that should be flagged for additional review.

**Key design objective:** Investigate whether optimized classical model ensembles can provide competitive predictive performance with relatively low inference overhead.

### 3.2 TabularResNet v2 — Uncertainty-Aware Neural Network

**Artifact:** `disorder_resnet_v2.joblib`

TabularResNet v2 is a PyTorch-based residual neural architecture specifically designed for structured clinical and genetic data.

Unlike conventional fully connected classifiers, it uses gated residual transformations to improve feature representation and training stability.

#### A. Gated residual architecture

The residual transformation follows:

\[
h\_{l+1}=h_l+g(h_l)\odot F(h_l)
\]

Where:

- \(h_l\) represents the input to a residual block.
- \(F(h_l)\) represents the learned transformation.
- \(g(h_l)\) is a learned sigmoid gate.
- \(\odot\) represents element-wise multiplication.

The implementation incorporates Layer Normalization, expanded SiLU-based transformations, learned gating, and zero-initialized residual output layers.

#### B. Missingness-aware preprocessing

Clinical datasets frequently contain incomplete laboratory measurements.

The preprocessing pipeline incorporates:

- Winsorized z-score scaling.
- Configurable clipping (`clip_value=6.0`).
- Non-finite value sanitization.
- Median imputation.
- Binary missingness indicators for eligible features.

Rather than treating every missing measurement as an ordinary numerical value, the network receives additional information about whether a measurement was originally available.

#### C. Training stability

The training pipeline incorporates several optimization techniques:

| Technique                  | Purpose                                           |
| -------------------------- | ------------------------------------------------- |
| AdamW                      | Adaptive optimization with decoupled weight decay |
| Warmup + cosine scheduling | Controlled learning-rate progression              |
| Exponential Moving Average | Smoother model-weight estimates                   |
| Gradient clipping          | Limiting excessive gradient magnitudes            |
| Label smoothing            | Reducing overconfident training targets           |
| Class-weighted loss        | Addressing class imbalance                        |
| Backtracking rollbacks     | Recovering from detected training instability     |

Weight decay is excluded from normalization parameters and biases.

The training process also incorporates rollback mechanisms for detected divergence, abnormal loss spikes, or stalled optimization.

#### D. Seed ensemble

Instead of relying on a single neural network initialization, TabularResNet v2 trains multiple independently initialized members.

Their calibrated probability estimates are combined to produce the final prediction.

Each member receives its own temperature calibration, optimized using L-BFGS with a fallback to \(T=1.0\) when calibration does not improve validation loss.

This provides a basis for studying variation between independently trained models.

#### E. Uncertainty estimation

The classifier provides:

```python
predict_with_uncertainty(X)
```

The method decomposes predictive uncertainty into:

- **Aleatoric uncertainty:** Uncertainty associated with the predictive distribution itself.
- **Epistemic uncertainty:** Uncertainty associated with disagreement between ensemble members.
- **Total uncertainty:** The combined uncertainty estimate.

The implementation uses entropy-based uncertainty measurements.

#### F. Integrated Gradients explainability

The classifier also provides:

```python
explain(X)
```

The explanation mechanism computes ensemble-averaged Integrated Gradients, combining contributions from observed feature values and missingness indicators.

This helps investigate which input features influence the model's predicted class probabilities.

These attributions describe model behaviour; they do not establish biological or clinical causation.

#### G. Portable persistence

TabularResNet v2 uses a portable format (v2) through:

```python
model.save_portable("disorder_resnet_v2.joblib")

model = DisorderResNetClassifier.load_portable(
    "disorder_resnet_v2.joblib"
)
```

The artifact preserves preprocessing parameters, class labels, calibration temperatures, and CPU-compatible PyTorch state dictionaries.

---

## 4. Evaluation Framework

Both architectures are evaluated against the same test dataset and class-label ordering.

The evaluation framework investigates several dimensions of model behaviour.

### 4.1 Predictive performance

| Metric            | What it measures                          | Preferred direction |
| ----------------- | ----------------------------------------- | ------------------- |
| Accuracy          | Overall proportion of correct predictions | Higher              |
| Macro F1          | Average F1 across disorder classes        | Higher              |
| Balanced Accuracy | Average recall across classes             | Higher              |
| Accepted Accuracy | Accuracy among accepted predictions       | Higher              |

Macro F1 and balanced accuracy are particularly useful when evaluating datasets with unequal class representation.

### 4.2 Probability calibration

A model can predict the correct class while assigning an unreliable probability to that prediction.

The project evaluates calibration through:

- Log Loss.
- Brier Score.
- Expected Calibration Error (ECE).
- Reliability diagrams.

These measurements help determine whether predicted probabilities correspond reasonably well with observed outcomes.

Lower values are preferred for all three error-based calibration metrics.

### 4.3 Confidence-based triage

The GA-v2 evaluation incorporates confidence and prediction-margin requirements.

A prediction is accepted when:

\[
C(x)\geq \tau_c(y)
\]

and

\[
C_1(x)-C_2(x)\geq \tau_m
\]

Where:

- \(C(x)\) is the highest predicted class probability.
- \(C_1(x)\) is the highest class probability.
- \(C_2(x)\) is the second-highest class probability.
- \(\tau_c(y)\) is the applicable confidence threshold.
- \(\tau_m\) is the minimum prediction margin.

The evaluation reports:

- Prediction coverage.
- Accuracy among accepted predictions.
- Confidence distributions.
- Review rates.

These metrics illustrate the relationship between prediction acceptance and predictive performance.

### 4.4 Missing-laboratory stress testing

The evaluation investigates model behaviour when critical laboratory measurements are unavailable.

The currently configured biomarkers are:

```python
CRITICAL_LABS = [
    "sweat_chloride_mmol_l",
    "brca1_expr"
]
```

The experiment compares predictions under two conditions:

1. Original laboratory measurements.
2. The same measurements replaced with missing values.

The evaluation records:

| Measurement           | Interpretation                                        |
| --------------------- | ----------------------------------------------------- |
| Prediction flips      | Number of predictions whose predicted class changes   |
| Clean review rate     | Review rate with original laboratory measurements     |
| Masked review rate    | Review rate after laboratory measurements are removed |
| Review-rate lift      | Change in review rate following missingness           |
| Confidence delta      | Change in maximum predicted probability               |
| Epistemic uncertainty | Change in neural ensemble uncertainty                 |

This experiment helps investigate whether the models recognize incomplete input information and how their predictions respond to it.

### 4.5 Statistical evaluation

The reporting pipeline also supports paired bootstrap confidence intervals.

The evaluated metrics include:

- Accuracy.
- Macro F1.
- Balanced accuracy.
- Log Loss.
- Accepted Accuracy.

Using paired resampling allows the comparison to account for the fact that both models are evaluated on the same test observations.

### 4.6 Computational profiling

The project measures inference performance using:

- Total prediction time.
- Average inference latency per sample.
- Neural network parameter inspection.
- PyTorch model architecture inspection.
- Symbolic graph inspection through `torch.fx`.
- Weight visualization and heatmaps.

This makes it possible to compare predictive performance against computational cost.

---

## 5. Reporting and Visualization

The evaluation pipeline produces both technical and human-readable reporting outputs.

### Visual evaluation

The multi-panel comparison report includes:

1. Predictive performance comparison.
2. Calibration error comparison.
3. Reliability curves.
4. Per-class F1 differences.
5. Missing-laboratory stress response.
6. Confidence distribution overlap.

### Executive summary

A separate reporting layer translates numerical results into understandable findings.

It highlights:

- Best-performing model by accuracy.
- Best-performing model by Macro F1.
- Best-calibrated model.
- Lowest inference latency.
- Behaviour under missing laboratory measurements.
- Operational trade-offs between prediction coverage and accepted accuracy.

### Report artifacts

| Artifact                       | Description                                         |
| ------------------------------ | --------------------------------------------------- |
| `model_comparison_report.png`  | Multi-panel model comparison visualization          |
| `model_comparison_report.html` | Standalone HTML report                              |
| Executive summary              | Human-readable interpretation of evaluation results |
| Performance scorecard          | Detailed numerical comparison                       |

---

## 6. Project Structure

```text
Genetic Disorder Prediction/
│
├── best_disorder_model.joblib
│   └── GA-v2 ensemble and triage configuration
│
├── disorder_resnet_v2.joblib
│   └── Portable TabularResNet v2 checkpoint
│
├── model_comparison_report.png
│   └── Multi-panel evaluation visualization
│
├── model_comparison_report.html
│   └── Interactive or standalone HTML report
│
├── notebooks/
│   └── Experimental development and evaluation notebooks
│
├── scripts/
│   ├── train_ensemble.py
│   │   └── Classical baselines, calibration and GA-v2 training
│   │
│   ├── resnet_classifier.py
│   │   └── ResidualBlock, TabularDisorderResNet and classifier
│   │
│   ├── inspect_resnet.py
│   │   └── Neural architecture and parameter inspection
│   │
│   └── evaluate_and_report.py
│       └── Comparative evaluation and reporting
│
└── README.md
```

---

## 7. Installation

### Requirements

- Python 3.10 or later (Python 3.13 compatibility depends on the installed dependency versions).
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Joblib
- Matplotlib
- SciPy
- TorchInfo (optional, for architecture inspection)

### Create an environment

```bash
python -m venv mymlenv
```

Activate it:

**macOS / Linux**

```bash
source mymlenv/bin/activate
```

**Windows**

```bash
mymlenv\Scripts\activate
```

### Install dependencies

```bash
pip install numpy pandas scikit-learn joblib matplotlib scipy torch torchinfo jupyter
```

---

## 8. Running the Project

The project supports separate model development, inspection, and evaluation workflows.

### Train the GA-v2 ensemble

```bash
python scripts/train_ensemble.py
```

Expected artifact:

```text
best_disorder_model.joblib
```

### Inspect TabularResNet v2

```bash
python scripts/inspect_resnet.py
```

This provides access to the model's structural and parameter-level inspection utilities.

### Evaluate both architectures

```bash
python scripts/evaluate_and_report.py
```

Expected outputs include the comparative evaluation figures and reporting artifacts, depending on the configured export pipeline.

**Important:** The evaluation stage requires the trained model artifacts and the corresponding test dataset, feature definitions, class labels, and custom model-class definitions.

For notebook-based execution, ensure that custom classes used during Joblib serialization are imported or defined before loading their respective artifacts.

---

## 9. Reproducibility and Experimental Considerations

The comparison is designed to evaluate both architectures on a common dataset.

For meaningful comparisons:

- Use identical test observations.
- Maintain consistent feature ordering.
- Align class labels before comparing predicted probabilities.
- Keep the test dataset separate from model training and calibration.
- Use fixed random seeds where appropriate.
- Preserve the original model artifacts and their configurations.
- Document preprocessing and threshold settings.
- Report confidence intervals alongside point estimates.

Missing-data stress testing should also be interpreted carefully. Artificially removing selected laboratory values does not necessarily reproduce real-world clinical missingness mechanisms.

Similarly, prediction changes, review-rate increases, and uncertainty estimates should not independently be interpreted as evidence of clinical safety.

---

## 10. Research Scope and Limitations

This project investigates several important questions:

1. Can a Genetic Algorithm-optimized ensemble provide competitive classification performance on structured genetic and clinical data?
2. Can a residual neural architecture improve representation learning for tabular clinical features?
3. How does ensemble disagreement contribute to predictive uncertainty estimation?
4. How reliably do predicted probabilities correspond to observed classification outcomes?
5. How do different architectures respond when important laboratory measurements are unavailable?
6. What trade-offs exist between predictive accuracy, prediction coverage, calibration, and inference latency?

The experiments are intended to provide empirical evidence for these questions, rather than establish a clinically validated diagnostic system.

Further work would require external validation, independent datasets, clinically appropriate missingness studies, subgroup evaluation, and expert medical assessment.

---

## 11. Disclaimer

This software is an experimental machine-learning research project.

It is not intended to:

- Diagnose genetic disorders.
- Replace genetic testing or laboratory investigations.
- Recommend treatment or medical interventions.
- Replace qualified medical professionals.
- Provide clinically validated risk estimates.

All predictions, confidence scores, uncertainty measurements, and explanations are experimental outputs of machine-learning models.

No clinical performance or safety claims should be inferred without appropriate independent validation.

---

## 12. Project Summary

The Genetic Disorder Diagnostic Suite brings together two complementary approaches to structured clinical and genetic classification.

The GA-v2 ensemble investigates the effectiveness of evolutionary optimization, calibrated probability aggregation, and confidence-based triage.

TabularResNet v2 investigates gated residual learning, missingness-aware feature processing, seed-based ensembling, uncertainty decomposition, and gradient-based explainability.

Together, they form a comparative research framework that evaluates more than classification accuracy: it examines how models behave, how reliable their probabilities are, how they respond to incomplete information, and what computational trade-offs accompany their predictions.

**The central objective is to move from simply predicting a disorder category toward systematically evaluating the reliability and limitations of the prediction process.**

# Gas Lift Optimization with Machine Learning and Numerical Optimization

<p align="center">
  <img src="assets/notebook_images/cell_134_output_01_plotly.png" alt="3D optimization surface" width="49%">
  <img src="assets/notebook_images/cell_014_output_00_plotly.png" alt="IPR vs VLP curve" width="49%">
</p>

## Abstract

This repository presents a research-style workflow for gas-lift performance modeling and operating-point optimization using synthetic field-like data. The pipeline integrates:

- data conditioning and feature engineering,
- supervised multi-output regression for production indicators,
- numerical optimization of controllable variables under bounds,
- explainability and response-surface analysis for engineering interpretation.

Dataset note: the project uses a synthetic dataset for learning and experimentation.

## 1. Problem Statement

Given measured operating context and controllable lift settings, estimate:

- oil rate (`Oil_Rate`),
- gas-oil ratio (`GOR`),
- water cut (`WaterCut`),

then determine a control setting that maximizes predicted oil production while respecting feasible operational bounds.

## 2. Methodology

### 2.1 Data pipeline summary

From notebook execution:

- Combined seven well datasets: `(15599, 18)`
- Production/injection separation:
  - injection rows: `(6463, 18)`
  - production rows: `(9136, 18)`
- After cleaning, NaN filtering, and non-zero operating constraints: `(3729, 18)`
- Final supervised matrix:
  - features: `(3724, 7)`
  - targets: `(3724, 3)`

### 2.2 Feature engineering

A key engineered feature is:

$$
\phi_{time} = \left(\frac{P_{dh}}{\log(1.1 + d)}\right)^{0.3}
$$

where $P_{dh}$ is downhole pressure and $d$ is elapsed-day index.

### 2.3 Modeling setup

Input vector:

$$
\mathbf{x} =
\left[
T_{dh},
\Delta P_{tub},
P_{wh},
\Delta P_{choke},
GLR,
W_{inj},
\phi_{time}
\right]
$$

Target vector:

$$
\hat{\mathbf{y}} = f_{\theta}(\mathbf{x}) =
\left[
\hat{y}_{oil},
\hat{y}_{gor},
\hat{y}_{wc}
\right]
$$

Data split used in training:

- train: `(2979, 7)` and `(2979, 3)`
- test: `(372, 7)` and `(372, 3)`
- validation: `(373, 7)` and `(373, 3)`

## 3. Exploratory and Dependency Structure

<p align="center">
  <img src="assets/notebook_images/cell_066_output_00_png.png" alt="Correlation heatmap" width="49%">
  <img src="assets/notebook_images/cell_068_output_00_png.png" alt="Spearman rank correlation" width="49%">
</p>

The correlation and rank-correlation diagnostics show strong coupling between production targets and pressure/flow variables, supporting the use of non-linear supervised models.

## 4. Model Training Results

### 4.1 XGBoost configuration

- `n_estimators = 5000`
- `learning_rate = 0.001`
- `max_depth = 16`
- `subsample = 0.5`
- `eval_metric = rmse`

### 4.2 Performance metrics

| Model | Split | MSE | RMSE | MAE | R2 |
|---|---|---:|---:|---:|---:|
| XGBoost | training-style report | 0.045710 | 0.168475 | 0.052507 | 0.960973 |
| XGBoost | test | 0.030807 | 0.150529 | 0.074145 | 0.886658 |
| ANN | train | 0.204513 | 0.355300 | 0.136381 | 0.825445 |
| ANN | test | 0.100238 | 0.260251 | 0.136269 | 0.616753 |

<p align="center">
  <img src="assets/notebook_images/cell_091_output_00_png.png" alt="XGBoost RMSE over boosting rounds" width="49%">
  <img src="assets/notebook_images/cell_103_output_00_png.png" alt="ANN loss curves" width="49%">
</p>

Result summary: XGBoost is the stronger surrogate for downstream optimization due to lower test error and higher explained variance.

## 5. Explainability Analysis

Top learned drivers from XGBoost:

- `Tubing_Differential_Pressure`: `0.357148`
- `dhp_time_feature`: `0.261483`
- `Gas_Lift_Rate`: `0.127780`
- `Downhole_Temp`: `0.114727`
- `Wellhead_Pressure`: `0.067096`

<p align="center">
  <img src="assets/notebook_images/cell_095_output_00_png.png" alt="Feature importance bar chart" width="49%">
  <img src="assets/notebook_images/cell_098_output_01_png.png" alt="SHAP summary plot" width="49%">
</p>

The SHAP summary corroborates the global importance ranking and exposes signed directional effects across the feature domain.

## 6. Optimization Formulation

For fixed context
$c = [T_{dh}, \Delta P_{tub}, W_{inj}, \phi_{time}]$,
optimize control vector
$\mathbf{u} = [P_{wh}, \Delta P_{choke}, GLR]$.

Objective:

$$
\max_{\mathbf{u}} \; \hat{y}_{oil}(c, \mathbf{u})
$$

subject to box constraints:

$$
\mathbf{u}_{min} \le \mathbf{u} \le \mathbf{u}_{max}
$$

The notebook implementation solves this using `scipy.optimize.minimize` on $-\hat{y}_{oil}$.

## 7. Scenario-Based Optimization Outcome

Baseline prediction (scenario input):

- `Oil_Rate = 518.60864`
- `GOR = 158.23177`
- `WaterCut = 83.06585`

Optimized prediction:

- `Oil_Rate = 552.82750`
- `GOR = 156.28227`
- `WaterCut = 77.45372`

Quantified effect:

- oil-rate increase: `+6.60%`
- water-cut reduction: `-5.61` percentage points
- GOR reduction: `-1.95`

![Gas Lift Performance Curve](assets/notebook_images/cell_136_output_00_plotly.png)

Interpretation:
the optimization moves operation toward a higher-productivity region of the response surface while slightly reducing undesirable gas and water signatures.

## 8. Repository Structure

```text
.
|-- assets/
|   `-- notebook_images/
|-- artifacts/
|   `-- tuner_runs/
|-- datasets/
|   `-- DATA_NOTICE.md
|-- models/
|-- notebooks/
|   |-- DataGenerator.ipynb
|   `-- Notebook10-MLGasLiftOptimization.ipynb
|-- scripts/
|   `-- extract_notebook_images.py
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## 9. Reproducibility

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# Linux/macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Execution order:

1. `notebooks/DataGenerator.ipynb`
2. `notebooks/Notebook10-MLGasLiftOptimization.ipynb`

To regenerate extracted figures:

```bash
python scripts/extract_notebook_images.py \
  --notebook notebooks/Notebook10-MLGasLiftOptimization.ipynb \
  --output-dir assets/notebook_images
```

## 10. Credits

Developed by **Destiny Otto**.

## 11. License

This project is open source under the **MIT License**.
See [LICENSE](LICENSE) for full terms.

# Klasifikasi Diabetes (Decision Tree vs Random Forest) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit app that predicts diabetes risk from the Pima Indians dataset with two side-by-side models (Decision Tree and Random Forest), plus an evaluation tab and a data/method tab.

**Architecture:** Training is offline (`src/train.py`) and writes two artifacts: `models/diabetes_models.joblib` (single source of truth: 2 models × 2 feature configs, features, train medians, fixed test indices) and `models/metrics.json` (all numbers for Tab 2, with an artifact hash). `app.py` only loads those artifacts - it never trains. UI strings are Indonesian; code identifiers are English.

**Tech Stack:** Python 3.14 venv (local), pandas, scikit-learn, matplotlib, joblib, streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-klasifikasi-diabetes-design.md`

## Global Constraints

- UI language: Indonesian; medical/technical terms get English in parentheses (`Glukosa (Glucose)`, `Indeks Massa Tubuh (BMI)`). Algorithm names stay English (Decision Tree, Random Forest, Accuracy, F1-Score, Confusion Matrix).
- Medians are computed from the **training split only**, never the full file.
- Zeros are treated as missing only for `Glucose, BloodPressure, SkinThickness, Insulin, BMI`. `Pregnancies` and `Age` zeros are real values and untouched.
- `app.py` must never call `fit()` or `train_test_split`. Failure to load artifacts raises a visible error.
- Two feature configs everywhere: `"6"` = all features except `SkinThickness, Insulin`; `"8"` = all features. Key strings are exactly `"6"` and `"8"`.
- Labels: positive class = `Diabetik`, negative = `Non-Diabetik`. Never display 0/1.
- Headline metric = F1 of the Diabetik class, plus Accuracy.
- Confusion matrix default view is normalized (row-normalized), with a toggle to raw counts.
- Required disclaimer text, verbatim: `Hasil ini bukan diagnosis medis.`
- Artifacts must be loadable on Streamlit Cloud (Linux, Python 3.12). No path is hardcoded outside `src/paths.py`.
- Repo root must contain `app.py` and `requirements.txt`.

## Review Focus

- Someone enters an impossible value (Age 0, Glucose 0, BMI 0 through the sliders): expected a prediction, not a crash or NaN.
- Someone toggles 6→8 features after already predicting: expected the form fields and results to stay consistent, not mix the two configs.
- A missing artifact file (`models/` absent, e.g. fresh clone): expected a clear Indonesian error message, not a traceback or a silent retrain.
- A user clicks predict with default slider values before touching anything: expected a valid result on first render.
- Two models disagree on the same input: expected both verdicts visible plus the neutral explanation line.

---

### Task 1: Project scaffolding, paths, and data loading

**Files:**
- Create: `requirements.txt`, `.gitignore`, `src/__init__.py`, `src/paths.py`, `src/data.py`, `data/diabetes.csv` (copied from `C:\Users\Farhan\Downloads\diabetes.csv`)
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `src.paths.DATA_CSV: Path`, `MODELS_DIR: Path`, `MODEL_PATH: Path` (`models/diabetes_models.joblib`), `METRICS_PATH: Path` (`models/metrics.json`); `src.data.load_raw() -> pandas.DataFrame` (768 rows, 9 columns, exact column order); `src.data.binary_counts(df) -> dict[str, int]` returning `{"Diabetik": int, "Non-Diabetik": int}`.

- [ ] **Step 1: Create the venv and install pinned deps**

Python 3.15 is the default interpreter and is *not* usable here (no sklearn/streamlit wheels). Use the 3.14 runtime as the closest available to Cloud's 3.12:

```powershell
& "C:\Users\Farhan\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install pandas scikit-learn matplotlib joblib streamlit pytest
.\.venv\Scripts\python.exe -m pip freeze
```

Expected: installs succeed. Copy the exact resolved versions of `pandas`, `scikit-learn`, `matplotlib`, `joblib`, `streamlit`, `numpy` into `requirements.txt` as `==` pins.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_data.py
from src.data import load_raw, binary_counts
from src.paths import DATA_CSV, MODEL_PATH


def test_dataset_shape_and_columns():
    df = load_raw()
    assert df.shape == (768, 9)
    assert list(df.columns) == [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]


def test_binary_counts():
    assert binary_counts(load_raw()) == {"Diabetik": 268, "Non-Diabetik": 500}


def test_paths_point_into_repo():
    assert DATA_CSV.exists()
    assert MODEL_PATH.name == "diabetes_models.joblib"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'` or `No module named 'src.paths'`.

- [ ] **Step 4: Implement the scaffolding**

`src/paths.py` derives every path from `Path(__file__).resolve().parents[1]` (repo root). `src/data.py`:

```python
def load_raw() -> pd.DataFrame
def binary_counts(df: pd.DataFrame) -> dict[str, int]
```

`binary_counts` maps `Outcome == 1` to `"Diabetik"`. Also create `pytest.ini` with `pythonpath = .` so `src` imports resolve, `.gitignore` (`.venv/`, `__pycache__/`, `.pytest_cache/`), and an empty `src/__init__.py`. Copy the CSV into `data/diabetes.csv` and commit it - the app must not download anything at runtime.

- [ ] **Step 5: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_data.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git init
git add requirements.txt pytest.ini .gitignore src/ tests/ data/
git commit -m "feat: project scaffolding, pinned deps, dataset loader"
```

---

### Task 2: Median imputation without leakage

**Files:**
- Create: `src/preprocess.py`
- Test: `tests/test_preprocess.py`

**Interfaces:**
- Consumes: `src.data.load_raw()`.
- Produces: `ZERO_AS_MISSING: list[str]`; `ALL_FEATURES: list[str]` (8 names, CSV order minus `Outcome`); `FEATURE_SETS: dict[str, list[str]]` with keys `"6"` and `"8"`; `compute_medians(df: pd.DataFrame) -> dict[str, float]` (only over rows where the value != 0, for columns in `ZERO_AS_MISSING`); `impute(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame` (returns a copy, no in-place mutation); `split_indices(y: pd.Series, random_state: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (train/val/test index arrays, stratified 70/15/15).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_preprocess.py
import numpy as np
import pandas as pd

from src.data import load_raw
from src.preprocess import (
    ALL_FEATURES, FEATURE_SETS, ZERO_AS_MISSING,
    compute_medians, impute, split_indices,
)


def test_feature_sets():
    assert len(ALL_FEATURES) == 8
    assert FEATURE_SETS["6"] == [f for f in ALL_FEATURES if f not in ("SkinThickness", "Insulin")]
    assert FEATURE_SETS["8"] == ALL_FEATURES


def test_medians_ignore_zeros():
    df = pd.DataFrame({"Glucose": [0, 0, 100, 200], "Pregnancies": [0, 0, 1, 2]})
    medians = compute_medians(df)
    assert medians["Glucose"] == 150.0
    assert "Pregnancies" not in medians


def test_impute_replaces_zeros_and_keeps_real_zeros():
    df = pd.DataFrame({"BMI": [0, 25.0], "Pregnancies": [0, 3]})
    out = impute(df, {"BMI": 27.5})
    assert out["BMI"].tolist() == [27.5, 25.0]
    assert out["Pregnancies"].tolist() == [0, 3]
    assert df["BMI"].tolist() == [0, 25.0]  # original untouched


def test_split_is_stratified_and_disjoint():
    df = load_raw()
    tr, va, te = split_indices(df["Outcome"])
    assert len(tr) + len(va) + len(te) == 768
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    pos_rate = df["Outcome"].loc[tr].mean()
    assert 0.32 < pos_rate < 0.38
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_preprocess.py -v`
Expected: FAIL, `No module named 'src.preprocess'`.

- [ ] **Step 3: Implement `src/preprocess.py`**

Use `sklearn.model_selection.train_test_split(..., test_size=0.30, stratify=y, random_state=42)` once to carve off 30%, then split that 30% in half for val/test (`test_size=0.5, stratify=y_sub`). Return integer index arrays via `.index.to_numpy()`. `compute_medians` filters `df[c] != 0` before `.median()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_preprocess.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/preprocess.py tests/test_preprocess.py
git commit -m "feat: median imputation from train split only, stratified 70/15/15 split"
```

---

### Task 3: Evaluation helpers and tree-path extraction

**Files:**
- Create: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: models from `sklearn`, `FEATURE_SETS`.
- Produces: `normalized_cm(y_true, y_pred) -> np.ndarray` (2×2, rows sum to 1, zero rows stay 0); `raw_cm(y_true, y_pred) -> np.ndarray`; `report_dict(y_true, y_pred) -> dict` (sklearn `classification_report(output_dict=True)`, keys `Diabetik`/`Non-Diabetik`); `feature_importance(model, features) -> pd.DataFrame` with columns `Fitur`, `Importance` (descending); `tree_decision_path(tree_model, row: pd.DataFrame, features: list[str]) -> list[dict]` where each dict is `{"fitur": str, "nilai": float, "threshold": float, "arah": "Ya"|"Tidak", "kelas_akhir": str}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_evaluate.py
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import (
    feature_importance, normalized_cm, raw_cm, report_dict, tree_decision_path,
)


def test_confusion_matrices():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 0]
    assert raw_cm(y_true, y_pred).tolist() == [[2, 0], [1, 1]]
    cm = normalized_cm(y_true, y_pred)
    assert np.allclose(cm.sum(axis=1), [1.0, 1.0])


def test_report_uses_readable_labels():
    r = report_dict([1, 0], [1, 0])
    assert "Diabetik" in r and "Non-Diabetik" in r
    assert "accuracy" in r


def test_importance_is_sorted_desc():
    X = pd.DataFrame({"a": [0, 1, 2, 3, 4, 5], "b": [1, 1, 1, 2, 2, 2]})
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, [0, 0, 0, 1, 1, 1])
    imp = feature_importance(m, list(X.columns))
    assert list(imp.columns) == ["Fitur", "Importance"]
    assert imp["Importance"].is_monotonic_decreasing
    assert imp.iloc[0]["Fitur"] == "a"


def test_tree_decision_path_follows_the_splits():
    X = pd.DataFrame({"Glucose": [50, 60, 180, 190]})
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, [0, 0, 1, 1])
    path = tree_decision_path(m, pd.DataFrame({"Glucose": [185]}), ["Glucose"])
    assert path[0]["fitur"] == "Glucose"
    assert path[0]["arah"] == "Ya"
    assert path[-1]["kelas_akhir"] == "Diabetik"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_evaluate.py -v`
Expected: FAIL, `No module named 'src.evaluate'`.

- [ ] **Step 3: Implement `src/evaluate.py`**

Labels order: `labels=[1, 0]`, `target_names=["Diabetik", "Non-Diabetik"]` so the positive class comes first. `tree_decision_path` walks `tree_model.tree_`, starting at node 0, comparing the row value against each `threshold`, recording `arah = "Ya"` for `left` and `"Tidak"` for `right`, stopping at the first leaf and resolving `kelas_akhir` from `classes_[argmax(value)]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_evaluate.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: evaluation helpers and decision-path extraction"
```

---

### Task 4: Training script writing both artifacts

**Files:**
- Create: `src/train.py`, `src/model_store.py`
- Test: `tests/test_training.py`
- Produces (files): `models/diabetes_models.joblib`, `models/metrics.json`

**Interfaces:**
- Consumes: `src.data.load_raw`, `src.preprocess.*`, `src.evaluate.*`.
- Produces: `src.model_store.load_models() -> dict` and `src.model_store.load_metrics() -> tuple[dict, bool]` (second value = hash mismatch); `src.train.run(save: bool = True) -> dict` returning the same structure as the joblib; `src.model_store.artifact_hash(path: Path) -> str` (sha256 hexdigest, 16 chars).

Joblib structure - later tasks rely on these exact keys:

```python
{
  "version": 1,
  "features": {"6": [...], "8": [...]},
  "medians": {"6": {...}, "8": {...}},
  "models": {"6": {"dt": clf, "rf": clf}, "8": {"dt": clf, "rf": clf}},
  "test_indices": [int, ...],
  "default_config": "6" | "8",
  "best_config": "6" | "8",
  "sklearn_version": str,
  "n_estimators": 200,
  "hyperparams": {"dt": {...}, "rf": {...}},
  "example_row": {<feature>: float, ...},   # one raw (un-imputed) test row for Tab 1
}
```

`metrics.json` keys: `artifact_hash`, `generated_at`, `validation` and `test` - each `{"6": {"dt": {...}, "rf": {...}}, "8": {...}}` with `accuracy`, `f1_diabetik`, `f1_macro`; plus `cv`: `{"6": {"dt": float, "rf": float}, "8": {...}}` (mean 5-fold CV F1 on train), `counts`, and `data_problems` (list of `{"kolom", "jumlah_nol", "persen", "tindakan"}`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_training.py
import json

import pytest

from src.model_store import artifact_hash, load_metrics, load_models
from src.paths import METRICS_PATH, MODEL_PATH
from src.train import run


@pytest.fixture(scope="module")
def artifacts():
    run(save=True)
    return load_models()


def test_artifact_keys_and_shapes(artifacts):
    assert set(artifacts["models"]) == {"6", "8"}
    for cfg in ("6", "8"):
        assert set(artifacts["models"][cfg]) == {"dt", "rf"}
        assert artifacts["models"][cfg]["rf"].n_estimators == 200
        assert len(artifacts["features"][cfg]) in (6, 8)
        assert set(artifacts["medians"][cfg]) <= set(artifacts["features"][cfg])


def test_medians_come_from_train_split_only(artifacts):
    from src.data import load_raw
    from src.preprocess import compute_medians, impute

    df = load_raw()
    tr = df.index.difference(artifacts["test_indices"])
    medians = compute_medians(df.loc[tr])
    assert artifacts["medians"]["8"]["Glucose"] == pytest.approx(medians["Glucose"])


def test_metrics_match_joblib_hash(artifacts):
    metrics, stale = load_metrics()
    assert stale is False
    assert metrics["artifact_hash"] == artifact_hash(MODEL_PATH)
    for split in ("validation", "test"):
        for cfg in ("6", "8"):
            assert set(metrics[split][cfg]) == {"dt", "rf"}
            assert 0.5 < metrics[split][cfg]["rf"]["accuracy"] <= 1.0


def test_example_row_has_no_missing_zeros(artifacts):
    assert set(artifacts["example_row"]) == set(artifacts["features"]["8"])
    assert all(v > 0 for k, v in artifacts["example_row"].items() if k != "Pregnancies")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_training.py -v`
Expected: FAIL, `No module named 'src.train'`.

- [ ] **Step 3: Implement `src/model_store.py` then `src/train.py`**

`run()`: split indices once → for each config compute medians on `train` rows only → impute train/val/test → fit `DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=42)` and `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42)` → score val and test → `best_config` = config with higher mean validation F1 across the two models → `default_config = best_config` → pick `example_row` as the first raw test row with all five missing-prone columns non-zero → write joblib then `metrics.json` with `artifact_hash` of the joblib it just wrote. Print one table of F1 per config/model/split.

`load_models()` raises `ArtifactMissingError(RuntimeError)` with the Indonesian message `"Model belum tersedia. Jalankan: python src/train.py"` when the file is absent. `load_metrics()` recomputes the hash and returns `(metrics, True)` when it differs.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_training.py -v`
Expected: 4 passed, and `models/diabetes_models.joblib` + `models/metrics.json` exist.

- [ ] **Step 5: Record the actual numbers**

Run: `.\.venv\Scripts\python.exe src/train.py` and copy the printed table into a note for the README and for your report. Expected sanity range: accuracy 0.72–0.82, F1 Diabetik 0.55–0.72. If RF falls below 0.70 accuracy, stop and report before continuing.

- [ ] **Step 6: Commit**

```bash
git add src/train.py src/model_store.py tests/test_training.py models/
git commit -m "feat: train DT and RF for 6/8-feature configs, write joblib and metrics"
```

---

### Task 5: Prediction service

**Files:**
- Create: `src/predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: output of `src.model_store.load_models()`.
- Produces: `predict_both(artifacts: dict, values: dict[str, float], config: str) -> dict` returning:

```python
{
  "dt": {"label": "Diabetik"|"Non-Diabetik", "prob_diabetik": float, "path": list[dict]},
  "rf": {"label": str, "prob_diabetik": float, "votes_diabetik": int, "n_estimators": int},
  "agreement": bool,
}
```

Also `def prepare_row(artifacts, config, values) -> pd.DataFrame` applying the stored medians to any `None` value (from the "Saya tidak tahu" checkbox) and to any 0 in a missing-prone column.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_predict.py
import pytest

from src.model_store import load_models
from src.predict import predict_both, prepare_row


@pytest.fixture(scope="module")
def artifacts():
    return load_models()


def test_predict_returns_both_models(artifacts):
    vals = artifacts["example_row"]
    out = predict_both(artifacts, vals, "8")
    assert set(out) == {"dt", "rf", "agreement"}
    assert out["dt"]["label"] in ("Diabetik", "Non-Diabetik")
    assert out["rf"]["label"] in ("Diabetik", "Non-Diabetik")
    assert 0.0 <= out["rf"]["prob_diabetik"] <= 1.0
    assert 0 <= out["rf"]["votes_diabetik"] <= out["rf"]["n_estimators"] == 200
    assert out["agreement"] == (out["dt"]["label"] == out["rf"]["label"])


def test_eight_config_path_is_non_empty(artifacts):
    out = predict_both(artifacts, artifacts["example_row"], "8")
    assert len(out["dt"]["path"]) >= 1
    assert out["dt"]["path"][-1]["kelas_akhir"] in ("Diabetik", "Non-Diabetik")


def test_none_values_become_train_medians(artifacts):
    vals = dict(artifacts["example_row"])
    vals["Insulin"] = None
    row = prepare_row(artifacts, "8", vals)
    assert row["Insulin"].iloc[0] == pytest.approx(artifacts["medians"]["8"]["Insulin"])


def test_impossible_values_do_not_crash(artifacts):
    vals = {k: 0 for k in artifacts["features"]["8"]}
    out = predict_both(artifacts, vals, "8")
    assert out["dt"]["label"] in ("Diabetik", "Non-Diabetik")


def test_six_config_has_six_columns(artifacts):
    vals = {k: v for k, v in artifacts["example_row"].items() if k in artifacts["features"]["6"]}
    row = prepare_row(artifacts, "6", vals)
    assert list(row.columns) == artifacts["features"]["6"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_predict.py -v`
Expected: FAIL, `No module named 'src.predict'`.

- [ ] **Step 3: Implement `src/predict.py`**

`votes_diabetik` = sum over `model.estimators_` of `est.predict(row)[0] == 1`. `prob_diabetik` uses `predict_proba(...)[0][index_of_class_1]` and must look up the class index via `list(model.classes_).index(1)` rather than assuming position 1.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_predict.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/predict.py tests/test_predict.py
git commit -m "feat: prediction service with per-tree votes and tree path"
```

---

### Task 6: UI components and theme

**Files:**
- Create: `src/ui_components.py`, `.streamlit/config.toml`
- Test: `tests/test_ui_components.py`

**Interfaces:**
- Consumes: `src.predict` output shape, `metrics.json` shape.
- Produces: `verdict_card_html(label: str, prob: float, model_name: str) -> str` (pure HTML string, testable); `VERDICT_COLORS: dict[str, str]` with exactly `{"Diabetik": ..., "Non-Diabetik": ...}`; `FIELD_SPECS: dict[str, dict]` mapping each of the 8 feature names to `{"label": "Glukosa (Glucose)", "min": .., "max": .., "default": .., "normal": "70–140 mg/dL", "step": .., "group": "lab"|"diri"}`; `DISCLAIMER: str` equal to the verbatim text from Global Constraints.

Field spec values: `Glucose 0–200 step 1 default 117 normal "70–140 mg/dL"`; `BloodPressure 0–140 step 1 default 72 normal "60–90 mmHg"`; `BMI 0–70 step 0.1 default 32.0 normal "18.5–24.9"`; `Insulin 0–900 step 1 default 125 normal "16–166 µIU/mL"`; `SkinThickness 0–100 step 1 default 29 normal "10–40 mm"`; `Age 1–100 step 1 default 33 normal " - "`; `Pregnancies 0–17 step 1 default 3 normal " - "`; `DiabetesPedigreeFunction 0.0–2.5 step 0.001 default 0.47 normal "makin tinggi makin besar risiko"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ui_components.py
from src.ui_components import DISCLAIMER, FIELD_SPECS, VERDICT_COLORS, verdict_card_html


def test_field_specs_cover_all_features_with_indonesian_labels():
    assert len(FIELD_SPECS) == 8
    assert FIELD_SPECS["Glucose"]["label"] == "Glukosa (Glucose)"
    assert FIELD_SPECS["BMI"]["label"] == "Indeks Massa Tubuh (BMI)"
    assert FIELD_SPECS["SkinThickness"]["label"] == "Ketebalan Lipatan Kulit (SkinThickness)"
    for spec in FIELD_SPECS.values():
        assert spec["min"] < spec["default"] <= spec["max"]
        assert spec["group"] in ("lab", "diri")


def test_verdict_html_contains_label_and_disclaimer_text_shape():
    html = verdict_card_html("Diabetik", 0.73, "Random Forest")
    assert "Terindikasi Diabetes" in html
    assert "73%" in html
    assert "Random Forest" in html
    html_neg = verdict_card_html("Non-Diabetik", 0.21, "Decision Tree")
    assert "Tidak Terindikasi Diabetes" in html_neg
    assert VERDICT_COLORS["Diabetik"] != VERDICT_COLORS["Non-Diabetik"]


def test_disclaimer_is_verbatim():
    assert DISCLAIMER == "Hasil ini bukan diagnosis medis."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ui_components.py -v`
Expected: FAIL, `No module named 'src.ui_components'`.

- [ ] **Step 3: Implement `src/ui_components.py` and `.streamlit/config.toml`**

`verdict_card_html` returns an inline-styled `<div>` (border, padding, large label, probability line, model name) using `VERDICT_COLORS` (`#1B7F79`-family for negative, `#B3261E`-family for positive) - no emoji dependency. Theme file sets `primaryColor`, `backgroundColor`, `secondaryBackgroundColor`, `font` in `[theme]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ui_components.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ui_components.py .streamlit/config.toml tests/test_ui_components.py
git commit -m "feat: Indonesian field specs, verdict cards, medical theme"
```

---

### Task 7: Tab 1 - Prediksi

**Files:**
- Create: `app.py` (header + tabs + tab 1), `src/tabs/prediksi.py`, `src/tabs/__init__.py`
- Test: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `load_models`, `load_metrics`, `predict_both`, `prepare_row`, `FIELD_SPECS`, `verdict_card_html`, `DISCLAIMER`.
- Produces: `src.tabs.prediksi.render(artifacts, metrics, config) -> None`; session-state key names used across tabs: `"config"` (str `"6"`/`"8"`), `"last_values"` (dict).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_app_smoke.py
from streamlit.testing.v1 import AppTest


def test_app_renders_three_tabs_and_predicts_without_error():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) >= 3
    assert any("Hasil ini bukan diagnosis medis." in md.value for md in at.markdown)


def test_switching_config_changes_fields():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.radio(key="config_selector").set_value("8").run()
    labels = [s.label for s in at.slider]
    assert "Insulin (Insulin)" in labels
    assert not at.exception


def test_disagreeing_models_show_neutral_line(monkeypatch):
    import src.tabs.prediksi as prediksi

    monkeypatch.setattr(
        prediksi, "predict_both",
        lambda *a, **k: {
            "dt": {"label": "Diabetik", "prob_diabetik": 0.71, "path": []},
            "rf": {"label": "Non-Diabetik", "prob_diabetik": 0.42,
                   "votes_diabetik": 40, "n_estimators": 200},
            "agreement": False,
        },
    )
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert any("Kedua model memberi hasil berbeda" in i.value for i in at.info)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_app_smoke.py -v`
Expected: FAIL, `app.py` does not exist.

- [ ] **Step 3: Implement `app.py` and `src/tabs/prediksi.py`**

`app.py`: `st.set_page_config(page_title="Prediksi Diabetes - Decision Tree vs Random Forest", layout="wide")`, a cached `@st.cache_resource` loader around `load_models()`, wrap it in `try/except ArtifactMissingError` showing the Indonesian message via `st.error` and `st.stop()`, then three `st.tabs`. Tab 1 renders the radio `key="config_selector"` seeded from `artifacts["default_config"]` and writes it to `st.session_state["config"]`.

Form: two `st.subheader` groups (`Hasil Laboratorium`, `Data Diri`); `FIELD_SPECS[feat]["group"]` decides placement; slider `key=f"in_{feat}"`, help text `Normal: {normal}`. For `Insulin` and `SkinThickness` (8-feature only) add `st.checkbox("Saya tidak tahu", key=f"unknown_{feat}")` → value `None`. Buttons: `st.form_submit_button("Prediksi")` and a plain `st.button("Isi contoh pasien")` that writes `artifacts["example_row"]` into `st.session_state` for each slider key and calls `st.rerun()`.

Results: two `st.columns(2)`; left = Decision Tree card + path rendered as a `st.markdown` list (`Glukosa (Glucose) 148 > 127.5? → Ya`, indented `└`), right = Random Forest card + `X dari 200 pohon memprediksi Diabetes`. When `agreement` is False, add `st.info("Kedua model memberi hasil berbeda - bandingkan akurasi di tab Evaluasi Model.")`. Always end with `st.caption(DISCLAIMER)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_app_smoke.py -v`
Expected: 2 passed.

- [ ] **Step 5: Manual check**

Run: `streamlit run app.py` → verify: first render shows default values and both cards; "Isi contoh pasien" fills the form; toggling 6↔8 adds/removes Insulin and SkinThickness; the disclaimer is visible.

- [ ] **Step 6: Commit**

```bash
git add app.py src/tabs/ tests/test_app_smoke.py
git commit -m "feat: prediction tab with dual verdicts, tree path, example patient"
```

---

### Task 8: Tab 2 - Evaluasi Model

**Files:**
- Create: `src/tabs/evaluasi.py`
- Modify: `app.py` (wire tab 2)

**Interfaces:**
- Consumes: `metrics`, `artifacts`, `config`; `src.evaluate.*`; `src.data.load_raw`, `src.preprocess.split_indices`, `compute_medians`, `impute`.
- Produces: `src.tabs.evaluasi.render(artifacts, metrics, config: str, stale: bool = False) -> None`.

- [ ] **Step 1: Build the top section**

Four `st.metric` in 4 columns from `metrics["test"][config]`: `Accuracy` and `F1-Score` for Decision Tree and Random Forest, with a caption `Testing Set`. Then `st.dataframe` of the 8-vs-6 validation table:

```
Konfigurasi | DT Accuracy | DT F1 | RF Accuracy | RF F1 | Dipilih
6 fitur     | ...         | ...   | ...         | ...   | ✅
8 fitur     | ...         | ...   | ...         | ...   |
```

Caption: `Validation Set - dasar pemilihan konfigurasi`. If `metrics` came back stale, show `st.warning("metrics.json tidak sinkron dengan model. Jalankan ulang: python src/train.py")` above everything.

- [ ] **Step 2: Build the six expanders**

1. `Perbandingan Fitur 8 vs 6` - grouped bar chart of F1 (DT and RF) from `st.bar_chart` over a small DataFrame.
2. `Confusion Matrix` - `st.radio("Tampilan", ["Ternormalisasi", "Jumlah asli"])`; two columns side by side; each draws `st.dataframe` of the 2×2 with index/columns labelled `Diabetik`/`Non-Diabetik` and a `st.caption` stating actual vs predicted axes. No seaborn.
3. `Classification Report` - two `st.dataframe` from `report_dict` on the test split (recompute predictions from `artifacts["test_indices"]`).
4. `Feature Importance` - two `st.bar_chart` from `feature_importance` with Indonesian field labels on the axis.
5. `Struktur Decision Tree` - `st.slider("Kedalaman", 2, 5, 3)` + `sklearn.tree.plot_tree(..., max_depth=depth, feature_names=<labels>, class_names=["Non-Diabetik", "Diabetik"], filled=True, rounded=True, fontsize=7)` rendered via matplotlib into `st.pyplot` with `plt.close(fig)` afterwards to avoid leaks.
6. `Hyperparameter & Cross-Validation` - `st.json(artifacts["hyperparams"])` plus a small table of `metrics["cv"]` labelled `5-Fold Cross-Validation (data latih)`.

- [ ] **Step 3: Verify manually**

Run: `streamlit run app.py` → open Tab 2 → confirm all six expanders open, the confusion matrix toggle switches between ratios and counts, the depth slider redraws the tree, and switching the config radio in Tab 1 changes Tab 2's numbers.

- [ ] **Step 4: Commit**

```bash
git add src/tabs/evaluasi.py app.py
git commit -m "feat: evaluation tab with normalized confusion matrix and tree view"
```

---

### Task 9: Tab 3 - Data & Metode

**Files:**
- Create: `src/tabs/data_metode.py`
- Modify: `app.py` (wire tab 3)

**Interfaces:**
- Consumes: `metrics["counts"]`, `metrics["data_problems"]`, `src.data.load_raw()`.
- Produces: `src.tabs.data_metode.render(artifacts, metrics) -> None`.

- [ ] **Step 1: Build the summary**

Three `st.metric`: `Total Pasien 768`, `Diabetik 268`, `Non-Diabetik 500`, plus `st.caption("Rasio kelas 35% : 65% - data tidak seimbang, karena itu F1 dilaporkan bersama accuracy.")`.

- [ ] **Step 2: Build the data-problems table and method text**

`st.dataframe` from `metrics["data_problems"]` with columns `Kolom | Nilai 0 | Persen | Tindakan`, plus an explicit row/note: `Pregnancies - 0 adalah nilai nyata (tidak hamil), tidak diimputasi.` Then `st.markdown` with five numbered pipeline steps: (1) muat 768 baris, (2) split stratified 70/15/15, (3) hitung median hanya dari data latih, (4) imputasi nilai 0 pada 5 kolom, (5) latih Decision Tree & Random Forest untuk 6 dan 8 fitur. Include the finding: `Insulin hilang pada 48.7% baris; imputasi median membuat hampir separuh kolom bernilai sama, sehingga informasi kolom itu praktis hilang - inilah alasan konfigurasi 6 fitur bisa menyamai 8 fitur.`

- [ ] **Step 3: Verify manually**

Run: `streamlit run app.py` → open Tab 3 → confirm the numbers match Tab 2's counts and that the missing-data table shows 374/227/35/11/5.

- [ ] **Step 4: Commit**

```bash
git add src/tabs/data_metode.py app.py
git commit -m "feat: data and method tab with missing-value audit"
```

---

### Task 10: README, full test run, and Cloud readiness

**Files:**
- Create: `README.md`
- Modify: `requirements.txt` (final pins)

- [ ] **Step 1: Run the whole suite**

Run: `.\.venv\Scripts\python.exe -m pytest -v`
Expected: all tests pass, 21+ tests.

- [ ] **Step 2: Prove the app loads without training**

Rename `models/` to `models_backup/` temporarily, run `streamlit run app.py`, confirm the Indonesian error appears and no traceback is shown; restore the folder. Then delete every `__pycache__` and re-run `AppTest` to confirm a cold process loads the joblib fine.

- [ ] **Step 3: Write `README.md`**

Sections, in Indonesian: `Tentang Proyek`, `Dataset` (link Kaggle + 768 baris/268 positif), `Struktur Folder`, `Cara Menjalankan Lokal` (venv commands, `python src/train.py`, `streamlit run app.py`), `Cara Deploy ke Streamlit Community Cloud` (push to GitHub → share.streamlit.io → main file `app.py` → Python 3.12), `Catatan Metodologi` (median from train split, why 6 vs 8 features, why F1), `Hasil` (the actual numbers from Task 4 Step 5), `Disclaimer`.

- [ ] **Step 4: Verify Cloud-shaped requirements**

Confirm `requirements.txt` contains only `==` pins, no local paths, and includes `streamlit` and `scikit-learn`. Run `.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements.txt` and confirm it resolves.

- [ ] **Step 5: Commit**

```bash
git add README.md requirements.txt
git commit -m "docs: README with local run, deploy steps, and methodology notes"
```
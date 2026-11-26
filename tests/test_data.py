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
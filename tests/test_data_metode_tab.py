# tests/test_data_metode_tab.py
from streamlit.testing.v1 import AppTest

from tests.conftest import app_path


def _run():
    return AppTest.from_file(app_path(), default_timeout=90).run()


def test_dataset_summary_metrics():
    at = _run()
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Total Pasien") == "768"
    assert labels.get("Diabetik") == "268"
    assert labels.get("Non-Diabetik") == "500"
    assert not at.exception


def test_missing_value_table_matches_the_csv():
    at = _run()
    tables = [df.value for df in at.dataframe]
    audit = next((t for t in tables if "Nilai 0" in getattr(t, "columns", [])), None)
    assert audit is not None
    zeros = dict(zip(audit["Kolom"], audit["Nilai 0"]))
    assert zeros["Insulin"] == 374
    assert zeros["Lipatan Kulit"] == 227
    assert zeros["Tekanan Darah"] == 35
    assert zeros["IMT (BMI)"] == 11
    assert zeros["Glukosa"] == 5


def test_method_text_explains_train_only_medians():
    at = _run()
    text = "\n".join([md.value for md in at.markdown])
    assert "data latih" in text
    assert "Insulin" in text
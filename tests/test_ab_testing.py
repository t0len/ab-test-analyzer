import pandas as pd

from src.ab_testing import conversion_z_test, detect_outliers_iqr, summarize_variants, welch_t_test, mann_whitney_u_test


def test_summary_and_tests_run():
    df = pd.DataFrame({
        "variant": ["A"] * 100 + ["B"] * 100,
        "converted": [1] * 20 + [0] * 80 + [1] * 30 + [0] * 70,
        "revenue": list(range(100)) + list(range(10, 110)),
    })
    summary = summarize_variants(df, "variant", "converted")
    assert set(summary["variant"]) == {"A", "B"}
    assert conversion_z_test(df, "variant", "converted").test_name == "Two-proportion Z-test"
    assert welch_t_test(df, "variant", "revenue").test_name == "Welch t-test"
    assert mann_whitney_u_test(df, "variant", "revenue").test_name == "Mann-Whitney U-test"


def test_outlier_detection():
    df = pd.DataFrame({"x": [1, 1, 2, 2, 3, 100]})
    mask = detect_outliers_iqr(df, "x")
    assert mask.iloc[-1]

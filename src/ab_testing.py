from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

Variant = Literal["A", "B"]


@dataclass(frozen=True)
class TestResult:
    test_name: str
    statistic: float
    p_value: float
    alpha: float
    significant: bool
    effect_size: float
    ci_low: float | None = None
    ci_high: float | None = None
    conclusion: str = ""


def validate_columns(df: pd.DataFrame, variant_col: str, metric_col: str) -> None:
    missing = [col for col in [variant_col, metric_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    variants = set(df[variant_col].dropna().astype(str).unique())
    if not {"A", "B"}.issubset(variants):
        raise ValueError("Dataset must contain both variants 'A' and 'B'.")
    if not pd.api.types.is_numeric_dtype(df[metric_col]):
        raise ValueError(f"Metric column '{metric_col}' must be numeric.")


def detect_outliers_iqr(df: pd.DataFrame, metric_col: str, factor: float = 1.5) -> pd.Series:
    q1 = df[metric_col].quantile(0.25)
    q3 = df[metric_col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (df[metric_col] < lower) | (df[metric_col] > upper)


def summarize_variants(df: pd.DataFrame, variant_col: str, metric_col: str) -> pd.DataFrame:
    summary = (
        df.groupby(variant_col)[metric_col]
        .agg(n="count", mean="mean", median="median", std="std", min="min", max="max")
        .reset_index()
    )
    summary["std"] = summary["std"].fillna(0)
    return summary


def _split_groups(df: pd.DataFrame, variant_col: str, metric_col: str) -> tuple[np.ndarray, np.ndarray]:
    a = df.loc[df[variant_col].astype(str) == "A", metric_col].dropna().to_numpy(dtype=float)
    b = df.loc[df[variant_col].astype(str) == "B", metric_col].dropna().to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each variant must contain at least 2 non-null observations.")
    return a, b


def conversion_z_test(df: pd.DataFrame, variant_col: str, metric_col: str, alpha: float = 0.05) -> TestResult:
    a, b = _split_groups(df, variant_col, metric_col)
    if not set(np.unique(np.concatenate([a, b]))).issubset({0, 1}):
        raise ValueError("Z-test expects a binary metric encoded as 0/1.")

    x_a, x_b = a.sum(), b.sum()
    n_a, n_b = len(a), len(b)
    p_a, p_b = x_a / n_a, x_b / n_b
    pooled = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        raise ValueError("Cannot run Z-test: standard error is zero.")

    z = (p_b - p_a) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    diff = p_b - p_a
    se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled
    significant = p_value < alpha
    lift = (p_b / p_a - 1) if p_a != 0 else np.nan

    conclusion = (
        f"Variant B {'outperforms' if diff > 0 else 'underperforms'} Variant A "
        f"by {diff:.2%} absolute difference ({lift:.2%} relative lift). "
        f"Result is {'statistically significant' if significant else 'not statistically significant'} at alpha={alpha}."
    )
    return TestResult("Two-proportion Z-test", float(z), float(p_value), alpha, significant, float(lift), float(ci_low), float(ci_high), conclusion)


def welch_t_test(df: pd.DataFrame, variant_col: str, metric_col: str, alpha: float = 0.05) -> TestResult:
    a, b = _split_groups(df, variant_col, metric_col)
    t_stat, p_value = stats.ttest_ind(b, a, equal_var=False, nan_policy="omit")
    diff = float(np.mean(b) - np.mean(a))
    se = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    df_num = se**4
    df_den = ((np.var(a, ddof=1) / len(a)) ** 2 / (len(a) - 1)) + ((np.var(b, ddof=1) / len(b)) ** 2 / (len(b) - 1))
    dof = df_num / df_den if df_den else min(len(a), len(b)) - 1
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    ci_low, ci_high = diff - t_crit * se, diff + t_crit * se
    pooled_sd = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    cohen_d = diff / pooled_sd if pooled_sd else np.nan
    significant = p_value < alpha
    conclusion = (
        f"Mean difference B-A is {diff:.4f}. "
        f"Result is {'statistically significant' if significant else 'not statistically significant'} at alpha={alpha}."
    )
    return TestResult("Welch t-test", float(t_stat), float(p_value), alpha, significant, float(cohen_d), float(ci_low), float(ci_high), conclusion)


def mann_whitney_u_test(df: pd.DataFrame, variant_col: str, metric_col: str, alpha: float = 0.05) -> TestResult:
    a, b = _split_groups(df, variant_col, metric_col)
    u_stat, p_value = stats.mannwhitneyu(b, a, alternative="two-sided")
    n_a, n_b = len(a), len(b)
    rank_biserial = (2 * u_stat / (n_a * n_b)) - 1
    significant = p_value < alpha
    conclusion = (
        f"Mann-Whitney U compares distributions without normality assumption. "
        f"Result is {'statistically significant' if significant else 'not statistically significant'} at alpha={alpha}."
    )
    return TestResult("Mann-Whitney U-test", float(u_stat), float(p_value), alpha, significant, float(rank_biserial), None, None, conclusion)

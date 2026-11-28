"""Recompute patient contributions using the archived proportions and Cox coefficients."""
from pathlib import Path

import numpy as np
import pandas as pd

from group_risk_figure import STATE_LABELS


def patient_contributions(data_dir: Path) -> pd.DataFrame:
    patients = pd.read_csv(data_dir / "cell_category_abundances.csv", float_precision="round_trip")
    coefficients = pd.read_csv(
        data_dir / "cell_category_cox_coefficients.csv", float_precision="round_trip"
    ).set_index("display_name").loc[list(STATE_LABELS)]
    columns = ["abundance_" + state for state in coefficients["group_id"]]
    abundances = patients[columns].to_numpy()
    np.testing.assert_allclose(abundances.sum(axis=1), 1, rtol=0, atol=5e-6)
    if (abundances < 0).any():
        raise ValueError("Cell-category abundances must be nonnegative.")
    contributions = abundances * coefficients["coef"].to_numpy()
    result = pd.DataFrame(contributions, columns=list(STATE_LABELS))
    result.insert(0, "Cox风险评分", contributions.sum(axis=1))
    result.insert(0, "数据划分", patients["split"])
    result.insert(0, "患者代号", patients["patient"])
    return result.sort_values("Cox风险评分", kind="stable").reset_index(drop=True)

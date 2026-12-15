"""Read and check post-OLV outcome measurements for revision analyses."""
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_P8 = Path(__file__).resolve().parent / "data" / "original_data_p8.xlsx"


def read_p8(path):
    x = pd.read_excel(path)
    if x.shape != (216, 83) or x.id.isna().any() or not x.id.is_unique:
        raise ValueError("Expected 216 distinct screening records in P8.")
    if x.columns[71] != "Screening status" or x.columns[81] != "Missing outcome comparison":
        raise ValueError("Expected the English P8 column order.")
    pa = x["PaO2 (mmHg) (OLV end +30 min)"]
    fio = x["FiO2 (%) (OLV end +30 min)"]
    pf = (pa * 100 / fio).where((pa > 0) & (fio > 0))
    y = (pf <= 300).astype(float).where(pf.notna())
    np.testing.assert_allclose(x["P/F recalculated (mmHg) (OLV end +30 min)"], pf, equal_nan=True, atol=1e-9, rtol=0)
    np.testing.assert_allclose(x["Outcome (P/F <= 300 mmHg)"], y, equal_nan=True)
    x.iloc[:, 68] = y
    x.iloc[:, 82] = pf
    inc = x["Screening status"].eq("Included")
    if inc.sum() != 181 or y[inc].isna().any() or y[inc].sum() != 52 or pf.isna().sum() != 29:
        raise ValueError("Check the development cohort and post-OLV outcome pairs.")
    return x

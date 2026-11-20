"""Fat-protein corrected milk (FPCM): the partner's single evaluation number.

The partner (EPJ) combines milk, fat % and protein % into FPCM and scores models with the
median absolute error of FPCM (kg/day). Milk matters most, then fat and protein.

    from src.fpcm import fpcm, fpcm_medae
    df["fpcm"] = fpcm(df["milk_kg"], df["fat_pct"], df["protein_pct"])
    score = fpcm_medae(y_true, y_pred)        # both: DataFrames with milk_kg, fat_pct, protein_pct

Formula: FPCM = milk x (A + B x fat% + C x protein%), the CVB formula used by CRV in the
Netherlands (the partner's slides follow the CRV presentation).
TODO: confirm the three coefficients against the partner's slides. Change them only here.
"""
import numpy as np
import pandas as pd

FPCM_A, FPCM_B, FPCM_C = 0.337, 0.116, 0.06


def fpcm(milk_kg, fat_pct, protein_pct):
    """FPCM in kg/day. Missing fat or protein gives a missing FPCM."""
    return milk_kg * (FPCM_A + FPCM_B * fat_pct + FPCM_C * protein_pct)


def fpcm_medae(y_true, y_pred):
    """MEDAE of FPCM. y_true, y_pred: DataFrames with milk_kg, fat_pct, protein_pct.

    Rows where the true FPCM is missing (missing fat or protein target) are skipped,
    as in src.evaluation.evaluate().
    """
    t = fpcm(y_true["milk_kg"], y_true["fat_pct"], y_true["protein_pct"]).to_numpy()
    p = fpcm(y_pred["milk_kg"], y_pred["fat_pct"], y_pred["protein_pct"]).to_numpy()
    known = ~np.isnan(t)
    if np.isnan(p[known]).any():
        raise ValueError("Missing FPCM prediction where the target is known")
    return float(np.median(np.abs(t[known] - p[known])))


if __name__ == "__main__":  # tiny self-check: python -m src.fpcm
    x = pd.DataFrame({"milk_kg": [30.0, 20.0], "fat_pct": [4.0, np.nan], "protein_pct": [3.5, 3.4]})
    assert abs(fpcm(30.0, 4.0, 3.5) - 30 * (0.337 + 0.464 + 0.21)) < 1e-12
    assert fpcm_medae(x, x.fillna(4.0)) == 0.0
    print("ok", round(fpcm(30.0, 4.0, 3.5), 3))

"""Optional GluonTS rolling helper for Moirai 2.0.

Kept separate because uni2ts + gluonts wiring is heavier than Chronos/TimesFM
and may not be installed on every machine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def predict_moirai2_gluonts(
    history: pd.DataFrame,
    eval_rows: pd.DataFrame,
    context_length: int = 168,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    from gluonts.dataset.common import ListDataset
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    model = Moirai2Forecast(
        module=module,
        prediction_length=1,
        context_length=context_length,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    predictor = model.create_predictor(batch_size=8)

    preds, truths, b0s = [], [], []
    for row in eval_rows.itertuples(index=False):
        hist = history[
            (history["location_id"] == row.location_id)
            & (history["hour"] <= row.hour)
            & history["pm25_train"].notna()
            & (history["pm25_train"] >= 0)
        ].tail(context_length)
        if len(hist) < max(24, context_length // 4):
            continue
        start = hist["hour"].iloc[0].to_pydatetime()
        ds = ListDataset(
            [{"start": start, "target": hist["pm25_train"].to_numpy(dtype=np.float32)}],
            freq="h",
        )
        forecast = next(iter(predictor.predict(ds)))
        pred = float(np.asarray(forecast.mean)[0])
        preds.append(pred)
        truths.append(float(row.pm25_next))
        b0s.append(float(row.pm25_train))

    return (
        np.asarray(truths),
        np.asarray(preds),
        np.asarray(b0s),
        f"moirai-2.0-R-small gluonts context={context_length}",
    )

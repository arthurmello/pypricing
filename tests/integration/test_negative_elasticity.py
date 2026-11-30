"""negative_elasticity / elasticity_pooling_scale model_config options."""

from __future__ import annotations

import numpy as np

from pypricing import LogLogDemandModel, PanelColumns, PromoSpec
from pypricing.synthetic_promo import generate_promo_panel


def test_negative_elasticity_survives_save_load(tmp_path):
    df, _ = generate_promo_panel(n_brands=2, n_categories=2, n_weeks=60, random_state=4)
    model = LogLogDemandModel(
        panel_columns=PanelColumns(discount_col="discount", group_columns=("category",)),
        promo=PromoSpec(),
        center_price=True,
        model_config={"negative_elasticity": True, "elasticity_pooling_scale": 0.5},
    )
    model.fit(
        df, draws=80, tune=120, chains=2, random_seed=2, progressbar=False,
        compute_convergence_checks=False,
    )
    el = model.idata.posterior["elasticity_sku"].values
    assert (el < 0).all()
    assert "elasticity_raw_sku" in model.idata.posterior
    path = tmp_path / "neg.nc"
    model.save(str(path))
    loaded = LogLogDemandModel.load(str(path))
    assert loaded.model_config["negative_elasticity"] is True
    np.testing.assert_allclose(
        loaded.predict(df.head(20), random_seed=1)["quantity_mean"],
        model.predict(df.head(20), random_seed=1)["quantity_mean"],
    )
    # The same options rebuild the same model (e.g. for a refit or a backtest).
    assert loaded.clone().model_config == loaded.model_config

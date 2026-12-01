from __future__ import annotations


import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr

from pypricing.data import PricePanelData
from pypricing.models.basic import DemandModel
from pypricing.model_components.priors import (
    DEFAULT_ELASTICITY_MU,
    DEFAULT_ELASTICITY_SIGMA,
)
from pypricing.model_components.sku_effects import get_sku_effect
from pypricing.model_components.global_terms import get_sigma, get_controls_term
from pypricing.model_components.posterior_mu import add_controls_and_cross, add_promo
from pypricing.model_components.promo_terms import get_promo_term
from pypricing.model_components.promo_extras import ExtraFeatures
from pypricing.model_components.time_terms import (
    get_period_effect_term,
    get_season_term,
    get_trend_term,
)


class LogLogDemandModel(DemandModel):
    """Constant-elasticity log-log demand.

    Mean log-quantity:

    ``mu = alpha_sku + elasticity_sku * log(R) + promo_elasticity_sku * log(1 - d) + controls + cross + trend + season + period``
    (plus a control-function residual when instruments are present).

    ``R`` is the regular price. With ``discount_col`` unset, ``R`` is the paid
    price and the promo term is omitted. ``elasticity_sku`` is the regular-price
    elasticity (e.g. ``-1.5`` ≈ 1% higher regular price → 1.5% less quantity).
    ``promo_elasticity_sku`` is log-linear in the discount index. Best as a
    simple constant-elasticity baseline.
    Quantity-multiplier helpers apply only to this model.

    Optional control-function IV: pass ``iv_columns`` (or ``iv_*`` columns) on
    ``PanelColumns``. The first-stage residual is used in estimation only;
    ``predict`` / ``optimize_prices`` use the structural demand curve (residual 0).
    """

    @property
    def model_name(self) -> str:
        return "log_log"

    def _price_center(self, obs_sku_idx: np.ndarray) -> np.ndarray | float:
        """Per-row log-price center: the SKU's training median with ``center_price``."""
        if not self.center_price:
            return 0.0
        if self.log_price_midpoint_sku_ is None:
            raise RuntimeError("Missing log_price_midpoint_sku_; fit the model first.")
        return np.asarray(self.log_price_midpoint_sku_, dtype=np.float64)[obs_sku_idx]

    def _trend_center_codes(self, data: PricePanelData):
        """With period effects, per-SKU trends are centred within the time-effect
        group (category for group_period, all SKUs otherwise)."""
        if self.time_effects is None or self.trend != "sku":
            return None
        if self.time_group_codes_ is not None:
            return self.time_group_codes_
        return np.zeros(data.n_skus, dtype=np.int64)

    def _elasticity_effect(self, data: PricePanelData):
        """``elasticity_sku`` inside the active model.

        ``model_config`` options (plain values, so they survive save/load):

        - ``elasticity_pooling_scale``: HalfNormal scale of how far a product (and
          each group level) may sit from its parent; the default prior is 1.0.
        - ``negative_elasticity``: own-price demand slopes down. The elasticity is
          ``-softplus(e)`` with ``e`` pooled as usual (prior centred on 2.6), so a
          product whose data barely identifies it shrinks toward zero instead of
          crossing it.
        """
        cfg = dict(self.model_config)
        neg = bool(cfg.get("negative_elasticity"))
        base = "elasticity_raw" if neg else "elasticity"
        scale = cfg.get("elasticity_pooling_scale")
        if scale is not None:
            for name in [f"sigma_{base}_sku"] + [f"sigma_{base}_group_{k}" for k in range(8)]:
                cfg.setdefault(name, {"dist": pm.HalfNormal, "kwargs": {"sigma": float(scale)}})
        effect = get_sku_effect(
            base,
            data,
            cfg,
            mu_default_mu=-DEFAULT_ELASTICITY_MU if neg else DEFAULT_ELASTICITY_MU,
            mu_default_sigma=DEFAULT_ELASTICITY_SIGMA,
        )
        if not neg:
            return effect
        return pm.Deterministic("elasticity_sku", -pt.softplus(effect), dims="sku")

    def _build_pymc_model(self, data: PricePanelData) -> pm.Model:
        coords = self._pymc_coords(data)
        obs_sku = pt.constant(data.obs_sku_idx)
        log_p = pt.constant(data.log_regular_price - self._price_center(data.obs_sku_idx))

        with pm.Model(coords=coords) as model:
            alpha_sku = get_sku_effect(
                "alpha",
                data,
                self.model_config,
                mu_default_mu=6.0,
                mu_default_sigma=2.0,
                mean_shift=self._mundlak_mean_shift(),
            )
            elasticity_sku = self._elasticity_effect(data)

            sigma = get_sigma(self.model_config)

            controls_term = get_controls_term(self.model_config, data)
            trend_term = get_trend_term(
                self.model_config,
                data,
                trend=self.trend,
                t0=self.t0_,
                center_codes=self._trend_center_codes(data),
            )
            season_term = get_season_term(
                self.model_config, data, components=self.seasonality_
            )
            period_term = get_period_effect_term(
                self.model_config, data, self.time_effects
            )
            control_function_term = self._endogeneity_term(data)

            mu = (
                alpha_sku[obs_sku]
                + elasticity_sku[obs_sku] * log_p
                + controls_term
                + self._cross_term(data)
                + trend_term
                + season_term
                + period_term
                + control_function_term
            )
            if data.log_discount_index is not None:
                mu = mu + get_promo_term(self.model_config, data)
            mu = mu + self._extra_term(data)
            pm.Normal(
                "log_quantity",
                mu=mu,
                sigma=sigma,
                observed=data.log_quantity,
                dims="obs",
            )
        return model

    def compute_mu_from_posterior(
        self,
        *,
        posterior: xr.Dataset,
        log_price: np.ndarray,
        obs_sku_idx: np.ndarray,
        X_control: np.ndarray | None,
        X_cross: np.ndarray | None = None,
        t_years: np.ndarray | None = None,
        X_season: np.ndarray | None = None,
        log_discount_index: np.ndarray | None = None,
        lambda_obs: np.ndarray | None = None,
        extra: ExtraFeatures | None = None,
    ) -> np.ndarray:
        alpha = posterior["alpha_sku"].values
        elasticity = posterior["elasticity_sku"].values
        log_price = log_price - self._price_center(obs_sku_idx)
        mu = (
            alpha[:, :, obs_sku_idx]
            + elasticity[:, :, obs_sku_idx] * log_price[None, None, :]
        )
        mu = add_promo(mu, posterior, log_discount_index, obs_sku_idx)
        return add_controls_and_cross(
            mu=mu,
            posterior=posterior,
            X_control=X_control,
            X_cross=X_cross,
            t_years=t_years,
            obs_sku_idx=obs_sku_idx,
            X_season=X_season,
            lambda_obs=lambda_obs,
            extra=extra,
        )

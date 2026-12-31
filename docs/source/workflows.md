# Prediction, evaluation, and persistence

## Prediction

- `sample_posterior_predictive(df)` returns an `xarray.Dataset` with posterior
  draws for `log_quantity` and `quantity`.
- `predict(df)` returns a DataFrame with `quantity_mean`, `quantity_hdi_lower`,
  and `quantity_hdi_upper`.

Prediction requires:

- `sku` and `price`
- all control columns used during fit (if any)
- datetime `period` if the model was fit with `trend` or `seasonality`
- `quantity` is **not** required

`price` and the control columns must be finite: NaN and infinite values raise an
error.

Unknown SKUs at prediction time raise an error (no cold-start handling yet).

If the model was fit with instruments, the control-function residual is set to 0.
`predict`, posterior predictive calibration, and `fit_train_test` all use that
structural curve. In-sample HDI coverage is coverage of the structural curve,
not of the observation model fitted during estimation, which still includes the
residual.

## Train/test evaluation (time-aware)

`fit_train_test(df, test_size=0.2, ...)`:

- holds out the **last** fraction of unique periods (avoids time leakage), using
  `PanelColumns.period_col` unless you pass `period_col=`
- fits on train, predicts on test
- returns `rmse` on `quantity_mean`, `rmse_log` and `bias_log` (relative error
  and bias on the log scale), `hdi_coverage` (fraction of true quantities
  inside the predicted HDI), and `test_predictions`

For fit by price range, see [Diagnostics](diagnostics.md#model-fit).

## Save / load

`<ModelClass>.save(path)` writes the model `InferenceData` to NetCDF (`.nc`)
with model attrs. Categorical columns in the training data are stored as plain
values.

`<ModelClass>.load(path)` restores from that artifact and rebuilds the PyMC
model.

## Posterior SKU labels

Per-SKU parameters such as `elasticity_sku` use the SKU id as the `sku`
coordinate, in `sku_levels_` order. `sel(sku="10")` selects that SKU.
`isel(sku=0)` selects the first level. `sel(sku=0)` does not.

`model.elasticities()` is a DataFrame of the posterior mean and HDI, indexed
by the SKU id.

## Quantity-multiplier helpers

`pypricing.posterior.summarize_quantity_multiplier_one_sku(...)` converts
posterior elasticity draws into a posterior over relative quantity change for a
price multiplier $m$ via $m^{\varepsilon}$.

For all SKUs at once:

- `model.quantity_multiplier_summary(price_multiplier=..., hdi_prob=...)`
  — one row per SKU with mean and HDI bounds
- `return_draws=True` also returns an `xarray` with dims
  `("chain", "draw", "sku")`

Only valid for {class}`~pypricing.LogLogDemandModel` (constant elasticity).

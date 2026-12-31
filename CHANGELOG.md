# Changelog

## Unreleased

### Fixed

- `train_test_split` and `fit_train_test` split on `PanelColumns.period_col` by
  default instead of always using a column named `period`.
- `save` works when the training data has categorical columns. SKU, group, period
  and region levels of a categorical column are now sorted by value, and unused
  categories are ignored.
- `fit` rejects infinite prices, quantities, controls and instruments, and
  `predict` rejects NaN or infinite prices and controls. `optimize_prices` does
  the same for `price_bounds` and `controls_df`. These used to give NaN, 0 or
  infinite results without an error.

## 0.2.0

### Added

- Period fixed effects via `time_effects="period"` and
  `time_effects="region_period"`. These cannot be combined with `trend` or
  `seasonality`.
- Optional Mundlak correction (`mundlak=True`) so hierarchical SKU intercepts
  are not pulled toward zero when baseline demand correlates with a SKU's
  price level.
- Endogeneity interface: `endogeneity="iv" | "copula" | "lewbel" | "latent"`.
  Unset still uses control-function IV when instrument columns are present.
  Copula, Lewbel, and latent IV are for panels without an external instrument.
  `latent` is experimental.
- `compare_endogeneity()` for a fast side-by-side check of those corrections,
  plus an endogeneity reporting checklist in the diagnostics guide.
- First-stage R² in the weak-instrument warning, and a warning when `rho`
  shows no endogeneity.

### Changed

- The posterior `sku` coordinate is the SKU label, in `sku_levels_` order.
  Integer codes stay internal (`obs_sku_idx`). `sel(sku=0)` no longer selects
  the first SKU; use the label, or `isel(sku=0)`. `model.elasticities()`
  returns the posterior mean and HDI indexed by those labels.
- Fit, save, load, and HDI work with ArviZ 1 `DataTree` as well as
  `InferenceData`.

### Fixed

- Sampling no longer crashes after fit when ArviZ 1 is installed.

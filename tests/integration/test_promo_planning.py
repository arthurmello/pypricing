"""Integration checks for plan frames, scenarios and the promo optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pypricing import (
    LogLogDemandModel,
    PanelColumns,
    PromoSpec,
    add_event_columns,
    generate_promo_panel,
)
from pypricing.promo import WINDOW_COL, apply_promos, compare_scenarios, plan_frame


@pytest.fixture(scope="module")
def fitted():
    df, _ = generate_promo_panel(
        n_brands=2, n_categories=2, n_weeks=70, promo_prob=0.3, random_state=7
    )
    df = add_event_columns(df)
    model = LogLogDemandModel(
        panel_columns=PanelColumns(
            discount_col="discount", group_columns=("category",)
        ),
        promo=PromoSpec(type_col="promo_type", lags=1, pressure_level=0),
    )
    model.fit(
        df,
        draws=120,
        tune=150,
        chains=2,
        random_seed=2,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return model, df


def test_plan_frame_layout(fitted):
    model, df = fitted
    frame = plan_frame(model, 3)
    n_skus = df["sku"].nunique()
    assert len(frame) == n_skus * 4  # 3 window periods + 1 lag tail
    assert frame[WINDOW_COL].sum() == n_skus * 3
    assert (frame["discount"] == 0).all()
    assert (frame["promo_type"] == "none").all()
    assert frame["period"].min() > df["period"].max()
    last = df[df["period"] == df["period"].max()].set_index("sku")
    regular = last["price"] / (1 - last["discount"])
    first = frame[frame["period"] == frame["period"].min()].set_index("sku")
    np.testing.assert_allclose(first["price"], regular.loc[first.index])


def test_apply_promos_only_touches_window(fitted):
    model, _ = fitted
    frame = plan_frame(model, 2)
    sku = frame["sku"].iloc[0]
    out = apply_promos(
        model,
        frame,
        pd.DataFrame({"sku": [sku], "discount": [0.25], "promo_type": ["featured"]}),
    )
    hit = (out["sku"] == sku) & out[WINDOW_COL]
    assert np.allclose(out.loc[hit, "discount"], 0.25)
    assert (out.loc[~hit, "discount"] == 0).all()
    assert (out.loc[hit, "promo_type"] == "featured").all()
    np.testing.assert_allclose(out.loc[hit, "price"], frame.loc[hit, "price"] * 0.75)


def test_compare_scenarios(fitted):
    model, _ = fitted
    frame = plan_frame(model, 2)
    skus = frame[["sku"]].drop_duplicates()
    result = compare_scenarios(
        model,
        frame,
        {"shallow": skus.assign(discount=0.1), "deep": skus.assign(discount=0.4)},
        objective="units",
    )
    s = result.summary
    assert list(s.index) == ["baseline", "shallow", "deep"]
    assert (
        s.loc["deep", "units"] > s.loc["shallow", "units"] > s.loc["baseline", "units"]
    )
    assert s.loc["deep", "promo_cost"] > s.loc["shallow", "promo_cost"] > 0
    assert np.isclose(s["prob_best"].sum(), 1.0)
    assert result.draws.shape[1] == 3


def test_promo_options_table(fitted):
    from pypricing.promo import promo_options

    model, df = fitted
    frame = plan_frame(model, 2)
    opts = promo_options(
        model, frame, discounts=(0.1, 0.6), promo_types=("pct_off", "featured")
    )
    n_units = df["sku"].nunique()
    assert len(opts.table) == n_units * 5  # no promo + 2 depths x 2 types
    none = opts.table[opts.table["discount"] == 0]
    assert (none["incremental_margin"] == 0).all()
    deep = opts.table[opts.table["discount"] == 0.6]
    assert deep["extrapolated"].all()
    assert opts.draws["margin"].shape[1:] == (n_units, 5)


def test_optimize_respects_constraints(fitted):
    from pypricing.promo import PromoConstraints, optimize_promotions

    model, _ = fitted
    frame = plan_frame(model, 2)
    c = PromoConstraints(max_promos=1, max_discount=0.2)
    result = optimize_promotions(
        model, frame, discounts=(0.1, 0.2, 0.3), objective="revenue", constraints=c
    )
    assert (result.plan["discount"] > 0).sum() <= 1
    assert (result.plan["discount"] <= 0.2).all()
    assert result.comparison.index[0] == "baseline"
    assert "best" in result.comparison.index
    assert result.usage["n_promos"] <= 1


def test_optimize_by_category_units_and_budget(fitted):
    from pypricing.promo import PromoConstraints, optimize_promotions

    model, _ = fitted
    frame = plan_frame(model, 2)
    result = optimize_promotions(
        model,
        frame,
        discounts=(0.1, 0.3),
        unit_cols=("category",),
        objective="units",
        constraints=PromoConstraints(budget=1e9),
        n_alternatives=2,
    )
    assert list(result.plan["category"]) == sorted(frame["category"].unique())
    # Units always rise with a deeper discount, so with no real budget limit the
    # deepest option wins everywhere.
    assert (result.plan["discount"] == 0.3).all()
    assert len(result.alternatives) >= 1


def test_infeasible_plan_raises(fitted):
    from pypricing.promo import PromoConstraints, optimize_promotions

    model, _ = fitted
    frame = plan_frame(model, 2)
    with pytest.raises(ValueError, match="(?i)margin|feasible"):
        optimize_promotions(
            model,
            frame,
            discounts=(0.2,),
            constraints=PromoConstraints(min_margin_rate=0.99),
        )


def test_promo_backtest(fitted):
    from pypricing import promo_backtest

    model, df = fitted
    result = promo_backtest(
        model,
        df,
        test_size=0.2,
        draws=100,
        tune=150,
        chains=2,
        random_seed=4,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert set(result.metrics.index) == {"overall", "promo", "regular"}
    assert result.metrics.loc["promo", "n"] > 0
    assert result.metrics.loc["overall", "wape"] < 0.5
    assert (result.lift["predicted_lift"] > 0).mean() > 0.8
    assert result.n_train + result.n_test == len(df)
    assert model.idata is not None  # original model untouched


def test_best_plan_is_best_on_joint_simulation(fitted):
    from pypricing.promo import optimize_promotions

    model, _ = fitted
    frame = plan_frame(model, 2)
    result = optimize_promotions(
        model, frame, discounts=(0.1, 0.2, 0.3), objective="revenue", n_alternatives=3
    )
    c = result.comparison.drop(index="baseline")
    assert c["mean"].idxmax() == "best"


def test_default_promo_type_is_most_common_not_alphabetical(fitted):
    from pypricing.promo import default_promo_type, promo_options

    model, df = fitted
    common = df.loc[df["discount"] > 0, "promo_type"].value_counts().index[0]
    assert default_promo_type(model) == common
    opts = promo_options(model, plan_frame(model, 2), discounts=(0.1,))
    promo_rows = opts.table[opts.table["discount"] > 0]
    assert set(promo_rows["promo_type"]) == {common}


def test_timing_plan_respects_gap_and_caps(fitted):
    from pypricing.promo import PromoConstraints, optimize_promotions

    model, _ = fitted
    frame = plan_frame(model, 4)
    c = PromoConstraints(max_promos_per_unit=2, min_gap=1, max_promos_per={"period": 2})
    result = optimize_promotions(
        model,
        frame,
        discounts=(0.1, 0.3),
        objective="units",
        constraints=c,
        timing=True,
        n_alternatives=1,
    )
    plan = result.plan
    assert "period" in plan.columns
    assert len(plan) == frame[frame["promo_window"]].shape[0]
    on = plan[plan["discount"] > 0]
    assert on.groupby("sku").size().max() <= 2
    assert on.groupby("period").size().max() <= 2
    periods = sorted(frame.loc[frame["promo_window"], "period"].unique())
    rank = {p: i for i, p in enumerate(periods)}
    for _, g in on.groupby("sku"):
        r = sorted(rank[p] for p in g["period"])
        assert all(b - a >= 2 for a, b in zip(r, r[1:]))
    assert result.usage["timing"] is True


def test_block_evaluation_matches_full_frame(fitted):
    from pypricing.promo import evaluate, promo_options

    model, _ = fitted
    frame = plan_frame(model, 2)
    opts = promo_options(model, frame, discounts=(0.2,), objective="units")
    assert opts.evaluator is not None  # pressure model: block path
    from pypricing.promo import default_promo_type

    sku = opts.units.iloc[0]["sku"]
    a = pd.DataFrame(
        {"sku": [sku], "discount": [0.2], "promo_type": [default_promo_type(model)]}
    )
    full = evaluate(model, apply_promos(model, frame, a), unit_cost_col=None)
    base = evaluate(model, frame, unit_cost_col=None)
    inc_full = (full.quantity.sum(axis=1) - base.quantity.sum(axis=1)).mean()
    row = opts.table[(opts.table["sku"] == sku) & (opts.table["discount"] == 0.2)]
    np.testing.assert_allclose(row["incremental_units"].iloc[0], inc_full, rtol=1e-9)


def test_untested_units_are_never_promoted():
    """A product never promoted has only the prior for its promo response."""
    from pypricing.promo import PromoConstraints, optimize_promotions, promo_options

    df, _ = generate_promo_panel(
        n_brands=2, n_categories=1, n_weeks=60, promo_prob=0.3, random_state=11
    )
    never = df["sku"].unique()[0]
    sel = df["sku"] == never
    df.loc[sel, "price"] = df.loc[sel, "price"] / (1 - df.loc[sel, "discount"])
    df.loc[sel, "discount"] = 0.0
    df.loc[sel, "promo_type"] = "none"
    model = LogLogDemandModel(
        panel_columns=PanelColumns(discount_col="discount"),
        promo=PromoSpec(),
    )
    model.fit(df, draws=80, tune=120, chains=2, random_seed=3, progressbar=False,
              compute_convergence_checks=False)
    frame = plan_frame(model, 2)
    opts = promo_options(model, frame, discounts=(0.1, 0.3), objective="revenue")
    t = opts.table
    assert t.loc[(t["sku"] == never) & (t["discount"] > 0), "untested"].all()
    assert not t.loc[t["sku"] != never, "untested"].any()
    plan = optimize_promotions(model, frame, discounts=(0.1, 0.3), objective="revenue").plan
    assert plan.loc[plan["sku"] == never, "discount"].eq(0).all()
    allowed = optimize_promotions(
        model, frame, discounts=(0.1, 0.3), objective="revenue",
        constraints=PromoConstraints(exclude_untested=False),
    ).plan
    assert len(allowed) == len(plan)

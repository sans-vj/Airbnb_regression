# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.0",
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
#     "pingouin==0.7.0",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg

    return alt, mo, np, pd, pg


@app.cell
def _(pd):
    base_url = "https://docs.google.com/spreadsheets/d/"
    doc_id = "1ecopK6oyyb4d_7-QLrCr8YlgFrCetHU7-VQfnYej7JY/"
    format_doc = "export/format=excel"

    url = base_url + doc_id + format_doc

    excel_file = pd.ExcelFile(url)
    return (excel_file,)


@app.cell
def _(excel_file, pd):
    dfs = []

    for sheet in excel_file.sheet_names:
        _df = excel_file.parse(sheet)
        _df["city"] = sheet.split("_")[0]
        _df["type_of_day"] = sheet.split("_")[1]
        dfs.append(_df)

    df = pd.concat(dfs, ignore_index=True)
    return (df,)


@app.cell
def _(df):
    ## Written partially by AI

    df_clean = df.drop(columns=[
        "Unnamed: 0",
        "room_shared",
        "room_private",
        "attr_index",
        "rest_index"
    ]).copy()
    return (df_clean,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data Cleaning

    The original Airbnb dataset contains 51,707 observations and 22 columns.

    We checked the dataset for missing values and zero or negative prices. No missing values or non-positive prices were found.

    We removed five unnecessary or redundant columns to avoid using repeated information in our regression models.

    After cleaning, the dataset contains 51,707 observations and 17 columns. We retained all observations and kept the weekday and weekend information for further analysis.

    The cleaned dataset is stored as `df_clean` and is ready for log price transformation and further predictor checks.
    """)


@app.cell
def _(df_clean, np):
    ## Written partially by AI

    df_log = df_clean.assign(
        log_price=np.log(df_clean["realSum"])
    )
    return (df_log,)


@app.cell
def _(alt, df_log, np, pd):
    ## Written partially by AI

    _price_counts, _price_edges = np.histogram(
        df_log["realSum"], bins=50
    )

    price_bins = pd.DataFrame({
        "start": _price_edges[:-1],
        "end": _price_edges[1:],
        "count": _price_counts
    })

    price_hist = alt.Chart(price_bins).mark_bar().encode(
        x=alt.X("start:Q", bin="binned", title="Original price (€)"),
        x2="end:Q",
        y=alt.Y("count:Q", title="Number of observations", scale=alt.Scale(zero=True)),
    y2=alt.Y2(datum=0)
    ).properties(
        title="Distribution of Original Airbnb Prices",
        width=600,
        height=300
    )
    return (price_hist,)


@app.cell
def _(alt, df_log, np, pd):
    ## Written partially by AI

    _log_counts, _log_edges = np.histogram(
        df_log["log_price"], bins=50
    )

    log_bins = pd.DataFrame({
        "start": _log_edges[:-1],
        "end": _log_edges[1:],
        "count": _log_counts
    })

    log_hist = alt.Chart(log_bins).mark_bar().encode(
        x=alt.X("start:Q", bin="binned", title="Log price"),
        x2="end:Q",
        y=alt.Y("count:Q", title="Number of observations"),
        y2=alt.Y2(datum=0)
    ).properties(
        title="Distribution of Log Airbnb Prices",
        width=600,
        height=300
    )
    return (log_hist,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Log Price Transformation

    The original Airbnb price distribution is strongly right-skewed because most stays have relatively low prices, while a few stays are extremely expensive.

    To reduce this skewness, we applied the natural logarithm to the original price using `np.log()` and created a new column called `log_price`.

    The histograms show that the log price distribution is more balanced than the original price distribution, although some right skewness remains.

    This transformation also helps us interpret regression coefficients as percentage changes in Airbnb prices.

    The transformed dataset is stored as `df_log` for further regression analysis.
    """)


@app.cell
def _(df_log):
    ## Written partially by AI

    correlation_columns = [
        "person_capacity",
        "bedrooms",
        "dist",
        "metro_dist",
        "attr_index_norm",
        "rest_index_norm",
        "cleanliness_rating",
        "guest_satisfaction_overall",
        "host_is_superhost",
        "multi",
        "biz"
    ]

    corr_matrix = df_log[correlation_columns].corr().round(2)
    return corr_matrix, correlation_columns


@app.cell
def _(alt, corr_matrix):
    ## Written partially by AI

    corr_long = (
        corr_matrix.rename_axis("Variable_1")
        .reset_index()
        .melt(
            id_vars="Variable_1",
            var_name="Variable_2",
            value_name="Correlation"
        )
    )

    corr_heatmap = alt.Chart(corr_long).mark_rect().encode(
        x=alt.X("Variable_1:N", title=None),
        y=alt.Y("Variable_2:N", title=None),
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(
                domain=[-1, 0, 1],
                range=["#2166ac", "#ffffff", "#b2182b"]
            )
        ),
        tooltip=[
            "Variable_1",
            "Variable_2",
            alt.Tooltip("Correlation:Q", format=".2f")
        ]
    ).properties(
        title="Correlation Between Airbnb Predictors",
        width=500,
        height=500
    )
    return corr_heatmap, corr_long


@app.cell
def _(corr_long):
    ## Written partially by AI

    strong_corr = corr_long[
        (corr_long["Correlation"].abs() >= 0.80)
        & (corr_long["Variable_1"] < corr_long["Variable_2"])
    ]
    return (strong_corr,)


@app.cell
def _(correlation_columns):
    ## Written partially by AI

    selected_predictors = correlation_columns.copy()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Collinearity Analysis

    We checked the correlations between 11 Airbnb predictors using a correlation matrix and a heatmap.

    The correlation between person capacity and bedrooms is 0.56. The correlation between city centre distance and metro distance is also 0.56.

    We used an absolute correlation threshold of 0.80 to identify strongly correlated variables. No predictor pairs reached this threshold.

    Therefore, we retained all 11 predictors as candidates for regression analysis. Further multicollinearity checks can be performed when building the final regression model.
    """)


@app.cell
def _(df_log, pd):
    ## Written partially by AI
    # Dummies for the three categorical columns. drop_first=True drops the first
    # category (alphabetical) of each column: that one is the REFERENCE.
    _cat_cols = ["room_type", "city", "type_of_day"]
    model_dummies = pd.get_dummies(df_log[_cat_cols], drop_first=True, dtype=int)

    reference_levels = {_c: sorted(df_log[_c].unique())[0] for _c in _cat_cols}

    # what each dummy coefficient is compared with
    dummy_notes = {
        _d: f"vs {_c} = {reference_levels[_c]}"
        for _c in _cat_cols
        for _d in model_dummies.columns
        if _d.startswith(_c + "_")
    }
    return dummy_notes, model_dummies, reference_levels


@app.cell
def _(df_log, model_dummies, pd, pg):
    ## Written partially by AI

    _listing = ["person_capacity", "bedrooms"]
    _location = ["dist", "metro_dist", "attr_index_norm", "rest_index_norm"]
    _host = [
        "host_is_superhost",
        "multi",
        "biz",
        "cleanliness_rating",
        "guest_satisfaction_overall",
    ]
    _room = [_c for _c in model_dummies.columns if _c.startswith("room_type_")]
    _city = [_c for _c in model_dummies.columns if _c.startswith("city_")]
    _day = [_c for _c in model_dummies.columns if _c.startswith("type_of_day_")]

    X_all = pd.concat(
        [
            df_log[_listing + _location + _host].astype(float),
            model_dummies.astype(float),
        ],
        axis=1,
    )
    y_log = df_log["log_price"]

    # Three nested models: each one adds a block of predictors
    model_specs = {
        "Model 1: listing": _listing + _room,
        "Model 2: + location": _listing + _room + _location + _city,
        "Model 3: + host, quality, day": (
            _listing + _room + _location + _city + _host + _day
        ),
    }

    model_fits = {
        _n: pg.linear_regression(X_all[_cols], y_log)
        for _n, _cols in model_specs.items()
    }
    return X_all, model_fits, model_specs, y_log


@app.cell
def _(alt, model_fits, model_specs, pd):
    ## Written partially by AI
    r2_table = pd.DataFrame(
        {
            "Model": list(model_fits),
            "Predictors": [len(model_specs[_n]) for _n in model_fits],
            "R2": [float(model_fits[_n]["r2"].iloc[0]) for _n in model_fits],
            "Adj_R2": [float(model_fits[_n]["adj_r2"].iloc[0]) for _n in model_fits],
        }
    )
    r2_table["R2_gain"] = r2_table["R2"].diff()

    r2_chart = (
        alt.Chart(r2_table)
        .mark_bar()
        .encode(
            x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "R2:Q",
                title="Share of log-price variation explained (R²)",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("R2:Q", format=".3f", title="R²"),
                alt.Tooltip("Adj_R2:Q", format=".3f", title="Adjusted R²"),
            ],
        )
        .properties(width=420, height=260, title="How much do the models explain?")
    )
    return r2_chart, r2_table


@app.cell
def _(dummy_notes, model_fits, np):
    ## Written partially by AI

    _units = {
        "person_capacity": "per +1 guest",
        "bedrooms": "per +1 bedroom",
        "dist": "per +1 km from city centre",
        "metro_dist": "per +1 km from metro",
        "attr_index_norm": "per +1 point of attractions index",
        "rest_index_norm": "per +1 point of restaurants index",
        "cleanliness_rating": "per +1 rating point",
        "guest_satisfaction_overall": "per +1 satisfaction point",
        "host_is_superhost": "vs host without superhost status",
        "multi": "vs host with a single listing",
        "biz": "vs host with a single listing",
    }

    def _size(_e):
        _a = abs(_e)
        if _a < 2:
            return "very small (<2%)"
        if _a < 10:
            return "small (2-10%)"
        if _a < 30:
            return "moderate (10-30%)"
        return "large (>30%)"

    _final = list(model_fits.values())[-1]
    effects_table = _final[_final["names"] != "Intercept"].copy()

    # Find confidence interval columns safely
    _ci_cols = [c for c in effects_table.columns if "CI" in c]

    if len(_ci_cols) < 2:
        raise ValueError(
            f"Confidence interval columns not found. Available columns: {effects_table.columns.tolist()}"
        )

    _lo, _hi = _ci_cols[:2]

    effects_table["effect_pct"] = (np.exp(effects_table["coef"]) - 1) * 100
    effects_table["ci_low_pct"] = (np.exp(effects_table[_lo]) - 1) * 100
    effects_table["ci_high_pct"] = (np.exp(effects_table[_hi]) - 1) * 100

    effects_table["compared_with"] = effects_table["names"].map(
        lambda _n: dummy_notes.get(_n, _units.get(_n, ""))
    )

    effects_table["size"] = effects_table["effect_pct"].map(_size)

    effects_table = effects_table.sort_values(
        "effect_pct", key=lambda _s: _s.abs(), ascending=False
    )

    effects_show = effects_table[
        ["names", "effect_pct", "ci_low_pct", "ci_high_pct", "pval", "compared_with", "size"]
    ].copy()

    effects_show["pval"] = effects_show["pval"].map(
        lambda _p: "<0.001" if _p < 0.001 else f"{_p:.3f}"
    )

    effects_show = effects_show.rename(
        columns={
            "names": "Predictor",
            "effect_pct": "Price change (%)",
            "ci_low_pct": "CI low (%)",
            "ci_high_pct": "CI high (%)",
            "pval": "p-value",
            "compared_with": "Compared with",
            "size": "Effect size",
        }
    ).round(1)
    return effects_show, effects_table


@app.cell
def _(alt, effects_table):
    ## Written partially by AI
    _base = alt.Chart(effects_table).encode(
        y=alt.Y("names:N", sort=None, title=None)
    )
    _zero = (
        alt.Chart(effects_table)
        .mark_rule(color="gray", strokeDash=[4, 4])
        .encode(x=alt.XDatum(0))
    )
    _bars = _base.mark_rule().encode(
        x=alt.X("ci_low_pct:Q", title="Price change (%) with 95% confidence interval"),
        x2="ci_high_pct:Q",
    )
    _points = _base.mark_point(filled=True, size=60).encode(
        x="effect_pct:Q",
        tooltip=[
            alt.Tooltip("names:N", title="Predictor"),
            alt.Tooltip("effect_pct:Q", format=".1f", title="Price change (%)"),
            alt.Tooltip("compared_with:N", title="Compared with"),
        ],
    )
    effects_chart = (_zero + _bars + _points).properties(
        width=480,
        height=22 * len(effects_table),
        title="What changes the price? (final model)",
    )
    return (effects_chart,)


@app.cell(hide_code=True)
def _(X_all, dummies, effects_table, mo, r2_table, reference_levels):
    _m1, _m2, _m3 = r2_table.iloc[0], r2_table.iloc[1], r2_table.iloc[2]
    _n = len(effects_table)
    _sig = int((effects_table["pval"] < 0.05).sum())
    _tiny = int(
        ((effects_table["pval"] < 0.05) & (effects_table["effect_pct"].abs() < 2)).sum()
    )
    _room_ref = reference_levels["room_type"]
    _city_ref = reference_levels["city"]
    _day_ref = reference_levels["type_of_day"]

    mo.md(
            f"""
        ## Dummies, R² and p-values

        **Reference categories.** Dummy variables compare each category with one reference
        category that is left out: room type is compared with **{_room_ref}**, city with
        **{_city_ref}** and day with **{_day_ref}**. For example, a coefficient of a city dummy
        tells how much more or less expensive that city is than {_city_ref}, for an otherwise
        identical listing.

        **How much do the models explain?** Model 1 (listing size and room type) explains
        **{_m1["R2"]:.0%}** of the variation in log price. Adding location (distances, attractions,
        restaurants, city) raises this to **{_m2["R2"]:.0%}** (+{(_m2["R2"] - _m1["R2"]) * 100:.1f}
        percentage points). Adding host type, ratings and day gives **{_m3["R2"]:.0%}**
        (+{(_m3["R2"] - _m2["R2"]) * 100:.1f} points). Adjusted R² is almost the same
        ({_m3["Adj_R2"]:.3f} vs. {_m3["R2"]:.3f}), so the added predictors are not just padding.

        **p-values.** A p-value below 0.05 means a predictor has a statistically significant
        relationship with price. With {len(X_all):,} listings, {_sig} of {_n} predictors are
        significant at the 5% level, so the p-value alone does not separate important from
        unimportant predictors: {_tiny} of the significant ones change the price by less than 2%.
        We therefore show the price change in percent (with its confidence interval) next to each
        p-value. Effects are for a listing that is otherwise the same: for numeric predictors
        per one extra unit, for dummies compared with the reference category.
        """
    )
    dummies


@app.cell
def _(model_fits, model_specs):
    green = "#2a9d8f"
    red = "#d95f5f"
    blue = "#4c78a8"
    amber = "#e9a23b"
    grey = "#a8a79f"
    navy = "#26466d"

    final_name = list(model_fits)[-1]
    final_cols = model_specs[final_name]
    return amber, blue, final_cols, final_name, green, grey, navy, red


@app.cell
def _(alt, blue, df_log, log_hist, mo, price_hist):
    ## written partially by AI 
    _medians = df_log.groupby("city")["realSum"].median().sort_values()

    _sample = (
        df_log[["city", "realSum"]]
        .sample(4000, random_state=2)
        .assign(City=lambda d: d["city"].str.title())[["City", "realSum"]]
        .round(2)
    )

    cities_chart = (
        alt.Chart(_sample)
        .mark_boxplot(color=blue, extent=1.5)
        .encode(
            x=alt.X("City:N", sort=alt.EncodingSortField("realSum", op="median", order="descending"), title=None),
            y=alt.Y("realSum:Q", scale=alt.Scale(type="log"), title="Price (EUR, log scale)"),
        )
        .properties(width=560, height=320)
    )

    prices_tab = mo.vstack([
        mo.md("### Prices are very skewed, so we model the log price"),
        mo.md(
            f"The skewness of the price is {df_log['realSum'].skew():.1f}; after taking the log it is "
            f"{df_log['log_price'].skew():.1f} (0 would be symmetric). A coefficient on the log price "
            "reads as a percent change."
        ),
        mo.hstack([price_hist, log_hist], wrap=True, justify="start"),
        mo.md("### Prices differ a lot between cities"),
        mo.md(
            f"{_medians.index[-1].title()} has the highest median price ({_medians.iloc[-1]:,.0f} EUR) "
            f"and {_medians.index[0].title()} the lowest ({_medians.iloc[0]:,.0f} EUR). "
            "The box shows the middle half of the listings, the line inside is the median."
        ),
        cities_chart,
    ])
    return (prices_tab,)


@app.cell
def _(corr_heatmap, corr_long, gentri, km, mo, strong_corr):
    ## written partially by AI 
    _pairs = corr_long[corr_long["Variable_1"] < corr_long["Variable_2"]]
    _top = _pairs.loc[_pairs["Correlation"].abs().sort_values(ascending=False).index].head(3)
    _top_text = "; ".join(
        f"{a} and {b} ({r:.2f})"
        for a, b, r in zip(_top["Variable_1"], _top["Variable_2"], _top["Correlation"])
    )
    _limit = "No pair reaches 0.8" if strong_corr.empty else "Some pairs are above 0.8"

    predictors_tab = mo.vstack([
        mo.md("### Do the predictors measure the same thing?"),
        mo.md(
            f"The strongest pairs are {_top_text}. {_limit}, so we kept all predictors. "
            "Related predictors still matter for distance: the distance effect is "
            f"{gentri.iloc[0]['effect']:+.1f}% per {km} km with attractions, restaurants and metro "
            f"in the model and {gentri.iloc[1]['effect']:+.1f}% without them."
        ),
        corr_heatmap,
    ])
    return (predictors_tab,)


@app.cell
def _(effects_chart, effects_show, effects_table, mo, reference_levels):
    ## written partially by AI
    pretty_names = {
        "room_type_Private room": "Private room (vs entire home)",
        "room_type_Shared room": "Shared room (vs entire home)",
        "person_capacity": "Guest capacity (+1 guest)",
        "bedrooms": "Bedrooms (+1)",
        "dist": "Distance to centre (+1 km)",
        "metro_dist": "Distance to metro (+1 km)",
        "attr_index_norm": "Attractions index (+1 point)",
        "rest_index_norm": "Restaurants index (+1 point)",
        "host_is_superhost": "Superhost",
        "multi": "Host with 2 to 4 listings",
        "biz": "Host with more than 4 listings",
        "cleanliness_rating": "Cleanliness rating (+1)",
        "guest_satisfaction_overall": "Guest satisfaction (+1 point)",
        "type_of_day_weekends": "Weekend offer (vs weekday)",
    }

    _is_city = effects_table["names"].str.startswith("city_")
    _city_effects = effects_table[_is_city]["effect_pct"]

    drivers_tab = mo.vstack([
        mo.md("### What makes a stay more expensive?"),
        mo.md(
            "Each dot compares two listings that are the same in everything else; the line is the "
            "95% interval. Distance, ratings and indices are per 1 unit, so they look small. "
            f"Compared with {reference_levels['city'].title()}, the other cities differ by "
            f"{_city_effects.max():.0f}% to {_city_effects.min():.0f}%."
        ),
        effects_chart,
        mo.md("### Effect sizes and p-values"),
        mo.md("With about 50,000 listings almost every p-value is tiny, so look at the size of the effect."),
        effects_show,
    ])
    return drivers_tab, pretty_names


@app.cell
def _(alt, amber, blue, df_log, grey, np, pd):
    ## written partially by AI
    _bands = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", "5-8 km", "8+ km"]

    _relative = df_log["log_price"] - df_log.groupby("city")["log_price"].transform("mean")
    _data = df_log.assign(
        relative=_relative,
        band=pd.cut(df_log["dist"], [0, 1, 2, 3, 5, 8, 1000], labels=_bands, include_lowest=True),
    )
    _data = _data[_data["room_type"].isin(["Entire home/apt", "Private room"])]

    location_data = _data.groupby(["band", "room_type"], observed=True)["relative"].mean().reset_index()
    location_data = location_data.sort_values(["room_type", "band"])
    location_data["change"] = (np.exp(location_data["relative"]) - 1) * 100
    location_data["band"] = location_data["band"].astype(str)

    _colors = alt.Scale(domain=["Entire home/apt", "Private room"], range=[blue, amber])
    _line = (
        alt.Chart(location_data)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("band:N", sort=_bands, title="Distance from the city centre", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("change:Q", title="Price vs city average (%)"),
            color=alt.Color("room_type:N", scale=_colors, legend=alt.Legend(title=None, orient="top")),
            tooltip=[
                alt.Tooltip("room_type:N", title="Room type"),
                alt.Tooltip("band:N", title="Distance"),
                alt.Tooltip("change:Q", format="+.1f", title="Price vs city average (%)"),
            ],
        )
    )
    _zero_line = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=grey, strokeDash=[4, 4]).encode(y=alt.YDatum(0))
    location_chart = (_zero_line + _line).properties(width=520, height=300)

    _entire_rows = location_data[location_data["room_type"] == "Entire home/apt"]
    location_text = (
        "Prices are compared with the average of their own city. Entire homes within 1 km of the centre are "
        f"{_entire_rows['change'].iloc[0]:+.0f}% from their city average, those beyond 8 km "
        f"{_entire_rows['change'].iloc[-1]:+.0f}%. This is the raw pattern; the models below hold "
        "the other predictors fixed."
    )
    return location_chart, location_text


@app.cell
def _(X_all, df_log, final_cols, final_name, model_fits, np, pd, pg, y_log):
    ## written partially by AI 
    km = 3 

    _ci = [c for c in model_fits[final_name].columns if "CI" in c][:2]
    _final = model_fits[final_name]

    _no_amenities = [
        c for c in final_cols if c not in ["metro_dist", "attr_index_norm", "rest_index_norm"]
    ]
    _fit_less = pg.linear_regression(X_all[_no_amenities], y_log)


    def _fit_room(room):
        mask = df_log["room_type"] == room
        cols = [
            c for c in final_cols
            if not c.startswith("room_type_") and X_all.loc[mask, c].nunique() > 1
        ]
        return pg.linear_regression(X_all.loc[mask, cols], y_log[mask])


    def _effect(fit, name, steps):
        row = fit.set_index("names").loc[name]
        return [(np.exp(row[col] * steps) - 1) * 100 for col in ("coef", _ci[0], _ci[1])]


    _checks = [
        ("Central location", "Distance, other predictors fixed", _final, "dist", km, -1),
        ("Central location", "Distance, without amenity predictors", _fit_less, "dist", km, -1),
        ("Entire homes in the centre", "Entire homes", _fit_room("Entire home/apt"), "dist", km, -1),
        ("Entire homes in the centre", "Private rooms", _fit_room("Private room"), "dist", km, -1),
        ("Professional hosts", "Hosts with 2 to 4 listings", _final, "multi", 1, 1),
        ("Professional hosts", "Hosts with more than 4 listings", _final, "biz", 1, 1),
    ]

    _rows = []
    for _check, _group, _fit, _name, _steps, _sign in _checks:
        _e, _lo, _hi = _effect(_fit, _name, _steps)

        if _lo <= 0 <= _hi:
            _result = "No clear pattern"
        elif abs(_e) < 2:
            _result = "Pattern very small"
        elif (_e < 0) == (_sign < 0):
            _result = "Pattern found"
        else:
            _result = "Opposite pattern"

        if _name == "dist":
            _more = "cheaper" if _e < 0 else "more expensive"
            _words = f"{_group}: {abs(_e):.1f}% {_more} for every {km} km farther from the centre"
        else:
            _more = "more" if _e > 0 else "less"
            _words = f"{_group}: {abs(_e):.1f}% {_more} than a host with one listing"

        _rows.append({
            "check": _check, "group": _group, "effect": _e, "low": _lo, "high": _hi,
            "result": _result, "words": _words,
        })

    gentri = pd.DataFrame(_rows)

    _entire, _private = gentri.iloc[2], gentri.iloc[3]
    _gap = _entire["effect"] - _private["effect"]
    if _entire["high"] < _private["low"] and _gap <= -2:
        entire_text = "Entire homes lose more value with distance than private rooms, so the centre premium is larger for entire homes."
        _pair_result = "Pattern found"
    elif _private["high"] < _entire["low"] and _gap >= 2:
        entire_text = "Entire homes lose less value with distance than private rooms, so the centre premium is smaller for entire homes."
        _pair_result = "Opposite pattern"
    else:
        entire_text = (
            f"Entire homes ({_entire['effect']:+.1f}% per {km} km) and private rooms ({_private['effect']:+.1f}%) "
            "change in price by about the same amount with distance, so we find no extra centre premium for entire homes."
        )
        _pair_result = "No clear pattern"

    gentri.loc[[2, 3], "result"] = _pair_result
    return entire_text, gentri, km


@app.cell
def _(
    alt,
    entire_text,
    gentri,
    green,
    grey,
    km,
    location_chart,
    location_text,
    mo,
    pd,
    red,
):
    ## written partially by AI 
    _colors = alt.Scale(
        domain=["Pattern found", "Pattern very small", "No clear pattern", "Opposite pattern"],
        range=[green, grey, grey, red],
    )
    _base = alt.Chart(gentri).encode(
        y=alt.Y("group:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.Color("result:N", scale=_colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=[
            alt.Tooltip("words:N", title="Reading"),
            alt.Tooltip("effect:Q", format=".1f", title="Price change (%)"),
            alt.Tooltip("result:N", title="Result"),
        ],
    )
    _lines = _base.mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title="Price change (%), with 95% interval"), x2="high:Q"
    )
    _dots = _base.mark_point(filled=True, size=100).encode(x="effect:Q")
    _zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=grey).encode(x=alt.XDatum(0))

    gentri_chart = (_zero + _lines + _dots).properties(width=420, height=40 * len(gentri) + 30)

    gentri_tab = mo.vstack([
        mo.md("### Do central listings cost more?"),
        mo.md(location_text),
        location_chart,
        mo.md("### Do the models fit the gentrification debate?"),
        mo.md(
            "Each dot is a price difference, the line is its 95% interval. Green: the pattern the debate "
            "expects. Grey: very small or not clear. Red: the opposite. Distance effects are for "
            f"{km} km; host effects are compared with a host with one listing."
        ),
        gentri_chart,
        mo.md(entire_text),
    ])
    return (gentri_tab,)


@app.cell
def _(mo, r2_chart, r2_table):
    ## written partially by AI 
    _r2 = r2_table["R2"].iloc[-1]

    fit_tab = mo.vstack([
        mo.md("### How much of the price does the model explain?"),
        mo.md(
            f"The final model explains about {_r2:.0%} of the differences in log price. The listing alone "
            f"explains {r2_table['R2'].iloc[0]:.0%}; adding location and city raises it to "
            f"{r2_table['R2'].iloc[1]:.0%}, and host, ratings and day add "
            f"{r2_table['R2_gain'].iloc[2] * 100:.1f} percentage points."
        ),
        r2_chart,
        mo.ui.table(r2_table.round(3), selection=None),
    ])
    return (fit_tab,)


@app.cell
def _(
    X_all,
    alt,
    blue,
    final_cols,
    final_name,
    mo,
    model_fits,
    np,
    pd,
    red,
    y_log,
):
    ## written partially by AI 
    _coefs = model_fits[final_name].set_index("names")["coef"]
    predicted = _coefs["Intercept"] + X_all[final_cols] @ _coefs[final_cols]
    residuals = y_log - predicted

    _sample = pd.DataFrame({"predicted": predicted, "residual": residuals}).sample(
        3000, random_state=1
    ).round(3)

    _hist = (
        alt.Chart(_sample)
        .mark_bar(color=blue)
        .encode(
            x=alt.X("residual:Q", bin=alt.Bin(maxbins=40), title="Residual (log price)"),
            y=alt.Y("count()", title="Listings (sample)"),
        )
        .properties(title="Residuals", width=300, height=240)
    )
    _points = (
        alt.Chart(_sample)
        .mark_circle(color=blue, opacity=0.25, size=12)
        .encode(
            x=alt.X("predicted:Q", title="Predicted log price", scale=alt.Scale(zero=False)),
            y=alt.Y("residual:Q", title="Residual (log price)"),
        )
        .properties(title="Residuals vs predicted", width=300, height=240)
    )
    _zero_x = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=red).encode(x=alt.XDatum(0))
    _zero_y = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=red).encode(y=alt.YDatum(0))

    _skew = residuals.skew()
    _symmetric = "Almost" if abs(_skew) < 1 else "No"
    _by_group = residuals.groupby(pd.qcut(predicted, 10), observed=True).mean()
    _typical = (np.exp(residuals.abs()) - 1).median()

    resid_tab = mo.vstack([
        mo.md("###Are the model errors fine?"),
        "A residual is the real log price minus the predicted log price.",
        mo.hstack([_hist + _zero_x, _points + _zero_y], wrap=True, justify="start"),
        mo.md(f"""
    - **Centred on 0?** The mean residual is {residuals.mean():.3f}, so yes.
    - **Symmetric?** {_symmetric}: the skewness is {_skew:.1f} (0 would be symmetric).
    - **Without a pattern?** In ten equal groups of predicted price, the mean residual lies between {_by_group.min():+.2f} and {_by_group.max():+.2f}.
    - **How far off?** For half of the listings the real price is within {_typical:.0%} of the prediction.
    """),
    ])
    return (resid_tab,)


@app.cell
def _(effects_table, entire_text, gentri, km, mo, pretty_names, r2_table):
    ## written partially by AI 
    _is_city = effects_table["names"].str.startswith("city_")
    _others = effects_table[~_is_city].head(3)
    _top = ", ".join(
        f"{pretty_names.get(n, n)} ({e:+.0f}%)"
        for n, e in zip(_others["names"], _others["effect_pct"])
    )

    _d1, _d2 = gentri.iloc[0], gentri.iloc[1]
    _way = "cheaper" if _d1["effect"] < 0 else "more expensive"
    distance_text = (
        f"Central location: with attractions, restaurants and metro held fixed, a listing is "
        f"{abs(_d1['effect']):.1f}% {_way} for every {km} km farther from the centre; without them it is "
        f"{abs(_d2['effect']):.1f}%."
    )
    if abs(_d2["effect"]) > 1.5 * abs(_d1["effect"]):
        distance_text += " Most of the centre premium therefore goes together with the attractions and restaurants around the listing."

    _items = [
        (gentri.iloc[0]["result"], distance_text),
        (gentri.iloc[2]["result"], entire_text),
        (gentri.iloc[4]["result"], gentri.iloc[4]["words"]),
        (gentri.iloc[5]["result"], gentri.iloc[5]["words"]),
    ]
    _found = [t for r, t in _items if r == "Pattern found"]
    _weak = [t for r, t in _items if r in ["Pattern very small", "No clear pattern"]]
    _opposite = [t for r, t in _items if r == "Opposite pattern"]


    def _bullets(items):
        return "\n".join("- " + i for i in items)


    _boxes = [
        mo.callout(
            mo.md(
                f"**What explains the price?** Our final model explains about **{r2_table['R2'].iloc[-1]:.0%}** "
                f"of the price differences. The city matters most; the biggest other effects are {_top}."
            ),
            kind="info",
        )
    ]
    if _found:
        _boxes.append(mo.callout(mo.md("**Supported by our models**\n\n" + _bullets(_found)), kind="success"))
    if _weak:
        _boxes.append(mo.callout(mo.md("**Very small or not clear**\n\n" + _bullets(_weak)), kind="warn"))
    if _opposite:
        _boxes.append(mo.callout(mo.md("**Opposite to the debate**\n\n" + _bullets(_opposite)), kind="danger"))
    _boxes.append(
        mo.callout(
            mo.md(
                "**What the data cannot tell.** The prices are for a two-night tourist stay, not rents, "
                "from one point in time and without information about residents. So we cannot show rising "
                "rents or displacement. The same listing probably appears as weekday and weekend offer, so "
                "our intervals are probably a little too narrow. The models show connections, not causes."
            ),
            kind="neutral",
        )
    )

    verdict = mo.vstack([mo.md("### Our verdict")] + _boxes, gap=0.75)
    return (verdict,)


@app.cell
def _(green, mo, navy):
    ## written partially by AI 
    group_number = "7"
    members = [
        "Sumitsinh Dharmendra Rahevar",
        "Sana Ullah Khan",
        "Sanskriti Vijayvargiya",
    ]

    _names = "<br>".join(members)
    intro = mo.md(f"""
    <div style="background-color: {navy}; color: white; padding: 20px 24px; border-radius: 12px; border-left: 8px solid {green};">
    <div style="font-size: 12px; letter-spacing: 2px;">GROUP {group_number}</div>
    <div style="font-size: 26px; font-weight: bold; margin: 6px 0 10px 0;">Airbnb prices and gentrification</div>
    <div style="font-size: 14px; margin-bottom: 12px;">What drives Airbnb prices in ten European cities, and what do the prices say about gentrification?</div>
    <div style="font-size: 12px; letter-spacing: 1px;"></div>
    <div style="font-size: 15px; line-height: 1.7;">{_names}</div>
    </div>
    """)
    return (intro,)


@app.cell
def _(
    drivers_tab,
    fit_tab,
    gentri_tab,
    intro,
    mo,
    predictors_tab,
    prices_tab,
    resid_tab,
    verdict,
):
    tabs = mo.ui.tabs({
        "Prices": prices_tab,
        "Predictors": predictors_tab,
        "Drivers": drivers_tab,
        "Gentrification": gentri_tab,
        "Model fit": fit_tab,
        "Residuals": resid_tab,
    })

    mo.vstack([intro, verdict, tabs])


if __name__ == "__main__":
    app.run()

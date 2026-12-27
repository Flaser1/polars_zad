import pandas as pd
import pandas.errors
import polars as pl
import polars.exceptions
from pathlib import Path


data = [
    {"order_id": 101, "customer_id": 1, "country": "PL", "status": "paid", "amount_grosze": 10000},
    {"order_id": 102, "customer_id": 2, "country": "DE", "status": "paid", "amount_grosze": 8000},
    {"order_id": 103, "customer_id": 1, "country": "PL", "status": "pending", "amount_grosze": 5000},
    {"order_id": 104, "customer_id": 3, "country": "DE", "status": "paid", "amount_grosze": 8000},
    {"order_id": 105, "customer_id": 99, "country": "CZ", "status": "paid", "amount_grosze": 0},
    {"order_id": 106, "customer_id": 4, "country": "PL", "status": "cancelled", "amount_grosze": 1000},
]

customer_data = [
    {"customer_id": 1, "customer_name": "Anna"},
    {"customer_id": 2, "customer_name": "Ben"},
    {"customer_id": 3, "customer_name": "Celia"},
    {"customer_id": 4, "customer_name": "Darek"},
]

pandas_df = pd.DataFrame(data)
polars_df = pl.DataFrame(data)

print(pandas_df.shape)
print(polars_df.shape)
print(pandas_df.columns.tolist())
print(polars_df.columns)
print(pandas_df.dtypes.tolist())
print(polars_df.dtypes)

pandas_amount = pandas_df["amount_grosze"]
polars_amount = polars_df["amount_grosze"]
print(pandas_amount.tolist())
print(polars_amount.to_list())

polars_amount_col = pl.col("amount_grosze")
print(type(polars_amount_col).__name__)
print(type(polars_df.select(polars_amount_col)).__name__)


pandas_paid = pandas_df.loc[
    (pandas_df["status"] == "paid")
    & (pandas_df["amount_grosze"] >= 8000),
    ["order_id", "amount_grosze"]
].sort_values("order_id")

polars_paid = polars_df.filter(
    (pl.col("status") == "paid")
    & (pl.col("amount_grosze") >= 8000)
).select("order_id", "amount_grosze").sort("order_id")

print(pandas_paid["order_id"].tolist())
print(polars_paid["order_id"].to_list())
pd.testing.assert_frame_equal(
    pandas_paid.reset_index(drop=True),
    polars_paid.to_pandas(),
)

pandas_copy = pandas_df.copy()
pandas_copy["amount_with_fee_grosze"] = pandas_copy["amount_grosze"] + 500
pandas_copy["segment"] = "standard"
pandas_copy.loc[pandas_copy["amount_grosze"] >= 10000, "segment"] = "high"

polars_extended = polars_df.with_columns(
    (pl.col("amount_grosze") + 500).alias("amount_with_fee_grosze"),
    pl.when(pl.col("amount_grosze") >= 10000)
    .then(pl.lit("high"))
    .otherwise(pl.lit("standard"))
    .alias("segment"),
)

print(pandas_copy)
print(polars_extended)
print(pandas_df.columns.tolist())


paid_pandas = pandas_df.loc[pandas_df["status"] == "paid"]
pandas_by_country = (
    paid_pandas.groupby("country", as_index=False).agg(
    orders_count=("order_id", "size"),
    customers_count=("customer_id", "nunique"),
    revenue_grosze=("amount_grosze", "sum"),
).sort_values(["revenue_grosze", "country"], ascending=[False, True])
                     .reset_index(drop=True))

polars_by_country = (
    polars_df.filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)

print(pandas_by_country)
print(polars_by_country)
print(pandas_by_country.to_dict("records") == polars_by_country.to_dicts())
print(pandas_by_country.dtypes)
print(polars_by_country.dtypes)


pandas_customers = pd.DataFrame(customer_data)
merged_pandas = pandas_df.merge(
    pandas_customers,
    how="left",
    on="customer_id",
    validate="m:1",
).sort_values("order_id")
pandas_labeled = merged_pandas.copy()
pandas_labeled["customer_name"] = pandas_labeled["customer_name"].fillna("UNKNOWN_CUSTOMER")

polars_customers = pl.DataFrame(customer_data)
merged_polars = polars_df.join(
    polars_customers,
    on="customer_id",
    how="left",
    validate="m:1",
).sort("order_id")
polars_labeled = merged_polars.with_columns(
    pl.col("customer_name").fill_null("UNKNOWN_CUSTOMER")
)

print(merged_pandas)
print(merged_polars)
print(merged_pandas[merged_pandas["customer_name"].isna()]["order_id"].tolist())
print(merged_polars.filter(pl.col("customer_name").is_null())["order_id"].to_list())

customers_pandas_copy = pandas_customers.copy()
duplicated_record_pandas = pd.DataFrame([{"customer_id": 1, "customer_name": "Anna"}])
duplicated_customers_pandas = pd.concat([customers_pandas_copy, duplicated_record_pandas], ignore_index=True)

customers_polars_copy = polars_customers
duplicated_record_polars = pl.DataFrame([{"customer_id": 1, "customer_name": "Anna"}])
duplicated_customers_polars = customers_polars_copy.vstack(duplicated_record_polars)
print(duplicated_customers_pandas)
print(duplicated_customers_polars)

try:
    duplicated_pandas_merge = pandas_df.merge(
        duplicated_customers_pandas,
        how="left",
        on="customer_id",
        validate="m:1",
    ).sort_values("order_id")
except pandas.errors.MergeError:
    print("failed pandas merge")

try:
    merged_polars = polars_df.join(
        duplicated_customers_polars,
        on="customer_id",
        how="left",
        validate="m:1",
    ).sort("order_id")
except polars.exceptions.ComputeError:
    print("failed polars merge")


output_dir = Path("polars_tasks")
output_dir.mkdir(parents=True, exist_ok=True)
output_path_merged = output_dir / "orders.parquet"
merged_polars.write_parquet(output_path_merged, compression="snappy")

eager_by_country = (
    polars_df.filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)

lazy_by_country = (
    polars_df.lazy()
    .filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)
lazy_result = lazy_by_country.collect()

file_query = (
    pl.scan_parquet(output_path_merged)
    .filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),
    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)
file_result = file_query.collect()

print(type(eager_by_country).__name__)
print(type(lazy_by_country).__name__)
print(type(file_query).__name__)
print(type(file_result).__name__)

assert (eager_by_country.to_dicts() == lazy_result.to_dicts() == file_result.to_dicts())


profiles_data = [
    {"customer_id": 1, "country": " pl "},
    {"customer_id": 2, "country": None},
    {"customer_id": 3, "country": "   "},
    {"customer_id": 4, "country": "De"},
]

pandas_profiles = pd.DataFrame(profiles_data)
pandas_profiles_copy = pandas_profiles.copy()
pandas_profiles_copy["country"] = (
    pandas_profiles_copy["country"]
    .str.strip().str.upper()
    .fillna("UNKNOWN")
)
pandas_profiles_copy["country"] = (
    pandas_profiles_copy["country"]
    .mask(pandas_profiles_copy["country"] == "", "UNKNOWN")
)
print(pandas_profiles_copy)

polars_profiles = pl.DataFrame(profiles_data)
polars_profiles_cleaned = (
    polars_profiles.with_columns(
        pl.when(
            (pl.col("country").is_null())
            | (pl.col("country").str.strip_chars() == "")
        )
        .then(pl.lit("UNKNOWN"))
        .otherwise(pl.col("country").str.strip_chars().str.to_uppercase())
        .alias("country")
    )
)
print(polars_profiles_cleaned)
assert (polars_profiles_cleaned["customer_id"].to_list()
      == pandas_profiles_copy["customer_id"].tolist())
print(
    polars_profiles_cleaned["country"].filter(
        polars_profiles_cleaned["country"] != "UNKNOWN"
    ).unique().to_list()
)


values = [10.0, None, float("nan"), 0.0]

values_pandas = pd.Series(values, dtype="float64")
values_polars = pl.Series(values, dtype=pl.Float64)
print(values_pandas.dtype)
print(values_polars.dtype)
print(values_polars.is_nan())
print(values_polars.is_null())
print(values_polars.filter(values_polars.is_nan()).count())
print(values_polars.null_count())

polars_null = values_polars.fill_null(0)
polars_null_nan = values_polars.fill_null(0).fill_nan(0)
print(polars_null)
print(polars_null_nan)
print(values_pandas.isna())
print(values_pandas.fillna(0))


extra_customer = [{"customer_id": 5, "customer_name": "Ewa"}]
extra_customer_pandas = pd.DataFrame(extra_customer)
extra_customer_polars = pl.DataFrame(extra_customer)

extra_customers_pandas = pd.concat(
    [pandas_customers, extra_customer_pandas],
    ignore_index=True
)

extra_customers_polars = pl.concat(
    [polars_customers, extra_customer_polars]
)

anti_pandas_orders = pandas_df.merge(
    extra_customers_pandas,
    on="customer_id",
    how="left_anti",
    validate="m:1",
).sort_values("order_id")

anti_pandas_customers = extra_customers_pandas.merge(
    pandas_df,
    on="customer_id",
    how="left_anti",
    validate="1:m",
).sort_values("customer_id")

anti_polars_orders = polars_df.join(
    extra_customers_polars,
    on="customer_id",
    how="anti",
).sort("order_id")

anti_polars_customers = extra_customers_polars.join(
    polars_df,
    on="customer_id",
    how="anti",
).sort("customer_id")

print(anti_pandas_orders)
print(anti_pandas_customers)
print(anti_polars_orders)
print(anti_polars_customers)


pandas_by_country_zero = (
    paid_pandas.iloc[0:0].groupby("country", as_index=False).agg(
    orders_count=("order_id", "size"),
    customers_count=("customer_id", "nunique"),
    revenue_grosze=("amount_grosze", "sum"),
).sort_values(["revenue_grosze", "country"], ascending=[False, True])
                     .reset_index(drop=True))

polars_by_country_zero = (
    polars_df.clear().filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)

pd_df_pend_cancelled = pandas_df.copy()
pd_df_pend_cancelled.loc[pd_df_pend_cancelled["status"] == "paid", "status"] = "pending"
pl_df_pend_cancelled = polars_df.with_columns(
    pl.when(pl.col("status") == "paid")
    .then(pl.lit("pending"))
    .otherwise(pl.col("status"))
    .alias("status")
)

pandas_by_country_pend_cancelled = (
    pd_df_pend_cancelled.loc[pd_df_pend_cancelled["status"] == "paid"]
    .groupby("country", as_index=False).agg(
    orders_count=("order_id", "size"),
    customers_count=("customer_id", "nunique"),
    revenue_grosze=("amount_grosze", "sum"),
).sort_values(["revenue_grosze", "country"], ascending=[False, True])
                     .reset_index(drop=True))

polars_by_country_pend_cancelled = (
    pl_df_pend_cancelled.filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)

print(pandas_by_country_zero)
print(polars_by_country_zero)
print(pandas_by_country_pend_cancelled)
print(polars_by_country_pend_cancelled)


pd_by_country = (
    paid_pandas.groupby("country", as_index=False).agg(
    orders_count=("order_id", "size"),
    customers_count=("customer_id", "nunique"),
    revenue_grosze=("amount_grosze", "sum"),
).sort_values(["revenue_grosze", "country"], ascending=[False, True])
                     .reset_index(drop=True))
selected_pd_report = pd_by_country.loc[
    pd_by_country["revenue_grosze"] >= 15000]

pl_by_country = (
    polars_df.filter(pl.col("status") == "paid")
    .group_by("country")
    .agg(
        pl.len().alias("orders_count"),
        pl.n_unique("customer_id").alias("customers_count"),
        pl.col("amount_grosze").sum().alias("revenue_grosze"),

    )
    .sort(["revenue_grosze", "country"], descending=[True, False])
)
selected_pl_report_eager = pl_by_country.filter(
    pl.col("revenue_grosze") >= 15000
)

selected_pl_report_lazy = pl_by_country.filter(
    pl.col("revenue_grosze") >= 15000
).lazy()
show_pl_report = selected_pl_report_lazy.collect()

print(selected_pd_report)
print(selected_pl_report_eager)
print(show_pl_report)

assert (
        selected_pd_report.to_dict("records") ==
        selected_pl_report_eager.to_dicts() ==
        show_pl_report.to_dicts()
)

assert show_pl_report.schema == selected_pl_report_eager.schema
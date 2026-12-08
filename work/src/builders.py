"""Constructions réutilisables : table large (B) et agrégats (C) à partir du modèle A.
Mêmes définitions qu'en M5 et M6 — utilisées par M8 pour reconstruire après une mise à jour."""
from pyspark.sql import functions as F


def date_attrs(A):
    return A.dim_date.select("date_key", "full_date", "year", "year_month", "day_name", "is_weekend",
                             F.date_trunc("week", "full_date").cast("date").alias("week_start"))


def wide_df(A):
    return (A.priced()
            .join(date_attrs(A), "date_key")
            .join(A.dim_time.select("time_key", "hour", "day_part"), "time_key")
            .join(A.dim_geo.select("geo_key", "country", "state"), "geo_key")
            .join(A.dim_user.select("user_key", "segment", "cohort_month", "main_country", "favorite_model"), "user_key")
            .select("call_id", "conversation_id", "date_key", "time_key", "model_id", "user_key", "geo_key",
                    "full_date", "year", "year_month", "week_start", "day_name", "is_weekend", "hour", "day_part",
                    "model", "family", "price_in_1m", "price_out_1m",
                    "country", "state", "segment", "cohort_month", "main_country", "favorite_model",
                    "language", "turn_number", "input_tokens", "output_tokens", "latency_s", "cost_usd",
                    "is_spike_day", "is_duplicate_content", "month_key"))


def agg_builders(A):
    priced = A.priced()
    d = date_attrs(A)
    return {
        "agg_month_country": lambda: (priced
            .join(d, "date_key").join(A.dim_geo.select("geo_key", "country"), "geo_key")
            .groupBy("year_month", "country")
            .agg(F.count("*").alias("calls"), F.sum("cost_usd").alias("cost_usd"))),
        "agg_week_family_latency": lambda: (A.fact
            .join(A.dim_model.select("model_id", "family").distinct(), "model_id")
            .join(d, "date_key")
            .groupBy("family", "week_start")
            .agg(F.count("*").alias("calls"),
                 F.percentile_approx("latency_s", 0.95, 10000).alias("p95_latency_s"))),
        "agg_segment": lambda: (priced
            .join(A.dim_user.select("user_key", "segment"), "user_key")
            .groupBy("segment")
            .agg(F.countDistinct("user_key").alias("users"), F.count("*").alias("calls"),
                 F.sum("input_tokens").alias("input_tokens"), F.sum("output_tokens").alias("output_tokens"),
                 F.sum("cost_usd").alias("cost_usd"))),
        "agg_day_users": lambda: (A.fact
            .join(d, "date_key")
            .groupBy("full_date", "year_month")
            .agg(F.countDistinct("user_key").alias("active_users"),
                 F.count("*").alias("calls"),
                 F.hll_sketch_agg("user_key", 12).alias("users_hll"))),
    }

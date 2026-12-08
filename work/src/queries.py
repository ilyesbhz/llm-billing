"""Requêtes de référence (Q1–Q6) — Modèle A (étoile).

Le coût n'est PAS stocké dans le fait : il est calculé à la lecture par une jointure
« as-of » sur la période de validité du prix (dim_model en SCD2).
Aucun hint de broadcast : on laisse l'optimiseur choisir (important pour les expériences de M7).
"""
from pyspark.sql import functions as F

Q5_MONTH = 202411          # mois filtré par Q5 (élagage de partition)


def cost_usd():
    return (F.col("input_tokens") * F.col("price_in_1m")
            + F.col("output_tokens") * F.col("price_out_1m")) / F.lit(1e6)


class StarModel:
    """Modèle A : fact_api_calls + dimensions, jointures à la lecture."""

    name = "A_star"

    def __init__(self, spark, star_path):
        read = lambda t: spark.read.parquet(f"{star_path}/{t}")
        self.fact = read("fact_api_calls")
        self.dim_date = read("dim_date")
        self.dim_time = read("dim_time")
        self.dim_geo = read("dim_geo")
        self.dim_model = read("dim_model")
        self.dim_user = read("dim_user")

    # --- brique commune : prix as-of + coût ---------------------------------
    def priced(self, fact=None):
        f = self.fact if fact is None else fact
        m = self.dim_model.select("model_id", "model", "family", "price_in_1m", "price_out_1m",
                                  "valid_from_key", "valid_to_key").alias("m")
        return (f.alias("f")
                .join(m, (F.col("f.model_id") == F.col("m.model_id"))
                      & F.col("f.date_key").between(F.col("m.valid_from_key"), F.col("m.valid_to_key")))
                .drop(F.col("m.model_id"))
                .withColumn("cost_usd", cost_usd()))

    # --- Q1 : coût par pays et par mois -------------------------------------
    def q1(self):
        return (self.priced()
                .join(self.dim_date.select("date_key", "year_month"), "date_key")
                .join(self.dim_geo.select("geo_key", "country"), "geo_key")
                .groupBy("year_month", "country")
                .agg(F.count("*").alias("calls"), F.sum("cost_usd").alias("cost_usd"))
                .orderBy("year_month", "country"))

    # --- Q2 : latence p95 par famille de modèle et par semaine --------------
    def q2(self):
        return (self.fact
                .join(self.dim_model.select("model_id", "family").distinct(), "model_id")
                .join(self.dim_date.select("date_key", F.date_trunc("week", "full_date").cast("date").alias("week_start")), "date_key")
                .groupBy("family", "week_start")
                .agg(F.count("*").alias("calls"),
                     F.percentile_approx("latency_s", 0.95, 10000).alias("p95_latency_s"))
                .orderBy("family", "week_start"))

    # --- Q3 : appels, tokens et coût par segment d'utilisateur --------------
    def q3(self):
        return (self.priced()
                .join(self.dim_user.select("user_key", "segment"), "user_key")
                .groupBy("segment")
                .agg(F.countDistinct("user_key").alias("users"),
                     F.count("*").alias("calls"),
                     F.sum("input_tokens").alias("input_tokens"),
                     F.sum("output_tokens").alias("output_tokens"),
                     F.sum("cost_usd").alias("cost_usd"))
                .orderBy("segment"))

    # --- Q4 : utilisateurs actifs distincts par jour ------------------------
    def q4(self):
        return (self.fact
                .groupBy("date_key")
                .agg(F.countDistinct("user_key").alias("active_users"), F.count("*").alias("calls"))
                .join(self.dim_date.select("date_key", "full_date"), "date_key")
                .select("full_date", "active_users", "calls")
                .orderBy("full_date"))

    # --- Q5 : top 10 utilisateurs par coût sur un mois ----------------------
    def q5(self, month_key=Q5_MONTH):
        month = self.fact.where(F.col("month_key") == month_key)      # élagage de partition
        top = (self.priced(month)
               .groupBy("user_key")
               .agg(F.count("*").alias("calls"), F.sum("cost_usd").alias("cost_usd"))
               .orderBy(F.desc("cost_usd"), "user_key")
               .limit(10))
        return (top.join(self.dim_user.select("user_key", "segment", "main_country", "favorite_model"), "user_key")
                .orderBy(F.desc("cost_usd"), "user_key"))

    # --- Q6 (ad hoc) : coût par cohorte × famille de modèle -----------------
    def q6(self):
        return (self.priced()
                .join(self.dim_user.select("user_key", "cohort_month"), "user_key")
                .groupBy("cohort_month", "family")
                .agg(F.countDistinct("user_key").alias("users"),
                     F.count("*").alias("calls"),
                     F.sum("cost_usd").alias("cost_usd"))
                .orderBy("cohort_month", "family"))

    def queries(self):
        return {"Q1": self.q1, "Q2": self.q2, "Q3": self.q3, "Q4": self.q4, "Q5": self.q5, "Q6": self.q6}


class WideModel:
    """Modèle B : une seule table dénormalisée, jointures faites à l'écriture, coût stocké."""

    name = "B_wide"

    def __init__(self, spark, wide_path):
        self.wide = spark.read.parquet(wide_path)

    # --- Q1 : coût par pays et par mois -------------------------------------
    def q1(self):
        return (self.wide.groupBy("year_month", "country")
                .agg(F.count("*").alias("calls"), F.sum("cost_usd").alias("cost_usd"))
                .orderBy("year_month", "country"))

    # --- Q2 : latence p95 par famille et par semaine ------------------------
    def q2(self):
        return (self.wide.groupBy("family", "week_start")
                .agg(F.count("*").alias("calls"),
                     F.percentile_approx("latency_s", 0.95, 10000).alias("p95_latency_s"))
                .orderBy("family", "week_start"))

    # --- Q3 : par segment d'utilisateur -------------------------------------
    def q3(self):
        return (self.wide.groupBy("segment")
                .agg(F.countDistinct("user_key").alias("users"),
                     F.count("*").alias("calls"),
                     F.sum("input_tokens").alias("input_tokens"),
                     F.sum("output_tokens").alias("output_tokens"),
                     F.sum("cost_usd").alias("cost_usd"))
                .orderBy("segment"))

    # --- Q4 : utilisateurs actifs distincts par jour ------------------------
    def q4(self):
        return (self.wide.groupBy("full_date")
                .agg(F.countDistinct("user_key").alias("active_users"), F.count("*").alias("calls"))
                .orderBy("full_date"))

    # --- Q5 : top 10 utilisateurs par coût sur un mois ----------------------
    def q5(self, month_key=Q5_MONTH):
        return (self.wide.where(F.col("month_key") == month_key)
                .groupBy("user_key", "segment", "main_country", "favorite_model")
                .agg(F.count("*").alias("calls"), F.sum("cost_usd").alias("cost_usd"))
                .orderBy(F.desc("cost_usd"), "user_key")
                .limit(10)
                .select("user_key", "calls", "cost_usd", "segment", "main_country", "favorite_model"))

    # --- Q6 (ad hoc) : cohorte × famille ------------------------------------
    def q6(self):
        return (self.wide.groupBy("cohort_month", "family")
                .agg(F.countDistinct("user_key").alias("users"),
                     F.count("*").alias("calls"),
                     F.sum("cost_usd").alias("cost_usd"))
                .orderBy("cohort_month", "family"))

    def queries(self):
        return {"Q1": self.q1, "Q2": self.q2, "Q3": self.q3, "Q4": self.q4, "Q5": self.q5, "Q6": self.q6}


class AggModel:
    """Modèle C : tables d'agrégats pré-calculées pour des KPI fixes.

    Q1–Q4 sont servies par un agrégat dédié. Q5 (top utilisateurs d'un mois) et Q6 (cohorte × famille)
    sont des questions ad hoc : aucun agrégat ne les couvre → None (il faut revenir au modèle A).
    """

    name = "C_agg"

    def __init__(self, spark, agg_path):
        read = lambda t: spark.read.parquet(f"{agg_path}/{t}")
        self.month_country = read("agg_month_country")
        self.week_family = read("agg_week_family_latency")
        self.segment = read("agg_segment")
        self.day_users = read("agg_day_users")

    def q1(self):
        return self.month_country.select("year_month", "country", "calls", "cost_usd").orderBy("year_month", "country")

    def q2(self):
        return self.week_family.select("family", "week_start", "calls", "p95_latency_s").orderBy("family", "week_start")

    def q3(self):
        return self.segment.select("segment", "users", "calls", "input_tokens", "output_tokens", "cost_usd").orderBy("segment")

    def q4(self):
        return self.day_users.select("full_date", "active_users", "calls").orderBy("full_date")

    def q5(self, month_key=Q5_MONTH):
        return None        # non couvert : grain utilisateur × mois absent des agrégats

    def q6(self):
        return None        # non couvert : croisement cohorte × famille non prévu

    def queries(self):
        return {"Q1": self.q1, "Q2": self.q2, "Q3": self.q3, "Q4": self.q4, "Q5": self.q5, "Q6": self.q6}

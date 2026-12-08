"""Comparaison des résultats d'un modèle avec la baseline du modèle A."""
import numpy as np
import pandas as pd

KEYS = {
    "Q1": ["year_month", "country"],
    "Q2": ["family", "week_start"],
    "Q3": ["segment"],
    "Q4": ["full_date"],
    "Q5": ["user_key"],
    "Q6": ["cohort_month", "family"],
}
APPROX = {"p95_latency_s"}        # percentile_approx : petite différence tolérée


def compare(new_df, base_df, query, rel_tol=1e-6, approx_tol=0.05):
    """Retourne un dict : statut, lignes, clés manquantes, écart relatif max par colonne."""
    keys = KEYS[query]
    b = base_df.toPandas()
    n = new_df.toPandas()
    m = b.merge(n, on=keys, how="outer", suffixes=("_A", "_new"), indicator=True)
    only_base = int((m["_merge"] == "left_only").sum())
    only_new = int((m["_merge"] == "right_only").sum())
    both = m[m["_merge"] == "both"]

    worst = {}
    ok = only_base == 0 and only_new == 0
    for c in [c for c in b.columns if c not in keys]:
        if pd.api.types.is_numeric_dtype(b[c]):
            a, x = both[f"{c}_A"].astype(float).to_numpy(), both[f"{c}_new"].astype(float).to_numpy()
            rel = np.abs(a - x) / np.maximum(np.abs(a), 1e-12)
            worst[c] = float(rel.max()) if len(rel) else 0.0
            tol = approx_tol if c in APPROX else rel_tol
        else:                                   # colonnes texte : égalité stricte
            worst[c] = float((both[f"{c}_A"].astype(str) != both[f"{c}_new"].astype(str)).sum())
            tol = 0
        if worst[c] > tol:
            ok = False
    return {"query": query, "status": "PASS" if ok else "FAIL",
            "rows_A": len(b), "rows_new": len(n),
            "only_in_A": only_base, "only_in_new": only_new,
            "max_rel_diff": {k: round(v, 9) for k, v in worst.items()}}

"""Banc de mesure : durée, octets lus, shuffle, tâches et type de jointure, par requête.

Méthode
- cache Spark vidé avant chaque série ;
- 1 exécution d'échauffement (non comptée) puis N exécutions mesurées → médiane ;
- un DataFrame NEUF à chaque exécution (aucune réutilisation de shuffle entre exécutions) ;
- métriques lues dans l'API REST de Spark, filtrées par groupe de jobs ;
- type de jointure lu dans le plan FINAL (après AQE).
"""
import json
import statistics
import time
import urllib.request

JOINS = ["BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin", "BroadcastNestedLoopJoin", "CartesianProduct"]
MB = 1e6

CONFIGS = {
    "default":      {"spark.sql.adaptive.enabled": "true",
                     "spark.sql.autoBroadcastJoinThreshold": "10485760",
                     "spark.sql.adaptive.autoBroadcastJoinThreshold": "10485760"},
    "no_broadcast": {"spark.sql.adaptive.enabled": "true",
                     "spark.sql.autoBroadcastJoinThreshold": "-1",
                     "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1"},
    "no_aqe":       {"spark.sql.adaptive.enabled": "false",
                     "spark.sql.autoBroadcastJoinThreshold": "10485760",
                     "spark.sql.adaptive.autoBroadcastJoinThreshold": "10485760"},
}


class Meter:
    def __init__(self, spark):
        self.spark = spark
        self.sc = spark.sparkContext
        self.app = self.sc.applicationId
        self.ui = self.sc.uiWebUrl
        self._n = 0

    # --- API REST ------------------------------------------------------------
    def _get(self, path):
        with urllib.request.urlopen(f"{self.ui}/api/v1/applications/{self.app}/{path}", timeout=30) as r:
            return json.loads(r.read())

    def _metrics(self, group, retries=40):
        for _ in range(retries):
            jobs = [j for j in self._get("jobs") if j.get("jobGroup") == group]
            if jobs and all(j["status"] == "SUCCEEDED" for j in jobs):
                stage_ids = sorted({s for j in jobs for s in j["stageIds"]})
                m = {"input_bytes": 0, "shuffle_read_bytes": 0, "shuffle_write_bytes": 0,
                     "tasks": 0, "executor_run_ms": 0, "stages": 0}
                pending = False
                for sid in stage_ids:
                    try:
                        attempts = self._get(f"stages/{sid}")
                    except Exception:
                        continue
                    for a in attempts:
                        if a["status"] == "COMPLETE":
                            m["input_bytes"] += a.get("inputBytes", 0)
                            m["shuffle_read_bytes"] += a.get("shuffleReadBytes", 0)
                            m["shuffle_write_bytes"] += a.get("shuffleWriteBytes", 0)
                            m["tasks"] += a.get("numCompleteTasks", 0)
                            m["executor_run_ms"] += a.get("executorRunTime", 0)
                            m["stages"] += 1
                        elif a["status"] in ("ACTIVE", "PENDING"):
                            pending = True
                if not pending:
                    m["jobs"] = len(jobs)
                    return m
            time.sleep(0.25)
        raise RuntimeError(f"métriques introuvables pour le groupe {group}")

    # --- plan final ------------------------------------------------------------
    @staticmethod
    def _joins(df):
        plan = df._jdf.queryExecution().executedPlan().toString()
        if "== Final Plan ==" in plan:                 # AQE : ne compter que le plan final
            plan = plan.split("== Final Plan ==")[1].split("== Initial Plan ==")[0]
        return {j: plan.count(j) for j in JOINS if plan.count(j)}

    # --- une exécution -----------------------------------------------------------
    def run_once(self, factory):
        self._n += 1
        group = f"m7-{self._n}"
        self.sc.setJobGroup(group, group)
        t = time.perf_counter()
        df = factory()
        rows = len(df.collect())
        seconds = time.perf_counter() - t
        self.sc.setJobGroup("idle", "idle")
        m = self._metrics(group)
        m.update({"seconds": seconds, "rows": rows, "joins": self._joins(df)})
        return m

    # --- une série : échauffement + N mesures -----------------------------------
    def measure(self, factory, runs=3):
        self.spark.catalog.clearCache()
        warm = self.run_once(factory)
        res = [self.run_once(factory) for _ in range(runs)]
        med = lambda k: statistics.median(r[k] for r in res)
        joins = res[-1]["joins"]
        return {
            "first_run_s": round(warm["seconds"], 3),
            "median_s": round(med("seconds"), 3),
            "min_s": round(min(r["seconds"] for r in res), 3),
            "max_s": round(max(r["seconds"] for r in res), 3),
            "input_mb": round(med("input_bytes") / MB, 3),
            "shuffle_read_mb": round(med("shuffle_read_bytes") / MB, 3),
            "shuffle_write_mb": round(med("shuffle_write_bytes") / MB, 3),
            "tasks": int(med("tasks")),
            "stages": int(med("stages")),
            "executor_run_s": round(med("executor_run_ms") / 1000, 3),
            "rows": res[-1]["rows"],
            "joins": " + ".join(f"{v}×{k}" for k, v in joins.items()) or "none",
            "n_broadcast_join": joins.get("BroadcastHashJoin", 0),
            "n_sort_merge_join": joins.get("SortMergeJoin", 0),
        }

    def apply(self, config):
        for k, v in CONFIGS[config].items():
            self.spark.conf.set(k, v)


# ---------------------------------------------------------------------------
# Octets réellement lus sur disque, calculés depuis les métadonnées Parquet.
#
# Pourquoi : avec Spark 4 et un système de fichiers local, le compteur `inputBytes`
# de l'API REST reste quasi constant (~quelques Ko) quelles que soient les colonnes lues
# → il ne mesure pas les lectures Parquet. On reconstruit donc la lecture à partir du plan :
#   - fichiers scannés (après élagage des partitions)       → scan_files_mb
#   - colonnes lues dans ces fichiers (ReadSchema du plan)  → scan_columns_mb
# scan_columns_mb = somme des tailles compressées des « column chunks » lus : c'est
# exactement ce que le lecteur Parquet doit charger du disque.
# ---------------------------------------------------------------------------
import os
import re

_SCAN = re.compile(r"FileScan parquet .*?Location: \w+\([^)]*\)\[([^\]]+)\]"
                   r".*?PartitionFilters: \[([^\]]*)\].*?ReadSchema: struct<([^>]*)>")
_PART_EQ = re.compile(r"\((\w+)#\d+ = (\d+)\)")
_footer_cache = {}


def _footer(path):
    if path not in _footer_cache:
        import pyarrow.parquet as pq
        md = pq.read_metadata(path)
        sizes = {}
        for rg in range(md.num_row_groups):
            g = md.row_group(rg)
            for c in range(g.num_columns):
                col = g.column(c)
                sizes[col.path_in_schema] = sizes.get(col.path_in_schema, 0) + col.total_compressed_size
        _footer_cache[path] = sizes
    return _footer_cache[path]


def scan_bytes(df):
    """Retourne (Mo de fichiers scannés, Mo de colonnes lues, nombre de fichiers) pour un DataFrame."""
    df.sparkSession.conf.set("spark.sql.maxMetadataStringLength", "100000")   # plan non tronqué
    plan = df._jdf.queryExecution().executedPlan().toString()
    files_b = cols_b = n_files = 0
    for loc, part_filters, schema in _SCAN.findall(plan):
        root = loc.split(",")[0].strip().replace("file:", "")
        wanted_parts = {f"{k}={v}" for k, v in _PART_EQ.findall(part_filters)}
        columns = {f.split(":")[0] for f in schema.split(",") if f}
        for r, _, fs in os.walk(root):
            if wanted_parts and not any(p in r for p in wanted_parts):
                continue
            for f in fs:
                if f.endswith(".parquet"):
                    p = os.path.join(r, f)
                    n_files += 1
                    files_b += os.path.getsize(p)
                    cols_b += sum(v for k, v in _footer(p).items() if k in columns)
    return round(files_b / MB, 3), round(cols_b / MB, 3), n_files

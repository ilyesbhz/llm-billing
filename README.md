# Modélisation Big Data : facturation des API LLM (WildChat)

Mini-projet du cours Big Data Modeling. Sur les mêmes données de facturation d'API LLM, on compare trois modèles physiques :

| Modèle | Contenu |
|---|---|
| **A · étoile** | `fait_appel` + `dim_date`, `dim_modele` (SCD2, prix par période), `dim_geo`, `dim_utilisateur` (calculée) |
| **B · table large** | A déjà joint et dénormalisé, une seule table |
| **C · agrégats** | `agg_utilisateur_jour` (C1) et `agg_modele_jour` (C2), construits à partir de B |

On mesure sur 5 requêtes la durée, les octets lus et le shuffle, puis le coût de deux mises à jour : un changement de segment utilisateur et une baisse de prix. La méthode et la boîte à outils de mesure sont celles des TP1 et TP2.

**Recommandation :** un modèle hybride A + C. L'étoile sert de source de vérité, parce qu'une baisse de prix y réécrit 2,9 Kio contre 161,9 Mio pour B. Les agrégats servent les tableaux de bord.

Livrables à la racine : le rapport (`.docx`) et la présentation (`.pdf`).

---

## 1. Prérequis

- **Docker Desktop**, avec le backend WSL 2 sous Windows.
- **16 Go de RAM** conseillés. Le conteneur est limité à 14 Go dans `docker-compose.yml`. Avec moins de mémoire, baissez `mem_limit`, ainsi que `spark.driver.memory` dans les notebooks.
- **Environ 8 Go d'espace disque libre** : 3,5 Go de données brutes, plus le silver et les modèles écrits.

## 2. Démarrer l'environnement

```bash
git clone <url-du-depot>
cd llm-billing
docker compose up -d
```

Ensuite :

- ouvrez Jupyter sur http://localhost:8888 (jeton : `bigdata`) ;
- l'interface Spark est sur http://localhost:4040 pendant qu'un notebook tourne ;
- dans Jupyter, ouvrez `notebooks/00_check_env.py` ou lancez-le depuis un terminal pour vérifier Spark.

## 3. Récupérer les données (non versionnées)

Les données font 3,5 Go et ne sont pas dans le dépôt, à cause de la limite de taille de GitHub. On utilise 20 des 86 fichiers de `allenai/WildChat-4.8M`, soit un fichier sur quatre (00, 04, 08, …, 76).

Dans Jupyter, ouvrez **New → Terminal** et lancez :

```bash
pip install -q -U huggingface_hub
cd ~/work
for i in $(seq 0 4 76); do
  f=$(printf "data/train-%05d-of-00086.parquet" $i)
  hf download allenai/WildChat-4.8M "$f" --repo-type dataset --local-dir data/raw/wildchat
done
ls data/raw/wildchat/data | wc -l     # doit afficher 20
```

Si Hugging Face refuse l'accès, connectez-vous avec `hf auth login` et acceptez les conditions du jeu sur sa page.

Lancez le téléchargement depuis le terminal et non depuis une cellule de notebook : dans une cellule, les barres de progression provoquent l'erreur « Too many open files ».

## 4. Ordre d'exécution

| # | Notebook | Rôle | Produit |
|---|---|---|---|
| 1 | `01_profiling.ipynb` | Profil du brut, calibrage caractères/token par langue | `results/profile.json`, `results/chars_per_token.json` |
| 2 | `02_silver.ipynb` | Nettoyage : 1 ligne = 1 appel API | `data/silver/calls/`, `results/m2_audit.json` |
| 3 | **`projet_methode_TP.ipynb`** | **Projet final** : A, B, C, mesures, mises à jour, recommandation | `sortie/` |

Pour chaque notebook : **Kernel → Restart & Run All**. Les notebooks `03` à `08` et le dossier `src/` sont la première version, faite jalon par jalon. Ils restent dans le dépôt pour référence, mais ne sont pas nécessaires au notebook final.

## 5. Comment vérifier que tout marche

| Où | Valeur attendue |
|---|---|
| fin de `02_silver` | **1 240 520** appels silver |
| étape 3 du notebook final | coût total sur A : **18 856,34 $** |
| étapes 4 à 6 | `identiques(...)` renvoie **True** : B et C donnent les mêmes résultats que A |
| étape 2 | le contrôle DuckDB donne les mêmes chiffres que Spark |
| `sortie/mesures_projet.csv` | ordre des durées : C < B < A. Les valeurs exactes dépendent de la machine. |
| `sortie/mise_a_jour_projet.csv` | baisse de prix : A ≈ 2,9 Kio, B ≈ 161,9 Mio, C ≈ 9,7 Mio |

Les durées varient d'une machine à l'autre. Ce qui doit rester stable, ce sont les **rapports** entre modèles, ainsi que les octets lus et réécrits.

## 6. Pour comprendre le projet (ordre de lecture conseillé)

1. **Le rapport (`.docx`)**, sections 1 à 3 : le sujet, les données et les choix de modélisation.
2. **`02_silver.ipynb`**, cellule d'en-tête : les 6 décisions de nettoyage. Deux points demandent de l'attention :
   - `token_counter` compte des morceaux de streaming ;
   - les tokens d'entrée sont estimés, et validés sur o1 (corrélation 0,98).
3. **Notebook final, cellule 8** : la boîte à outils du cours (`mesurer`, `comparer`, `plan`, …). Toutes les mesures passent par elle.
4. **Étape 3** : le prix n'est pas stocké dans le fait. Il est calculé à la lecture par une jointure « as-of » (`jour BETWEEN valid_from AND valid_to`) sur `dim_modele` en SCD2.
5. **Étapes 6 et 7** : comparez les mesures avec les slides « Évaluation » et « Graphiques ».
6. **Pour aller plus loin** : refaites l'étape 7.b avec un autre modèle ou une autre date. L'écart entre A et B ne change pas, parce que B doit toujours être réécrit en entier.

## 7. Structure

```
docker-compose.yml          # conteneur PySpark + Jupyter
work/
  notebooks/                # 01, 02, projet_methode_TP (+ 03 à 08 : première version)
  src/                      # modules de la première version
  data/ref/model_prices.csv # prix par modèle, avec sources et dates de validité
  data/raw/, data/silver/   # générés localement (ignorés par git)
  results/                  # JSON et CSV des jalons, graphiques
  sortie/                   # sorties du notebook final (CSV versionnés, modèles ignorés)
```

## 8. Problèmes connus

- **Le noyau meurt (OutOfMemory)** : augmentez la mémoire de WSL (`%UserProfile%\.wslconfig`, `memory=14GB`) ou baissez `spark.driver.memory`.
- **`FILE_NOT_EXIST` après une réécriture** : relancez le notebook depuis le début. Les DataFrames lus avant un `overwrite` ne sont plus valides.
- **Le port 8888 est déjà pris** : changez `"8888:8888"` en `"8889:8888"` dans `docker-compose.yml`.

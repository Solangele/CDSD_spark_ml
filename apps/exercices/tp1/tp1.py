from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.functions import min as spark_min, max as spark_max
from pyspark.sql.functions import sum as spark_sum
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.ml import Pipeline, PipelineModel


# ## SparkSession & Exploration

# **1.1** Créer une `SparkSession` connectée au cluster Docker.

# - `appName` : `"TP_SoundStream_J1"`
# - `spark.executor.memory` : `1g`
# - `spark.sql.shuffle.partitions` : `"8"`
spark = SparkSession.builder\
            .appName("TP_SoundStream_J1")\
            .master("spark://spark-master:7077")\
            .config("spark.executor.memory", "1g")\
            .config("spark.sql.shuffle.partitions", "8")\
            .getOrCreate()

spark.sparkContext.setLogLevel("WARN")



# **1.2** Charger `/data/streams.csv` avec inférence de schéma.
df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/data/streams.csv")

# Afficher : 
# - Le schéma complet
print("Schéma :")
df.printSchema()

# - Les 10 premières lignes
df.show(10)

# - Le nombre total d'écoutes et de colonnes
n_rows = df.count()
n_cols = len(df.columns)
print(f"Dimensions : {n_rows} lignes x {n_cols} colonnes")


# **1.3** Analyser la qualité des données :
# - Calculer le **nombre et le pourcentage de nulls** pour chaque colonne
print("Valeurs nulles par colonne :")

total_count = df.count()

df.select([
    spark_sum(when(col(c).isNull() | isnan(col(c)), 1).otherwise(0)).alias(f"{c}_nulls")
    for c in df.columns
] + [
    round((spark_sum(when(col(c).isNull() & isnan(col(c)), 1).otherwise(0)) / total_count) * 100, 2).alias(f"{c}_percent")
    for c in df.columns
]).show()


# - Afficher les statistiques descriptives (`describe`) pour les colonnes numériques
df["hour_of_day", "listen_duration_s", "nb_skips", "nb_likes", "explicit_content", "engagement_score"].describe().show()


# **1.4** Analyser la distribution des variables catégorielles :
# - Répartition des écoutes par `genre` (tri décroissant)
genre_distrib = df.groupBy("genre")\
    .agg(count("*").alias("nb_ecoutes_by_genre"))\
    .orderBy(col("nb_ecoutes_by_genre").desc())
genre_distrib.show()

# - Répartition des écoutes par `sub_type`
sub_distrib = df.groupBy("sub_type")\
    .agg(count("*").alias("nb_ecoutes_by_sub"))\
    .orderBy(col("nb_ecoutes_by_sub").desc())
sub_distrib.show()

# - Répartition des écoutes par `device_type`
device_distrib = df.groupBy("device_type")\
    .agg(count("*").alias("nb_ecoutes_by_device"))\
    .orderBy(col("nb_ecoutes_by_device").desc())
device_distrib.show()


# **1.5** Analyser la variable cible `engagement_score` :
# - Min, max, moyenne, médiane, Q1, Q3
stats = df.select(
    round(spark_min(col("engagement_score")),2).alias("min"),
    round(spark_max(col("engagement_score")),2).alias("max"),
    round(avg(col("engagement_score")),2).alias("moyenne"),
    round(percentile_approx(col("engagement_score"),0.25),2).alias("Q1"),
    round(percentile_approx(col("engagement_score"),0.5, accuracy = 10000),2).alias("mediane"),
    round(percentile_approx(col("engagement_score"),0.75),2).alias("Q3")
)
stats.show()

# - Distribution par tranche : `[0-25[`, `[25-50[`, `[50-75[`, `[75-100]`
# Définition des limites (le 100.01 assure que la valeur 100 est incluse dans le dernier bucket)

bucketizer = Bucketizer(
    splits = [0, 25, 50, 75, 100.01], 
    inputCol="engagement_score", 
    outputCol="score_bucket"
)

df_buckets = bucketizer.transform(df)
df_buckets.select("engagement_score", "score_bucket").show(10)


# ## Partie 2 — Transformers MLlib
# Appliquer **chaque transformer séparément** (fit + transform + show), puis les chaîner dans le Pipeline en Partie 3.
# **2.1 — Imputer**
# Remplacer les valeurs nulles de `listen_duration_s` et `nb_likes` par leur **médiane**.
# Nommer les sorties `listen_duration_imp` et `nb_likes_imp`.
imputer = Imputer(
    inputCols = ["listen_duration_s", "nb_likes"],
    outputCols = ["listen_duration_imp", "nb_likes_imp"],
    strategy="median"
)
# imputer_model = imputer.fit(df_buckets)
# df_imputed = imputer_model.transform(df_buckets)
# df_imputed.select([
#     spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
#     for c in df_imputed.columns
# ]).show()


# **2.2 — SQLTransformer**
# Créer les features suivantes dans une seule requête SQL :
# - `listen_minutes` : `listen_duration_imp / 60.0`
# - `engagement_per_like` : `engagement_score / (nb_likes_imp + 1)`
# - `peak_hour` : 1 si `hour_of_day` BETWEEN 18 AND 22, sinon 0
sql_trans = SQLTransformer(
    statement="""
        SELECT *, 
        (listen_duration_imp / 60.0) AS listen_minutes,
        (engagement_score / (nb_likes_imp + 1)) AS engagement_per_like,
        CASE 
            WHEN hour_of_day BETWEEN 18 AND 22 THEN 1 
            ELSE 0 
        END AS peak_hour
        FROM __THIS__
    """
)
# df_trans = sql_trans.transform(df_imputed)


# **2.3 — StringIndexer**
# Encoder les colonnes `genre`, `sub_type` et `device_type` avec un `StringIndexer` **multi-colonnes** (un seul objet `StringIndexer`).
# - `handleInvalid='keep'`
multi_idx = StringIndexer(
    inputCols=["genre", "sub_type", "device_type"],
    outputCols=["genre_idx", "sub_type_idx", "device_type_idx"],
    handleInvalid="keep" 
)
# model_multi = multi_idx.fit(df_trans)
# df_idx = model_multi.transform(df_trans)


# **2.4 — OneHotEncoder**
# Appliquer un `OneHotEncoder` sur les colonnes `genre_idx` et `device_type_idx` (pas `sub_type_idx` — il restera en index ordinal).
# - `dropLast=True`
ohe = OneHotEncoder(
    inputCols=["genre_idx", "device_type_idx"],
    outputCols=["genre_ohe", "device_type_ohe"]
)
# ohe_model = ohe.fit(df_idx)
# df_ohe = ohe_model.transform(df_idx)


# **2.5 — VectorAssembler**
# Assembler les features suivantes dans `features` :
# - `listen_minutes`, `nb_skips`, `nb_likes_imp`, `explicit_content`, `peak_hour`, `hour_of_day`
# - `engagement_per_like`
# - `sub_type_idx` (ordinal)
# - `genre_ohe`, `device_type_ohe`
# Utiliser `handleInvalid='skip'`.
assembler = VectorAssembler(
    inputCols=["listen_minutes", "nb_skips", "nb_likes_imp", "explicit_content", "peak_hour", "hour_of_day", "engagement_per_like", "sub_type_idx", "genre_ohe", "device_type_ohe"],
    outputCol="features",
    handleInvalid="skip"
)
# df_assembled = assembler.transform(df_ohe)


# **2.6 — StandardScaler**
# Appliquer un `StandardScaler` avec `withMean=True` et `withStd=True`.
std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled",
    withMean=True,
    withStd=True
)
# std_model = std_scaler.fit(df_assembled)
# df_std = std_model.transform(df_assembled)

# **2.7 — Bucketizer**
# Discrétiser `hour_of_day` en 4 tranches horaires :
# - `[0, 6[`
# - `[6, 12[`
# - `[12, 18[`
# - `[18, 24]`
# Nommer la sortie `time_slot`.
bucketizer2 = Bucketizer(
    splits = [0, 6, 12, 18, 24],
    inputCol= "hour_of_day",
    outputCol= "time_slot"
    )
# df_buckets2 = bucketizer.transform(df_std)
# df_buckets2.select("age_years", "age_bucket").show(10)



## Partie 3 — Pipeline complet
# **3.1** Diviser le dataset en **80% train / 20% test** (`seed=42`) **avant** de construire le Pipeline.
train_df, test_df = df.randomSplit([0.8, 0.2], seed = 42)

# **3.2** Construire un `Pipeline` MLlib avec les stages suivants dans l'ordre :
# 1. `Imputer` (2.1)
# 2. `SQLTransformer` (2.2)
# 3. `Bucketizer` sur `hour_of_day` (2.7)
# 4. `StringIndexer` multi-colonnes (2.3)
# 5. `OneHotEncoder` (2.4)
# 6. `VectorAssembler` (2.5)
# 7. `StandardScaler` (2.6)
pipeline = Pipeline(stages = [
    imputer,
    sql_trans,
    bucketizer2,
    multi_idx,
    ohe,
    assembler,
    std_scaler
])

# **3.3** Entraîner le Pipeline sur `train_df`
pipeline_model = pipeline.fit(train_df)

# **3.4** Transformer `train_df` et `test_df` avec le `PipelineModel`.
train_prepared = pipeline_model.transform(train_df)
test_prepared = pipeline_model.transform(test_df)

# **3.5** Sauvegarder le `PipelineModel` dans `/models/soundstream_pipeline`.
save_path = "/data/models/soundstream_pipeline"
pipeline_model.write().overwrite().save(save_path)
pipeline_reload = PipelineModel.load(save_path)
test_reload = pipeline_reload.transform(test_df)


spark.stop()
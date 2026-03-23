from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.functions import min as spark_min, max as spark_max
from pyspark.sql.functions import sum as spark_sum
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.ml import Pipeline, PipelineModel


spark = SparkSession.builder\
            .appName("Exercice_Jour1_Fitness")\
            .master("spark://spark-master:7077")\
            .config("spark.executor.memory", "1g")\
            .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print(f"Session Spark active : {spark.sparkContext.appName}")


# **2.** Lire le fichier `/data/fitness_sessions.csv` dans un DataFrame Spark avec inference automatique du schema et premiere ligne comme en-tete.
df_fitness = spark.read.csv(
    "/data/fitness_sessions.csv", 
    header=True, 
    inferSchema=True
)


# **3.** Afficher :

# - Le schema complet du DataFrame
# df_fitness.printSchema()

# - Les 5 premieres lignes
# df_fitness.show(5)

# - Le nombre total de lignes et de colonnes
# nb_lignes = df_fitness.count()
# nb_colonnes = len(df_fitness.columns)

# print(f"Le nombre total de lignes est de : {nb_lignes}")
# print(f"Le nombre total de colonnes est de : {nb_colonnes}")
# # Le nombre total de lignes est de : 8000
# # Le nombre total de colonnes est de : 10

# # - Les statistiques descriptives des colonnes numeriques
# df_fitness.describe().show()


# # **4.** Calculer le nombre de valeurs nulles **par colonne** et afficher le resultat sous forme de tableau.
# df_fitness.select([
#     spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
#     for c in df_fitness.columns
# ]).show()


# # **5.** Analyser la variable cible `calories_burned` :

# # - Minimum, maximum, moyenne et mediane
# # - Calories moyennes brulees par `activity_type`
# stats = df_fitness.select(
#     round(spark_min(col("calories_burned")),2).alias("min"),
#     round(spark_max(col("calories_burned")),2).alias("max"),
#     round(avg(col("calories_burned")),2).alias("moyenne"),
#     round(percentile_approx(col("calories_burned"), 0.5, accuracy=10000),2).alias("mediane")
# )
# stats.show()

# avg_by_activity = df_fitness.groupBy("activity_type") \
#     .agg(round(avg("calories_burned"),2).alias("avg_calories")) \
#     .orderBy("avg_calories", ascending=False)
# avg_by_activity.show()



## Preparation des donnees
# **6.** Utiliser un `Imputer` pour remplacer les valeurs nulles par leur **mediane** :

# - Colonnes d'entree : `duration_minutes`, `heart_rate_avg`, `steps_count`
# - Colonnes de sortie : `duration_imp`, `heart_rate_imp`, `steps_imp`
# - Strategie : `median`
imputer = Imputer(
    inputCols = ["duration_minutes", "heart_rate_avg", "steps_count"],
    outputCols = ["duration_imp", "heart_rate_imp", "steps_imp"],
    strategy="median"
)

# imputer_model = imputer.fit(df_fitness)
# df_imputed = imputer_model.transform(df_fitness)
# df_imputed.select([
#     spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
#     for c in df_imputed.columns
# ]).show()

# **7.** Creer deux nouvelles features via un `SQLTransformer` (en une seule requete SQL) :

# - `effort_score` : `heart_rate_imp * duration_imp / 60.0`
# - `is_active_sport` : 1 si `activity_type` est `running`, `cycling` ou `swimming`, 0 sinon
sql_trans = SQLTransformer(
    statement="""
        SELECT *, 
        (heart_rate_imp * duration_imp / 60.0) AS effort_score,
        CASE 
            WHEN activity_type IN ('running', 'cycling', 'swimming') THEN 1 
            ELSE 0 
        END AS is_active_sport
        FROM __THIS__
    """
)

# df_trans = sql_trans.transform(df_imputed)


#**8.** Encoder `activity_type` avec un `StringIndexer` (parametre `handleInvalid='keep'`), sortie `activity_idx`.
idx = StringIndexer(
    inputCol='activity_type',
    outputCol= 'activity_idx',
    handleInvalid="keep"
)
# model_idx = idx.fit(df_trans)
# df_idx = model_idx.transform(df_trans)

#**9.** Encoder `intensity_level` avec un `StringIndexer` (sortie `intensity_idx`), puis appliquer un `OneHotEncoder` (`dropLast=True`), sortie `intensity_ohe`.
idx2 = StringIndexer(
    inputCol='intensity_level',
    outputCol='intensity_idx',
    handleInvalid="keep"
)

# model_idx2 = idx2.fit(df_idx)
# df_idx2 = model_idx2.transform(df_idx)

ohe = OneHotEncoder(
    inputCol='intensity_idx',
    outputCol='intensity_ohe',
    dropLast=True
)
# ohe_model = ohe.fit(df_idx2)
# df_ohe = ohe_model.transform(df_idx2)


# **10.** Assembler toutes les features dans une colonne `features` avec `VectorAssembler`
assembler = VectorAssembler(
    inputCols=["duration_imp", "heart_rate_imp", "steps_imp", "activity_idx", "intensity_idx", "intensity_ohe"],
    outputCol="features",
    handleInvalid="skip"
)
# df_assembled = assembler.transform(df_ohe)

# **11.** Appliquer un `StandardScaler` sur la colonne `features` pour produire `features_scaled` (`withMean=True`, `withStd=True`).
std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled",
    withMean=True,
    withStd=True
)

# std_model = std_scaler.fit(df_assembled)
# df_std = std_model.transform(df_assembled)

# df_std.show()


## Pipeline complet
# **12.** Enchaîner **toutes** les etapes precedentes (6 a 11) dans un seul objet `Pipeline`.

# **13.** Diviser le dataset en **80% train / 20% test** avec `seed=42`. Effectuer le split **avant** le fit du pipeline.

train_df, test_df = df_fitness.randomSplit([0.8, 0.2], seed = 42)

pipeline = Pipeline(stages = [
    imputer,
    sql_trans,
    idx,
    idx2,
    ohe,
    assembler,
    std_scaler
])

# **14.** Appliquer `pipeline.fit(train_df)` pour entraîner le pipeline sur les donnees d'entraînement uniquement.
pipeline_model = pipeline.fit(train_df)

# **15.** Transformer les donnees de test avec `pipeline_model.transform(test_df)`.
train_prepared = pipeline_model.transform(train_df)
test_prepared = pipeline_model.transform(test_df)

# **16.** Afficher les colonnes `calories_burned`, `features` et `features_scaled` des 5 premieres lignes du test transforme.
test_prepared['calories_burned', 'features','features_scaled'].show(5)

# **17.** Sauvegarder le `PipelineModel` dans `/data/models/fitness_pipeline`.
save_path = "/data/models/fitness_pipeline"

pipeline_model.write().overwrite().save(save_path)

# **17.** Sauvegarder le `PipelineModel` dans `/data/models/fitness_pipeline`.
pipeline_reload = PipelineModel.load(save_path)
test_reload = pipeline_reload.transform(test_df)


spark.stop()
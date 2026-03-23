from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.sql.functions import (
    col, when, rand, lit, expr,
    sum as spark_sum, isnan,
    min as f_min, max as f_max, avg,
    percentile_approx, corr, count
)
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.evaluation import RegressionEvaluator
import time

spark = SparkSession.builder\
        .appName("tp2")\
        .master("spark://spark-master:7077")\
        .getOrCreate()

spark.sparkContext.setLogLevel("WARN")


## Partie A — Régression : Prédire la durée du retard
# **A.1** Charger `/data/flights.csv`. Afficher le schéma, les dimensions et les statistiques descriptives de `delay_minutes`.
df = spark.read.csv(
    "/data/flights.csv", 
    header=True, 
    inferSchema=True
)

print("Schéma :")
df.printSchema()

print("Dimensions :")
nb_rows = df.count()
nb_cols = len(df.columns)
print(f"Dimensions : {nb_rows} lignes et {nb_cols} colonnes")

print("Statistiques de delay_minutes :")
df.describe("delay_minutes").show()


# **A.2** Analyser le dataset :
# - Distribution de `delay_minutes` (min, max, moyenne, médiane, % de vols en retard > 0)
print("Distribution de delay_minutes :")
df.select(
    round(f_min("delay_minutes"),2).alias("min"),
    round(f_max("delay_minutes"),2).alias("max"),
    round(avg("delay_minutes"),2).alias("moyenne"),
    percentile_approx("delay_minutes", 0.5).alias("mediane"),
    round(
        (count(when(col("delay_minutes") > 0, 1)) / nb_rows) * 100, 
        2
    ).alias("pct_vols_retard")
).show()

# - Retard moyen par `airline` (trier du plus ponctuel au plus en retard)
print("Retard moyen par airline :")
delay_by_airline = df.groupBy("airline")\
    .agg(round(avg(col("delay_minutes")),2).alias("retard_moyen_airline"))\
    .orderBy(col("retard_moyen_airline").desc())
delay_by_airline.show()


# - Retard moyen par `origin`
print("Retard moyen par origin :")
delay_by_airline = df.groupBy("origin")\
    .agg(round(avg(col("delay_minutes")),2).alias("retard_moyen_origin"))\
    .orderBy(col("retard_moyen_origin").desc())
delay_by_airline.show()


# **A.3** Construire un Pipeline de preprocessing :
# - Imputer `weather_score` et `runway_congestion` par la **médiane**
imputer = Imputer(
    inputCols=["weather_score", "runway_congestion"],
    outputCols=["weather_score_imp", "runway_congestion_imp"],
    strategy="median"
)

# - Créer via `SQLTransformer` la feature `is_peak_departure` : 1 si `departure_hour` IN (7, 8, 17, 18, 19), sinon 0
is_peak_departure = SQLTransformer(
    statement="""
        SELECT *, 
        CASE
            WHEN departure_hour IN (7, 8, 17, 18, 19) THEN 1
            ELSE 0
        END AS is_peak_departure
        FROM __THIS__
    """ 
)

# - Encoder `airline` et `origin` avec `StringIndexer` + `OneHotEncoder` (`dropLast=True`)
multi_idx = StringIndexer(
    inputCols=["airline", "origin"],
    outputCols=["airline_idx", "origin_idx"],
    handleInvalid= "keep"
)

ohe = OneHotEncoder(
    inputCols=["airline_idx", "origin_idx"],
    outputCols=["airline_ohe", "origin_ohe"],
    dropLast= True
)

# - Assembler dans `features` : `distance_km`, `nb_passengers`, `weather_score_imp`, `runway_congestion_imp`, `aircraft_age_years`, `departure_hour`, `is_peak_departure`, `airline_ohe`, `origin_ohe`
assembler = VectorAssembler(
    inputCols=["distance_km", "nb_passengers", "weather_score_imp", "runway_congestion_imp", "aircraft_age_years", "departure_hour", "is_peak_departure", "airline_ohe", "origin_ohe"],
    outputCol="features",
    handleInvalid="skip"
)

# - Standardiser avec `StandardScaler`
std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled"
)

# **A.4** Entraîner 3 modèles de régression (split 80/20, `seed=42`)
preprocessing = Pipeline(stages=[
    imputer,
    is_peak_departure,
    multi_idx,
    ohe,
    assembler,
    std_scaler
])

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

pipeline_model = preprocessing.fit(train_df)
train_prep = pipeline_model.transform(train_df)
test_prep  = pipeline_model.transform(test_df) 

evaluator = RegressionEvaluator(
    labelCol="delay_minutes", 
    predictionCol="prediction"
)

results = {}

# | `LinearRegression`      | `maxIter=100`, `regParam=0.1`
lr = LinearRegression(
    featuresCol="features_scaled",
    labelCol="delay_minutes",
    maxIter=100,
    regParam=0.1
)
pipeline_lr =  Pipeline(stages=preprocessing.getStages() + [lr])
t0 = time.time()
model_lr = pipeline_lr.fit(train_df)
time_lr = time.time() - t0

pred_lr = model_lr.transform(test_df)

rmse_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "rmse"})
r2_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "r2"})
mae_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "mae"})
results["LinearRegression"] = {"RMSE" : rmse_lr, "R²" : r2_lr, "MAE" : mae_lr, "temps" : time_lr}

print(f"RMSE : {rmse_lr} min | R² : {r2_lr} | MAE : {mae_lr} min | time : {time_lr}s")

                  
# | `RandomForestRegressor` | `numTrees=100`, `maxDepth=8`, `seed=42` 
rf = RandomForestRegressor(
    featuresCol="features_scaled",
    labelCol="delay_minutes",
    numTrees=100,
    maxDepth=8,
    seed=42
)
pipeline_rf =  Pipeline(stages=preprocessing.getStages() + [rf])
t0 = time.time()
model_rf = pipeline_rf.fit(train_df)
time_rf = time.time() - t0

pred_rf = model_rf.transform(test_df)

rmse_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "rmse"})
r2_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "r2"})
mae_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "mae"})
results["RandomForest"] = {"RMSE" : rmse_rf, "R²" : r2_rf, "MAE" : mae_rf, "temps" : time_rf}

print(f"RMSE : {rmse_rf} min | R² : {r2_rf} | MAE : {mae_rf} min | time : {time_rf}s")


# | `GBTRegressor`          | `maxIter=50`, `stepSize=0.1`, `maxDepth=5`, `seed=42` 
gbt = GBTRegressor(
    featuresCol="features_scaled",
    labelCol="delay_minutes",
    maxIter=50,
    stepSize=0.1,
    maxDepth=5,
    seed = 42
)
pipeline_gbt =  Pipeline(stages=preprocessing.getStages() + [gbt])
t0 = time.time()
model_gbt = pipeline_gbt.fit(train_df)
time_gbt = time.time() - t0

pred_gbt = model_gbt.transform(test_df)

rmse_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "rmse"})
r2_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "r2"})
mae_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "mae"})
results["GBT"] = {"RMSE" : rmse_gbt, "R²" : r2_gbt, "MAE" : mae_gbt, "temps" : time_gbt}

print(f"RMSE : {rmse_gbt} min | R² : {r2_gbt} | MAE : {mae_gbt} min | time : {time_gbt}s")

for name, m in results.items() :
    print(f"{name} : RMSE : {m['RMSE']} min | R² : {m['R²']} | MAE : {m['MAE']} min | time : {m['temps']}s")


# ## Partie B — Classification : Retard sévère ou non ? (60 min)
# **B.1** Vérifier la distribution de la cible `severe_delay` (équilibre des classes).
evaluator_f1 = MulticlassClassificationEvaluator(labelCol="severe_delay", predictionCol="prediction", metricName="f1")
evaluator_acc = MulticlassClassificationEvaluator(labelCol="severe_delay", predictionCol="prediction", metricName="accuracy")
evaluator_recall = MulticlassClassificationEvaluator(labelCol="severe_delay", predictionCol="prediction", metricName="weightedRecall")
evaluator_precision = MulticlassClassificationEvaluator(labelCol="severe_delay", predictionCol="prediction", metricName="weightedPrecision")
results = {}

# | `LogisticRegression`     | `maxIter=100`, `regParam=0.05`, `family='binomial'`
lor = LogisticRegression(
    featuresCol="features_scaled",
    labelCol="severe_delay",
    maxIter= 100,
    regParam= 0.05,
    family= "binomial"
)
pipeline_lr = Pipeline(stages=preprocessing.getStages() + [lor])
t0 = time.time()
model_lr = pipeline_lr.fit(train_df)
time_lr = time.time() - t0

pred_lr = model_lr.transform(test_df)

f1_lr = evaluator_f1.evaluate(pred_lr)
acc_lr = evaluator_acc.evaluate(pred_lr)
prec_lr = evaluator_precision.evaluate(pred_lr)
recall_lr = evaluator_recall.evaluate(pred_lr)
results["LogisticRegression"] = {"f1" : f1_lr, "accuracy": acc_lr, "precision": prec_lr, "recall" : recall_lr, "temps": time_lr}

print(f"f1 : {f1_lr}, accuracy: {acc_lr}, precision: {prec_lr},recall : {recall_lr} , temps: {time_lr}")

# | `RandomForestClassifier` | `numTrees=100`, `maxDepth=8`, `featureSubsetStrategy='sqrt'`, `seed=42`
rfc = RandomForestClassifier(
    featuresCol="features_scaled",
    labelCol="severe_delay",
    numTrees= 100,
    maxDepth= 8,
    featureSubsetStrategy= "sqrt",
    seed=42
)
pipeline_rf = Pipeline(stages=preprocessing.getStages() + [rfc])
t0 = time.time()
model_rf = pipeline_rf.fit(train_df)
time_rf = time.time() - t0

pred_rfc = model_rf.transform(test_df)

f1_rf = evaluator_f1.evaluate(pred_rf)
acc_rf = evaluator_acc.evaluate(pred_rf)
prec_rf = evaluator_precision.evaluate(pred_rf)
recall_rf = evaluator_recall.evaluate(pred_rf)
results["RandomForest"] = {"f1" : f1_rf, "accuracy": acc_rf, "precision": prec_rf, "recall" : recall_rf, "temps": time_rf}

print(f"f1 : {f1_rf}, accuracy: {acc_rf}, precision: {prec_rf},recall : {recall_rf} , temps: {time_rf}")


# | `GBTClassifier`          | `maxIter=50`, `stepSize=0.1`, `maxDepth=5`, `seed=42`
gbtc = GBTClassifier(
    featuresCol="features_scaled",
    labelCol="severe_delay",
    maxIter=50,
    stepSize= 0.1,
    maxDepth= 5,
    seed=42
)

pipeline_gbt = Pipeline(stages=preprocessing.getStages() + [gbtc])
t0 = time.time()
model_gbt = pipeline_gbt.fit(train_df)
time_gbt = time.time() - t0

pred_gbt = model_gbt.transform(test_df)

f1_gbt = evaluator_f1.evaluate(pred_gbt)
acc_gbt = evaluator_acc.evaluate(pred_gbt)
prec_gbt = evaluator_precision.evaluate(pred_gbt)
recall_gbt = evaluator_recall.evaluate(pred_gbt)
results["GBT"] = {"f1" : f1_gbt, "accuracy": acc_gbt, "precision": prec_gbt, "recall" : recall_gbt, "temps": time_gbt}

print(f"f1 : {f1_gbt}, accuracy: {acc_gbt}, precision: {prec_gbt},recall : {recall_gbt} , temps: {time_gbt}")


# **B.5** Afficher la **matrice de confusion** du meilleur modèle.
print(" Matrice de confision : ")
confusion_matrix = pred_rfc.groupBy("severe_delay", "prediction").count().orderBy("severe_delay", "prediction").show()


# **B.6** Pour le `RandomForestClassifier` :
# - Afficher les **features les plus importantes**
# - Interpréter : quelle variable prédit le mieux un retard sévère ?
print("Importance des variables (Meilleur Modèle : RandomForest)")

rf_model = model_rf.stages[-1]

input_cols = ["distance_km", "nb_passengers", "weather_score_imp", 
              "runway_congestion_imp", "aircraft_age_years", 
              "departure_hour", "is_peak_departure", "airline_ohe", "origin_ohe"]

importances = rf_model.featureImportances.toArray()

feature_imp = sorted(zip(input_cols, importances), key=lambda x: x[1], reverse=True)

for name, val in feature_imp[:5]:
    print(f" {name:<25} : {val:.4f} {'#' * int(val*50)}")

print("Interprétation : La variable qui prédit le mieux le retard est probablement le weather_score ou la congestion.")
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, avg
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer, SQLTransformer, StringIndexer, OneHotEncoder,
    VectorAssembler, StandardScaler
)
from pyspark.ml.regression import (
    LinearRegression, RandomForestRegressor, GBTRegressor
)
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, GBTClassifier
)
from pyspark.ml.evaluation import (
    RegressionEvaluator,
    MulticlassClassificationEvaluator
)

spark = SparkSession.builder \
    .appName("Correction_Meteo") \
    .master("spark://spark-master:7077") \
    .config("spark.executor.memory", "1g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("PARTIE A")

df_weather = spark.read.csv("/data/weather_data.csv", header=True, inferSchema=True)
total_weather = df_weather.count()
print(f"{total_weather} lignes")
print("Schéma :")
df_weather.printSchema()
print("Statistiques de temperature_max :")
df_weather.select("temperature_max").describe().show()

# Analyse exploratoire
print("Température moyenne par saison (décroissant) :")
df_weather.groupBy("season") \
    .agg(avg("temperature_max").alias("temp_moy")) \
    .orderBy("temp_moy", ascending=False) \
    .show()

print("Température moyenne par région (décroissant) :")
df_weather.groupBy("region") \
    .agg(avg("temperature_max").alias("temp_moy")) \
    .orderBy("temp_moy", ascending=False) \
    .show()

nulls_humidity = df_weather.filter(col("humidity").isNull()).count()
nulls_pressure = df_weather.filter(col("pressure_hpa").isNull()).count()
print(f"Valeurs nulles — humidity : {nulls_humidity}  |  pressure_hpa : {nulls_pressure}")

train_weather, test_weather = df_weather.randomSplit([0.8, 0.2], seed=42)

# Pipeline de prétraitement
imputer_w = Imputer(
    inputCols=["humidity", "pressure_hpa"],
    outputCols=["humidity_imp", "pressure_imp"],
    strategy="median"
)
interaction_w = SQLTransformer(
    statement="SELECT *, (humidity_imp * uv_index / 10.0) AS temp_humidity_interaction FROM __THIS__"
)
season_idx_w = StringIndexer(inputCol="season", outputCol="season_idx", handleInvalid="keep")
region_idx_w = StringIndexer(inputCol="region", outputCol="region_idx", handleInvalid="keep")
season_ohe_w = OneHotEncoder(inputCols=["season_idx"], outputCols=["season_ohe"], dropLast=True)
region_ohe_w = OneHotEncoder(inputCols=["region_idx"], outputCols=["region_ohe"], dropLast=True)
assembler_w = VectorAssembler(
    inputCols=[
        "month", "humidity_imp", "pressure_imp", "wind_speed_kmh",
        "cloud_cover_pct", "uv_index", "temp_humidity_interaction",
        "season_ohe", "region_ohe"
    ],
    outputCol="features",
    handleInvalid="skip"
)
scaler_w = StandardScaler(inputCol="features", outputCol="features_scaled", withMean=True, withStd=True)

preprocessing_w = Pipeline(stages=[
    imputer_w, interaction_w, season_idx_w, region_idx_w,
    season_ohe_w, region_ohe_w, assembler_w, scaler_w
])

FEATURE_NAMES_W = [
    "month", "humidity_imp", "pressure_imp", "wind_speed_kmh",
    "cloud_cover_pct", "uv_index", "temp_humidity_interaction",
    "season_ohe", "region_ohe"
]

reg_evaluator = RegressionEvaluator(labelCol="temperature_max", predictionCol="prediction")
regression_results = {}

print("LinearRegression :")
lr = LinearRegression(
    featuresCol="features_scaled", labelCol="temperature_max",
    maxIter=100, regParam=0.1
)
pipeline_lr = Pipeline(stages=preprocessing_w.getStages() + [lr])
t0 = time.time()
model_lr = pipeline_lr.fit(train_weather)
elapsed_lr = time.time() - t0
preds_lr = model_lr.transform(test_weather)
rmse_lr = reg_evaluator.evaluate(preds_lr, {reg_evaluator.metricName: "rmse"})
r2_lr   = reg_evaluator.evaluate(preds_lr, {reg_evaluator.metricName: "r2"})
mae_lr  = reg_evaluator.evaluate(preds_lr, {reg_evaluator.metricName: "mae"})
regression_results["LinearRegression"] = {"RMSE": rmse_lr, "R2": r2_lr, "MAE": mae_lr, "temps": elapsed_lr}
print(f"  RMSE : {rmse_lr:.4f}  |  R² : {r2_lr:.4f}  |  MAE : {mae_lr:.4f}  |  Temps : {elapsed_lr:.2f}s")

print("RandomForestRegressor :")
rf = RandomForestRegressor(
    featuresCol="features_scaled", labelCol="temperature_max",
    numTrees=100, maxDepth=6, seed=42
)
pipeline_rf = Pipeline(stages=preprocessing_w.getStages() + [rf])
t0 = time.time()
model_rf = pipeline_rf.fit(train_weather)
elapsed_rf = time.time() - t0
preds_rf = model_rf.transform(test_weather)
rmse_rf = reg_evaluator.evaluate(preds_rf, {reg_evaluator.metricName: "rmse"})
r2_rf   = reg_evaluator.evaluate(preds_rf, {reg_evaluator.metricName: "r2"})
mae_rf  = reg_evaluator.evaluate(preds_rf, {reg_evaluator.metricName: "mae"})
regression_results["RandomForest"] = {"RMSE": rmse_rf, "R2": r2_rf, "MAE": mae_rf, "temps": elapsed_rf}
print(f"  RMSE : {rmse_rf:.4f}  |  R² : {r2_rf:.4f}  |  MAE : {mae_rf:.4f}  |  Temps : {elapsed_rf:.2f}s")

print("GBTRegressor :")
gbt = GBTRegressor(
    featuresCol="features_scaled", labelCol="temperature_max",
    maxIter=50, stepSize=0.1, maxDepth=4, seed=42
)
pipeline_gbt = Pipeline(stages=preprocessing_w.getStages() + [gbt])
t0 = time.time()
model_gbt = pipeline_gbt.fit(train_weather)
elapsed_gbt = time.time() - t0
preds_gbt = model_gbt.transform(test_weather)
rmse_gbt = reg_evaluator.evaluate(preds_gbt, {reg_evaluator.metricName: "rmse"})
r2_gbt   = reg_evaluator.evaluate(preds_gbt, {reg_evaluator.metricName: "r2"})
mae_gbt  = reg_evaluator.evaluate(preds_gbt, {reg_evaluator.metricName: "mae"})
regression_results["GBT"] = {"RMSE": rmse_gbt, "R2": r2_gbt, "MAE": mae_gbt, "temps": elapsed_gbt}
print(f"  RMSE : {rmse_gbt:.4f}  |  R² : {r2_gbt:.4f}  |  MAE : {mae_gbt:.4f}  |  Temps : {elapsed_gbt:.2f}s")


print("Tableau comparatif :")
for mname, metrics in regression_results.items():
    print(f"  {mname} {metrics['RMSE']} {metrics['R2']} "
          f"{metrics['MAE']} {metrics['temps']}")

# meilleur modèle
best_reg_name = min(regression_results, key=lambda x: regression_results[x]["RMSE"])
print(f"Meilleur modèle : {best_reg_name}")

if best_reg_name in ("RandomForest", "GBT"):
    best_reg_model = {"RandomForest": model_rf, "GBT": model_gbt}[best_reg_name]
    importances = best_reg_model.stages[-1].featureImportances.toArray()
    fi_pairs = sorted(zip(FEATURE_NAMES_W, importances), key=lambda x: -x[1])
    print(f"Top 5 features les plus importantes ({best_reg_name}) :")
    for fname, importance in fi_pairs[:5]:
        bar = "|" * int(importance * 100)
        print(f"  {fname:<35} {importance:.4f}  {bar}")

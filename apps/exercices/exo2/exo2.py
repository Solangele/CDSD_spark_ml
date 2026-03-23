from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.functions import sum as spark_sum
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import time


spark = SparkSession.builder\
            .appName("exo2_meteo")\
            .master("spark://spark-master:7077")\
            .config("spark.executor.memory", "1g")\
            .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print(f"Session Spark active : {spark.sparkContext.appName}")

### Chargement et exploration
# Charger le fichier `/data/weather_data.csv` avec `header=True` et `inferSchema=True`.
df = spark.read.csv(
    "/data/weather_data.csv", 
    header=True, 
    inferSchema=True
)

# - Afficher le schéma du DataFrame.
df.printSchema()

# - Afficher les statistiques descriptives de la colonne `temperature_max` (min, max, moyenne, écart-type).
df.describe("temperature_max").show()

# - Afficher le nombre total de lignes.
nb_lignes = df.count()
print(f"Le nombre total de lignes est de : {nb_lignes}")



### Analyse exploratoire
# - Calculer la **température moyenne par saison**, triée par ordre décroissant.
temp_avg_by_season = df.groupBy("season")\
        .agg(round(avg(col("temperature_max")),2).alias("temp_moyenne_saison"))\
        .orderBy(col("temp_moyenne_saison").desc())
temp_avg_by_season.show()

# - Calculer la **température moyenne par région**, triée par ordre décroissant.
temp_avg_by_region = df.groupBy("region")\
        .agg(round(avg(col("temperature_max")),2).alias("temp_moyenne_region"))\
        .orderBy(col("temp_moyenne_region").desc())
temp_avg_by_region.show()

# - Compter le nombre de valeurs nulles dans `humidity` et dans `pressure_hpa`.
df.select([
    spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
]).show()


### Pipeline de prétraitement
# Construire un pipeline de prétraitement comprenant les étapes suivantes dans l'ordre :
# 1. **Imputer** `humidity` et `pressure_hpa` par la **médiane** → colonnes `humidity_imp` et `pressure_imp`
imputer = Imputer(
    inputCols=["humidity", "pressure_hpa"],
    outputCols=["humidity_imp", "pressure_imp"],
    strategy="median"
)

# 2. **SQLTransformer** : créer la colonne `temp_humidity_interaction = humidity_imp * uv_index / 10.0`
temp_humidity_interaction = SQLTransformer(
    statement="SELECT *, (humidity_imp * uv_index / 10) AS temp_humidity_interaction FROM __THIS__"
)

# 3. **StringIndexer** sur `season` → `season_idx` (handleInvalid="keep")
# 4. **StringIndexer** sur `region` → `region_idx` (handleInvalid="keep")
multi_idx = StringIndexer(
    inputCols=["season", "region"],
    outputCols=["season_idx", "region_idx"],
    handleInvalid="keep"
)

# 5. **OneHotEncoder** sur `season_idx` → `season_ohe` (dropLast=True)
# 6. **OneHotEncoder** sur `region_idx` → `region_ohe` (dropLast=True)
multi_ohe = OneHotEncoder(
    inputCols=["season_idx", "region_idx"],
    outputCols=["season_ohe", "region_ohe"],
    dropLast=True
)

# 7. **VectorAssembler** avec les colonnes : `month`, `humidity_imp`, `pressure_imp`, `wind_speed_kmh`, `cloud_cover_pct`, `uv_index`, `temp_humidity_interaction`, `season_ohe`, `region_ohe` → colonne `features`
assembler = VectorAssembler(
    inputCols=["month", "humidity_imp", "pressure_imp", "wind_speed_kmh", "cloud_cover_pct", "uv_index", "temp_humidity_interaction", "season_ohe", "region_ohe"],
    outputCol="features",
    handleInvalid="skip"
)

# 8. **StandardScaler** sur `features` → `features_scaled` (withMean=True, withStd=True)
std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled"
)


### Entraînement de 3 modèles de régression
# Effectuer un split 80/20 (seed=42). Intégrer les étapes de prétraitement dans un pipeline complet pour chaque modèle.
train_df, test_df = df.randomSplit([0.8, 0.2], seed = 42)

pipeline = Pipeline(stages = [
    imputer,
    temp_humidity_interaction,
    multi_idx,
    multi_ohe,
    assembler,
    std_scaler
])

pipeline_model = pipeline.fit(train_df)

train_prepared = pipeline_model.transform(train_df)
test_prepared = pipeline_model.transform(test_df)

evaluator = RegressionEvaluator(
    labelCol="temperature_max", 
    predictionCol="prediction"
)

results = {}

FEATURE_NAMES_W = [
    "month", "humidity_imp", "pressure_imp", "wind_speed_kmh",
    "cloud_cover_pct", "uv_index", "temp_humidity_interaction",
    "season_ohe", "region_ohe"
]




# | `LinearRegression`      | maxIter=100, regParam=0.1, featuresCol="features_scaled", labelCol="temperature_max"   
lr = LinearRegression(
    featuresCol="features_scaled",
    labelCol="temperature_max",
    maxIter=100,
    regParam=0.1
)
pipeline_lr =  Pipeline(stages=pipeline.getStages() + [lr])
t0 = time.time()
model_lr = pipeline_lr.fit(train_df)
time_lr = time.time() - t0

pred_lr = model_lr.transform(test_df)

rmse_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "rmse"})
r2_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "r2"})
mae_lr = evaluator.evaluate(pred_lr, {evaluator.metricName : "mae"})
results["LinearRegression"] = {"RMSE" : rmse_lr, "R²" : r2_lr, "MAE" : mae_lr, "temps" : time_lr}



# | `RandomForestRegressor` | numTrees=100, maxDepth=6, seed=42, featuresCol="features_scaled", labelCol="temperature_max"      
rf = RandomForestRegressor(
    featuresCol="features_scaled",
    labelCol="temperature_max",
    numTrees=100,
    maxDepth=6,
    seed=42
)
pipeline_rf =  Pipeline(stages=pipeline.getStages() + [rf])
t0 = time.time()
model_rf = pipeline_rf.fit(train_df)
time_rf = time.time() - t0

pred_rf = model_rf.transform(test_df)

rmse_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "rmse"})
r2_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "r2"})
mae_rf = evaluator.evaluate(pred_rf, {evaluator.metricName : "mae"})
results["RandomForest"] = {"RMSE" : rmse_rf, "R²" : r2_rf, "MAE" : mae_rf, "temps" : time_rf}



# | `GBTRegressor`          | maxIter=50, stepSize=0.1, maxDepth=4, seed=42, featuresCol="features_scaled", labelCol="temperature_max" |
gbt = GBTRegressor(
    featuresCol="features_scaled",
    labelCol="temperature_max",
    maxIter=50,
    stepSize=0.1,
    maxDepth=4,
    seed = 42
)
pipeline_gbt =  Pipeline(stages=pipeline.getStages() + [gbt])
t0 = time.time()
model_gbt = pipeline_gbt.fit(train_df)
time_gbt = time.time() - t0

pred_gbt = model_gbt.transform(test_df)

rmse_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "rmse"})
r2_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "r2"})
mae_gbt = evaluator.evaluate(pred_gbt, {evaluator.metricName : "mae"})
results["GBT"] = {"RMSE" : rmse_gbt, "R²" : r2_gbt, "MAE" : mae_gbt, "temps" : time_gbt}


data_rows = []
for name, m in results.items():
    data_rows.append((name, float(m['RMSE']), float(m['R²']), float(m['MAE']), float(m['temps'])))

summary_df = spark.createDataFrame(data_rows, ["Modèle", "RMSE (°C)", "R²", "MAE (°C)", "Temps (s)"])

print("\n--- TABLEAU COMPARATIF FINAL ---")
summary_df.select(
    "Modèle", 
    round("RMSE (°C)", 3).alias("RMSE"),
    round("R²", 4).alias("R²"),
    round("MAE (°C)", 3).alias("MAE"),
    round("Temps (s)", 2).alias("Temps")
).show()



best_reg_name = sorted(results.items(), key=lambda x: x[1]["RMSE"])[0][0]
print(f"Meilleur modèle : {best_reg_name}")

if best_reg_name in ("RandomForest", "GBT"):
    best_reg_model = {"RandomForest": model_rf, "GBT": model_gbt}[best_reg_name]
    importances = best_reg_model.stages[-1].featureImportances.toArray()
    fi_pairs = sorted(zip(FEATURE_NAMES_W, importances), key=lambda x: -x[1])
    print(f"Top 5 features les plus importantes ({best_reg_name}) :")
    for fname, importance in fi_pairs[:5]:
        bar = "|" * int(importance * 100)
        print(f"  {fname:<35} {importance:.4f}  {bar}")



spark.stop()
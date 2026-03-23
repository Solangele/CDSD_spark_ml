from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.sql.functions import sum as spark_sum
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import time

spark = SparkSession.builder\
        .appName("exo2bis_classification")\
        .master("spark://spark-master:7077")\
        .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(
    "/data/rain_prediction.csv", 
    header=True, 
    inferSchema=True
)

# - Afficher la distribution de la colonne `will_rain` (nombre et pourcentage de 0 et de 1).
total_lignes = df.count()

distrib_rain = df.groupBy("will_rain")\
    .agg(
        count("*").alias("nombre"),
        round((count("*") / total_lignes) * 100, 2).alias("pourcentage")
    )

distrib_rain.show()

# - Conclure si les classes sont équilibrées ou déséquilibrées.
# Les classes sont modérémment déséquilibrées, mais pas non plus de manière critique


### Pipeline de prétraitement (10 min)
# Construire un pipeline de prétraitement comprenant :
# 1. **Imputer** `humidity`, `pressure_hpa` et `dew_point` par la **médiane** → colonnes `humidity_imp`, `pressure_imp`, `dew_point_imp`
imputer = Imputer(
    inputCols = ["humidity", "pressure_hpa", "dew_point"],
    outputCols = ["humidity_imp", "pressure_imp", "dew_point_imp"],
    strategy="median"
)

# 2. **StringIndexer** sur `season` → `season_idx` (handleInvalid="keep")
season_idx = StringIndexer(
    inputCol= "season",
    outputCol= "season_idx",
    handleInvalid= "keep"
)

# 3. **StringIndexer** sur `region` → `region_idx` (handleInvalid="keep")
region_idx = StringIndexer(
    inputCol= "region",
    outputCol= "region_idx",
    handleInvalid= "keep"
)

# 4. **OneHotEncoder** sur `season_idx` → `season_ohe` et `region_idx` → `region_ohe` (dropLast=True)
ohe = OneHotEncoder(
    inputCols= ["season_idx", "region_idx"],
    outputCols= ["season_ohe", "region_ohe"],
    dropLast= True
)

# 5. **VectorAssembler** avec : `humidity_imp`, `pressure_imp`, `wind_speed_kmh`, `cloud_cover_pct`, `temperature_morning`, `dew_point_imp`, `season_ohe`, `region_ohe` → `features`
assembler = VectorAssembler(
    inputCols=["humidity_imp", "pressure_imp", "wind_speed_kmh", "cloud_cover_pct", "temperature_morning", "dew_point_imp", "season_ohe", "region_ohe"],
    outputCol="features",
    handleInvalid="skip"
)

# 6. **StandardScaler** sur `features` → `features_scaled`
std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled"
)



### Entraînement de 3 classifieurs

# Effectuer un split 80/20 (seed=42).
train_df, test_df = df.randomSplit([0.8, 0.2], seed = 42)

preprocessing = Pipeline(stages = [
    imputer,
    season_idx,
    region_idx,
    ohe,
    assembler,
    std_scaler
])
pipeline_model = preprocessing.fit(train_df)

pipeline_model = preprocessing.fit(train_df)
train_prepared = pipeline_model.transform(train_df)
test_prepared = pipeline_model.transform(test_df)

evaluator_f1 = MulticlassClassificationEvaluator(labelCol="will_rain", predictionCol="prediction", metricName="f1")
evaluator_acc = MulticlassClassificationEvaluator(labelCol="will_rain", predictionCol="prediction", metricName="accuracy")
evaluator_recall = MulticlassClassificationEvaluator(labelCol="will_rain", predictionCol="prediction", metricName="weightedRecall")
evaluator_precision = MulticlassClassificationEvaluator(labelCol="will_rain", predictionCol="prediction", metricName="weightedPrecision")
results = {}
                                                                            
# | `LogisticRegression`     | maxIter=100, regParam=0.05, family="binomial", featuresCol="features_scaled", labelCol="will_rain" |
lr = LogisticRegression(
    featuresCol="features_scaled",
    labelCol="will_rain",
    maxIter= 100,
    regParam= 0.05,
    family= "binomial"
)

pipeline_lr = Pipeline(stages=preprocessing.getStages() + [lr])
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



# | `RandomForestClassifier` | numTrees=100, maxDepth=8, seed=42, featuresCol="features_scaled", labelCol="will_rain"   
rf = RandomForestClassifier(
    featuresCol="features_scaled",
    labelCol="will_rain",
    numTrees=100,
    maxDepth=8,
    seed=42
)
pipeline_rf = Pipeline(stages=preprocessing.getStages() + [rf])
t0 = time.time()
model_rf = pipeline_rf.fit(train_df)
time_rf = time.time() - t0

pred_rf = model_rf.transform(test_df)

f1_rf = evaluator_f1.evaluate(pred_rf)
acc_rf = evaluator_acc.evaluate(pred_rf)
prec_rf = evaluator_precision.evaluate(pred_rf)
recall_rf = evaluator_recall.evaluate(pred_rf)
results["RandomForest"] = {"f1" : f1_rf, "accuracy": acc_rf, "precision": prec_rf, "recall" : recall_rf, "temps": time_rf}

print(f"f1 : {f1_rf}, accuracy: {acc_rf}, precision: {prec_rf},recall : {recall_rf} , temps: {time_rf}")



# | `GBTClassifier`          | maxIter=50, stepSize=0.1, maxDepth=5, seed=42, featuresCol="features_scaled", labelCol="will_rain"
gbt = GBTClassifier(
    featuresCol="features_scaled",
    labelCol="will_rain",
    maxIter=50,
    stepSize=0.1,
    maxDepth=5,
    seed=42
)
pipeline_gbt = Pipeline(stages=preprocessing.getStages() + [gbt])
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



# ### Matrice de confusion du meilleur modèle
# Identifier le meilleur modèle.
# Afficher sa **matrice de confusion** en croisant les colonnes `will_rain` (valeur réelle) et `prediction` sur le jeu de test.
# On utilise les prédictions du GBT (pred_gbt)
print("\n--- MATRICE DE CONFUSION (GBT) ---")

# Calcul de la matrice
confusion_matrix = pred_gbt.groupBy("will_rain") \
    .pivot("prediction") \
    .count() \
    .orderBy("will_rain")

confusion_matrix.show()



### Tableau récapitulatif
# Afficher un tableau comparatif des trois classifieurs :
data_summary = [
    ("LogisticRegression", float(results["LogisticRegression"]["accuracy"]), float(results["LogisticRegression"]["f1"])),
    ("RandomForest", float(results["RandomForest"]["accuracy"]), float(results["RandomForest"]["f1"])),
    ("GBT", float(results["GBT"]["f1"]), float(results["GBT"]["f1"])) 
]


summary_df = spark.createDataFrame(data_summary, ["Modèle", "Accuracy", "F1-Score"])

print("\n--- TABLEAU RÉCAPITULATIF DES CLASSIFIEURS ---")
summary_df.select(
    "Modèle", 
    round("Accuracy", 4).alias("Accuracy"), 
    round("F1-Score", 4).alias("F1-Score")
).show()

spark.stop()
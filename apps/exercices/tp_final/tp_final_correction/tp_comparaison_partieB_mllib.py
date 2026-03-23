import time
import json
import warnings

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
    Imputer,
)
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import (
    RegressionEvaluator,
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)

warnings.filterwarnings("ignore")

spark = SparkSession.builder \
    .appName("TP_SoundStream_J1") \
    .master("spark://spark-master:7077") \
    .config("spark.executor.memory", "1g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df_spark = spark.read.csv("/data/crop_yield.csv", header=True, inferSchema=True)

print(f"Dimensions : {df_spark.count()} lignes x {len(df_spark.columns)} colonnes")
df_spark.printSchema()

print("Analyse exploratoire Spark")

print("Statistiques descriptives :")
df_spark.describe().show(truncate=False)

print("Valeurs manquantes par colonne :")
df_spark.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in df_spark.columns
]).show()

print("Top 10 cultures (rendement moyen) :")
df_spark.groupBy("Item") \
    .agg(F.avg("`hg/ha_yield`").alias("avg_yield")) \
    .orderBy(F.desc("avg_yield")) \
    .show(10, truncate=False)

print("Top 10 pays (rendement moyen) :")
df_spark.groupBy("Area") \
    .agg(F.avg("`hg/ha_yield`").alias("avg_yield")) \
    .orderBy(F.desc("avg_yield")) \
    .show(10, truncate=False)


print("Création de la cible classification")

median_yield_spark = df_spark.approxQuantile("hg/ha_yield", [0.5], 0.001)[0]
print(f"Médiane Spark : {median_yield_spark:.0f} hg/ha")

df_spark = df_spark.withColumn(
    "high_yield",
    F.when(F.col("`hg/ha_yield`") > median_yield_spark, 1).otherwise(0).cast(DoubleType())
)

df_spark.groupBy("high_yield").count().show()

# Cast des colonnes numériques en Double pour MLlib
numeric_cols = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
for c in numeric_cols:
    df_spark = df_spark.withColumn(c, F.col(c).cast(DoubleType()))

# Renommer la colonne cible régression (les backticks posent problème dans MLlib)
df_spark = df_spark.withColumnRenamed("hg/ha_yield", "hgha_yield")


print("Pipeline MLlib — Régression")

categorical_cols = ["Area", "Item"]

imputer = Imputer(
    inputCols=numeric_cols,
    outputCols=[c + "_imp" for c in numeric_cols],
    strategy="median"
)

indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep")
    for c in categorical_cols
]

encoders = [
    OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe")
    for c in categorical_cols
]

assembler_inputs = [c + "_imp" for c in numeric_cols] + [c + "_ohe" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=assembler_inputs,
    outputCol="features_raw",
    handleInvalid="keep"
)

scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withStd=True,
    withMean=True
)

rf_reg = RandomForestRegressor(
    featuresCol="features",
    labelCol="hgha_yield",
    numTrees=100,
    seed=42
)

pipeline_reg = Pipeline(stages=indexers + encoders + [imputer, assembler, scaler, rf_reg])

print("Pipeline MLlib — Classification")

rf_clf = RandomForestClassifier(
    featuresCol="features",
    labelCol="high_yield",
    numTrees=100,
    seed=42
)

pipeline_clf = Pipeline(stages=indexers + encoders + [imputer, assembler, scaler, rf_clf])

train_df, test_df = df_spark.randomSplit([0.8, 0.2], seed=42)

# Entraînement Régression
start = time.time()
model_reg = pipeline_reg.fit(train_df)
time_reg = time.time() - start
print(f"Temps entraînement Régression : {time_reg:.2f} s")

# Entraînement Classification
start = time.time()
model_clf = pipeline_clf.fit(train_df)
time_clf = time.time() - start
print(f"Temps entraînement Classification : {time_clf:.2f} s")

print("B.7 — Évaluation")

# Régression
pred_reg = model_reg.transform(test_df)

evaluator_mae  = RegressionEvaluator(labelCol="hgha_yield", predictionCol="prediction", metricName="mae")
evaluator_rmse = RegressionEvaluator(labelCol="hgha_yield", predictionCol="prediction", metricName="rmse")
evaluator_r2   = RegressionEvaluator(labelCol="hgha_yield", predictionCol="prediction", metricName="r2")

mae_reg  = evaluator_mae.evaluate(pred_reg)
rmse_reg = evaluator_rmse.evaluate(pred_reg)
r2_reg   = evaluator_r2.evaluate(pred_reg)

print("Régression")
print(f"  MAE  : {mae_reg:,.0f} hg/ha")
print(f"  RMSE : {rmse_reg:,.0f} hg/ha")
print(f"  R²   : {r2_reg:.4f}")

# Classification
pred_clf = model_clf.transform(test_df)

evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="high_yield", predictionCol="prediction", metricName="accuracy"
)
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="high_yield", predictionCol="prediction", metricName="f1"
)

acc_clf = evaluator_acc.evaluate(pred_clf)
f1_clf  = evaluator_f1.evaluate(pred_clf)

print("Classification")
print(f"  Accuracy : {acc_clf:.4f}")
print(f"  F1-score : {f1_clf:.4f}")

print("Matrice de confusion :")
cm_df = pred_clf.groupBy("high_yield", "prediction").count().orderBy("high_yield", "prediction")
cm_df.show()


print("Feature Importances Spark")

def get_spark_feature_names(pipeline_model, numeric_cols, categorical_cols):
    num_names = [c + "_imp" for c in numeric_cols]
    cat_names = []
    for i, c in enumerate(categorical_cols):
        ohe_model = pipeline_model.stages[len(categorical_cols) + i]
        n_cats = ohe_model.categorySizes[0]
        cat_names += [f"{c}_ohe_{j}" for j in range(n_cats)]

    return num_names + cat_names

feature_names = get_spark_feature_names(model_reg, numeric_cols, categorical_cols)

# Régression
importances_reg = model_reg.stages[-1].featureImportances.toArray()
import pandas as pd
fi_reg = pd.Series(importances_reg[:len(feature_names)], index=feature_names[:len(importances_reg)])
fi_reg = fi_reg.sort_values(ascending=False)

print("Top 10 features — Régression :")
print(fi_reg.head(10))

# Classification
importances_clf = model_clf.stages[-1].featureImportances.toArray()
fi_clf = pd.Series(importances_clf[:len(feature_names)], index=feature_names[:len(importances_clf)])
fi_clf = fi_clf.sort_values(ascending=False)

print("Top 10 features — Classification :")
print(fi_clf.head(10))


print("B.9 — Sauvegarde")
model_reg.write().overwrite().save("spark_model_regression")
model_clf.write().overwrite().save("spark_model_classification")

spark_results = {
    "regression": {
        "time":  time_reg,
        "mae":   mae_reg,
        "rmse":  rmse_reg,
        "r2":    r2_reg
    },
    "classification": {
        "time":     time_clf,
        "accuracy": acc_clf,
        "f1":       f1_clf
    },
}

with open("spark_results.json", "w") as f:
    json.dump(spark_results, f, indent=2)
spark.stop()

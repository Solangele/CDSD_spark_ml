from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from itertools import chain
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, MinMaxScaler, Bucketizer, SQLTransformer
from pyspark.sql.functions import sum as spark_sum
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import time


## Partie B — Implémentation Spark MLlib

### B.1 SparkSession et chargement
spark = SparkSession.builder\
        .appName("demo_regression")\
        .master("spark://spark-master:7077")\
        .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df_spark = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/data/archive/yield_df.csv")

#df.show(10)

### B.2 Analyse exploratoire Spark
print("Schéma :")
df_spark.printSchema()

print("*" * 50)
print("Dimensions :")
nb_rows = df_spark.count()
nb_cols = len(df_spark.columns)
print(f"{nb_rows} lignes x {nb_cols} colonnes")

print("*" * 50)
print("Valeurs nulles :")
null_df = df_spark.select([
    spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df_spark.columns
])
null_df.show()

print("*" * 50)
print("Statistiques descriptives :")
df_spark.describe().show()

print("*" * 50)
print("Top 10, rendement moyen par région")
top10_yield_reg = df_spark.groupBy("Area")\
        .agg(round(avg(col("hg/ha_yield")),2).alias("avg_yield_by_reg"))\
        .orderBy(col("avg_yield_by_reg").desc())

top10_yield_reg.show()


print("*" * 50)
print("Top 10, rendement moyen par pays")
top10_yield_item = df_spark.groupBy("Item")\
        .agg(round(avg(col("hg/ha_yield")),2).alias("avg_yield_by_item"))\
        .orderBy(col("avg_yield_by_item").desc())

top10_yield_item.show()


print("*" * 50)
print("Création de la cible de classification :")
# **Créer la cible de classification :**
median_yield_spark = df_spark.approxQuantile("hg/ha_yield", [0.5], 0.001)[0]
print(f"Médiane Spark : {median_yield_spark:.0f} hg/ha")

df_spark = df_spark.withColumn(
    "high_yield",
    when(col("hg/ha_yield") > median_yield_spark, 1).otherwise(0)
)

df_spark.groupBy("high_yield").count().show()




### B.4 Pipeline MLlib — Régression
print("*" * 50)
print("Pipeline MLlib - Régression :")
multi_idx = StringIndexer(
    inputCols=["Area", "Item"],
    outputCols=["Area_idx", "Item_idx"],
    handleInvalid="keep" 
)

ohe = OneHotEncoder(
    inputCols=["Area", "Item"],
    outputCols=["Area_ohe", "Item_ohe"]
)


assembler = VectorAssembler(
    inputCols=["Area_ohe", "Item_ohe", "Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"],
    outputCol="features",
    handleInvalid="skip"
)

std_scaler = StandardScaler(
    inputCol="features",
    outputCol="features_std"
)

preprocessing = Pipeline(stages = [
    multi_idx,
    ohe,
    assembler,
    std_scaler
])

lr = LogisticRegression(
    featuresCol="features_std",
    labelCol="hg/ha_yield"
)

train_df, test_df = df_spark.randomSplit([0.8, 0.2], seed=42)

pipeline_model = preprocessing.fit(train_df)
train_prepared = pipeline_model.transform(train_df)
test_prepared = pipeline_model.transform(test_df)

### B.5 Pipeline MLlib — Classification
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="high_yield", 
    predictionCol="prediction", 
    metricName="f1"
    )

evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="high_yield",
    predictionCol="prediction", 
    metricName="accuracy"
    )

evaluator_recall = MulticlassClassificationEvaluator(
    labelCol="high_yield", 
    predictionCol="prediction", 
    metricName="weightedRecall"
    )

evaluator_precision = MulticlassClassificationEvaluator(
    labelCol="high_yield", 
    predictionCol="prediction", 
    metricName="weightedPrecision"
    )

results = {}


lr = LogisticRegression(
    featuresCol="features_std",
    labelCol="Survived"
)

spark.stop()

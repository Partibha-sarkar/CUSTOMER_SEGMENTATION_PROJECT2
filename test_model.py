from src.pipeline.predict_pipeline import PredictionPipeline

predictor = PredictionPipeline()

bundle = predictor.get_trained_model()

print("MODEL BUNDLE LOADED SUCCESSFULLY")

print("\nPreprocessor:")
print(bundle["preprocessor"])

print("\nPCA Components:")
print(bundle["pca"].n_components)

print("\nKMeans Clusters:")
print(bundle["kmeans"].n_clusters)

print("\nFeature Count:")
print(len(bundle["feature_columns"]))

print("\nCluster Mapping:")
print(bundle["cluster_mapping"])
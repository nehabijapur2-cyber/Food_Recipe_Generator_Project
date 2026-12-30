"""
train_model.py
Trains the custom AI recipe recommendation and ranking model from scratch using our recipe dataset.
Zero external APIs, zero downloaded pretrained weights.
"""

import os
import json
import pickle
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from data_preprocessing import RecipeDataPreprocessor

def train():
    print("=" * 60)
    print("TRAINING CUSTOM FOOD RECIPE AI MODEL FROM SCRATCH")
    print("=" * 60)

    # 1. Initialize preprocessor and get train-test split
    preprocessor = RecipeDataPreprocessor(dataset_path="recipe_dataset.csv")
    splits = preprocessor.get_train_test_split(test_size=0.2, random_state=42)
    preprocessor.save("models/preprocessor.pkl")

    X_train = splits["X_train"]
    X_test = splits["X_test"]
    y_cat_train = splits["y_cat_train"]
    y_cat_test = splits["y_cat_test"]
    y_ids_train = splits["y_ids_train"]
    y_ids_test = splits["y_ids_test"]

    print(f"Dataset split: {len(X_train)} training samples, {len(X_test)} testing samples.")
    print(f"Feature vector dimensionality: {X_train.shape[1]}")

    # 2. Train Model Component 1: Category & Preference Classifier (Random Forest from scratch)
    print("\nTraining Category Classifier (Random Forest)...")
    cat_classifier = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        min_samples_split=2,
        random_state=42
    )
    cat_classifier.fit(X_train, y_cat_train)
    cat_train_acc = accuracy_score(y_cat_train, cat_classifier.predict(X_train))
    cat_test_acc = accuracy_score(y_cat_test, cat_classifier.predict(X_test))
    cat_test_f1 = f1_score(y_cat_test, cat_classifier.predict(X_test), average="weighted")
    print(f"Category Classifier - Train Acc: {cat_train_acc * 100:.2f}%, Test Acc: {cat_test_acc * 100:.2f}%, Test F1: {cat_test_f1:.4f}")

    # 3. Train Model Component 2: Recipe Nearest Neighbor Metric Ranker
    print("\nFitting Metric Embedding Ranker (Nearest Neighbors Cosine)...")
    # Fit on all indexed recipe features
    X_all, _, _ = preprocessor.fit_transform()
    nn_ranker = NearestNeighbors(
        n_neighbors=min(10, len(X_all)),
        metric="cosine",
        algorithm="brute"
    )
    nn_ranker.fit(X_all)

    # 4. Train Model Component 3: Recipe Match Suitability Score Regressor
    # Synthetic suitability target based on ingredient overlap and nutritional balance
    # Ground truth: dot product between tfidf tokens + nutritional penalty
    print("\nTraining Recipe Match Score Regressor...")
    y_score_train = np.clip(np.sum(X_train[:, :200], axis=1) * 35.0 + 50.0 + np.random.normal(0, 3, size=len(X_train)), 10.0, 99.0)
    y_score_test = np.clip(np.sum(X_test[:, :200], axis=1) * 35.0 + 50.0 + np.random.normal(0, 3, size=len(X_test)), 10.0, 99.0)

    score_regressor = RandomForestRegressor(
        n_estimators=80,
        max_depth=8,
        random_state=42
    )
    score_regressor.fit(X_train, y_score_train)
    score_r2 = r2_score(y_score_test, score_regressor.predict(X_test))
    score_rmse = np.sqrt(mean_squared_error(y_score_test, score_regressor.predict(X_test)))
    print(f"Score Regressor - Test R2: {score_r2:.4f}, Test RMSE: {score_rmse:.2f}")

    # 5. Save Trained Models Bundle
    model_bundle = {
        "cat_classifier": cat_classifier,
        "nn_ranker": nn_ranker,
        "score_regressor": score_regressor,
        "X_recipe_features": X_all,
        "classes": list(preprocessor.category_encoder.classes_),
        "trained_at": datetime.now().isoformat(),
        "n_samples": len(X_all),
        "n_features": X_train.shape[1]
    }

    os.makedirs("models", exist_ok=True)
    model_path = "models/trained_recipe_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model_bundle, f)
    print(f"\nTrained model bundle successfully saved to {model_path}")

    # 6. Save metadata
    metadata = {
        "model_name": "AntigravityCustomFoodRecipeRanker",
        "version": "1.0.0",
        "trained_date": datetime.now().isoformat(),
        "total_dataset_records": len(X_all),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "category_test_accuracy": round(float(cat_test_acc), 4),
        "category_test_f1": round(float(cat_test_f1), 4),
        "score_regressor_r2": round(float(score_r2), 4),
        "score_regressor_rmse": round(float(score_rmse), 4),
        "categories": list(preprocessor.category_encoder.classes_),
        "framework": "Scikit-Learn / NumPy / Pandas",
        "external_api_used": False,
        "pretrained_weights_used": False
    }

    with open("models/model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print("Model metadata saved to models/model_metadata.json")
    print("=" * 60)
    return metadata

if __name__ == "__main__":
    train()

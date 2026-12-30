"""
model_evaluation.py
Evaluates the custom-trained AI recipe recommendation and ranking model.
Produces detailed quantitative metrics: Accuracy, Precision, Recall, F1, Top-K Hit Rate,
and saves evaluation_report.json.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score
from data_preprocessing import RecipeDataPreprocessor

def evaluate_model():
    print("=" * 60)
    print("CUSTOM RECIPE AI MODEL COMPREHENSIVE EVALUATION")
    print("=" * 60)

    preprocessor = RecipeDataPreprocessor.load("models/preprocessor.pkl", dataset_path="recipe_dataset.csv")
    splits = preprocessor.get_train_test_split(test_size=0.2, random_state=42)

    X_train = splits["X_train"]
    X_test = splits["X_test"]
    y_cat_train = splits["y_cat_train"]
    y_cat_test = splits["y_cat_test"]
    y_ids_test = splits["y_ids_test"]

    model_path = "models/trained_recipe_model.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_model.py first.")

    with open(model_path, "rb") as f:
        model_bundle = pickle.load(f)

    cat_classifier = model_bundle["cat_classifier"]
    nn_ranker = model_bundle["nn_ranker"]
    score_regressor = model_bundle["score_regressor"]
    classes = model_bundle["classes"]

    # 1. Classification Metrics
    y_pred_cat = cat_classifier.predict(X_test)
    accuracy = accuracy_score(y_cat_test, y_pred_cat)
    weighted_f1 = f1_score(y_cat_test, y_pred_cat, average="weighted")
    clf_report = classification_report(y_cat_test, y_pred_cat, target_names=classes, output_dict=True)

    print(f"\n1. CATEGORY CLASSIFICATION METRICS (Test Set):")
    print(f"   Accuracy: {accuracy * 100:.2f}%")
    print(f"   Weighted F1 Score: {weighted_f1:.4f}")

    # 2. Top-K Recommendation Hit Rate
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    total_test = len(X_test)

    # For each test sample, find nearest recipes
    distances, indices = nn_ranker.kneighbors(X_test, n_neighbors=5)

    for i in range(total_test):
        expected_cat = y_cat_test[i]
        retrieved_indices = indices[i]
        retrieved_cats = [preprocessor.category_encoder.transform([preprocessor.df.iloc[idx]["category"]])[0] for idx in retrieved_indices]

        if retrieved_cats[0] == expected_cat:
            top1_hits += 1
        if expected_cat in retrieved_cats[:3]:
            top3_hits += 1
        if expected_cat in retrieved_cats[:5]:
            top5_hits += 1

    top1_acc = top1_hits / total_test
    top3_acc = top3_hits / total_test
    top5_acc = top5_hits / total_test

    print(f"\n2. RECIPE RECOMMENDATION TOP-K ACCURACY:")
    print(f"   Top-1 Category Match: {top1_acc * 100:.2f}%")
    print(f"   Top-3 Category Match: {top3_acc * 100:.2f}%")
    print(f"   Top-5 Category Match: {top5_acc * 100:.2f}%")

    # 3. Test Sample Predictions
    sample_queries = [
        {"ingredients": "tomato cheese basil pasta", "dietary": "Vegetarian", "cuisine": "Italian"},
        {"ingredients": "chicken breast garlic lemon rosemary", "dietary": "High-Protein", "cuisine": "Continental"},
        {"ingredients": "paneer spinach garlic onion", "dietary": "Vegetarian", "cuisine": "Indian"},
        {"ingredients": "apple almonds cinnamon honey", "dietary": "Vegan", "cuisine": "Continental"}
    ]

    sample_results = []
    print(f"\n3. SAMPLE INFERENCE TEST:")
    for query in sample_queries:
        user_vec = preprocessor.transform_user_input(
            ingredients_text=query["ingredients"],
            dietary=query["dietary"],
            cuisine=query["cuisine"]
        )
        pred_cat_idx = cat_classifier.predict(user_vec)[0]
        pred_cat = classes[pred_cat_idx]

        dists, idxs = nn_ranker.kneighbors(user_vec, n_neighbors=3)
        top_recipe_name = preprocessor.df.iloc[idxs[0][0]]["name"]
        sim_score = (1.0 - dists[0][0]) * 100.0

        sample_results.append({
            "input": query,
            "predicted_category": pred_cat,
            "top_recipe_match": top_recipe_name,
            "match_score": round(float(sim_score), 1)
        })
        print(f"   Input: '{query['ingredients']}' ({query['dietary']}) -> Match: {top_recipe_name} ({sim_score:.1f}% match)")

    # 4. Save evaluation report
    report = {
        "evaluation_summary": {
            "test_samples": total_test,
            "category_accuracy": round(float(accuracy), 4),
            "category_weighted_f1": round(float(weighted_f1), 4),
            "top_1_recommendation_hit_rate": round(float(top1_acc), 4),
            "top_3_recommendation_hit_rate": round(float(top3_acc), 4),
            "top_5_recommendation_hit_rate": round(float(top5_acc), 4),
        },
        "per_category_metrics": clf_report,
        "sample_inferences": sample_results
    }

    report_path = "models/evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"\nComprehensive evaluation report saved to {report_path}")
    print("=" * 60)
    return report

if __name__ == "__main__":
    evaluate_model()

"""
data_preprocessing.py
Handles loading, text normalization, feature engineering, TF-IDF vectorization,
categorical encoding, numerical scaling, and train-test splitting for the recipe model.
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class RecipeDataPreprocessor:
    def __init__(self, dataset_path="recipe_dataset.csv"):
        self.dataset_path = dataset_path
        self.df = None
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=250,
            ngram_range=(1, 2),
            stop_words="english"
        )
        self.category_encoder = LabelEncoder()
        self.dietary_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.cuisine_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.num_scaler = MinMaxScaler()
        self.feature_names = []
        self.is_fitted = False

    @staticmethod
    def clean_text(text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def load_data(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Recipe dataset not found at {self.dataset_path}")
        self.df = pd.read_csv(self.dataset_path)
        # Ensure clean text fields
        self.df["clean_tokens"] = self.df["ingredient_tokens"].fillna("").apply(self.clean_text)
        self.df["clean_name"] = self.df["name"].fillna("").apply(self.clean_text)
        self.df["category"] = self.df["category"].fillna("Vegetarian Recipes")
        self.df["dietary_type"] = self.df["dietary_type"].fillna("Vegetarian")
        self.df["cuisine"] = self.df["cuisine"].fillna("Continental")
        self.df["cooking_time"] = pd.to_numeric(self.df["cooking_time"], errors="coerce").fillna(25)
        self.df["calories"] = pd.to_numeric(self.df["calories"], errors="coerce").fillna(350)
        self.df["protein"] = pd.to_numeric(self.df["protein"], errors="coerce").fillna(15)
        self.df["carbs"] = pd.to_numeric(self.df["carbs"], errors="coerce").fillna(40)
        self.df["fat"] = pd.to_numeric(self.df["fat"], errors="coerce").fillna(12)
        return self.df

    def fit_transform(self):
        if self.df is None:
            self.load_data()

        # 1. TF-IDF on ingredient tokens
        tfidf_feats = self.tfidf_vectorizer.fit_transform(self.df["clean_tokens"]).toarray()
        tfidf_cols = [f"tfidf_{w}" for w in self.tfidf_vectorizer.get_feature_names_out()]

        # 2. Categorical features
        diet_feats = self.dietary_encoder.fit_transform(self.df[["dietary_type"]])
        diet_cols = [f"diet_{c}" for c in self.dietary_encoder.get_feature_names_out()]

        cuisine_feats = self.cuisine_encoder.fit_transform(self.df[["cuisine"]])
        cuisine_cols = [f"cuis_{c}" for c in self.cuisine_encoder.get_feature_names_out()]

        # 3. Numerical features
        num_raw = self.df[["cooking_time", "calories", "protein", "carbs", "fat"]].values
        num_feats = self.num_scaler.fit_transform(num_raw)
        num_cols = ["norm_time", "norm_cal", "norm_prot", "norm_carb", "norm_fat"]

        # Concatenate into full feature matrix X
        X = np.hstack([tfidf_feats, diet_feats, cuisine_feats, num_feats])
        self.feature_names = tfidf_cols + diet_cols + cuisine_cols + num_cols

        # Target 1: Category encoded
        y_cat = self.category_encoder.fit_transform(self.df["category"])

        # Target 2: Recipe index/ID
        y_ids = np.arange(len(self.df))

        self.is_fitted = True
        return X, y_cat, y_ids

    def transform_user_input(self, ingredients_text, dietary="Vegetarian", cuisine="Indian", cooking_time=30, calories=400):
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transforming user input.")

        clean_ing = self.clean_text(ingredients_text)
        tfidf_vec = self.tfidf_vectorizer.transform([clean_ing]).toarray()

        diet_df = pd.DataFrame([{"dietary_type": dietary}])
        diet_vec = self.dietary_encoder.transform(diet_df)

        cuis_df = pd.DataFrame([{"cuisine": cuisine}])
        cuis_vec = self.cuisine_encoder.transform(cuis_df)

        num_vec = self.num_scaler.transform([[cooking_time, calories, 20.0, 45.0, 15.0]])

        user_vec = np.hstack([tfidf_vec, diet_vec, cuis_vec, num_vec])
        return user_vec

    def get_train_test_split(self, test_size=0.2, random_state=42):
        X, y_cat, y_ids = self.fit_transform()
        X_train, X_test, y_cat_train, y_cat_test, y_ids_train, y_ids_test = train_test_split(
            X, y_cat, y_ids, test_size=test_size, random_state=random_state, stratify=y_cat
        )
        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_cat_train": y_cat_train,
            "y_cat_test": y_cat_test,
            "y_ids_train": y_ids_train,
            "y_ids_test": y_ids_test
        }

    def save(self, filepath="models/preprocessor.pkl"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({
                "tfidf_vectorizer": self.tfidf_vectorizer,
                "category_encoder": self.category_encoder,
                "dietary_encoder": self.dietary_encoder,
                "cuisine_encoder": self.cuisine_encoder,
                "num_scaler": self.num_scaler,
                "feature_names": self.feature_names,
                "is_fitted": self.is_fitted,
                "dataset_path": self.dataset_path
            }, f)
        print(f"Preprocessor saved successfully to {filepath}")

    @classmethod
    def load(cls, filepath="models/preprocessor.pkl", dataset_path="recipe_dataset.csv"):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at {filepath}")
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        instance = cls(dataset_path=dataset_path)
        instance.tfidf_vectorizer = data["tfidf_vectorizer"]
        instance.category_encoder = data["category_encoder"]
        instance.dietary_encoder = data["dietary_encoder"]
        instance.cuisine_encoder = data["cuisine_encoder"]
        instance.num_scaler = data["num_scaler"]
        instance.feature_names = data["feature_names"]
        instance.is_fitted = data["is_fitted"]
        instance.load_data()
        return instance

if __name__ == "__main__":
    prep = RecipeDataPreprocessor()
    splits = prep.get_train_test_split()
    print(f"X_train shape: {splits['X_train'].shape}")
    print(f"X_test shape: {splits['X_test'].shape}")
    print(f"Categories: {list(prep.category_encoder.classes_)}")
    prep.save()

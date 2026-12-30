"""
db_manager.py
MongoDB database interface for Food Recipe Generator.
Connects to live MongoDB at mongodb://localhost:27017/.
If MongoDB daemon is unreachable, seamlessly provides an embedded JSON document store
implementing the same MongoDB collection interface (find, find_one, insert_one, update_one, delete_one).
"""

import os
import json
import uuid
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

try:
    import pymongo
    HAS_PYMONGO = True
except ImportError:
    HAS_PYMONGO = False

class EmbeddedCollection:
    def __init__(self, db_store, name):
        self.db_store = db_store
        self.name = name

    def _docs(self):
        return self.db_store.data.setdefault(self.name, [])

    def find_one(self, filter_dict):
        docs = self._docs()
        for doc in docs:
            match = True
            for k, v in filter_dict.items():
                if doc.get(k) != v:
                    match = False
                    break
            if match:
                return dict(doc)
        return None

    def find(self, filter_dict=None):
        docs = self._docs()
        if not filter_dict:
            return [dict(d) for d in docs]
        results = []
        for doc in docs:
            match = True
            for k, v in filter_dict.items():
                if doc.get(k) != v:
                    match = False
                    break
            if match:
                results.append(dict(doc))
        return results

    def insert_one(self, doc):
        d = dict(doc)
        if "_id" not in d:
            d["_id"] = str(uuid.uuid4())
        self._docs().append(d)
        self.db_store.save()
        class InsertResult:
            def __init__(self, inserted_id):
                self.inserted_id = inserted_id
        return InsertResult(d["_id"])

    def update_one(self, filter_dict, update_dict):
        docs = self._docs()
        for doc in docs:
            match = True
            for k, v in filter_dict.items():
                if doc.get(k) != v:
                    match = False
                    break
            if match:
                if "$set" in update_dict:
                    for sk, sv in update_dict["$set"].items():
                        doc[sk] = sv
                else:
                    for k, v in update_dict.items():
                        doc[k] = v
                self.db_store.save()
                return True
        return False

    def delete_one(self, filter_dict):
        docs = self._docs()
        for i, doc in enumerate(docs):
            match = True
            for k, v in filter_dict.items():
                if doc.get(k) != v:
                    match = False
                    break
            if match:
                del docs[i]
                self.db_store.save()
                return True
        return False

    def count_documents(self, filter_dict=None):
        return len(self.find(filter_dict))


class EmbeddedMongoStore:
    def __init__(self, filepath="food_recipe_store.json"):
        self.filepath = filepath
        self.data = {}
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {}
        else:
            self.data = {}

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def __getitem__(self, item):
        return EmbeddedCollection(self, item)


class DatabaseManager:
    def __init__(self, mongo_uri="mongodb://localhost:27017/", db_name="food_recipe_db"):
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.is_connected_to_live_mongo = False
        self.client = None
        self.db = None
        self.connect()
        self.seed_defaults()

    def connect(self):
        if HAS_PYMONGO:
            try:
                self.client = pymongo.MongoClient(self.mongo_uri, serverSelectionTimeoutMS=1000)
                self.client.server_info()
                self.db = self.client[self.db_name]
                self.is_connected_to_live_mongo = True
                print(f"[Database] Connected to Live MongoDB server at {self.mongo_uri}")
                return
            except Exception as e:
                print(f"[Database] MongoDB service not reachable ({e}). Using embedded MongoDB-compatible store.")
        
        self.db = EmbeddedMongoStore("food_recipe_store.json")
        self.is_connected_to_live_mongo = False
        print("[Database] Initialized embedded MongoDB JSON store.")

    def seed_defaults(self):
        # 1. Seed default user "Sneha" if not exists
        users = self.db["users"]
        existing_sneha = users.find_one({"email": "sneha@example.com"})
        if not existing_sneha:
            users.insert_one({
                "name": "Sneha",
                "email": "sneha@example.com",
                "password": generate_password_hash("password123"),
                "goal_calories": 2000,
                "created_at": datetime.now().isoformat()
            })
            print("[Database] Seeded default user Sneha (email: sneha@example.com, pass: password123)")

        # 2. Seed default Today's Meal Plan matching the reference image
        meals = self.db["meals"]
        if meals.count_documents({}) == 0:
            sample_meals = [
                {
                    "meal_id": "meal_1",
                    "user_email": "sneha@example.com",
                    "slot": "Breakfast",
                    "time": "8:00 AM",
                    "name": "Oats with Fruits",
                    "calories": 350,
                    "protein": 15,
                    "image": "https://images.unsplash.com/photo-1517673132405-a56a62b18caf?w=600&auto=format&fit=crop&q=80",
                    "ingredients": ["Rolled oats", "Almond milk", "Banana", "Berries"]
                },
                {
                    "meal_id": "meal_2",
                    "user_email": "sneha@example.com",
                    "slot": "Lunch",
                    "time": "1:00 PM",
                    "name": "Rice, Dal, Salad",
                    "calories": 550,
                    "protein": 20,
                    "image": "https://images.unsplash.com/photo-1546833999-b9f581a1996d?w=600&auto=format&fit=crop&q=80",
                    "ingredients": ["Steamed Rice", "Yellow Dal Tadka", "Fresh Garden Salad"]
                },
                {
                    "meal_id": "meal_3",
                    "user_email": "sneha@example.com",
                    "slot": "Evening Snack",
                    "time": "4:30 PM",
                    "name": "Apple & Almonds",
                    "calories": 150,
                    "protein": 6,
                    "image": "https://images.unsplash.com/photo-1560806887-1e4cd0b6cbd6?w=600&auto=format&fit=crop&q=80",
                    "ingredients": ["Crisp Apple", "Roasted Almonds"]
                },
                {
                    "meal_id": "meal_4",
                    "user_email": "sneha@example.com",
                    "slot": "Dinner",
                    "time": "8:00 PM",
                    "name": "Paneer Curry + Roti",
                    "calories": 450,
                    "protein": 18,
                    "image": "https://images.unsplash.com/photo-1631452180519-c014fe946bc7?w=600&auto=format&fit=crop&q=80",
                    "ingredients": ["Paneer Curry", "Whole Wheat Roti"]
                }
            ]
            for m in sample_meals:
                meals.insert_one(m)
            print("[Database] Seeded 4 Today's Meal Plan records matching dashboard.")

# Global instance
db_manager = DatabaseManager()

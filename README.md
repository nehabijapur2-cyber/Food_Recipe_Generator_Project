# Food Recipe Generator – Generative AI Project

## 1. Project Overview

Food Recipe Generator is a machine-learning-based web application that helps users discover and generate recipes using available ingredients and food preferences.

The application uses a custom-trained machine learning model to recommend suitable recipes. It provides recipe details, cooking instructions, ingredient matching, and recipe search functionality.

The project combines Python, Flask, machine learning, and web technologies to make recipe discovery easier and more convenient.

## 2. Project Objectives

- Generate suitable recipes based on available ingredients.
- Recommend recipes using a custom-trained machine learning model.
- Support recipe searching and dietary preferences.
- Provide cooking instructions and recipe details.
- Store recipe information using local database and JSON storage.
- Evaluate the performance of the trained machine learning model.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Additional Storage | JSON |
| Model Serialization | Pickle |
| Development Environment | Visual Studio Code |

## 4. Main Features

### 4.1 Ingredient-Based Recipe Generation
Users can enter available ingredients and receive suitable recipe recommendations.

### 4.2 Machine Learning-Based Recommendations
A custom-trained machine learning model helps rank and recommend recipes based on ingredient matching.

### 4.3 Recipe Search
Users can search for recipes using recipe names or ingredients.

### 4.4 Dietary Preferences
Users can select supported dietary categories when generating recipes.

### 4.5 Recipe Information
The application provides available recipe details and cooking instructions.

### 4.6 Local Data Storage
Recipe information and application data are managed using SQLite and JSON-based storage.

## 5. Machine Learning Model

The project uses a custom-trained recipe recommendation model.

The model includes:

- Recipe dataset preprocessing.
- Ingredient data processing.
- Feature preparation.
- Recipe matching and ranking.
- Recipe recommendation and inference.
- Model evaluation.

The trained model and preprocessing components are stored in the `models/` directory.

The project uses its own trained model files rather than relying on an external pretrained generative AI service.

## 6. Model Evaluation

The trained model was evaluated using the following metrics:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 87.50% |
| Weighted F1 Score | 0.8697 |
| Top-1 Category Match | 100% |
| Top-3 Category Match | 100% |
| Top-5 Category Match | 100% |

The evaluation report is saved in `models/evaluation_report.json`.

## 7. Project Structure

```text
Food_Recipe_Generator_Project/
│
├── frontend/
│   └── index.html
│
├── models/
│   ├── evaluation_report.json
│   ├── model_metadata.json
│   ├── preprocessor.pkl
│   └── trained_recipe_model.pkl
│
├── app.py
├── data_preprocessing.py
├── db_manager.py
├── model_evaluation.py
├── recipe_model.py
├── train_model.py
├── recipe_dataset.csv
├── food_recipe.db
├── food_recipe_store.json
├── requirements.txt
├── README.md
└── RUN_GUIDE.md
```

## 8. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/nehabijapur2-cyber/Food_Recipe_Generator_Project.git
```

### Step 2: Open the Project Directory

```bash
cd Food_Recipe_Generator_Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## 9. Model Evaluation

To evaluate the trained machine learning model, execute:

```bash
python model_evaluation.py
```

The evaluation results are displayed in the terminal and saved in the models directory.

## 10. GitHub Repository

Project Repository:

https://github.com/nehabijapur2-cyber/Food_Recipe_Generator_Project

## 11. Conclusion

The Food Recipe Generator project demonstrates the application of machine learning and web development in recipe recommendation and generation.

By combining a custom-trained machine learning model, ingredient-based matching, recipe search, and local data storage, the application provides a convenient platform for discovering recipes using available ingredients.

The project also demonstrates practical implementation of Python programming, machine learning, data preprocessing, model evaluation, and Flask-based web application development.
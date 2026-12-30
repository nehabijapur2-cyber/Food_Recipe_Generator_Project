# Food Recipe Generator — Run Guide

## Important: what is included and what is missing
This folder contains the Python backend and recipe recommendation/training files that were uploaded.
The uploaded set does **not** contain the `frontend/` folder (HTML/CSS/JavaScript), so the complete
website interface cannot be opened yet. `app.py` serves that missing folder at `/`.
Trained model artifacts are included in the ZIP under `models/`; you can retrain them with the command below.

## 1. Install Python
Install Python 3.10 or 3.11 (64-bit). During installation on Windows, tick **Add Python to PATH**.

## 2. Open the project
Extract this ZIP. In VS Code choose **File → Open Folder** and select `Food_Recipe_Generator_Project`.
Open Terminal → New Terminal.

## 3. Create and activate a virtual environment (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run this once in that terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. (Optional) Retrain the recipe model
```powershell
python train_model.py
```
This creates a `models` folder containing `preprocessor.pkl`, `trained_recipe_model.pkl`,
and `model_metadata.json`. Wait until the command finishes successfully.

## 6. Evaluate the model (optional)
```powershell
python model_evaluation.py
```
This creates `models/evaluation_report.json`.

## 7. Start the backend
```powershell
python app.py
```
Keep this terminal open. Flask normally reports a local address such as
`http://127.0.0.1:5000`.

**Note:** The current `app.py` expects a `frontend` folder. Since that folder was not among
the uploaded files, the browser home page will not work until the original frontend files
(`index.html`, CSS and JavaScript) are added. The API server can still start after model
training, and API routes can be tested separately.

## 8. Database note
`db_manager.py` first tries MongoDB at `mongodb://localhost:27017/`. If it cannot connect
(or PyMongo is not installed), it uses `food_recipe_store.json` as its embedded JSON store.
The uploaded `food_recipe.db` is not used by the shown `db_manager.py` code.

## Common fixes
- `py` not recognized: reinstall Python and enable **Add Python to PATH**, then reopen VS Code.
- `No module named ...`: activate `.venv` and rerun `pip install -r requirements.txt`.
- `Model or preprocessor artifact missing`: run `python train_model.py` first.
- `Recipe dataset not found`: make sure `recipe_dataset.csv` is in the same folder as the Python files.
- Port 5000 busy: close the other app using it, then run `python app.py` again.

## Quick command sequence
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python app.py
```

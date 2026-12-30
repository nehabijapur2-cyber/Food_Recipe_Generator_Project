# Food Recipe Generator – Generative AI Project

A complete, end-to-end Generative AI platform designed to recognize food ingredients from images and generate custom recipes, supported by deterministic nutrition calculation and a voice-assisted cooking mode.

---

## Strict AI Guidelines & Compliance

1. **NO Pretrained Models / Embeddings / Weights**:
   - ResNet, MobileNet, EfficientNet, VGG, BERT, GPT-2/3/4, T5, LLaMA, Word2Vec, GloVe, etc., are strictly excluded.
2. **NO Transfer Learning or Fine-Tuning**:
   - Both AI models are architected from scratch and initialized strictly with random Gaussian / Kaiming / Xavier distributions.
3. **NO External AI APIs**:
   - Gemini API, OpenAI API, Hugging Face pretrained checkpoints, or external generation APIs are prohibited.
4. **Self-Prepared Datasets**:
   - Datasets are curated, prepared, tokenized, and preprocessed locally.
5. **Radical Transparency**:
   - The application strictly distinguishes between untrained baseline models (random weights) and trained models with verified evaluation metrics.

---

## Two Core AI Models (Built & Trained from Scratch)

### 1. Custom Ingredient Recognition Model (`ai_models/ingredient_recognition/`)
- **Architecture**: `IngredientCNN` (Deep Convolutional Residual Network built from raw PyTorch modules).
- **Weight Initialization**: Kaiming Normal for Conv2D, Xavier Uniform for Linear, zeros for biases.
- **Input Pipeline**: Accepts user-uploaded images or live camera frame captures via HTML5 Canvas. Resizes to 128x128 with custom data augmentations (flips, random rotation, brightness & contrast jitter).
- **Output**: Multi-class softmax probabilities, top-k predicted ingredients, confidence scores, and latency.
- **Active Learning Feedback**: Real-time user correction mechanism allowing users to correct misclassifications, saving correction logs to SQLite for active dataset refinement.

### 2. Custom Recipe Generation Model (`ai_models/recipe_generation/`)
- **Architecture**: `RecipeTransformerDecoder` (Autoregressive Causal Generative Transformer built with raw PyTorch `CausalSelfAttention`, Multi-Head Attention, Pre-LN Transformer Blocks, and Positional Embeddings).
- **Weight Initialization**: Normal distribution $\mathcal{N}(0, 0.02)$, zero biases, LayerNorm weights set to 1.0.
- **Custom Tokenizer**: `RecipeTokenizer` built from the recipe dataset corpus with domain-specific special tokens (`<ingr_start>`, `<ingr_end>`, `<title_start>`, `<title_end>`, `<steps_start>`, `<steps_end>`, `<servings_start>`, `<servings_end>`).
- **Generation Engine**: Autoregressive decoding conditioned on identified or manual ingredients, utilizing temperature, top-k, and nucleus (top-p) sampling.
- **Structured Parsing**: Generates complete recipe title, ingredient quantities, cooking instructions, servings, prep time, and accurately identifies missing pantry items and optional enhancements.

---

## Supporting Application Features

1. **Dashboard with 53 Curated Food Items**:
   - 8 Culinary Categories: Soups & Appetizers, Breakfast & Brunch, Main Courses & Curries, Pastas & Noodles, Salads & Bowls, Rice & Grains, Breads & Wraps, Desserts & Healthy Drinks.
   - Filtering by category, cuisine, and ingredients with one-click quick cooking.
2. **Deterministic Nutrition Engine**:
   - Uses reliable food-composition data (USDA/ICMR reference metrics per 100g).
   - Deterministically calculates exact calories (kcal), protein (g), carbohydrates (g), fat (g), dietary fiber (g), sodium, and micronutrients.
   - Calculates macronutrient caloric distribution (% protein, % carbs, % fat) with zero generative hallucinations.
3. **Interactive Step-by-Step Cooking Mode with Voice Controls**:
   - Powered by browser-native Web Speech API.
   - Comprehensive controls: `Play / Speak`, `Pause`, `Resume`, `Stop`, `Replay`, `Previous Step`, `Next Step`, and speech rate slider.
4. **User Authentication & Profiles**:
   - Registration and login with PBKDF2-SHA256 password hashing.
   - User favorites management and generation history tracking.
5. **Admin & Dataset Telemetry Panel**:
   - Transparent model status monitor (untrained vs trained checkpoints, loss, perplexity, accuracy).
   - Local dataset repository inspection (ingredient classes, image counts, recipe count).
   - Active learning user-corrections audit table.

---

## Project Structure

```
c:\foodreceipe/
│
├── README.md                      # Project architecture, guidelines & phase roadmap
├── requirements.txt               # Dependencies
├── food_recipe.db                 # SQLite database for persistence
│
├── ai_models/                     # Core Custom AI Models (Strictly from scratch)
│   ├── __init__.py
│   ├── ingredient_recognition/    # Model 1: Custom Deep Learning Classifier
│   │   ├── __init__.py
│   │   ├── architecture.py        # IngredientCNN (ResNet-style ConvNet from scratch)
│   │   ├── dataset.py             # Custom PIL/PyTorch dataset loader & augmentations
│   │   ├── train.py               # Training loop with CrossEntropyLoss, AdamW & scheduler
│   │   ├── predict.py             # Inference pipeline returning top-k & confidence
│   │   ├── labels.json            # Target ingredient classes
│   │   └── weights/               # Trained checkpoints directory
│   │
│   └── recipe_generation/         # Model 2: Custom Generative AI Model
│       ├── __init__.py
│       ├── architecture.py        # RecipeTransformerDecoder (Causal autoregressive transformer)
│       ├── tokenizer.py           # Custom vocabulary & tokenizer from recipe corpus
│       ├── dataset.py             # Tokenization, causal masking & batching
│       ├── train.py               # Autoregressive training loop & perplexity tracking
│       ├── generate.py            # Autoregressive inference with sampling & structured parsing
│       ├── vocab.json             # Trained vocabulary mapping
│       └── weights/               # Trained checkpoints directory
│
├── datasets/                      # Datasets prepared & curated locally
│   ├── ingredients/               # Labeled ingredient images for Model 1
│   ├── recipes/                   # Structured recipe JSON corpus for Model 2
│   │   └── catalog_53.json        # 53 Curated recipes across 8 categories
│   └── nutrition/                 # Structured food composition data
│       └── food_composition.json  # USDA/ICMR reference nutrition metrics per 100g
│
├── backend/                       # Supporting Full-stack Backend (FastAPI)
│   ├── __init__.py
│   ├── main.py                    # FastAPI entrypoint & router configuration
│   ├── config.py                  # Environment paths & settings
│   ├── database.py                # SQLite database persistence layer
│   ├── schemas/                   # Pydantic models for validation
│   ├── routers/                   # API route handlers
│   │   ├── auth.py                # User registration & login
│   │   ├── ingredients.py         # Image upload, camera & user correction
│   │   ├── recipes.py             # Recipe generation & missing items
│   │   ├── dashboard.py           # 53 food items catalog queries
│   │   ├── nutrition.py           # Deterministic nutrition calculator
│   │   ├── user_profile.py        # Favorites & generation history
│   │   └── admin.py               # Model health & dataset telemetry
│   └── services/
│       ├── model_service.py       # Manages model instances & status reporting
│       └── nutrition_engine.py    # Deterministic macro/micro calculation engine
│
├── frontend/                      # Modern responsive web interface
│   ├── index.html                 # Tabbed application layout
│   ├── css/
│   │   └── styles.css             # Polished UI theme, cards, audio controls
│   └── js/
│       ├── api.js                 # API client for backend communication
│       ├── camera.js              # Camera capture & file upload module
│       ├── cooking_mode.js        # Web Speech audio narration controls
│       └── app.js                 # Main UI controller & state management
│
└── tests/                         # Automated test suite
    ├── test_ingredient_model.py   # Model 1 architecture & forward pass tests
    ├── test_recipe_model.py       # Model 2 transformer & generation tests
    └── test_backend_api.py        # Backend endpoints tests
```

---

## Small-Phase Implementation Roadmap

- **Phase 1: Project Blueprint & Initial Architecture Setup** *(Completed)*
  - Environment inspection & dependency setup.
  - Complete project directory structure creation.
  - Custom deep learning & generative transformer architectures designed from scratch.
  - Definition of 53 food items across 8 categories and structured nutrition database.
  - Full-stack FastAPI backend and modern frontend interface with audio cooking mode and camera modules.
  - Review and approval request.

- **Phase 2: Dataset Preparation & Curation** *(Upcoming)*
  - Curate and expand ingredient image dataset for Model 1 across target classes with augmentation pipelines.
  - Prepare and augment rich recipe dataset JSON with diverse ingredients, cooking methods, and step variations for Model 2.
  - Expand food-composition tables and build dataset inspection tools in the Admin panel.

- **Phase 3: Model 1 Training & Evaluation (Ingredient Recognition)**
  - Execute training of `IngredientCNN` strictly from random weights.
  - Track loss curves, validation accuracy, top-1 and top-3 accuracy.
  - Save best checkpoint to `ai_models/ingredient_recognition/weights/ingredient_cnn_best.pt`.
  - Validate image upload and camera inference on live test samples.

- **Phase 4: Model 2 Training & Evaluation (Recipe Generation)**
  - Build vocabulary using `RecipeTokenizer` from recipe corpus.
  - Train `RecipeTransformerDecoder` autoregressively with causal masking from random weights.
  - Monitor training loss, validation loss, and perplexity ($e^{\text{loss}}$).
  - Save best checkpoint to `ai_models/recipe_generation/weights/recipe_transformer_best.pt`.
  - Test recipe generation with varied temperature and top-k/top-p sampling.

- **Phase 5: Full-Stack Integration & End-to-End Verification**
  - Verify complete loop: Image/Camera Capture $\rightarrow$ Ingredient Recognition $\rightarrow$ User Correction $\rightarrow$ Generative Recipe Inference $\rightarrow$ Deterministic Nutrition $\rightarrow$ Audio Cooking Mode.
  - Automated testing with PyTest.

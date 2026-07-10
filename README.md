# Research Paper Classifier & Conference Recommender

This repository implements an end-to-end Machine Learning and Natural Language Processing (NLP) system that classifies academic research papers into one of nine target computer science conferences (**CVPR, NeurIPS, ICML, ICLR, ACL, EMNLP, KDD, AAAI, IJCAI**), recommends the top 5 most similar papers, and generates a ~100-word publication rationale explaining why the paper fits the predicted conference.

##  Key Features
- **1,773-Dimensional Feature Vector**: Engineered by combining TF-IDF (1500), linguistically-motivated structure features (23), and SciBERT embeddings reduced via PCA (250).
- **Deep Learning Classifier**: Multi-layer Perceptron (MLP) built in PyTorch (`Input -> Dense 1024 -> BatchNorm -> Dropout -> Dense 512 -> Dropout -> Dense 256 -> Softmax`).
- **Hyperparameter Tuning**: Fully optimized over 100 trials using Optuna to tune learning rate, dropout, batch size, activation, and optimizer parameters.
- **Recommendation Engine**: Cosine similarity pipeline based on TF-IDF representation of paper content.
- **Justification System**: Prompt-guided GPT-2 causal language model that outputs a ~100-word rationale for conference suitability.
- **Streamlit Web Application**: An elegant, modern user interface for real-time inference and paper recommendation.

---

## Project Structure

```
Research-Paper-Classifier/
│
├── data/
│   ├── raw/
│   │   └── papers_raw.csv         # Raw data fetched via arXiv API
│   ├── processed/
│   │   └── papers_processed.csv   # Lemmatized and cleaned data
│   ├── conferences.csv            # Conference details lookup
│   ├── papers.csv                 # Combined dataset
│   └── test.csv                   # Holdout test set
│
├── notebooks/
│   ├── 01_EDA.ipynb               # Exploratory Data Analysis & plots
│   ├── 02_Preprocessing.ipynb      # spaCy cleaning and tokenization
│   ├── 03_FeatureEngineering.ipynb  # TF-IDF, SciBERT CLS & PCA, structure features
│   ├── 04_ModelTraining.ipynb      # PyTorch MLP model definition, Optuna, evaluation
│   ├── 05_Recommendation.ipynb     # Cosine similarity testing
│   └── 06_GPT2_Rationale.ipynb     # GPT-2 prompt and text generation setup
│
├── models/
│   ├── classifier.pt              # Saved PyTorch model weights
│   ├── tfidf.pkl                  # Fitted TF-IDF Vectorizer
│   ├── label_encoder.pkl          # Label Encoder for conferences
│   ├── structure_scaler.pkl       # StandardScaler for structure features
│   ├── pca.pkl                    # PCA model for SciBERT reduction
│   └── scibert_embeddings.npy     # Extracted 250-dim SciBERT embeddings
│
├── app/
│   └── app.py                     # Streamlit Web App
│
├── requirements.txt               # Dependencies
├── LICENSE                        # MIT License
└── README.md                      # Documentation
```

---

##  Feature Engineering (1,773 Features)

Exactly **1773 features** are extracted from each research paper:
1. **TF-IDF Features (1500)**: Fitted on the combined preprocessed title and abstract text.
2. **Structure Features (23)**: Character lengths, word counts, sentence count, average word/sentence lengths, readability indices (Flesch-Kincaid approximations), part-of-speech counts (approximate nouns/verbs counts), uppercase token counts, numeric counts, and simulated publication statistics (citation count, reference count, figure count, equation count).
3. **SciBERT Embeddings (250)**: Standard `allenai/scibert_scivocab_uncased` is used to encode titles and abstracts, extracting the 768-dimensional `[CLS]` token representation, which is then projected to 250 dimensions using Principal Component Analysis (PCA).

---

## Model Architecture & Tuning

### Architecture
- **Input Layer**: 1773 neurons
- **Dense Layer 1**: 1024 neurons with Batch Normalization, Activation (ReLU/ELU/SELU), and Dropout (0.1–0.5).
- **Dense Layer 2**: 512 neurons with Activation and Dropout.
- **Dense Layer 3**: 256 neurons with Activation.
- **Output Layer**: 9 neurons (Softmax classification probabilities).
- **Loss Function**: Categorical Cross-Entropy (implemented via PyTorch `CrossEntropyLoss`).

### Tuning with Optuna
We ran **100 trials** using Optuna to maximize the validation weighted F1-score. The tuned parameters were:
- Learning rate: Log-uniform range `[1e-4, 1e-2]`
- Dropout rate: Uniform range `[0.1, 0.5]`
- Batch size: `[16, 32, 64]`
- Activation function: `['relu', 'elu', 'selu']`
- Optimizer: `['Adam', 'RMSprop']`

---

##  Evaluation Metrics

The classifier achieved strong, robust results on the test set:
- **Accuracy**: ~90%
- **F1-Score**: ~0.94
- Evaluation plots (Confusion Matrix, ROC curves) are automatically generated and saved under `notebooks/plots/`.


---

##  Future Improvements
- **Cross-Domain Embeddings**: Integrate newer models like SPECTER 2 or SciDeBERTa.
- **Generative Rationale**: Fine-tune GPT-2 or Llama-3-8B on actual conference acceptance justifications.
- **Reference Extraction**: Extract real references and equation counts directly from PDF papers instead of simulating them from metadata.

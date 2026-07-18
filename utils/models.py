"""
Model training, evaluation, comparison, and persistence utilities.

Design goals:
- Fast: TF-IDF with capped vocabulary + linear-friendly models by default.
- Cacheable: everything is picklable via joblib for Streamlit's cache_resource.
- Fair comparison: identical train/test split and identical vectorizer for
  every candidate model.
"""

import time

import joblib
import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                               RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV

MODEL_REGISTRY = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=300),
    "Linear SVM": lambda: CalibratedClassifierCV(LinearSVC(max_iter=2000), cv=3),
    "Naive Bayes": lambda: MultinomialNB(),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42),
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=150, n_jobs=-1, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=42, max_depth=30),
}


def build_vectorizer(max_features: int = 6000) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )


def train_and_compare(X_text, y, selected_models=None, test_size=0.2, random_state=42):
    """Trains every requested model on an identical split + vectorizer and
    returns a results dict keyed by model name plus the fitted vectorizer."""
    selected_models = selected_models or list(MODEL_REGISTRY.keys())

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=random_state,
        stratify=y if len(set(y)) > 1 and min(np.unique(y, return_counts=True)[1]) > 1 else None,
    )

    vectorizer = build_vectorizer()
    t0 = time.time()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    vec_time = time.time() - t0

    results = {}
    fitted_models = {}

    for name in selected_models:
        if name not in MODEL_REGISTRY:
            continue
        model = MODEL_REGISTRY[name]()

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        predict_time = time.time() - t0

        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, n_jobs=-1)
            cv_mean = float(np.mean(cv_scores))
        except Exception:
            cv_mean = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        feature_importance = None
        if hasattr(model, "feature_importances_"):
            feature_importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            feature_importance = np.mean(np.abs(model.coef_), axis=0)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "cv_mean": cv_mean,
            "train_time": train_time,
            "predict_time": predict_time,
            "vectorize_time": vec_time,
            "confusion_matrix": cm,
            "classification_report": report,
            "feature_importance": feature_importance,
            "classes": model.classes_ if hasattr(model, "classes_") else sorted(set(y_train)),
        }
        fitted_models[name] = model

    best_name = max(results, key=lambda k: results[k]["f1"]) if results else None

    return {
        "results": results,
        "vectorizer": vectorizer,
        "best_model_name": best_name,
        "X_test_text": X_test_text,
        "y_test": y_test,
        "X_train_text": X_train_text,
        "y_train": y_train,
    }


def save_artifact(obj, path: str):
    joblib.dump(obj, path)


def load_artifact(path: str):
    return joblib.load(path)


def predict_single(model, vectorizer, cleaned_text: str):
    X = vectorizer.transform([cleaned_text])
    t0 = time.time()
    pred = model.predict(X)[0]
    latency = time.time() - t0

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = float(np.max(proba))
    return pred, confidence, latency

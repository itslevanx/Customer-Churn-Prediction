"""Pipeline, evaluación fuera de muestra y explicaciones aditivas exactas."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import generate, SEED
from .schema import FEATURES, NUMERIC, CATEGORICAL, FIELDS, TARGET, validate


def make_pipeline() -> Pipeline:
    prep = ColumnTransformer([('numeric', StandardScaler(), NUMERIC),
                              ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)],
                             remainder='drop')
    return Pipeline([('prep', prep), ('classifier', LogisticRegression(max_iter=1000, random_state=SEED))])


def split(df: pd.DataFrame):
    train, remaining = train_test_split(df, test_size=.4, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(remaining, test_size=.5, stratify=remaining[TARGET], random_state=SEED+1)
    return train, val, test


def choose_threshold(y, proba) -> float:
    # Solo validación: punto que maximiza F1 entre umbrales predefinidos.
    candidates = np.linspace(.10, .90, 81)
    return float(max(candidates, key=lambda t: (f1_score(y, proba >= t, zero_division=0), -abs(t-.5))))


def metrics(y, prob, threshold) -> dict:
    predicted = prob >= threshold
    return {'roc_auc': float(roc_auc_score(y, prob)), 'average_precision': float(average_precision_score(y, prob)),
            'accuracy': float(accuracy_score(y, predicted)), 'precision': float(precision_score(y, predicted, zero_division=0)),
            'recall': float(recall_score(y, predicted, zero_division=0)), 'f1': float(f1_score(y, predicted, zero_division=0)),
            'brier': float(brier_score_loss(y, prob)), 'confusion': confusion_matrix(y, predicted, labels=[0,1]).tolist(),
            'threshold': threshold}


def points(xs, ys, n=65):
    ids = np.unique(np.linspace(0, len(xs)-1, min(n,len(xs)), dtype=int))
    return [[float(xs[i]), float(ys[i])] for i in ids]


def fit():
    df = generate()
    tr, va, te = split(df)
    pipeline = make_pipeline().fit(tr[FEATURES], tr[TARGET])
    baseline = DummyClassifier(strategy='prior').fit(tr[FEATURES], tr[TARGET])
    p_valid = pipeline.predict_proba(va[FEATURES])[:,1]
    threshold = choose_threshold(va[TARGET], p_valid)
    p_test = pipeline.predict_proba(te[FEATURES])[:,1]
    p_base = baseline.predict_proba(te[FEATURES])[:,1]
    baseline_t = choose_threshold(va[TARGET], baseline.predict_proba(va[FEATURES])[:,1])
    m = metrics(te[TARGET], p_test, threshold)
    fpr, tpr, _ = roc_curve(te[TARGET], p_test)
    pr, rec, _ = precision_recall_curve(te[TARGET], p_test)
    prep = pipeline.named_steps['prep']
    train_background = prep.transform(tr[FEATURES]).mean(axis=0)
    weights = pipeline.named_steps['classifier'].coef_[0]
    base_logit = float(pipeline.named_steps['classifier'].intercept_[0] + np.dot(weights, train_background))
    validation_scores = [{'threshold': round(float(t),2), 'f1': float(f1_score(va[TARGET], p_valid >= t, zero_division=0))}
                         for t in np.linspace(.10,.90,81)]
    report = {'dataset': {'source': 'Cohorte sintética; semilla 2027', 'customers': len(df), 'churn_rate': float(df[TARGET].mean()),
                          'train':len(tr), 'validation':len(va), 'test':len(te), 'test_churn_rate':float(te[TARGET].mean())},
              'model': m, 'baseline': metrics(te[TARGET],p_base,baseline_t),
              'roc': points(fpr,tpr), 'pr': points(rec,pr), 'threshold_validation': validation_scores,
              'explanation': {'base_logit':base_logit, 'method':'SHAP lineal interventional en escala logit; referencia media de entrenamiento'}}
    return pipeline, train_background, threshold, report, df


def explain(pipeline, background, profile):
    frame = pd.DataFrame([validate(profile)], columns=FEATURES)
    prep = pipeline.named_steps['prep']
    classifier = pipeline.named_steps['classifier']
    z = prep.transform(frame)[0]
    delta = classifier.coef_[0]*(z-background)
    # Para una función lineal, SHAP interventional = coef_i*(x_i-E[X_i]).
    # Agrupamos cada bloque one-hot a su variable de origen para mostrar sumas interpretables.
    contrib = {key: float(delta[i]) for i,key in enumerate(NUMERIC)}
    offset = len(NUMERIC)
    encoder = prep.named_transformers_['category']
    for key, cats in zip(CATEGORICAL, encoder.categories_):
        contrib[key] = float(delta[offset:offset+len(cats)].sum())
        offset += len(cats)
    base = float(classifier.intercept_[0]+classifier.coef_[0]@background)
    logit = float(base + sum(contrib.values()))
    prob = float(pipeline.predict_proba(frame)[0,1])
    return {'probability':prob, 'base_logit':base, 'base_probability':float(1/(1+np.exp(-base))), 'logit':logit,
            'contributions': [{'feature':key, 'label':FIELDS[key]['label'], 'value':value}
                              for key,value in sorted(contrib.items(),key=lambda pair:abs(pair[1]),reverse=True)]}

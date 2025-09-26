import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.feature_selection import SelectFromModel

wine_df = pd.read_csv('./Dataset/wine_data.csv')

features = wine_df.drop(columns=["quality"])
target = wine_df["quality"]

X_train, X_val, y_train, y_val = train_test_split(
    features, target, test_size=0.2, random_state=0, stratify=target
)

normalizer = StandardScaler()
X_train_norm = normalizer.fit_transform(X_train)
X_val_norm = normalizer.transform(X_val)

initial_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    max_leaf_nodes=20,
    max_features='sqrt',
    class_weight='balanced',
    random_state=0
)
initial_rf.fit(X_train_norm, y_train)

selector = SelectFromModel(initial_rf, threshold='mean', prefit=True)
X_train_selected = selector.transform(X_train_norm)
X_val_selected = selector.transform(X_val_norm)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [8, 10, 12],
    'min_samples_split': [2, 4],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(class_weight='balanced', random_state=0),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_selected, y_train)
rf_model = grid_search.best_estimator_

print("Best parameters found by GridSearchCV:", grid_search.best_params_)
print("Random Forest model trained on selected features.")

train_preds = rf_model.predict(X_train_selected)
val_preds = rf_model.predict(X_val_selected)

print(f"Train Accuracy: {accuracy_score(y_train, train_preds) * 100:.2f}%")
print(f"Validation Accuracy: {accuracy_score(y_val, val_preds) * 100:.2f}%")

test_data = pd.read_csv('./Dataset/wine_data_test.csv')
X_test = test_data.drop(columns=["quality"])
y_test = test_data["quality"]
X_test_norm = normalizer.transform(X_test)
X_test_selected = selector.transform(X_test_norm)

test_preds = rf_model.predict(X_test_selected)
print(f"Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.2f}%")

print("\nConfusion Matrix - Train:\n", confusion_matrix(y_train, train_preds))
print("\nConfusion Matrix - Validation:\n", confusion_matrix(y_val, val_preds))
print("\nConfusion Matrix - Test:\n", confusion_matrix(y_test, test_preds))

X_full_scaled = normalizer.fit_transform(features)
X_full_selected = selector.transform(X_full_scaled)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
cv_scores = cross_val_score(rf_model, X_full_selected, target, cv=kfold, scoring='accuracy')

print("\n10-Fold Cross-Validation Accuracies:")
for idx, acc in enumerate(cv_scores, start=1):
    print(f"  Fold {idx}: {acc * 100:.2f}%")
print(f"Mean Accuracy across folds: {cv_scores.mean() * 100:.2f}%")

print(f"\nF1 Score (Train): {f1_score(y_train, train_preds):.4f}")
print(f"F1 Score (Validation): {f1_score(y_val, val_preds):.4f}")
print(f"F1 Score (Test): {f1_score(y_test, test_preds):.4f}")

print("\nClassification Report (Test Set):")
print(classification_report(y_test, test_preds))

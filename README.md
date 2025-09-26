# Wine Quality Classification with Random Forest

## 📌 Project Overview

This project implements a machine learning pipeline for predicting wine
quality using a **Random Forest Classifier**.\
The dataset is preprocessed, normalized, and optimized with feature
selection and hyperparameter tuning.\
Model performance is evaluated on training, validation, and test sets
with additional k-fold cross-validation.

------------------------------------------------------------------------

## ⚙️ Features

-   Data loading from CSV files\
-   Train-validation split with stratification\
-   Feature scaling using StandardScaler\
-   Random Forest Classifier with hyperparameter tuning (GridSearchCV)\
-   Feature selection using SelectFromModel\
-   Model evaluation with accuracy, F1 score, confusion matrix, and
    classification report\
-   10-Fold Cross-Validation for robustness

------------------------------------------------------------------------

## 📂 Dataset

Place your dataset files in the `./Dataset/` directory: -
`wine_data.csv` → training dataset\
- `wine_data_test.csv` → testing dataset

Ensure the dataset contains a target column named `quality`.

------------------------------------------------------------------------

## 🚀 How to Run

1.  Clone or download this repository.\

2.  Ensure Python 3.8+ is installed.\

3.  Install dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Place the dataset files in the `./Dataset/` directory.\

5.  Run the Python script:

    ``` bash
    python wine_quality_classifier.py
    ```

6.  Check the console output for accuracy scores, confusion matrices,
    and reports.

------------------------------------------------------------------------

## 📦 Dependencies

The following Python libraries are required: - pandas\
- numpy\
- scikit-learn

(ReportLab is only needed for generating documentation.)

------------------------------------------------------------------------

## 📝 Notes

-   You can adjust the parameter grid in the script to explore different
    hyperparameter settings.\
-   The feature selection threshold can also be modified depending on
    dataset size and complexity.

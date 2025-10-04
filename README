# 🏡 Housing Price Regression with Scikit-Learn

This project demonstrates a complete machine learning workflow for predicting housing prices using various regression models. It includes data preprocessing, visualization, model evaluation, hyperparameter tuning, and ensemble learning—all built with reproducible pipelines.

## 📁 Dataset

- **File**: `housing.csv`
- **Features**: 13 predictors including crime rate, number of rooms, and tax rate.
- **Target**: `MEDV` (Median value of owner-occupied homes)

## 📦 Libraries Used

- `scikit-learn`: modeling, pipelines, cross-validation
- `pandas`: data loading and manipulation
- `matplotlib`: visualization
- `numpy`: numerical operations

## 🧪 Workflow Overview

### 1. Data Preparation
- Load dataset and assign column names
- Convert all values to numeric
- Drop rows with all missing values
- Split into training and test sets (80/20)

### 2. Data Exploration
- Summary statistics and correlation matrix
- Histograms, density plots, scatter matrix
- Heatmap of feature correlations

### 3. Baseline Models
Evaluate six regression models using 10-fold cross-validation:
- Linear Regression
- Lasso
- ElasticNet
- K-Nearest Neighbors
- Decision Tree
- Support Vector Regression

### 4. Scaled Pipelines
Wrap models in `Pipeline` with `StandardScaler`:
- Scaled versions of all baseline models
- Evaluate with cross-validation

### 5. Hyperparameter Tuning
Use `GridSearchCV` to optimize `n_neighbors` for KNN:
```python
param_grid = {'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]}


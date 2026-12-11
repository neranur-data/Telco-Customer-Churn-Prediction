# Telco Customer Churn Prediction

## Project Overview

This end-to-end machine learning project predicts customer churn in the telecommunications industry. The objective is to identify customers at risk of leaving and provide actionable insights to support customer retention strategies.

## Dataset

- 7,043 customer records
- 21 original variables
- Target variable: Churn (Yes/No)
- Problem type: Binary Classification

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Numerical and categorical variable analysis
- Missing value detection and treatment
- Outlier detection using the IQR method
- Customer churn analysis

### 2. Feature Engineering
- Customer tenure segmentation
- Additional service count
- One-hot encoding
- Numerical feature standardization
- Pipeline-based preprocessing

### 3. Machine Learning Models
- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine

### 4. Model Optimization
- Stratified train-test split (80/20)
- Five-fold cross-validation
- Selection of the four best-performing models
- Hyperparameter optimization using GridSearchCV
- Final evaluation on held-out test data

## Model Performance

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 79.56% | 63.96% | 52.67% | 57.77% | 84.12% |
| Gradient Boosting | 79.91% | 65.85% | 50.53% | 57.19% | 84.52% |
| SVM | 79.28% | 65.30% | 46.79% | 54.52% | 80.36% |
| Random Forest | 80.13% | 65.88% | 52.14% | 58.21% | 84.25% |

Random Forest achieved the highest test accuracy and F1-score, while Gradient Boosting achieved the highest ROC-AUC. Logistic Regression achieved the highest cross-validation accuracy and test recall.

## Key Business Insights

- Month-to-month customers had a churn rate of 42.71%, compared with 2.83% for customers with two-year contracts.
- Customers without technical support showed higher churn rates.
- Among customers using at least one additional internet service, churn generally decreased as the number of services increased.
- Customers using all six additional services had a churn rate of only 5.28%.

These findings highlight potential opportunities for targeted customer retention strategies. The observed relationships do not establish causation.

## Business Applications

- Customer retention
- CRM analytics
- Customer segmentation
- Predictive analytics
- Data-driven decision-making

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Pipeline
- GridSearchCV

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

Place the dataset in the `datasets` directory as `Telco-Customer-Churn.csv`.

Run the Python script:

```bash
python telco_churn_prediction.py
```

## Limitations

Although the models achieved approximately 80% accuracy, recall remained moderate. Future improvements could include classification threshold optimization and class imbalance handling.

## Acknowledgments

Developed as part of the Miuul Machine Learning coursework and adapted into an end-to-end portfolio project.

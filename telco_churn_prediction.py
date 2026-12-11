"""Telco customer churn: exploratory analysis, feature engineering and modeling."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

DATA_PATH = Path(__file__).resolve().parent / 'datasets' / 'Telco-Customer-Churn.csv'
SEED = 42
NUM_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']
SERVICES = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']


def main():
    # 1. Exploratory data analysis and data quality
    df = pd.read_csv(DATA_PATH)
    print('Dataset shape:', df.shape)
    print(df.head().to_string())
    print(df.dtypes)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    print('Missing charges before cleaning:')
    print(df.loc[df['TotalCharges'].isna(), ['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges']])
    # Assume new customers with no completed month have no accumulated charges.
    df.loc[(df['tenure'] == 0) & df['TotalCharges'].isna(), 'TotalCharges'] = 0
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    print('Missing values:', df.isna().sum().to_string())
    if df.isna().any().any():
        raise ValueError('Unexpected missing values require investigation.')
    cat_cols = [c for c in df.columns if c not in NUM_COLS + ['customerID', 'Churn']]
    print('Numerical:', NUM_COLS, '\nCategorical:', cat_cols)
    print(df[NUM_COLS].describe().T)
    for col in cat_cols:
        print('\n', col)
        print(pd.DataFrame({'count': df[col].value_counts(), 'percent': df[col].value_counts(normalize=True)*100, 'churn_percent': df.groupby(col)['Churn'].mean()*100}))
    for col in NUM_COLS:
        q1, q3 = df[col].quantile([.25, .75])
        iqr = q3 - q1
        print(col, 'IQR outliers:', ((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum())
    # 2. Feature engineering: fixed tenure bands and additional service count
    df['TenureGroup'] = pd.cut(df['tenure'], [-1, 12, 24, 48, 72], labels=['0-12', '13-24', '25-48', '49-72'])
    df['TotalServices'] = (df[SERVICES] == 'Yes').sum(axis=1)
    for col in ['TenureGroup', 'TotalServices']:
        print(df[col].value_counts())
        print(df.groupby(col, observed=True)['Churn'].mean()*100)
    X = df.drop(columns=['customerID', 'Churn'])
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    print('Train/test:', X_train.shape, X_test.shape)
    print('Majority-class test baseline:', y_test.value_counts(normalize=True).max())
    # Learn encoding and scaling only from training folds.
    preprocessor = ColumnTransformer([
        ('scaler', StandardScaler(), NUM_COLS + ['TotalServices']),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'), [c for c in cat_cols if c != 'SeniorCitizen'] + ['TenureGroup'])
    ], remainder='passthrough', sparse_threshold=0)
    models = {
        'LR': LogisticRegression(max_iter=1000), 'KNN': KNeighborsClassifier(),
        'CART': DecisionTreeClassifier(random_state=SEED), 'RF': RandomForestClassifier(random_state=SEED),
        'GBM': GradientBoostingClassifier(random_state=SEED), 'SVM': SVC()
    }
    grids = {
        'LR': {'model__C': [.01, .1, 1, 10, 100]},
        'GBM': {'model__learning_rate': [.01, .1], 'model__n_estimators': [100, 200], 'model__max_depth': [2, 3]},
        'SVM': {'model__C': [.1, 1, 10], 'model__gamma': ['scale', 'auto']},
        'RF': {'model__n_estimators': [100, 200], 'model__max_depth': [5, 10, None], 'model__min_samples_split': [2, 5]},
        'KNN': {'model__n_neighbors': [3, 5, 9]},
        'CART': {'model__max_depth': [3, 5, 10, None]}
    }
    cv = StratifiedKFold(n_splits=5)
    def make_pipeline(name):
        return Pipeline([('preprocessing', preprocessor), ('model', models[name])])
    # 3. Compare six classifiers using training data only.
    scores = {name: cross_val_score(make_pipeline(name), X_train, y_train, cv=cv, scoring='accuracy').mean() for name in models}
    print('\nBaseline CV accuracy:', scores)
    top_four = sorted(scores, key=scores.get, reverse=True)[:4]
    searches = {}
    for name in top_four:
        search = GridSearchCV(make_pipeline(name), grids[name], cv=cv, scoring='accuracy', n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        searches[name] = search
        print(name, search.best_params_, 'CV accuracy:', search.best_score_)
    winner = max(searches, key=lambda name: searches[name].best_score_)
    print('Selected by training CV:', winner)
    # 4. Report held-out test metrics; do not tune on the test set.
    rows = []
    for name, search in searches.items():
        model = search.best_estimator_
        pred = model.predict(X_test)
        score = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        rows.append({'Model': name, 'Baseline CV': scores[name], 'Tuned CV': search.best_score_, 'Accuracy': accuracy_score(y_test, pred), 'Precision': precision_score(y_test, pred, zero_division=0), 'Recall': recall_score(y_test, pred, zero_division=0), 'F1': f1_score(y_test, pred, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, score)})
    print('\nFinal test results:\n', pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()

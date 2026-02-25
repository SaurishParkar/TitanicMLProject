# Titanic ML Project - Internship Ready
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1️⃣ Load dataset
df = pd.read_csv("train.csv")

# Make all column names lowercase
df.columns = df.columns.str.lower()

# 2️⃣ Drop unnecessary columns
df.drop(["name", "ticket", "cabin"], axis=1, inplace=True)

# 3️⃣ Handle missing values
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# 4️⃣ Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# 5️⃣ Define features and target
X = df.drop("survived", axis=1)
y = df["survived"]

# 6️⃣ Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7️⃣ Train models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

# Decision Tree
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# 8️⃣ Evaluate models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_model(name, y_true, y_pred):
    print(f"\n{name} Results:")
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall:", round(recall_score(y_true, y_pred), 4))
    print("F1 Score:", round(f1_score(y_true, y_pred), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

evaluate_model("Logistic Regression", y_test, log_pred)
evaluate_model("Decision Tree", y_test, dt_pred)
evaluate_model("Random Forest", y_test, rf_pred)

# 9️⃣ Cross-validation for Random Forest
from sklearn.model_selection import cross_val_score
rf_cv = cross_val_score(rf_model, X, y, cv=5)
print("\nRandom Forest 5-Fold CV Scores:", rf_cv)
print("Mean CV Score:", round(rf_cv.mean(), 4))

# 🔹 Feature importance for Random Forest
feature_importance = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nRandom Forest Feature Importance:\n", feature_importance)

# Optional: plot feature importance
feature_importance.plot(kind="bar", figsize=(10,5), title="Feature Importance")
plt.show()
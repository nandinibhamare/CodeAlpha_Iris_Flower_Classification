# IRIS FLOWER CLASSIFICATION PROJECT

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

flower_df = pd.read_csv("Iris.csv")

print("\nDataset Preview:\n")
print(flower_df.head())


# DATA UNDERSTANDING
print("\nDataset Shape :", flower_df.shape)

print("\nMissing Values :\n")
print(flower_df.isnull().sum())

print("\nStatistical Summary :\n")
print(flower_df.describe())


# DATA VISUALIZATION

sns.pairplot(flower_df, hue='Species')
plt.suptitle("Iris Flower Relationship Graph", y=1.02)
plt.show()

# Heatmap
plt.figure(figsize=(8, 5))

sns.heatmap(
    flower_df.drop(['Species', 'Id'], axis=1).corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")
plt.show()

#  SPLIT INPUT AND OUTPUT

X = flower_df.drop(['Species', 'Id'], axis=1)
y = flower_df['Species']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#  MODEL BUILDING

iris_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42
)

# Train Model
iris_model.fit(X_train_scaled, y_train)

# PREDICTION

predicted_species = iris_model.predict(X_test_scaled)

# MODEL EVALUATION

model_accuracy = accuracy_score(y_test, predicted_species)

print("\nModel Accuracy :", round(model_accuracy * 100, 2), "%")

print("\nClassification Report :\n")
print(classification_report(y_test, predicted_species))


#confusion matrix
conf_matrix = confusion_matrix(y_test, predicted_species)

plt.figure(figsize=(6, 4))

sns.heatmap(
    conf_matrix,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['setosa', 'versicolor', 'virginica'],
    yticklabels=['setosa', 'versicolor', 'virginica']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

#SAMPLE PREDICTION

sample_flower = [[5.1, 3.5, 1.4, 0.2]]

sample_scaled = scaler.transform(sample_flower)

prediction = iris_model.predict(sample_scaled)

print("\nPredicted Flower Species :", prediction[0])

# FEATURE IMPORTANCE

importance_values = iris_model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance_values
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance :\n")
print(importance_df)

# Bar Plot
plt.figure(figsize=(8, 5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

plt.title("Important Features for Prediction")
plt.show()

print("\nProject Executed Successfully")
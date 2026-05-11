# Student Exam Results Prediction using Machine Learning
# Linear Regression Algorithm

# Importing Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------------
# STEP 1: LOAD DATASET
# -----------------------------------------

# Load dataset
data = pd.read_csv("student_data.csv")

# Display first 5 rows
print("First 5 Rows of Dataset:")
print(data.head())

# -----------------------------------------
# STEP 2: DATASET INFORMATION
# -----------------------------------------

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

# -----------------------------------------
# STEP 3: SELECT INPUT AND OUTPUT VARIABLES
# -----------------------------------------

# Input Features
X = data[['attendance', 'study_hours', 'internal_marks']]

# Output Variable
y = data['final_marks']

# -----------------------------------------
# STEP 4: SPLIT DATA INTO TRAINING & TESTING
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------------
# STEP 5: CREATE AND TRAIN MODEL
# -----------------------------------------

model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed")

# -----------------------------------------
# STEP 6: PREDICTION
# -----------------------------------------

y_pred = model.predict(X_test)

print("\nPredicted Marks:")
print(y_pred)

# -----------------------------------------
# STEP 7: MODEL EVALUATION
# -----------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------")
print("Mean Absolute Error :", mae)
print("Mean Squared Error  :", mse)
print("R2 Score            :", r2)

# -----------------------------------------
# STEP 8: COMPARISON TABLE
# -----------------------------------------

results = pd.DataFrame({
    'Actual Marks': y_test,
    'Predicted Marks': y_pred
})

print("\nActual vs Predicted Marks")
print(results.head())

# -----------------------------------------
# STEP 9: GRAPH - ACTUAL VS PREDICTED
# -----------------------------------------

plt.figure(figsize=(8,5))

plt.plot(
    y_test.values,
    label='Actual Marks',
    marker='o'
)

plt.plot(
    y_pred,
    label='Predicted Marks',
    marker='x'
)

plt.title("Actual vs Predicted Student Marks")
plt.xlabel("Student Index")
plt.ylabel("Marks")
plt.legend()

plt.show()

# -----------------------------------------
# STEP 10: SCATTER GRAPH
# -----------------------------------------

plt.figure(figsize=(6,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Scatter Plot")

plt.show()

# -----------------------------------------
# STEP 11: SAMPLE PREDICTION
# -----------------------------------------

# Example:
# attendance = 90
# study_hours = 4
# internal_marks = 42

sample_input = np.array([[90, 4, 42]])

prediction = model.predict(sample_input)

print("\nSample Student Prediction")
print("--------------------------")
print("Predicted Final Marks:", prediction[0])
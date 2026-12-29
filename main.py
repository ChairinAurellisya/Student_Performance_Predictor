import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 2. LOAD DATASET

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student.csv"

df = pd.read_csv(DATA_PATH)

print("===== ORIGINAL DATASET =====")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)


# 3. DATA PREPROCESSING

selected_columns = [
    "Hours_Studied",
    "Attendance",
    "Motivation_Level",
    "Sleep_Hours",
    "Exam_Score"
]

df = df[selected_columns]

# Check missing values
print("\n===== MISSING VALUES BEFORE CLEANING =====")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Convert categorical data into numerical data
df = pd.get_dummies(
    df,
    columns=["Motivation_Level"],
    drop_first=True,
    dtype=int
)

print("\n===== CLEANED DATASET =====")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)


# 4. EXPLORATORY DATA ANALYSIS (EDA)

# A. Correlation Heatmap

plt.figure(figsize=(8, 6))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# B. Study Hours vs Exam Score

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Hours_Studied"],
    df["Exam_Score"]
)

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")

plt.tight_layout()
plt.show()


# C. Attendance vs Exam Score

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Attendance"],
    df["Exam_Score"]
)

plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.title("Attendance vs Exam Score")

plt.tight_layout()
plt.show()


# 5. MACHINE LEARNING - LINEAR REGRESSION

# Separate Features and Target

X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]


# Split Dataset (80% Training, 20% Testing)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===== DATASET SPLIT =====")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# Create Linear Regression Model

model = LinearRegression()


# Train Model

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# 6. MAKE PREDICTIONS

y_pred = model.predict(X_test)


# 7. MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R2 Score: {r2:.3f}")


# 8. SAVE TRAINED MODEL

MODEL_PATH = BASE_DIR / "student_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\n===== MODEL SAVING =====")
print("Model successfully saved!")
print("Model Location:", MODEL_PATH)


# 9. DATASET STATISTICS

print("\n===== DATASET STATISTICS =====")
print(df.describe())

print("\n===== PROGRAM COMPLETED =====")

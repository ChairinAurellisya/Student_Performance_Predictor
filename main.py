import joblib
import pandas as pd
from pathlib import Path

# 1. Load Dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student.csv"

df = pd.read_csv(DATA_PATH)

# 2. Select Required Columns
selected_columns = [
    "Hours_Studied",
    "Attendance",
    "Motivation_Level",
    "Sleep_Hours",
    "Exam_Score"
]

df = df[selected_columns]

# 3. Check Missing Values
print("Missing Values Before Cleaning:")
print(df.isnull().sum())

# 4. Remove Missing Data
df = df.dropna()

# 5. Convert Categorical Data
df = pd.get_dummies(
    df,
    columns=["Motivation_Level"],
    drop_first=True,
    dtype=int
)

# 6. Display Cleaned Dataset
print("\nCleaned Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)



import matplotlib.pyplot as plt
import seaborn as sns

# 1. Correlation Heatmap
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


# 2. Study Hours vs Exam Score
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Hours_Studied"],
    df["Exam_Score"]
)

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")

plt.tight_layout()


# 3. Attendance vs Exam Score
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Attendance"],
    df["Exam_Score"]
)

plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.title("Attendance vs Exam Score")

plt.tight_layout()


# Display All Figures
plt.show()


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Separate Features and Target
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Create Linear Regression Model
model = LinearRegression()

# 4. Train Model
model.fit(X_train, y_train)

# 5. Make Predictions
y_pred = model.predict(X_test)

# 6. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Separate Features and Target
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 3. Create Linear Regression Model
model = LinearRegression()

# 4. Train Model
model.fit(X_train, y_train)

# 5. Make Predictions
y_pred = model.predict(X_test)

# 6. Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)


# =================================
# MACHINE LEARNING - LINEAR REGRESSION
# =================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Separate Features and Target
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# 2. Split Dataset (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Create Model
model = LinearRegression()

# 4. Train Model
model.fit(X_train, y_train)

# 5. Make Prediction
y_pred = model.predict(X_test)

# 6. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Save trained model
joblib.dump(model, BASE_DIR / "student_model.pkl")

print("\nModel successfully saved!")

print("\n===== DATA RANGE =====")
print(df.describe())
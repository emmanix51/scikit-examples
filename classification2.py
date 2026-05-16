# =========================================
# CHILD MORTALITY CLASSIFICATION (FINAL)
# =========================================

# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Load dataset
df = pd.read_csv("../child-mortality.csv")

# Step 3: Check data
print(df.head())

# Step 4: Create categories
def categorize(rate):
    if rate < 10:
        return "Low"
    elif rate < 20:
        return "Medium"
    else:
        return "High"

df["Mortality_Level"] = df["Under-five_mortality_rate"].apply(categorize)

# Step 5: Features and labels
X = df[["Year", "Under-five_mortality_rate"]]
y = df["Mortality_Level"]

# Step 6: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 8: Predict
y_pred = model.predict(X_test)

# Step 9: Evaluate
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Step 10: Show predictions
results = X_test.copy()
results["Actual"] = y_test.values
results["Predicted"] = y_pred

print("\nSample Predictions:\n")
print(results.head(10))

# Step 11: Try your own input
print("\n--- Try Your Own Input ---")

year = int(input("Enter Year: "))
rate = float(input("Enter Under-5 Mortality Rate: "))

sample = [[year, rate]]
prediction = model.predict(sample)

print("Predicted Mortality Level:", prediction[0])
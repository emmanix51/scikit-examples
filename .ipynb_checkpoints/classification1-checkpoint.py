import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("students.csv")

# Features (input variables)
X = data.drop(columns=["student_id", "final_grade"])

# Target (output label)
y = data["final_grade"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("Predictions:", y_pred)
print("Actual:", list(y_test))

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


print("\n--- Try Your Own Input ---")

print("\n--- Try Your Own Input ---")

math_score = float(input("Math Score: "))
reading_score = float(input("Reading Score: "))
writing_score = float(input("Writing Score: "))
attendance_rate = float(input("Attendance Rate: "))
study_hours = float(input("Study Hours Per Week: "))
homework_completion = float(input("Homework Completion (%): "))
participation = float(input("Participation (1-10): "))
sleep_hours = float(input("Sleep Hours: "))

sample = [[
    math_score,
    reading_score,
    writing_score,
    attendance_rate,
    study_hours,
    homework_completion,
    participation,
    sleep_hours
]]

prediction = model.predict(sample)

print("Predicted Final Grade:", prediction[0])

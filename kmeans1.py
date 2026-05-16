import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("students.csv")


X = df[[
    "math_score",
    "reading_score",
    "writing_score",
    "attendance_rate",
    "study_hours_per_week"
]]

print(X)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled)


model = KMeans(n_clusters=3, random_state=42)
df["cluster"] = model.fit_predict(X_scaled)


# visualiez
plt.figure(figsize=(8,6))

plt.scatter(
    df["math_score"],
    df["reading_score"],
    c=df["cluster"],
    cmap="viridis",
    s=60
)

plt.xlabel("Math Score")
plt.ylabel("Reading Score")
plt.title("Student Clusters (KMeans)")

plt.show()
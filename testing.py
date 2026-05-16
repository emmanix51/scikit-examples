import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib


# -------------------------
# 1. Load and clean data
# -------------------------
df = pd.read_csv("../tennis_data.csv")

df = df[['winner_rank', 'loser_rank',
         'winner_age', 'loser_age',
         'winner_ht', 'loser_ht']].dropna()

# -------------------------
# 2. Create features
# -------------------------
df['rank_diff'] = df['loser_rank'] - df['winner_rank']
df['age_diff'] = df['winner_age'] - df['loser_age']
df['height_diff'] = df['winner_ht'] - df['loser_ht']

# -------------------------
# 3. Create target
# -------------------------
# 1 = better-ranked player won
df['target'] = (df['winner_rank'] < df['loser_rank']).astype(int)

# -------------------------
# 4. Select X and y
# -------------------------
X = df[['rank_diff', 'age_diff', 'height_diff']]
y = df['target']

# -------------------------
# 5. Train/test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 6. Train model
# -------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------
# 7. Evaluate
# -------------------------
print("Accuracy:", model.score(X_test, y_test))

# -------------------------
# 8. Save Model for later use
# -------------------------
joblib.dump(model, "tennis_model.pkl")
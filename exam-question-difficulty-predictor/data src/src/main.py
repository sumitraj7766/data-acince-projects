import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("data/questions.csv")

print("\nDataset Loaded Successfully\n")
print(df.head())

# -----------------------------
# 2. EDA GRAPHS (Previous Data)
# -----------------------------

# Time Taken vs Difficulty
plt.figure()
sns.boxplot(x="Difficulty_Label", y="Time_Taken", data=df)
plt.title("Time Taken vs Difficulty Level")
plt.xlabel("Difficulty")
plt.ylabel("Time Taken (seconds)")
plt.show()

# Average Score vs Difficulty
plt.figure()
sns.boxplot(x="Difficulty_Label", y="Average_Score", data=df)
plt.title("Average Score vs Difficulty Level")
plt.xlabel("Difficulty")
plt.ylabel("Average Score")
plt.show()

# Attempt Rate vs Difficulty
plt.figure()
sns.boxplot(x="Difficulty_Label", y="Attempt_Rate", data=df)
plt.title("Attempt Rate vs Difficulty Level")
plt.xlabel("Difficulty")
plt.ylabel("Attempt Rate")
plt.show()

# -----------------------------
# 3. NLP Feature Extraction
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X_text = vectorizer.fit_transform(df["Question_Text"])

# Numerical features
X_numeric = df[["Average_Score", "Attempt_Rate", "Time_Taken"]]

# Combine text + numeric features
X = hstack([X_text, X_numeric])
y = df["Difficulty_Label"]

# -----------------------------
# 4. Train ML Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", accuracy)

# -----------------------------
# 5. Predict New Question
# -----------------------------
new_question = ["Explain Faraday’s Law of Electromagnetic Induction"]
new_text = vectorizer.transform(new_question)

# avg_score, attempt_rate, time_taken
new_numeric = [[4.0, 0.48, 210]]

new_input = hstack([new_text, new_numeric])

prediction = model.predict(new_input)[0]
print("\nPredicted Difficulty:", prediction)

# -----------------------------
# 6. Graph: New Question vs Previous Data
# -----------------------------
plt.figure()
sns.scatterplot(
    x=df["Time_Taken"],
    y=df["Average_Score"],
    hue=df["Difficulty_Label"],
    s=100
)

# New question point
plt.scatter(
    210, 4.0,
    color="black",
    s=200,
    marker="X",
    label="New Question"
)

plt.xlabel("Time Taken (seconds)")
plt.ylabel("Average Score")
plt.title("New Question Position Compared to Previous Questions")
plt.legend()
plt.show()

print("\nExplanation:")
print(
    "The new question falls in the region where previous HARD questions lie "
    "(high time taken, low average score), hence it is predicted as:",
    prediction
)

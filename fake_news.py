
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Load dataset
data = pd.read_csv("news_dataset.csv")

# Step 2: Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["text"])

# Step 3: Set target labels
y = data["label"]

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 5: Train machine learning model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 6: Check accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Model Accuracy:", accuracy)

# Step 7: Take news from user
news = input("\nEnter news text: ")

# Step 8: Predict news
news_vector = vectorizer.transform([news])
result = model.predict(news_vector)

print("\nPrediction:", result[0], "NEWS")


import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset
df = pd.read_csv(
    "spam_dataset.csv",
    sep="\t",
    header=None,
    names=["Category", "Message"]
)

# Convert labels into numbers
df["Category"] = df["Category"].map({
    "ham": 0,
    "spam": 1
})

# Check dataset
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCategory Distribution:")
print(df["Category"].value_counts())

# Separate input and output
X = df["Message"]
y = df["Category"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTraining feature shape:", X_train_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)


from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create the model
model = MultinomialNB()

# Train the model
model.fit(X_train_tfidf, y_train)

# Predict test messages
y_pred = model.predict(X_test_tfidf)

# Evaluate the model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Test with a new message
print("\n--- Spam Message Detector ---")

message = input("Enter a message: ")

# Convert message into TF-IDF features
message_tfidf = vectorizer.transform([message])

# Predict
prediction = model.predict(message_tfidf)

if prediction[0] == 1:
    print("Result: SPAM MESSAGE")
else:
    print("Result: NOT SPAM (HAM)")
# Save trained model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

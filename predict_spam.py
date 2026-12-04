
import joblib

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("===== Spam Message Detector =====")

while True:
    message = input("\nEnter a message (or type 'exit' to stop): ")

    if message.lower() == "exit":
        print("Thank you for using Spam Detector!")
        break

    # Convert message into numerical features
    message_tfidf = vectorizer.transform([message])

    # Predict message
    prediction = model.predict(message_tfidf)

    if prediction[0] == 1:
        print("Result: SPAM MESSAGE")
    else:
        print("Result: NOT SPAM (HAM)")

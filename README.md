# Email & SMS Spam Detection System

## Project Overview
The Email & SMS Spam Detection System is a beginner-friendly machine learning project that classifies text messages as **Spam** or **Not Spam (Ham)**.

It uses Natural Language Processing (NLP), TF-IDF vectorization, and the Multinomial Naive Bayes algorithm to identify suspicious messages.

**Note:** The model is trained on the SMS Spam Collection dataset. It demonstrates spam detection on SMS text and is not yet trained on a dedicated email dataset.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Joblib
- VS Code

## Dataset
- Source: UCI Machine Learning Repository – SMS Spam Collection
- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747

## Machine Learning Workflow
1. Load the dataset.
2. Check and prepare the data.
3. Convert labels into numerical values.
4. Split data into training and testing sets.
5. Convert text into numerical features using TF-IDF.
6. Train a Multinomial Naive Bayes classifier.
7. Evaluate model performance.
8. Save the trained model and vectorizer.
9. Predict new messages.

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.04% |
| Spam Precision | 100% |
| Spam Recall | 78% |
| Spam F1-score | 88% |

## Project Files
- `spam_detection.py` – Data preparation, model training, and evaluation.
- `predict_spam.py` – Interactive spam prediction.
- `spam_dataset.csv` – SMS dataset.
- `spam_model.pkl` – Saved trained model.
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.
- `requirements.txt` – Required Python libraries.
- `.gitignore` – Files excluded from Git.

## How to Run

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the prediction program
```bash
python predict_spam.py
```

### 4. Enter a message
Type any message to check whether it is Spam or Not Spam. Type `exit` to stop.

## Future Improvements
- Train using a dedicated email dataset.
- Experiment with additional classification algorithms.
- Improve spam recall.
- Develop a simple graphical user interface.

## Author
Neha Siva
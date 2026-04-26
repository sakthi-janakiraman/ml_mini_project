import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("emails.csv")

# Display first rows
print(df.head())

# Check column names
print(df.columns)

# Rename columns if needed (EDIT based on your dataset)
# Example:
# df = df.rename(columns={'text': 'message', 'spam': 'label'})

# Convert labels (if not numeric)
# Example: 'spam' -> 1, 'ham' -> 0
if df['label'].dtype == 'object':
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})

# Text preprocessing
import re
import string

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['message'] = df['message'].apply(clean_text)

# Feature extraction (TF-IDF)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

# Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Diagnostic: Show top predictive words for each class
feature_names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]
top_spam_words = sorted(zip(feature_names, coefs), key=lambda x: x[1], reverse=True)[:10]
top_ham_words = sorted(zip(feature_names, coefs), key=lambda x: x[1])[:10]

print("\nTop 10 words indicating SPAM:")
for word, weight in top_spam_words:
    print(f"  {word}: {weight:.3f}")

print("\nTop 10 words indicating HAM:")
for word, weight in top_ham_words:
    print(f"  {word}: {weight:.3f}")

# Predictions
y_pred = model.predict(X_test)
y_train_pred = model.predict(X_train)

# Evaluation
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_pred)

print("\nTraining Accuracy:", train_accuracy)
print("\nTest Accuracy:", test_accuracy)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualization of Accuracy Comparison
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. Accuracy comparison bar chart
accuracies = [train_accuracy, test_accuracy]
labels = ['Training', 'Test']
colors = ['skyblue', 'lightcoral']
bars = axes[0].bar(labels, accuracies, color=colors)
axes[0].set_ylim(0, 1)
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Accuracy Comparison')
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{acc:.3f}', ha='center', va='bottom')

# 2. Confusion Matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")

# 3. Per-class metrics bar chart
report = classification_report(y_test, y_pred, output_dict=True)
metrics = ['precision', 'recall', 'f1-score']
ham_metrics = [report['0'][m] for m in metrics]
spam_metrics = [report['1'][m] for m in metrics]
x = np.arange(len(metrics))
width = 0.35
axes[2].bar(x - width/2, ham_metrics, width, label='Ham (0)', color='lightgreen')
axes[2].bar(x + width/2, spam_metrics, width, label='Spam (1)', color='lightcoral')
axes[2].set_xlabel('Metrics')
axes[2].set_ylabel('Score')
axes[2].set_title('Per-Class Performance Metrics')
axes[2].set_xticks(x)
axes[2].set_xticklabels(metrics)
axes[2].legend()
axes[2].set_ylim(0, 1)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=150, bbox_inches='tight')
print("\nPerformance graphs saved as 'model_performance.png'")
# plt.show()  # Disabled in headless environment

# Interactive prediction function
def predict_spam(text):
    """Predict if a given text is spam or ham."""
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]
    probability = model.predict_proba(vectorized_text)[0]
    label = "SPAM" if prediction == 1 else "HAM"
    confidence = max(probability) * 100
    return label, confidence

# Interactive mode
if __name__ == "__main__":
    print("\n" + "="*50)
    print("SPAM CHECKER - Enter text to classify (type 'quit' to exit)")
    print("="*50)
    
    while True:
        user_input = input("\nEnter message: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        if user_input:
            label, confidence = predict_spam(user_input)
            print(f"Prediction: {label} (Confidence: {confidence:.1f}%)")

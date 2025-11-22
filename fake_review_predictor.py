import re
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load tokenizer and model
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

model = load_model('simple_lstm_model.h5')

max_len = 200  # must match your training max_len

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def predict_review_sentiment(review_text):
    cleaned = clean_text(review_text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=max_len)
    prob = model.predict(padded)[0][0]
    label = int(prob > 0.5)
    print(f"\nReview: {review_text}")
    print(f"Cleaned: {cleaned}")
    print(f"Predicted Probability: {prob:.4f}")
    print("Prediction: ✅ Real Review" if label == 1 else "Prediction: ❌ Fake Review")

if __name__ == "__main__":
    print("Fake Review Detector (type 'exit' to quit)")
    while True:
        review = input("\nEnter a review: ")
        if review.strip().lower() == 'exit':
            print("Exiting...")
            break
        predict_review_sentiment(review)

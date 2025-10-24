from flask import Flask, render_template, request, jsonify
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load(r"C:\Projects\EmotionApp\emotion_model.pkl")
vectorizer = joblib.load(r"C:\Projects\EmotionApp\tfidf_vectorizer.pkl")


# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Predict route
@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Transform text and predict
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]

    return jsonify({"emotion": prediction})

# Run the app
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

from flask import Flask, render_template, request
import whisper
from transformers import pipeline
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = whisper.load_model("base")
sentiment = pipeline("sentiment-analysis")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():

    audio = request.files["audio"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], audio.filename)
    audio.save(filepath)

    result = model.transcribe(filepath)
    text = result["text"]

    sentiment_result = sentiment(text)

    return render_template(
        "index.html",
        transcription=text,
        sentiment=sentiment_result
    )

if __name__ == "__main__":
    app.run(debug=True)
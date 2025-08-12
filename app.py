# app.py

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sentiment_analysis_ml import predict_sentiment
# Load the trained model
model_path = 'model_pickle'
with open(model_path, 'rb') as file:
    model_pickle_rest = pickle.load(file)
app = Flask(__name__)

test_sentence="We are welcoming the new era of technology"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
#def predict(test_sentence,model_pickle_rest):
def submit():
    test_sentence = request.form['user_input']
    prediction=predict_sentiment(test_sentence,model_pickle_rest)
    return render_template('index.html', prediction_text='Prediction: {}'.format(prediction))
if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("kmeans.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['data']
    X = np.array(data)
    labels = model.predict(X)
    return jsonify({"cluster": labels.tolist()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

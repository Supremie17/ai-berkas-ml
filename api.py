from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("model_prioritas.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    fitur = [[
        data["is_lengkap"],
        data["is_darurat"],
        data["lama_tunggu_hari"],
        data["skor"]
    ]]

    prediksi = model.predict(fitur)[0]

    return jsonify({
        "lewat_sla": int(prediksi)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "ocr": "active",
        "ml": "active"
    }), 200


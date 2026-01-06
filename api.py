from flask import Flask, request, jsonify
import base64
import joblib

app = Flask(__name__)

model = joblib.load("model_prioritas.pkl")

from pdf2image import convert_from_bytes
import pytesseract

def ocr_pdf_from_base64(pdf_bytes):
    images = convert_from_bytes(pdf_bytes)
    full_text = ""

    for img in images:
        text = pytesseract.image_to_string(img, lang='ind')
        full_text += text + "\n"

    return full_text


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    pdf_base64 = data.get("file_base64")
    pdf_bytes = base64.b64decode(pdf_base64)

    ocr_text = ocr_pdf_from_base64(pdf_bytes)

    # =========================
    # RULE BASED CHECK (contoh)
    # =========================
    status = "lengkap"
    if "KTP" not in ocr_text.upper():
        status = "tidak lengkap"
        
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


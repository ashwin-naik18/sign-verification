from flask import Flask, request, render_template, jsonify
import cv2
import numpy as np
import base64

app = Flask(__name__)


def preprocess(img):
    img = cv2.resize(img, (300, 150))

    _, img = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY)

    img = 255 - img

    coords = cv2.findNonZero(img)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]

    img = cv2.resize(img, (200, 100))

    return img


def cosine_similarity(a, b):
    a = a.flatten().astype(np.float32)
    b = b.flatten().astype(np.float32)

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/verify", methods=["POST"])
def verify():
    try:
        genuine_file = request.files["genuine"]
        test_file = request.files["test"]

        
        genuine_bytes = np.frombuffer(genuine_file.read(), np.uint8)
        test_bytes = np.frombuffer(test_file.read(), np.uint8)

        img1 = cv2.imdecode(genuine_bytes, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imdecode(test_bytes, cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            return jsonify({"error": "Invalid image"}), 400

       
        sig1 = preprocess(img1)
        sig2 = preprocess(img2)

        score = cosine_similarity(sig1, sig2)

        result = "Signature Verified" if score > 0.80 else "Signature Rejected"

        # Convert processed images to base64 (for frontend display)
        _, buf1 = cv2.imencode('.png', sig1)
        _, buf2 = cv2.imencode('.png', sig2)

        img1_base64 = base64.b64encode(buf1).decode()
        img2_base64 = base64.b64encode(buf2).decode()

        return jsonify({
            "result": result,
            "score": float(score),
            "processed_genuine": "data:image/png;base64," + img1_base64,
            "processed_test": "data:image/png;base64," + img2_base64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
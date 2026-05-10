from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import requests
from io import BytesIO

app = Flask(__name__)

@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

@app.route('/analyse', methods=['POST', 'OPTIONS'])
def analyse():
    if request.method == 'OPTIONS':
        return jsonify({}), 200

    data = request.get_json()

    if not data or 'image_url' not in data:
        return jsonify({'error': 'image_url is required'}), 422

    try:
        # Download image from Cloudinary
        response = requests.get(data['image_url'], timeout=30)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))

        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Convert to numpy array
        arr = np.array(img).astype(np.float64)

        # Normalize to 0-1 range
        normalized = arr / 255.0

        # Avoid log(0)
        normalized = np.clip(normalized, 0.001, 1.0)

        # Convert to density: D = -log10(reflectance)
        density = -np.log10(normalized)

        # Luminance weighted density
        luminance = 0.299 * density[:,:,0] + 0.587 * density[:,:,1] + 0.114 * density[:,:,2]

        d_max    = float(np.percentile(luminance, 98))
        d_min    = float(np.percentile(luminance, 2))
        contrast = round(d_max - d_min, 3)
        mean     = float(np.mean(luminance))

        # Per channel averages
        channel_r = float(np.mean(density[:,:,0]))
        channel_g = float(np.mean(density[:,:,1]))
        channel_b = float(np.mean(density[:,:,2]))

        # Histogram (20 bins)
        hist, edges = np.histogram(luminance.flatten(), bins=20, range=(0, 2))
        histogram = [
            {'density': round(float(edges[i]), 3), 'count': int(hist[i])}
            for i in range(len(hist))
        ]

        return jsonify({
            'd_max':     round(d_max, 3),
            'd_min':     round(d_min, 3),
            'contrast':  contrast,
            'mean':      round(mean, 3),
            'channel_r': round(channel_r, 3),
            'channel_g': round(channel_g, 3),
            'channel_b': round(channel_b, 3),
            'histogram': histogram,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False)
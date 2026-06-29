import os
import io
import time
import base64
from flask import Flask, request, jsonify, render_template, send_file
import numpy as np
import skimage.io as io_sk
import skimage.transform as trans
from werkzeug.utils import secure_filename
from model import unet

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the model
try:
    print("Loading U-Net model...")
    model = unet()
    if os.path.exists('unet_membrane.keras'):
        model.load_weights('unet_membrane.keras')
        print("Model weights loaded successfully.")
    else:
        print("Warning: unet_membrane.keras not found. Using untrained model.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def process_image(image_path, target_size=(256, 256)):
    # Read as grayscale
    img = io_sk.imread(image_path, as_gray=True)
    
    # Store original size for insights
    original_shape = img.shape
    
    img = img / 255.0
    img = trans.resize(img, target_size)
    
    # Reshape for model input
    img = np.reshape(img, (1,) + img.shape + (1,))
    return img, original_shape

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/test_images/<path:filename>')
def serve_test_image(filename):
    from flask import send_from_directory
    return send_from_directory('test', filename)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model failed to load'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    try:
        start_time = time.time()
        
        # Process image
        input_data, original_shape = process_image(file_path)
        
        # Predict
        results = model.predict(input_data, verbose=0)
        
        # Process result
        mask = results[0, :, :, 0]
        
        # Calculate insights
        total_pixels = mask.shape[0] * mask.shape[1]
        segmented_pixels = np.sum(mask > 0.5)
        segmentation_percentage = (segmented_pixels / total_pixels) * 100
        
        inference_time = time.time() - start_time
        
        # Convert mask to colored transparent overlay
        mask_img = (mask * 255).astype(np.uint8)
        overlay = np.zeros((mask_img.shape[0], mask_img.shape[1], 4), dtype=np.uint8)
        # Cyan color overlay: B=255, G=255, R=0, A=130
        overlay[mask_img > 128] = [255, 255, 0, 130]
        
        import cv2
        _, buffer_overlay = cv2.imencode('.png', overlay)
        overlay_b64 = base64.b64encode(buffer_overlay).decode('utf-8')
        
        _, buffer_bw = cv2.imencode('.png', mask_img)
        bw_b64 = base64.b64encode(buffer_bw).decode('utf-8')
        
        # Remove uploaded file to save space
        os.remove(file_path)
        
        return jsonify({
            'success': True,
            'mask_overlay': f'data:image/png;base64,{overlay_b64}',
            'mask_bw': f'data:image/png;base64,{bw_b64}',
            'insights': {
                'original_resolution': f"{original_shape[1]}x{original_shape[0]}",
                'segmentation_percentage': round(segmentation_percentage, 2),
                'inference_time_ms': round(inference_time * 1000, 2),
                'status': 'Model initialized without weights' if not os.path.exists('unet_membrane.keras') else 'Prediction successful'
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from collections import defaultdict
from tensorflow.keras.models import load_model
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os
from skimage.feature import hog, local_binary_pattern
import torch
import io
import base64

app = Flask(__name__)

# Load models
def load_models():
    try:
        # Load YOLO model with error handling
        try:
            yolo_model = YOLO('yolov8n.pt')
        except Exception as e:
            print(f"Error loading YOLO model: {str(e)}")
            yolo_model = None

        # Load autoencoder with error handling
        try:
            autoencoder = load_model('models/trained_model.h5')
        except Exception as e:
            print(f"Error loading autoencoder model: {str(e)}")
            autoencoder = None
        
        # Load or create Isolation Forest model
        isolation_forest_path = 'models/isolation_forest.joblib'
        try:
            if os.path.exists(isolation_forest_path):
                isolation_forest = joblib.load(isolation_forest_path)
            else:
                print("Creating new Isolation Forest model...")
                isolation_forest = IsolationForest(
                    contamination=0.1,
                    random_state=42,
                    n_estimators=100
                )
        except Exception as e:
            print(f"Error with Isolation Forest model: {str(e)}")
            isolation_forest = None
        
        return yolo_model, autoencoder, isolation_forest
    
    except Exception as e:
        print(f"Critical error loading models: {str(e)}")
        return None, None, None

def extract_image_features(image):
    """Extract features from image for unsupervised learning."""
    try:
        # Ensure image is in correct format
        if image is None:
            raise ValueError("Invalid image input")
            
        # Convert image if needed
        if len(image.shape) == 2:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif len(image.shape) > 3:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            
        # Resize for consistent feature extraction
        resized = cv2.resize(image, (224, 224))
        
        # Extract basic image features
        features = []
        
        # Color distribution features
        for channel in cv2.split(resized):
            features.extend([
                np.mean(channel),  # Average intensity
                np.std(channel),   # Color spread
                np.max(channel),   # Maximum intensity
                np.min(channel),   # Minimum intensity
                np.median(channel),  # Median intensity
                np.percentile(channel, 25),  # First quartile
                np.percentile(channel, 75)   # Third quartile
            ])
        
        # Edge features using Canny with multiple thresholds
        edges_loose = cv2.Canny(resized, 50, 150)
        edges_tight = cv2.Canny(resized, 100, 200)
        features.extend([
            np.mean(edges_loose),
            np.std(edges_loose),
            np.sum(edges_loose > 0) / edges_loose.size,  # Edge density
            np.mean(edges_tight),
            np.std(edges_tight),
            np.sum(edges_tight > 0) / edges_tight.size
        ])
        
        # Texture features
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        features.extend([
            np.var(gray),  # Texture variance
            cv2.Laplacian(gray, cv2.CV_64F).var(),  # Laplacian variance
            *np.histogram(gray, bins=8, range=(0,256))[0]  # Intensity histogram
        ])
        
        # Add HOG features
        hog_features, _ = hog(gray, pixels_per_cell=(16, 16), cells_per_block=(1, 1), visualize=True)
        features.extend(hog_features)
        
        # Add Local Binary Patterns (LBP) features
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 10), range=(0, 9))
        features.extend(hist)
        
        # Add Color Moments
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        for channel in cv2.split(hsv):
            features.extend([
                np.mean(channel),
                np.std(channel),
                np.mean(np.power(channel - np.mean(channel), 3))  # Skewness
            ])
        
        return np.array(features).reshape(1, -1)
        
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        return None

# Convert OpenCV image to base64 for display in HTML
def convert_image_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    img_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{img_str}"

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Load models
    yolo_model, autoencoder, isolation_forest = load_models()
    if not yolo_model or not autoencoder or not isolation_forest:
        return jsonify({'error': 'Failed to load models'}), 500
    
    # Read and process the image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    opencv_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Extract features for unsupervised learning
    image_features = extract_image_features(opencv_image)
    
    # Analysis results
    result = {
        'original_image': convert_image_to_base64(opencv_image)
    }
        
    
    # Check if features were extracted successfully
    if image_features is not None:
        # Normalize features
        scaler = StandardScaler()
        normalized_features = scaler.fit_transform(image_features)
        
        # Fit the Isolation Forest model
        isolation_forest.fit(normalized_features)
        
        # Detect anomalies using Isolation Forest
        anomaly_score = isolation_forest.score_samples(normalized_features)[0]
        is_anomaly = isolation_forest.predict(normalized_features)[0]
        
        # Update the model (online learning)
        isolation_forest.fit(normalized_features)
        
        # Save updated model
        joblib.dump(isolation_forest, 'models/isolation_forest.joblib')
        
        # Store feature metrics
        result['scene_complexity_score'] = float(np.mean(image_features[0, :4]))
        result['edge_density_score'] = float(image_features[0, -1])
    else:
        return jsonify({'error': 'Failed to extract features from the image'}), 400
    
    # Run YOLOv8 detection
    yolo_results = yolo_model(opencv_image)
    
    # Process YOLO results
    for yolo_result in yolo_results:
        # Get annotated image
        annotated_image = yolo_result.plot()
        result['annotated_image'] = convert_image_to_base64(annotated_image)
        
        # Get predicted boxes and classes
        pred_boxes = yolo_result.boxes.xyxy.cpu().numpy()
        pred_classes = yolo_result.boxes.cls.cpu().numpy()
        pred_conf = yolo_result.boxes.conf.cpu().numpy()
        class_names = yolo_result.names
        
        # Define unwanted objects for airport runways
        UNWANTED_OBJECTS = {
            # Vehicles (non-aircraft)
            'truck', 'car', 'bus', 'motorcycle', 'bicycle',
            # Military vehicles
            'tank', 'military vehicle', 'armored vehicle', 'combat vehicle',
            # Living beings
            'person', 'dog', 'cat', 'bird', 'cow', 'horse', 'sheep', 'bear', 'zebra', 'giraffe',
            # Common objects
            'backpack', 'umbrella', 'handbag', 'suitcase', 'bottle', 'chair', 'bench',
            'potted plant', 'tv', 'laptop', 'cell phone', 'book', 'clock',
            # Construction/Debris
            'traffic light', 'stop sign', 'fire hydrant', 'parking meter',
            'couch', 'bed', 'dining table', 'toilet', 'refrigerator', 'oven',
            # Additional runway hazards
            'sports ball', 'kite', 'skateboard', 'surfboard', 'tennis racket'
        }
        
        # Expected runway objects
        EXPECTED_OBJECTS = {'airplane', 'aircraft'}
        
        # Severity levels for different objects
        CRITICAL_HAZARDS = {
            # Regular vehicles
            'truck', 'car', 'bus', 'person', 'motorcycle',
            # Military vehicles (highest priority)
            'tank', 'military vehicle', 'armored vehicle', 'combat vehicle'
        }
        
        MODERATE_HAZARDS = {
            'bicycle', 'dog', 'cow', 'horse', 'sheep', 'bear'
        }
        
        def get_hazard_level(object_name):
            if 'military' in object_name.lower() or 'tank' in object_name.lower() or 'combat' in object_name.lower() or 'armored' in object_name.lower():
                return "CRITICAL", "🚨 MILITARY VEHICLE"
            elif object_name in CRITICAL_HAZARDS:
                return "CRITICAL", "🚨"
            elif object_name in MODERATE_HAZARDS:
                return "MODERATE", "⚠️"
            return "LOW", "⚡"
        
        # Custom YOLO class mappings for military vehicles
        MILITARY_KEYWORDS = ['tank', 'military', 'armored', 'combat']
        
        # Check for objects
        unwanted_detections = []
        expected_detections = []
        
        for box, cls, conf in zip(pred_boxes, pred_classes, pred_conf):
            class_name = class_names[int(cls)]
            # Check if the detected object name contains military keywords
            is_military = any(keyword in class_name.lower() for keyword in MILITARY_KEYWORDS)
            
            if class_name in EXPECTED_OBJECTS:
                expected_detections.append({
                    "name": class_name,
                    "confidence": float(conf)
                })
            elif class_name in UNWANTED_OBJECTS or is_military:
                hazard_level, icon = get_hazard_level(class_name)
                unwanted_detections.append({
                    "name": class_name,
                    "confidence": float(conf),
                    "level": hazard_level,
                    "icon": icon
                })
        
        # Add detection results
        result['expected_objects'] = expected_detections
        result['unwanted_objects'] = unwanted_detections
    
    # Run autoencoder anomaly detection
    img_for_ae = cv2.resize(opencv_image, (224, 224))
    img_for_ae = img_for_ae.astype('float32') / 255.0
    img_for_ae = np.expand_dims(img_for_ae, axis=0)
    
    reconstructed = autoencoder.predict(img_for_ae)
    reconstruction_error = float(np.mean(np.abs(img_for_ae - reconstructed)))
    
    # Add reconstruction error to results
    result['reconstruction_error'] = reconstruction_error
    
    # Detect anomalies based on reconstruction error
    if reconstruction_error > 0.2:
        result['autoencoder_anomaly'] = True
        result['anomaly_details'] = "Unusual patterns detected: irregular surface, unexpected objects, or lighting conditions."
    else:
        result['autoencoder_anomaly'] = False
    
    return jsonify(result)

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Start the Flask app
    app.run(debug=True)
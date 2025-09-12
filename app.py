import streamlit as st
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
from gtts import gTTS
import pygame
import tempfile

def play_voice_alert(message):
    """Generate and play voice alert using gTTS and pygame."""
    try:
        # Initialize pygame mixer
        pygame.mixer.init()
        
        # Create a temporary file for the audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            # Generate the speech

            
            tts = gTTS(text=message, lang='en')
            tts.save(fp.name)
            
            # Play the audio
            pygame.mixer.music.load(fp.name)
            pygame.mixer.music.play()
            
            # Wait for the audio to finish
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            
            # Clean up
            pygame.mixer.music.unload()
            os.unlink(fp.name)
    except Exception as e:
        st.error(f"Error playing voice alert: {str(e)}")

# Load models
@st.cache_resource
def load_models():
    try:
        # Load YOLO model with error handling
        try:
            yolo_model = YOLO('yolov8n.pt')
        except Exception as e:
            st.error(f"Error loading YOLO model: {str(e)}")
            yolo_model = None

        # Load autoencoder with error handling
        try:
            autoencoder = load_model('models/trained_model.h5')
        except Exception as e:
            st.warning(f"Error loading autoencoder model: {str(e)}")
            autoencoder = None
        
        # Load or create Isolation Forest model
        isolation_forest_path = 'models/isolation_forest.joblib'
        try:
            if os.path.exists(isolation_forest_path):
                isolation_forest = joblib.load(isolation_forest_path)
            else:
                st.info("Creating new Isolation Forest model...")
# Load or create Isolation Forest model
                isolation_forest = IsolationForest(
                    contamination=0.1,
                    random_state=42,
                    n_estimators=100
    )
        except Exception as e:
            st.error(f"Error with Isolation Forest model: {str(e)}")
            isolation_forest = None
        
        return yolo_model, autoencoder, isolation_forest
    
    except Exception as e:
        st.error(f"Critical error loading models: {str(e)}")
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
        st.error(f"Error extracting features: {str(e)}")
        return None

# Streamlit app
def main():
    # Test the voice alert function
    play_voice_alert("Testing voice alert functionality.")
    
    st.title('Airport Runway Anomaly Detection')
    st.write('Upload an image of the runway to detect anomalies.')

    # Load models
    yolo_model, autoencoder, isolation_forest = load_models()

    # File uploader
    uploaded_file = st.file_uploader('Choose an image...', type=['jpg', 'png', 'jpeg'])
    if uploaded_file is not None:
        # Convert the file to an opencv image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        opencv_image = cv2.imdecode(file_bytes, 1)

        # Display the original image
        st.image(opencv_image, channels='BGR', caption='Uploaded Image')

        # Extract features for unsupervised learning
        image_features = extract_image_features(opencv_image)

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
        else:
            st.error("Failed to extract features from the image. Please try again.")

        # Run YOLOv8 detection
        results = yolo_model(opencv_image)

        # Visualize YOLOv8 results
        for result in results:
            annotated_image = result.plot()
            st.image(annotated_image, channels='BGR', caption='Detected Objects')

            # Get predicted boxes and classes
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_classes = result.boxes.cls.cpu().numpy()
            pred_conf = result.boxes.conf.cpu().numpy()
            class_names = result.names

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
                    expected_detections.append((class_name, conf))
                elif class_name in UNWANTED_OBJECTS or is_military:
                    hazard_level, icon = get_hazard_level(class_name)
                    unwanted_detections.append((class_name, conf, hazard_level, icon))

            # Show expected objects first
            if expected_detections:
                st.success("✈️ Expected Runway Activity:")
                for obj, conf in expected_detections:
                    st.success(f"✈️ {obj.upper()} detected (Confidence: {conf:.2f})")

            # Show alerts if unwanted objects detected
            if unwanted_detections:
                st.error('🚨 RUNWAY SAFETY ALERT: Unauthorized Objects Detected!')
                
                # Group detections by hazard level
                critical_alerts = []
                moderate_alerts = []
                low_alerts = []
                
                for obj, conf, level, icon in unwanted_detections:
                    # Special formatting for military vehicles
                    if any(keyword in obj.lower() for keyword in MILITARY_KEYWORDS):
                        alert_msg = f'🚨 ALERT: MILITARY VEHICLE DETECTED - {obj.upper()} (Confidence: {conf:.2f})'
                        critical_alerts.insert(0, alert_msg)  # Put military alerts at top of critical section
                    else:
                        alert_msg = f'{icon} {obj.upper()} detected (Confidence: {conf:.2f})'
                        if level == "CRITICAL":
                            critical_alerts.append(alert_msg)
                        elif level == "MODERATE":
                            moderate_alerts.append(alert_msg)
                        else:
                            low_alerts.append(alert_msg)
                
                # Display alerts by severity
                if critical_alerts:
                    st.error("CRITICAL HAZARDS:")
                    for alert in critical_alerts:
                        st.error(alert)
                
                if moderate_alerts:
                    st.warning("MODERATE HAZARDS:")
                    for alert in moderate_alerts:
                        st.warning(alert)
                
                if low_alerts:
                    st.info("LOW RISK OBJECTS:")
                    for alert in low_alerts:
                        st.info(alert)
                        
                # Add emergency instructions
                st.error("""
                🚨 EMERGENCY ACTIONS REQUIRED:
                1. Immediately notify airport control tower
                2. Suspend runway operations if critical hazards detected
                3. Deploy ground crew for object removal
                4. Document incident with timestamp and object details
                """)
            else:
                st.success('✅ Runway is clear of unauthorized objects')

        # Run autoencoder anomaly detection
        img_for_ae = cv2.resize(opencv_image, (224, 224))
        img_for_ae = img_for_ae.astype('float32') / 255.0
        img_for_ae = np.expand_dims(img_for_ae, axis=0)

        reconstructed = autoencoder.predict(img_for_ae)
        reconstruction_error = np.mean(np.abs(img_for_ae - reconstructed))

        # Show results
        st.subheader('Anomaly Detection Results')
        st.write(f'Reconstruction Error: {reconstruction_error:.4f}')

        # After detecting objects with YOLO
        detected_objects = [result.names[int(cls)] for cls in pred_classes]  # Assuming pred_classes are the detected classes

        # Check for unwanted objects near aircraft
        if any(obj in detected_objects for obj in UNWANTED_OBJECTS):
            anomaly_details = "Unusual patterns detected: Aircraft near unwanted objects like cars or trucks."
            play_voice_alert(f"Warning! An unusual pattern detected: {anomaly_details}")
            st.error("⚠️ ALERT: Anomaly detected in runway structure!")
        else:
            # Existing reconstruction error check
            if reconstruction_error > 0.2:
                anomaly_details = "Unusual patterns detected: irregular surface, unexpected objects, or lighting conditions."
                play_voice_alert(f"Warning! An unusual pattern detected: {anomaly_details}")
                st.error("⚠️ ALERT: Anomaly detected in runway structure!")
            else:
                play_voice_alert("No unusual patterns detected.")
                st.success("✅ No unusual patterns detected by unsupervised learning")

        # After all other detections, show unsupervised learning results
            # Show confidence metrics
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"Scene Complexity Score: {np.mean(image_features[0, :4]):.2f}")
            with col2:
                st.info(f"Edge Density Score: {image_features[0, -1]:.2f}")

if __name__ == '__main__':
    main()

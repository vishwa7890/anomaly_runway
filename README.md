# Airport Runway Anomaly Detection System

A sophisticated system for detecting anomalies and unauthorized objects on airport runways using computer vision and machine learning.

## 🌟 Features

- **Object Detection**: Uses YOLOv8 to detect unauthorized objects on runways
- **Anomaly Detection**: Multiple detection methods:
  - Structural anomalies (runway surface)
  - Pattern anomalies
  - Color distribution analysis
  - Edge/texture analysis
  - Motion blur detection
- **Real-time Analysis**: Instant feedback with visual and audio alerts
- **Multiple Interfaces**: 
  - Web interface (FastAPI)
  - Streamlit interface
- **Comprehensive Reporting**: Detailed analysis with confidence scores
- **Support for Multiple Image Formats**: JPEG, PNG, GIF, BMP, WebP, TIFF, HEIC/HEIF

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

## 🛠️ Installation

1. Clone the repository or download the project files

2. Create and activate a virtual environment (recommended):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## 🚀 Running the Application

### Option 1: Web Interface (FastAPI)

1. Start the FastAPI server:
```bash
uvicorn main:app --reload
```

2. Open your web browser and navigate to:
```
http://localhost:8000
```

### Option 2: Streamlit Interface

1. Start the Streamlit app:
```bash
streamlit run app.py
```

2. Your browser will automatically open to:
```
http://localhost:8501
```

## 📁 Project Structure

```
anomaly_finlay/
├── static/                  # Static files for web interface
│   ├── css/
│   │   └── style.css       # Custom styling
│   └── js/
│       └── main.js         # Frontend JavaScript
├── templates/
│   └── index.html          # Main web interface template
├── models/                  # ML model files
│   ├── trained_model.h5    # Autoencoder model
│   └── isolation_forest.joblib  # Isolation Forest model
├── app.py                  # Streamlit application
├── main.py                 # FastAPI application
├── requirements.txt        # Python dependencies
└── yolov8n.pt             # YOLO model file
```

## 🔧 Configuration

The application requires several model files to function properly:

1. `yolov8n.pt`: YOLOv8 model for object detection
   - Should be in the root directory
   - Downloads automatically on first run

2. `models/trained_model.h5`: Autoencoder model
   - Required for structural anomaly detection
   - Place in the models directory

3. `models/isolation_forest.joblib`: Isolation Forest model
   - Created automatically if not present
   - Used for pattern anomaly detection

## 💡 Usage

1. Launch the application using either the FastAPI or Streamlit interface
2. Upload an image of a runway
3. The system will analyze the image for:
   - Unauthorized objects (vehicles, people, animals, etc.)
   - Structural anomalies in the runway surface
   - Unusual patterns or conditions
4. Review the analysis results:
   - Visual indicators for detected objects
   - Anomaly reports with confidence scores
   - Audio alerts for critical findings

## ⚠️ Troubleshooting

1. **Model Loading Errors**:
   - Ensure all required model files are present
   - Check file permissions
   - Verify Python environment has sufficient memory

2. **Import Errors**:
   - Verify all requirements are installed: `pip install -r requirements.txt`
   - Check Python version compatibility

3. **Port Conflicts**:
   - For FastAPI: Use `uvicorn main:app --reload --port 8080`
   - Streamlit will automatically find next available port

4. **Image Processing Errors**:
   - Verify image format is supported
   - Check image file isn't corrupted
   - Ensure image size is under 20MB

## 🔒 Security Notes

- The system validates all uploaded files
- Maximum file size: 20MB
- Supported image formats only
- No data persistence (images are processed in memory)

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

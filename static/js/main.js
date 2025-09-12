document.addEventListener('DOMContentLoaded', function() {
    // DOM elements
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const previewImage = document.getElementById('preview-image');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resetBtn = document.getElementById('reset-btn');
    const resultsSection = document.getElementById('results-section');
    const loadingIndicator = document.getElementById('loading');
    const resultsContainer = document.getElementById('results-container');
    const originalImageDisplay = document.getElementById('original-image-display');
    const annotatedImageDisplay = document.getElementById('annotated-image-display');
    const reconstructionError = document.getElementById('reconstruction-error');
    const sceneComplexity = document.getElementById('scene-complexity');
    const edgeDensity = document.getElementById('edge-density');
    const statusIndicator = document.getElementById('status-indicator');
    const statusContent = document.getElementById('status-content');
    const expectedObjectsList = document.getElementById('expected-objects-list');
    const hazardsContainer = document.getElementById('hazards-container');
    const actionPanel = document.getElementById('action-panel');

    // Initialize file upload functionality
    initFileUpload();
    
    // Setup button event listeners
    analyzeBtn.addEventListener('click', analyzeImage);
    resetBtn.addEventListener('click', resetUpload);

    // Initialize drag and drop functionality
    function initFileUpload() {
        // File input change event
        fileInput.addEventListener('change', function(e) {
            handleFileSelection(e.target.files[0]);
        });

        // Drag and drop events
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadArea.classList.add('drag-over');
        });

        uploadArea.addEventListener('dragleave', function() {
            uploadArea.classList.remove('drag-over');
        });

        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('drag-over');
            
            if (e.dataTransfer.files.length) {
                handleFileSelection(e.dataTransfer.files[0]);
            }
        });

        // Click on upload area to trigger file input
        uploadArea.addEventListener('click', function() {
            fileInput.click();
        });
    }

    // Handle the selected file
    function handleFileSelection(file) {
        if (!file) return;
        
        // Check if file is an image
        if (!file.type.match('image.*')) {
            alert('Please select an image file');
            return;
        }

        // Create a FileReader to read and display the image
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            uploadArea.style.display = 'none';
            previewContainer.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }

    // Analyze the uploaded image
    function analyzeImage() {
        // Show loading and results section
        resultsSection.style.display = 'block';
        loadingIndicator.style.display = 'block';
        resultsContainer.style.display = 'none';
        
        // Scroll to results section
        resultsSection.scrollIntoView({ behavior: 'smooth' });

        // Get the uploaded image file
        const file = fileInput.files[0];
        if (!file) {
            alert('Please select an image first');
            resultsSection.style.display = 'none';
            return;
        }

        // Create form data for API request
        const formData = new FormData();
        formData.append('image', file);

        // Send API request to analyze the image
        fetch('/analyze', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            displayResults(data);
        })
        .catch(error => {
            console.error('Error:', error);
            alert('Error analyzing image: ' + error.message);
            loadingIndicator.style.display = 'none';
        });
    }

    // Display the analysis results
    function displayResults(data) {
        // Hide loading and show results
        loadingIndicator.style.display = 'none';
        resultsContainer.style.display = 'block';

        // Set images
        originalImageDisplay.src = data.original_image;
        annotatedImageDisplay.src = data.annotated_image;

        // Set metrics
        reconstructionError.querySelector('.metric-value').textContent = 
            data.reconstruction_error.toFixed(4);
        
        sceneComplexity.querySelector('.metric-value').textContent = 
            data.scene_complexity_score.toFixed(2);
        
        edgeDensity.querySelector('.metric-value').textContent = 
            data.edge_density_score.toFixed(2);

        // Determine runway status
        let runwayStatus = 'CLEAR';
        let statusClass = 'status-clear';
        let statusMessage = 'No hazards detected. Runway is clear for operations.';
        
        const criticalHazards = data.unwanted_objects.filter(obj => obj.level === 'CRITICAL');
        const moderateHazards = data.unwanted_objects.filter(obj => obj.level === 'MODERATE');
        const lowHazards = data.unwanted_objects.filter(obj => obj.level === 'LOW');
        
        if (criticalHazards.length > 0) {
            runwayStatus = 'CRITICAL ALERT';
            statusClass = 'status-critical';
            statusMessage = `${criticalHazards.length} critical hazard(s) detected. Runway operations should be suspended immediately.`;
            actionPanel.style.display = 'block';
        } else if (moderateHazards.length > 0) {
            runwayStatus = 'WARNING';
            statusClass = 'status-warning';
            statusMessage = `${moderateHazards.length} moderate hazard(s) detected. Caution advised for runway operations.`;
            actionPanel.style.display = criticalHazards.length > 0;
        } else if (lowHazards.length > 0 || data.autoencoder_anomaly) {
            runwayStatus = 'CAUTION';
            statusClass = 'status-caution';
            statusMessage = `${lowHazards.length} minor hazard(s) or anomalies detected. Proceed with caution.`;
            actionPanel.style.display = false;
        } else {
            actionPanel.style.display = false;
        }
        
        // Update status panel
        statusIndicator.textContent = runwayStatus;
        statusIndicator.className = 'status-indicator ' + statusClass;
        statusContent.innerHTML = `<p>${statusMessage}</p>`;
        
        if (data.autoencoder_anomaly) {
            statusContent.innerHTML += `<p class="anomaly-note">${data.anomaly_details}</p>`;
        }

        // Display expected objects
        expectedObjectsList.innerHTML = '';
        if (data.expected_objects && data.expected_objects.length > 0) {
            data.expected_objects.forEach(obj => {
                const objectEl = document.createElement('div');
                objectEl.className = 'object-item';
                objectEl.innerHTML = `
                    <span class="object-name">✈️ ${capitalizeFirstLetter(obj.name)}</span>
                    <span class="object-confidence">${(obj.confidence * 100).toFixed(1)}%</span>
                `;
                expectedObjectsList.appendChild(objectEl);
            });
        } else {
            expectedObjectsList.innerHTML = '<p class="no-objects">No expected runway activity detected</p>';
        }

        // Display hazards/unwanted objects
        hazardsContainer.innerHTML = '';
        if (data.unwanted_objects && data.unwanted_objects.length > 0) {
            // Sort by severity level
            const sortedHazards = [...data.unwanted_objects].sort((a, b) => {
                const levelOrder = { 'CRITICAL': 0, 'MODERATE': 1, 'LOW': 2 };
                return levelOrder[a.level] - levelOrder[b.level];
            });
            
            sortedHazards.forEach(obj => {
                const hazardEl = document.createElement('div');
                hazardEl.className = `hazard-item hazard-${obj.level.toLowerCase()}`;
                hazardEl.innerHTML = `
                    <div class="hazard-icon">${obj.icon}</div>
                    <div class="hazard-details">
                        <div class="hazard-name">${capitalizeFirstLetter(obj.name)}</div>
                        <div class="hazard-info">
                            <span class="hazard-level">${obj.level}</span>
                            <span class="hazard-confidence">${(obj.confidence * 100).toFixed(1)}%</span>
                        </div>
                    </div>
                `;
                hazardsContainer.appendChild(hazardEl);
            });
        } else {
            hazardsContainer.innerHTML = '<p class="no-hazards">No hazards detected</p>';
        }
        
        // Color-code metrics based on values
        colorCodeMetric(reconstructionError, data.reconstruction_error, 0.1, 0.2);
        colorCodeMetric(sceneComplexity, data.scene_complexity_score, 50, 80);
        colorCodeMetric(edgeDensity, data.edge_density_score, 0.3, 0.5);
    }

    // Reset the upload and results
    function resetUpload() {
        // Reset file input
        fileInput.value = '';
        
        // Hide preview and show upload area
        previewContainer.style.display = 'none';
        uploadArea.style.display = 'block';
        
        // Hide results section
        resultsSection.style.display = 'none';
        
        // Reset result containers
        hazardsContainer.innerHTML = '';
        expectedObjectsList.innerHTML = '';
        statusContent.innerHTML = '';
        actionPanel.style.display = 'none';
    }

    // Helper function to capitalize first letter of string
    function capitalizeFirstLetter(string) {
        return string.charAt(0).toUpperCase() + string.slice(1);
    }
    
    // Helper function to color-code metrics based on thresholds
    function colorCodeMetric(element, value, warningThreshold, criticalThreshold) {
        const metricValue = element.querySelector('.metric-value');
        
        if (value >= criticalThreshold) {
            metricValue.className = 'metric-value critical';
        } else if (value >= warningThreshold) {
            metricValue.className = 'metric-value warning';
        } else {
            metricValue.className = 'metric-value normal';
        }
    }
});
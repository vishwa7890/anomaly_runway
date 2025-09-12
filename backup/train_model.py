import numpy as np
import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Reshape
import matplotlib.pyplot as plt

# Load the dataset annotations
train_annotations = pd.read_csv('data/train/_annotations.csv')
valid_annotations = pd.read_csv('data/valid/_annotations.csv')

# Preprocess the data
train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_annotations,
    directory='data/train',
    x_col='filename',
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='input'  # Changed to 'input' for single-class datasets
)

valid_generator = valid_datagen.flow_from_dataframe(
    dataframe=valid_annotations,
    directory='data/valid',
    x_col='filename',
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='input'  # Changed to 'input' for single-class datasets
)

# Define the model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(224 * 224 * 3, activation='sigmoid'),
    Reshape((224, 224, 3))
])

# Compile the model
model.compile(optimizer='adam',
              loss='mean_squared_error',
              metrics=['accuracy'])

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=valid_generator,
    validation_steps=valid_generator.samples // valid_generator.batch_size,
    epochs=10
)

# Evaluate the model
loss, accuracy = model.evaluate(valid_generator)
print(f'Validation Accuracy: {accuracy:.4f}')

# Visualize reconstructions
def visualize_reconstructions(model, generator, num_samples=5):
    images, _ = next(generator)
    reconstructions = model.predict(images[:num_samples])

    plt.figure(figsize=(10, 4))
    for i in range(num_samples):
        # Original image
        plt.subplot(2, num_samples, i + 1)
        plt.imshow(images[i])
        plt.title('Original')
        plt.axis('off')

        # Reconstructed image
        plt.subplot(2, num_samples, num_samples + i + 1)
        plt.imshow(reconstructions[i])
        plt.title('Reconstructed')
        plt.axis('off')

    plt.tight_layout()
    plt.show()

# Visualize reconstructions from the validation set
visualize_reconstructions(model, valid_generator, num_samples=valid_generator.samples)

# Save the trained model
model.save('/home/rapl/anomaly_finlay/models/trained_model.h5')
print('Model saved successfully.')

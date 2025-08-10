"""
Task 2: Deep Learning with TensorFlow - MNIST Handwritten Digits Classification
This script implements a CNN model to classify handwritten digits from the MNIST dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def load_and_preprocess_data():
    """
    Load and preprocess the MNIST dataset
    """
    print("=== Loading and Preprocessing MNIST Dataset ===")
    
    # Load MNIST dataset
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Normalize pixel values to [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Reshape data for CNN (add channel dimension)
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    # Convert labels to categorical (one-hot encoding)
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)
    
    print(f"After preprocessing:")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train_cat shape: {y_train_cat.shape}")
    print(f"y_test_cat shape: {y_test_cat.shape}")
    
    return X_train, X_test, y_train, y_test, y_train_cat, y_test_cat

def visualize_sample_data(X_train, y_train):
    """
    Visualize sample images from the dataset
    """
    print("\n=== Visualizing Sample Data ===")
    
    # Create a grid of sample images
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle('Sample MNIST Images', fontsize=16, fontweight='bold')
    
    for i in range(15):
        row, col = i // 5, i % 5
        axes[row, col].imshow(X_train[i].reshape(28, 28), cmap='gray')
        axes[row, col].set_title(f'Label: {y_train[i]}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('mnist_sample_images.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Show class distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x=y_train)
    plt.title('Distribution of Digits in Training Set')
    plt.xlabel('Digit')
    plt.ylabel('Count')
    plt.savefig('mnist_class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Sample images and class distribution saved as PNG files.")

def build_cnn_model():
    """
    Build a CNN model for MNIST classification
    """
    print("\n=== Building CNN Model ===")
    
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    model.summary()
    
    return model

def train_model(model, X_train, y_train_cat, X_test, y_test_cat):
    """
    Train the CNN model with callbacks
    """
    print("\n=== Training CNN Model ===")
    
    # Define callbacks
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        X_train, y_train_cat,
        epochs=50,
        batch_size=128,
        validation_data=(X_test, y_test_cat),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return history

def evaluate_model(model, X_test, y_test, y_test_cat):
    """
    Evaluate the trained model
    """
    print("\n=== Evaluating Model ===")
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Make predictions
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - MNIST Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('mnist_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Confusion matrix saved as 'mnist_confusion_matrix.png'")
    
    return test_accuracy, y_pred, y_pred_proba

def plot_training_history(history):
    """
    Plot training history (accuracy and loss)
    """
    print("\n=== Plotting Training History ===")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('mnist_training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Training history saved as 'mnist_training_history.png'")

def visualize_predictions(X_test, y_test, y_pred, y_pred_proba, num_samples=5):
    """
    Visualize model predictions on sample images
    """
    print(f"\n=== Visualizing Predictions on {num_samples} Sample Images ===")
    
    # Select random samples
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    fig.suptitle('Model Predictions on Sample Images', fontsize=16, fontweight='bold')
    
    for i, idx in enumerate(indices):
        # Display image
        axes[i].imshow(X_test[idx].reshape(28, 28), cmap='gray')
        
        # Get prediction and confidence
        true_label = y_test[idx]
        pred_label = y_pred[idx]
        confidence = y_pred_proba[idx][pred_label]
        
        # Color code: green for correct, red for incorrect
        color = 'green' if true_label == pred_label else 'red'
        
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.3f}', 
                         color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('mnist_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Predictions visualization saved as 'mnist_predictions.png'")

def analyze_model_performance(y_test, y_pred):
    """
    Analyze model performance by digit
    """
    print("\n=== Analyzing Model Performance by Digit ===")
    
    # Calculate accuracy for each digit
    digit_accuracy = {}
    for digit in range(10):
        mask = y_test == digit
        if np.sum(mask) > 0:
            digit_accuracy[digit] = np.mean(y_pred[mask] == digit)
    
    # Plot accuracy by digit
    digits = list(digit_accuracy.keys())
    accuracies = list(digit_accuracy.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(digits, accuracies, color='skyblue', edgecolor='navy')
    plt.title('Model Accuracy by Digit')
    plt.xlabel('Digit')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    plt.savefig('mnist_digit_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Digit-wise accuracy plot saved as 'mnist_digit_accuracy.png'")
    
    # Print accuracy by digit
    print("\nAccuracy by digit:")
    for digit, acc in digit_accuracy.items():
        print(f"Digit {digit}: {acc:.4f}")

def main():
    """
    Main function to run the complete MNIST classification pipeline
    """
    print("MNIST Handwritten Digits Classification using CNN")
    print("=" * 60)
    
    # Step 1: Load and preprocess data
    X_train, X_test, y_train, y_test, y_train_cat, y_test_cat = load_and_preprocess_data()
    
    # Step 2: Visualize sample data
    visualize_sample_data(X_train, y_train)
    
    # Step 3: Build CNN model
    model = build_cnn_model()
    
    # Step 4: Train model
    history = train_model(model, X_train, y_train_cat, X_test, y_test_cat)
    
    # Step 5: Evaluate model
    test_accuracy, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, y_test_cat)
    
    # Step 6: Plot training history
    plot_training_history(history)
    
    # Step 7: Visualize predictions
    visualize_predictions(X_test, y_test, y_pred, y_pred_proba)
    
    # Step 8: Analyze performance by digit
    analyze_model_performance(y_test, y_pred)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy:.2%})")
    
    if test_accuracy > 0.95:
        print("✅ Goal achieved: Model accuracy > 95%")
    else:
        print("❌ Goal not achieved: Model accuracy < 95%")
    
    print(f"\nModel successfully trained and evaluated!")
    print("All visualizations have been saved as PNG files.")
    print("The CNN model can now be used for digit classification.")

if __name__ == "__main__":
    main()


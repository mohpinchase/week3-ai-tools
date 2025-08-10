"""
Bonus Task: Streamlit Web Interface for MNIST Digit Classifier
This creates an interactive web application for digit classification.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, models
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image, ImageDraw
import io
import base64

# Set page config
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_train_model():
    """
    Load MNIST data and train a model (cached for performance)
    """
    # Load data
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Preprocess
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)
    
    # Build model
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train model (with early stopping to avoid overfitting)
    from tensorflow.keras.callbacks import EarlyStopping
    early_stopping = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train_cat,
        epochs=10,
        batch_size=128,
        validation_data=(X_test, y_test_cat),
        callbacks=[early_stopping],
        verbose=0
    )
    
    return model, X_test, y_test, history

def create_drawing_canvas():
    """
    Create an interactive drawing canvas
    """
    # Create a canvas for drawing
    canvas_result = st.canvas(
        stroke_width=20,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas"
    )
    
    if canvas_result.image_data is not None:
        # Convert canvas to image
        img = Image.fromarray(canvas_result.image_data)
        
        # Convert to grayscale and resize to 28x28
        img = img.convert('L')
        img = img.resize((28, 28))
        
        # Convert to numpy array and normalize
        img_array = np.array(img)
        img_array = img_array.astype('float32') / 255.0
        
        # Invert colors (white background to black)
        img_array = 1.0 - img_array
        
        return img_array
    
    return None

def predict_digit(model, img_array):
    """
    Predict digit from image array
    """
    if img_array is None:
        return None, None
    
    # Reshape for model input
    img_input = img_array.reshape(1, 28, 28, 1)
    
    # Make prediction
    prediction = model.predict(img_input, verbose=0)
    predicted_digit = np.argmax(prediction[0])
    confidence = prediction[0][predicted_digit]
    
    return predicted_digit, prediction[0]

def plot_prediction_confidence(prediction_probs):
    """
    Create a bar chart of prediction probabilities
    """
    digits = list(range(10))
    
    fig = go.Figure(data=[
        go.Bar(
            x=digits,
            y=prediction_probs,
            marker_color=['#1f77b4' if i == np.argmax(prediction_probs) else '#ff7f0e' for i in range(10)],
            text=[f'{prob:.3f}' for prob in prediction_probs],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Confidence for Each Digit",
        xaxis_title="Digit",
        yaxis_title="Probability",
        xaxis=dict(tickmode='linear', tick0=0, dtick=1),
        yaxis=dict(range=[0, 1]),
        height=400
    )
    
    return fig

def plot_training_history(history):
    """
    Plot training history
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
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
    return fig

def main():
    """
    Main Streamlit application
    """
    # Header
    st.markdown('<h1 class="main-header">🔢 MNIST Digit Classifier</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading and training the model... This may take a moment."):
        model, X_test, y_test, history = load_and_train_model()
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Model performance metrics
    st.sidebar.markdown("### 📊 Model Performance")
    test_loss, test_accuracy = model.evaluate(X_test, to_categorical(y_test, 10), verbose=0)
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Test Accuracy", f"{test_accuracy:.3f}")
    with col2:
        st.metric("Test Loss", f"{test_loss:.3f}")
    
    # Mode selection
    mode = st.sidebar.selectbox(
        "Choose Input Mode:",
        ["🎨 Draw Digit", "📊 Test Samples", "📈 Model Analysis"]
    )
    
    if mode == "🎨 Draw Digit":
        st.header("🎨 Draw Your Digit")
        st.markdown("Draw a digit (0-9) in the canvas below and see the model's prediction!")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Drawing canvas
            img_array = create_drawing_canvas()
            
            if img_array is not None:
                # Display the processed image
                st.subheader("Processed Image (28x28)")
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(img_array, cmap='gray')
                ax.axis('off')
                st.pyplot(fig)
        
        with col2:
            if img_array is not None:
                # Make prediction
                predicted_digit, prediction_probs = predict_digit(model, img_array)
                
                if predicted_digit is not None:
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    st.subheader("🤖 Prediction")
                    st.markdown(f"**Predicted Digit:** {predicted_digit}")
                    st.markdown(f"**Confidence:** {prediction_probs[predicted_digit]:.3f}")
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Confidence chart
                    st.plotly_chart(plot_prediction_confidence(prediction_probs), use_container_width=True)
        
        # Clear button
        if st.button("🗑️ Clear Canvas"):
            st.rerun()
    
    elif mode == "📊 Test Samples":
        st.header("📊 Test with Sample Images")
        st.markdown("Test the model with random samples from the MNIST test set.")
        
        # Number of samples to test
        num_samples = st.slider("Number of samples to test:", 1, 20, 5)
        
        if st.button("🎲 Generate Random Samples"):
            # Select random samples
            indices = np.random.choice(len(X_test), num_samples, replace=False)
            
            # Create grid of predictions
            cols = st.columns(5)
            for i, idx in enumerate(indices):
                col_idx = i % 5
                with cols[col_idx]:
                    # Get image and prediction
                    img = X_test[idx].reshape(28, 28)
                    true_label = y_test[idx]
                    prediction = model.predict(X_test[idx:idx+1], verbose=0)
                    pred_label = np.argmax(prediction[0])
                    confidence = prediction[0][pred_label]
                    
                    # Display image
                    fig, ax = plt.subplots(figsize=(2, 2))
                    ax.imshow(img, cmap='gray')
                    ax.axis('off')
                    st.pyplot(fig)
                    
                    # Display prediction
                    color = "green" if true_label == pred_label else "red"
                    st.markdown(f"**True:** {true_label}")
                    st.markdown(f"**Pred:** {pred_label}")
                    st.markdown(f"**Conf:** {confidence:.3f}")
                    
                    # Color indicator
                    if true_label == pred_label:
                        st.success("✅ Correct")
                    else:
                        st.error("❌ Incorrect")
    
    elif mode == "📈 Model Analysis":
        st.header("📈 Model Analysis")
        
        # Training history
        st.subheader("Training History")
        history_fig = plot_training_history(history)
        st.pyplot(history_fig)
        
        # Model architecture
        st.subheader("Model Architecture")
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        st.text('\n'.join(model_summary))
        
        # Performance by digit
        st.subheader("Performance by Digit")
        
        # Calculate accuracy for each digit
        digit_accuracy = {}
        for digit in range(10):
            mask = y_test == digit
            if np.sum(mask) > 0:
                predictions = model.predict(X_test[mask], verbose=0)
                pred_labels = np.argmax(predictions, axis=1)
                digit_accuracy[digit] = np.mean(pred_labels == digit)
        
        # Create bar chart
        digits = list(digit_accuracy.keys())
        accuracies = list(digit_accuracy.values())
        
        fig = px.bar(
            x=digits,
            y=accuracies,
            title="Model Accuracy by Digit",
            labels={'x': 'Digit', 'y': 'Accuracy'},
            color=accuracies,
            color_continuous_scale='viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display accuracy table
        st.subheader("Detailed Performance")
        performance_df = pd.DataFrame({
            'Digit': digits,
            'Accuracy': accuracies,
            'Sample Count': [np.sum(y_test == digit) for digit in digits]
        })
        st.dataframe(performance_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🔢 MNIST Digit Classifier | Built with TensorFlow & Streamlit</p>
        <p>This application demonstrates a CNN model trained on the MNIST dataset for handwritten digit recognition.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    import pandas as pd
    main()

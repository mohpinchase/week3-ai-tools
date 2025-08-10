"""
Task 1: Classical ML with Scikit-learn - Iris Species Classification
This script demonstrates a complete machine learning pipeline for iris species prediction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def load_and_explore_data():
    """
    Load the iris dataset and perform initial exploration
    """
    print("=== Loading and Exploring Iris Dataset ===")
    
    # Load the iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    # Create DataFrame for easier manipulation
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = [target_names[i] for i in y]
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {feature_names}")
    print(f"Target classes: {target_names}")
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Basic statistics
    print(f"\nDataset statistics:\n{df.describe()}")
    
    # Class distribution
    print(f"\nClass distribution:\n{df['species'].value_counts()}")
    
    return X, y, feature_names, target_names, df

def visualize_data(df, feature_names):
    """
    Create visualizations to understand the data
    """
    print("\n=== Data Visualization ===")
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')
    
    # 1. Pairplot for feature relationships
    plt.figure(figsize=(10, 8))
    sns.pairplot(df, hue='species', diag_kind='hist')
    plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Box plots for each feature by species
    for i, feature in enumerate(feature_names):
        row, col = i // 2, i % 2
        sns.boxplot(data=df, x='species', y=feature, ax=axes[row, col])
        axes[row, col].set_title(f'{feature} by Species')
        axes[row, col].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('iris_boxplots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations saved as 'iris_pairplot.png' and 'iris_boxplots.png'")

def preprocess_data(X, y, target_names):
    """
    Preprocess the data for machine learning
    """
    print("\n=== Data Preprocessing ===")
    
    # Encode labels (convert string labels to numeric)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Training set class distribution: {np.bincount(y_train)}")
    print(f"Test set class distribution: {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test, label_encoder

def train_decision_tree(X_train, X_test, y_train, y_test, feature_names, target_names):
    """
    Train a decision tree classifier and evaluate its performance
    """
    print("\n=== Training Decision Tree Classifier ===")
    
    # Initialize the decision tree classifier
    dt_classifier = DecisionTreeClassifier(
        max_depth=5,  # Limit depth to prevent overfitting
        random_state=42,
        criterion='gini'
    )
    
    # Train the model
    dt_classifier.fit(X_train, y_train)
    
    # Make predictions
    y_pred = dt_classifier.predict(X_test)
    y_pred_proba = dt_classifier.predict_proba(X_test)
    
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('iris_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Confusion matrix saved as 'iris_confusion_matrix.png'")
    
    return dt_classifier, accuracy, precision, recall, f1

def visualize_decision_tree(dt_classifier, feature_names, target_names):
    """
    Visualize the decision tree structure
    """
    print("\n=== Decision Tree Visualization ===")
    
    from sklearn.tree import plot_tree
    
    plt.figure(figsize=(20, 10))
    plot_tree(dt_classifier, 
              feature_names=feature_names,
              class_names=target_names,
              filled=True,
              rounded=True,
              fontsize=10)
    plt.savefig('iris_decision_tree.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Decision tree visualization saved as 'iris_decision_tree.png'")

def feature_importance_analysis(dt_classifier, feature_names):
    """
    Analyze and visualize feature importance
    """
    print("\n=== Feature Importance Analysis ===")
    
    # Get feature importance
    importance = dt_classifier.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("Feature Importance:")
    for idx, row in feature_importance_df.iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")
    
    # Visualize feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance_df, x='importance', y='feature')
    plt.title('Feature Importance in Decision Tree')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('iris_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Feature importance plot saved as 'iris_feature_importance.png'")

def main():
    """
    Main function to run the complete iris classification pipeline
    """
    print("Iris Species Classification using Decision Trees")
    print("=" * 50)
    
    # Step 1: Load and explore data
    X, y, feature_names, target_names, df = load_and_explore_data()
    
    # Step 2: Visualize data
    visualize_data(df, feature_names)
    
    # Step 3: Preprocess data
    X_train, X_test, y_train, y_test, label_encoder = preprocess_data(X, y, target_names)
    
    # Step 4: Train and evaluate model
    dt_classifier, accuracy, precision, recall, f1 = train_decision_tree(
        X_train, X_test, y_train, y_test, feature_names, target_names
    )
    
    # Step 5: Visualize decision tree
    visualize_decision_tree(dt_classifier, feature_names, target_names)
    
    # Step 6: Analyze feature importance
    feature_importance_analysis(dt_classifier, feature_names)
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Final Model Performance:")
    print(f"- Accuracy: {accuracy:.4f}")
    print(f"- Precision: {precision:.4f}")
    print(f"- Recall: {recall:.4f}")
    print(f"- F1-Score: {f1:.4f}")
    print(f"\nThe decision tree classifier achieved {accuracy:.2%} accuracy on the test set.")
    print("All visualizations have been saved as PNG files.")

if __name__ == "__main__":
    main()


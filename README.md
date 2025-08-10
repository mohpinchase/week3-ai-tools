# AI/ML Assignment - Week 3

This repository contains a comprehensive AI/ML assignment covering theoretical understanding, practical implementation, and ethical considerations in machine learning and deep learning.

## 📋 Assignment Overview

### Part 1: Theoretical Understanding (40%)
- **Short Answer Questions**: TensorFlow vs PyTorch, Jupyter Notebooks, spaCy
- **Comparative Analysis**: Scikit-learn vs TensorFlow

### Part 2: Practical Implementation (50%)
- **Task 1**: Classical ML with Scikit-learn (Iris Classification)
- **Task 2**: Deep Learning with TensorFlow (MNIST CNN)
- **Task 3**: NLP with spaCy (Amazon Reviews Analysis)

### Part 3: Ethics & Optimization (10%)
- **Ethical Considerations**: Bias identification and mitigation
- **Troubleshooting**: Debugging TensorFlow code

### Bonus Task (Extra 10%)
- **Streamlit Web App**: Interactive MNIST digit classifier

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install Python packages
pip install -r requirements.txt

# Install spaCy language model
python -m spacy download en_core_web_sm
```

### 2. Run Individual Tasks

#### Task 1: Iris Classification
```bash
python task1_iris_classification.py
```
**Output**: Decision tree model with accuracy, precision, recall metrics and visualizations

#### Task 2: MNIST CNN
```bash
python task2_mnist_cnn.py
```
**Output**: CNN model achieving >95% accuracy with comprehensive analysis

#### Task 3: NLP Analysis
```bash
python task3_nlp_spacy.py
```
**Output**: NER and sentiment analysis on Amazon product reviews

#### Bonus: Streamlit Web App
```bash
streamlit run bonus_streamlit_app.py
```
**Output**: Interactive web interface for MNIST digit classification

## 📁 File Structure

```
week3/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── part1_theoretical_answers.md       # Part 1: Theoretical answers
├── task1_iris_classification.py       # Task 1: Iris classification
├── task2_mnist_cnn.py                 # Task 2: MNIST CNN
├── task3_nlp_spacy.py                 # Task 3: NLP with spaCy
├── part3_ethics_optimization.md       # Part 3: Ethics & optimization
├── bonus_streamlit_app.py             # Bonus: Streamlit web app
└── generated_visualizations/          # Output images (generated when running scripts)
```

## 📊 Expected Results

### Task 1: Iris Classification
- **Accuracy**: ~96-100%
- **Visualizations**: 
  - `iris_pairplot.png` - Feature relationships
  - `iris_confusion_matrix.png` - Classification results
  - `iris_decision_tree.png` - Model structure
  - `iris_feature_importance.png` - Feature importance

### Task 2: MNIST CNN
- **Accuracy**: >95% (typically 98-99%)
- **Visualizations**:
  - `mnist_sample_images.png` - Sample digits
  - `mnist_training_history.png` - Training curves
  - `mnist_confusion_matrix.png` - Classification results
  - `mnist_predictions.png` - Sample predictions
  - `mnist_digit_accuracy.png` - Performance by digit

### Task 3: NLP Analysis
- **NER Results**: Product and brand entity extraction
- **Sentiment Analysis**: Rule-based sentiment classification
- **Visualizations**:
  - `ner_analysis_results.png` - Entity recognition results
  - `sentiment_analysis_results.png` - Sentiment distribution

## 🔧 Technical Details

### Dependencies
- **Core ML**: scikit-learn, tensorflow, numpy, pandas
- **Visualization**: matplotlib, seaborn, plotly
- **NLP**: spacy
- **Web App**: streamlit
- **Utilities**: jupyter, flask

### Model Architectures

#### Iris Decision Tree
- **Algorithm**: Decision Tree Classifier
- **Max Depth**: 5 (to prevent overfitting)
- **Criterion**: Gini impurity
- **Features**: 4 (sepal length/width, petal length/width)

#### MNIST CNN
- **Architecture**: 3 Convolutional blocks + Dense layers
- **Filters**: 32 → 64 → 128
- **Regularization**: Batch Normalization, Dropout
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy

#### spaCy NLP Pipeline
- **Model**: en_core_web_sm
- **Tasks**: Named Entity Recognition, Sentiment Analysis
- **Custom Rules**: Product and brand detection

## 🎯 Key Learning Objectives

### Part 1: Theory
- Understand differences between TensorFlow and PyTorch
- Recognize use cases for Jupyter Notebooks
- Comprehend spaCy's advantages over basic string operations
- Compare classical ML vs deep learning frameworks

### Part 2: Practice
- **Data Preprocessing**: Handle missing values, encode labels
- **Model Training**: Train and evaluate ML models
- **Visualization**: Create comprehensive data and results visualizations
- **Deep Learning**: Build and train CNN architectures
- **NLP**: Perform entity recognition and sentiment analysis

### Part 3: Ethics & Optimization
- **Bias Identification**: Recognize potential biases in ML models
- **Mitigation Strategies**: Implement fairness indicators and bias reduction
- **Debugging**: Fix common TensorFlow/PyTorch errors
- **Optimization**: Apply performance and memory optimization techniques

## 🚨 Troubleshooting

### Common Issues

1. **spaCy Model Not Found**
   ```bash
   python -m spacy download en_core_web_sm
   ```

2. **Memory Issues with MNIST**
   - Reduce batch size in `task2_mnist_cnn.py`
   - Use smaller model architecture

3. **TensorFlow GPU Issues**
   - Install CPU-only version: `pip install tensorflow-cpu`
   - Or configure GPU properly with CUDA

4. **Streamlit Canvas Issues**
   - Ensure you have the latest streamlit version
   - Try running with: `streamlit run bonus_streamlit_app.py --server.port 8501`

### Performance Tips

- **MNIST Training**: Use GPU if available for faster training
- **spaCy**: Load model once and reuse for multiple texts
- **Visualizations**: Close matplotlib figures to save memory
- **Streamlit**: Use `@st.cache_resource` for expensive computations

## 📈 Evaluation Criteria

### Part 1: Theoretical Understanding (40%)
- **Q1**: Comprehensive comparison of TensorFlow vs PyTorch
- **Q2**: Clear use cases for Jupyter Notebooks
- **Q3**: Detailed explanation of spaCy advantages
- **Comparative Analysis**: Well-structured comparison table

### Part 2: Practical Implementation (50%)
- **Task 1**: Complete ML pipeline with >90% accuracy
- **Task 2**: CNN achieving >95% accuracy with visualizations
- **Task 3**: NER and sentiment analysis with rule-based approach

### Part 3: Ethics & Optimization (10%)
- **Ethical Analysis**: Thorough bias identification and mitigation
- **Troubleshooting**: Correct debugging of provided code

### Bonus Task (Extra 10%)
- **Streamlit App**: Functional web interface with drawing capability
- **Interactive Features**: Real-time predictions and analysis

## 🎓 Learning Outcomes

Upon completion, students will be able to:

1. **Choose Appropriate Tools**: Select between TensorFlow/PyTorch based on use case
2. **Build ML Pipelines**: Complete data preprocessing to model evaluation
3. **Implement Deep Learning**: Design and train CNN architectures
4. **Perform NLP Tasks**: Extract entities and analyze sentiment
5. **Address Ethical Concerns**: Identify and mitigate AI bias
6. **Debug ML Code**: Fix common errors in deep learning frameworks
7. **Deploy Models**: Create interactive web application

## 🤝 Contributing

This is an educational assignment. For questions or improvements:
1. Review the code thoroughly
2. Test all components
3. Ensure ethical considerations are addressed
4. Document any changes made


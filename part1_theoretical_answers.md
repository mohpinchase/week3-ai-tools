# Part 1: Theoretical Understanding

## 1. Short Answer Questions

### Q1: Primary differences between TensorFlow and PyTorch

**TensorFlow:**
- Developed by Google, more production-oriented
- Static computational graphs (though eager execution is now available)
- Better deployment options (TensorFlow Serving, TensorFlow Lite)
- More comprehensive ecosystem for production
- Steeper learning curve initially

**PyTorch:**
- Developed by Facebook (Meta), more research-oriented
- Dynamic computational graphs (define-by-run)
- More Pythonic and intuitive syntax
- Better for rapid prototyping and research
- Easier debugging and dynamic control flow

**When to choose:**
- **TensorFlow**: Production deployments, mobile/edge deployment, when you need TensorFlow Serving
- **PyTorch**: Research, rapid prototyping, when you need dynamic graphs, academic work

### Q2: Use cases for Jupyter Notebooks in AI development

1. **Exploratory Data Analysis (EDA)**: Interactive data visualization, statistical analysis, and data cleaning with immediate feedback
2. **Model Prototyping**: Rapid iteration of ML models with inline code execution, visualization of results, and documentation of the development process

### Q3: How spaCy enhances NLP tasks

**Compared to basic Python string operations:**
- **Linguistic accuracy**: Uses trained models for proper tokenization, POS tagging, and dependency parsing
- **Named Entity Recognition**: Pre-trained models can identify entities like people, organizations, locations
- **Vector representations**: Provides word vectors and document vectors for semantic similarity
- **Language models**: Contextual understanding beyond simple pattern matching
- **Performance**: Optimized Cython implementation for speed
- **Pre-trained models**: Ready-to-use models for multiple languages

## 2. Comparative Analysis: Scikit-learn vs TensorFlow

| Aspect | Scikit-learn | TensorFlow |
|--------|-------------|------------|
| **Target Applications** | Classical ML algorithms (SVM, Random Forest, etc.) | Deep learning, neural networks, large-scale ML |
| **Ease of Use for Beginners** | Very easy, simple API, great documentation | Moderate to difficult, requires understanding of neural networks |
| **Community Support** | Excellent, mature community, extensive tutorials | Excellent, large community, many resources and tutorials |

**Scikit-learn**: Best for traditional ML tasks, feature engineering, and when you need interpretable models.
**TensorFlow**: Best for deep learning, when you need GPU acceleration, and for production-scale deployments.


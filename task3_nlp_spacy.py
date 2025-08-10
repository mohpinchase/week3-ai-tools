"""
Task 3: NLP with spaCy - Amazon Product Reviews Analysis
This script performs Named Entity Recognition (NER) and sentiment analysis on Amazon product reviews.
"""

import spacy
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import re
import warnings
warnings.filterwarnings('ignore')

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
    print("✅ spaCy model 'en_core_web_sm' loaded successfully")
except OSError:
    print("❌ spaCy model not found. Please install it using:")
    print("python -m spacy download en_core_web_sm")
    exit(1)

def create_sample_reviews():
    """
    Create sample Amazon product reviews for analysis
    """
    print("=== Creating Sample Amazon Product Reviews ===")
    
    reviews = [
        {
            "text": "I absolutely love this iPhone 14 Pro! The camera quality is amazing and the battery life is incredible. Apple has really outdone themselves with this model. The A16 Bionic chip makes everything so fast.",
            "rating": 5,
            "product": "iPhone 14 Pro"
        },
        {
            "text": "This Samsung Galaxy S23 is terrible. The battery drains too quickly and the camera quality is poor. I regret buying this phone. Samsung needs to improve their quality control.",
            "rating": 2,
            "product": "Samsung Galaxy S23"
        },
        {
            "text": "The Sony WH-1000XM4 headphones are fantastic! The noise cancellation is incredible and the sound quality is top-notch. Bose has some serious competition now.",
            "rating": 5,
            "product": "Sony WH-1000XM4"
        },
        {
            "text": "I bought this MacBook Pro for work and it's been a game-changer. The M2 chip is incredibly fast and the Retina display is beautiful. Apple's build quality is unmatched.",
            "rating": 5,
            "product": "MacBook Pro M2"
        },
        {
            "text": "This Dell XPS 13 laptop is okay but nothing special. The keyboard feels cheap and the battery life is disappointing. For the price, I expected better quality.",
            "rating": 3,
            "product": "Dell XPS 13"
        },
        {
            "text": "The Canon EOS R5 camera is absolutely amazing! The 8K video recording is incredible and the autofocus is lightning fast. Canon has created a masterpiece.",
            "rating": 5,
            "product": "Canon EOS R5"
        },
        {
            "text": "I'm disappointed with this Nikon Z6 camera. The menu system is confusing and the battery life is terrible. Nikon needs to improve their user interface.",
            "rating": 2,
            "product": "Nikon Z6"
        },
        {
            "text": "This Bose QuietComfort 45 headphone is excellent for travel. The comfort level is amazing and the sound quality is perfect. Bose always delivers quality products.",
            "rating": 5,
            "product": "Bose QuietComfort 45"
        },
        {
            "text": "The Microsoft Surface Pro 8 is a decent tablet but overpriced. The performance is good but the battery life could be better. Microsoft needs to work on their pricing strategy.",
            "rating": 3,
            "product": "Microsoft Surface Pro 8"
        },
        {
            "text": "I love this GoPro Hero 11 Black! The video stabilization is incredible and the image quality is outstanding. GoPro continues to innovate and impress.",
            "rating": 5,
            "product": "GoPro Hero 11 Black"
        }
    ]
    
    df = pd.DataFrame(reviews)
    print(f"Created {len(reviews)} sample reviews")
    print(f"DataFrame shape: {df.shape}")
    print("\nSample reviews:")
    for i, review in enumerate(reviews[:3]):
        print(f"\nReview {i+1}:")
        print(f"Product: {review['product']}")
        print(f"Rating: {review['rating']}/5")
        print(f"Text: {review['text'][:100]}...")
    
    return df

def perform_ner_analysis(df):
    """
    Perform Named Entity Recognition on the reviews
    """
    print("\n=== Performing Named Entity Recognition ===")
    
    # Initialize containers for entities
    all_entities = []
    entities_by_type = defaultdict(list)
    product_entities = []
    brand_entities = []
    
    for idx, row in df.iterrows():
        text = row['text']
        doc = nlp(text)
        
        # Extract entities
        review_entities = []
        for ent in doc.ents:
            entity_info = {
                'text': ent.text,
                'label': ent.label_,
                'description': spacy.explain(ent.label_),
                'review_idx': idx,
                'product': row['product'],
                'rating': row['rating']
            }
            review_entities.append(entity_info)
            all_entities.append(entity_info)
            entities_by_type[ent.label_].append(ent.text)
            
            # Categorize entities
            if ent.label_ in ['PRODUCT', 'ORG']:
                product_entities.append(entity_info)
            if ent.label_ == 'ORG':
                brand_entities.append(entity_info)
    
    # Create DataFrames
    entities_df = pd.DataFrame(all_entities)
    product_entities_df = pd.DataFrame(product_entities)
    brand_entities_df = pd.DataFrame(brand_entities)
    
    # Print results
    print(f"Total entities found: {len(all_entities)}")
    print(f"Unique entity types: {list(entities_by_type.keys())}")
    
    print(f"\nEntity types and counts:")
    for entity_type, entities in entities_by_type.items():
        print(f"{entity_type}: {len(entities)} entities")
    
    print(f"\nProduct/Brand entities found: {len(product_entities)}")
    if len(product_entities) > 0:
        print("Sample product/brand entities:")
        for entity in product_entities[:5]:
            print(f"- {entity['text']} ({entity['label']})")
    
    return entities_df, product_entities_df, brand_entities_df, entities_by_type

def perform_sentiment_analysis(df):
    """
    Perform rule-based sentiment analysis on the reviews
    """
    print("\n=== Performing Rule-based Sentiment Analysis ===")
    
    # Define sentiment words
    positive_words = {
        'love', 'amazing', 'incredible', 'fantastic', 'excellent', 'perfect', 'outstanding',
        'great', 'good', 'wonderful', 'beautiful', 'fast', 'quality', 'impressive',
        'game-changer', 'masterpiece', 'innovative', 'outdone', 'delivers'
    }
    
    negative_words = {
        'terrible', 'poor', 'disappointing', 'regret', 'cheap', 'confusing', 'overpriced',
        'bad', 'awful', 'horrible', 'worst', 'waste', 'disappointed', 'terrible'
    }
    
    # Define intensifiers
    intensifiers = {
        'absolutely', 'really', 'very', 'extremely', 'incredibly', 'seriously',
        'totally', 'completely', 'highly', 'exceptionally'
    }
    
    def analyze_sentiment(text):
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        positive_score = 0
        negative_score = 0
        
        for i, word in enumerate(words):
            # Check for positive words
            if word in positive_words:
                # Check for intensifiers
                if i > 0 and words[i-1] in intensifiers:
                    positive_score += 2
                else:
                    positive_score += 1
            
            # Check for negative words
            elif word in negative_words:
                # Check for intensifiers
                if i > 0 and words[i-1] in intensifiers:
                    negative_score += 2
                else:
                    negative_score += 1
        
        # Determine sentiment
        if positive_score > negative_score:
            return 'positive', positive_score, negative_score
        elif negative_score > positive_score:
            return 'negative', positive_score, negative_score
        else:
            return 'neutral', positive_score, negative_score
    
    # Analyze each review
    sentiment_results = []
    for idx, row in df.iterrows():
        sentiment, pos_score, neg_score = analyze_sentiment(row['text'])
        
        result = {
            'review_idx': idx,
            'product': row['product'],
            'rating': row['rating'],
            'text': row['text'][:100] + '...',
            'sentiment': sentiment,
            'positive_score': pos_score,
            'negative_score': neg_score,
            'sentiment_score': pos_score - neg_score
        }
        sentiment_results.append(result)
    
    sentiment_df = pd.DataFrame(sentiment_results)
    
    # Print results
    print(f"Sentiment analysis completed for {len(sentiment_results)} reviews")
    
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    print(f"\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        print(f"{sentiment.capitalize()}: {count} reviews")
    
    # Compare with ratings
    print(f"\nSentiment vs Rating comparison:")
    for idx, row in sentiment_df.iterrows():
        print(f"Product: {row['product']}")
        print(f"Rating: {row['rating']}/5, Sentiment: {row['sentiment']}")
        print(f"Positive score: {row['positive_score']}, Negative score: {row['negative_score']}")
        print("-" * 50)
    
    return sentiment_df

def visualize_ner_results(entities_by_type, product_entities_df):
    """
    Visualize NER results
    """
    print("\n=== Visualizing NER Results ===")
    
    # Plot entity types distribution
    entity_types = list(entities_by_type.keys())
    entity_counts = [len(entities_by_type[et]) for et in entity_types]
    
    plt.figure(figsize=(12, 8))
    
    # Subplot 1: Entity types distribution
    plt.subplot(2, 2, 1)
    bars = plt.bar(entity_types, entity_counts, color='skyblue', edgecolor='navy')
    plt.title('Distribution of Entity Types')
    plt.xlabel('Entity Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, count in zip(bars, entity_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom')
    
    # Subplot 2: Product entities by rating
    if len(product_entities_df) > 0:
        plt.subplot(2, 2, 2)
        rating_counts = product_entities_df['rating'].value_counts().sort_index()
        plt.bar(rating_counts.index, rating_counts.values, color='lightgreen', edgecolor='darkgreen')
        plt.title('Product Entities by Rating')
        plt.xlabel('Rating')
        plt.ylabel('Count')
        plt.xticks(range(1, 6))
    
    # Subplot 3: Most common entities
    plt.subplot(2, 2, 3)
    all_entity_texts = [ent['text'] for ent in product_entities_df.to_dict('records')]
    if all_entity_texts:
        entity_counter = Counter(all_entity_texts)
        top_entities = entity_counter.most_common(5)
        entities, counts = zip(*top_entities)
        plt.barh(entities, counts, color='lightcoral', edgecolor='darkred')
        plt.title('Most Common Product/Brand Entities')
        plt.xlabel('Count')
    
    # Subplot 4: Entity types pie chart
    plt.subplot(2, 2, 4)
    if entity_counts:
        plt.pie(entity_counts, labels=entity_types, autopct='%1.1f%%', startangle=90)
        plt.title('Entity Types Distribution')
    
    plt.tight_layout()
    plt.savefig('ner_analysis_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("NER visualization saved as 'ner_analysis_results.png'")

def visualize_sentiment_results(sentiment_df):
    """
    Visualize sentiment analysis results
    """
    print("\n=== Visualizing Sentiment Analysis Results ===")
    
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: Sentiment distribution
    plt.subplot(2, 3, 1)
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    colors = ['lightgreen', 'lightcoral', 'lightblue']
    plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', 
            colors=colors, startangle=90)
    plt.title('Sentiment Distribution')
    
    # Subplot 2: Sentiment vs Rating
    plt.subplot(2, 3, 2)
    sentiment_rating = sentiment_df.groupby(['rating', 'sentiment']).size().unstack(fill_value=0)
    sentiment_rating.plot(kind='bar', ax=plt.gca())
    plt.title('Sentiment by Rating')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.legend(title='Sentiment')
    plt.xticks(rotation=0)
    
    # Subplot 3: Sentiment scores distribution
    plt.subplot(2, 3, 3)
    plt.hist(sentiment_df['sentiment_score'], bins=10, color='skyblue', edgecolor='navy', alpha=0.7)
    plt.title('Distribution of Sentiment Scores')
    plt.xlabel('Sentiment Score')
    plt.ylabel('Count')
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    
    # Subplot 4: Positive vs Negative scores
    plt.subplot(2, 3, 4)
    plt.scatter(sentiment_df['positive_score'], sentiment_df['negative_score'], 
               c=sentiment_df['rating'], cmap='viridis', alpha=0.7)
    plt.colorbar(label='Rating')
    plt.title('Positive vs Negative Scores')
    plt.xlabel('Positive Score')
    plt.ylabel('Negative Score')
    
    # Subplot 5: Average sentiment score by rating
    plt.subplot(2, 3, 5)
    avg_sentiment_by_rating = sentiment_df.groupby('rating')['sentiment_score'].mean()
    plt.bar(avg_sentiment_by_rating.index, avg_sentiment_by_rating.values, 
            color='lightgreen', edgecolor='darkgreen')
    plt.title('Average Sentiment Score by Rating')
    plt.xlabel('Rating')
    plt.ylabel('Average Sentiment Score')
    plt.xticks(range(1, 6))
    
    # Subplot 6: Sentiment analysis summary
    plt.subplot(2, 3, 6)
    plt.axis('off')
    summary_text = f"""
    Sentiment Analysis Summary:
    
    Total Reviews: {len(sentiment_df)}
    
    Sentiment Distribution:
    - Positive: {sentiment_counts.get('positive', 0)} ({sentiment_counts.get('positive', 0)/len(sentiment_df)*100:.1f}%)
    - Negative: {sentiment_counts.get('negative', 0)} ({sentiment_counts.get('negative', 0)/len(sentiment_df)*100:.1f}%)
    - Neutral: {sentiment_counts.get('neutral', 0)} ({sentiment_counts.get('neutral', 0)/len(sentiment_df)*100:.1f}%)
    
    Average Sentiment Score: {sentiment_df['sentiment_score'].mean():.2f}
    """
    plt.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('sentiment_analysis_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Sentiment analysis visualization saved as 'sentiment_analysis_results.png'")

def print_detailed_analysis(entities_df, sentiment_df):
    """
    Print detailed analysis results
    """
    print("\n=== Detailed Analysis Results ===")
    
    print("\n1. NAMED ENTITY RECOGNITION RESULTS:")
    print("-" * 50)
    
    if len(entities_df) > 0:
        print(f"Total entities extracted: {len(entities_df)}")
        print(f"Entity types found: {entities_df['label'].unique()}")
        
        # Show entities by type
        for entity_type in entities_df['label'].unique():
            type_entities = entities_df[entities_df['label'] == entity_type]
            print(f"\n{entity_type} entities ({len(type_entities)}):")
            for _, entity in type_entities.iterrows():
                print(f"  - {entity['text']} (in review of {entity['product']})")
    
    print("\n2. SENTIMENT ANALYSIS RESULTS:")
    print("-" * 50)
    
    print(f"Sentiment accuracy compared to ratings:")
    correct_sentiments = 0
    for _, row in sentiment_df.iterrows():
        # Simple rule: rating >= 4 is positive, rating <= 2 is negative, rating = 3 is neutral
        expected_sentiment = 'positive' if row['rating'] >= 4 else ('negative' if row['rating'] <= 2 else 'neutral')
        if row['sentiment'] == expected_sentiment:
            correct_sentiments += 1
    
    accuracy = correct_sentiments / len(sentiment_df)
    print(f"Sentiment accuracy: {accuracy:.2%} ({correct_sentiments}/{len(sentiment_df)})")
    
    print(f"\nDetailed sentiment analysis:")
    for _, row in sentiment_df.iterrows():
        print(f"\nProduct: {row['product']}")
        print(f"Rating: {row['rating']}/5")
        print(f"Detected sentiment: {row['sentiment']}")
        print(f"Positive words: {row['positive_score']}, Negative words: {row['negative_score']}")
        print(f"Sentiment score: {row['sentiment_score']}")

def main():
    """
    Main function to run the complete NLP analysis pipeline
    """
    print("NLP Analysis of Amazon Product Reviews using spaCy")
    print("=" * 60)
    
    # Step 1: Create sample reviews
    df = create_sample_reviews()
    
    # Step 2: Perform NER analysis
    entities_df, product_entities_df, brand_entities_df, entities_by_type = perform_ner_analysis(df)
    
    # Step 3: Perform sentiment analysis
    sentiment_df = perform_sentiment_analysis(df)
    
    # Step 4: Visualize NER results
    visualize_ner_results(entities_by_type, product_entities_df)
    
    # Step 5: Visualize sentiment results
    visualize_sentiment_results(sentiment_df)
    
    # Step 6: Print detailed analysis
    print_detailed_analysis(entities_df, sentiment_df)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"✅ NER Analysis: Extracted {len(entities_df)} entities from {len(df)} reviews")
    print(f"✅ Sentiment Analysis: Analyzed sentiment for {len(sentiment_df)} reviews")
    print(f"✅ Product/Brand Detection: Found {len(product_entities_df)} product/brand mentions")
    print(f"✅ Visualizations: Created comprehensive charts and graphs")
    print(f"\nAll results have been saved and can be used for further analysis.")
    print(f"The spaCy model successfully enhanced NLP tasks beyond basic string operations!")

if __name__ == "__main__":
    main()


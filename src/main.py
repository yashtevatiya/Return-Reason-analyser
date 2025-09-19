import pandas as pd
import requests
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline
import warnings
import logging
import os

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

# Data simulation
def simulate_data():
    data = {
        'order_id': [f'ORD{1001+i}' for i in range(10)],
        'product_id': ['PROD_A', 'PROD_B', 'PROD_C', 'PROD_A', 'PROD_D', 'PROD_B', 'PROD_E', 'PROD_C', 'PROD_A', 'PROD_D'],
        'product_category': ['Apparel', 'Electronics', 'Apparel', 'Apparel', 'Home Goods', 'Electronics', 'Footwear', 'Apparel', 'Apparel', 'Home Goods'],
        'return_reason_text': [
            "The t-shirt was way too small, the sizing chart must be wrong.",
            "The headphones arrived with a crack in the casing. Completely broken.",
            "I ordered a blue dress but this one is clearly green. Wrong color sent.",
            "This is the third shirt I've ordered, the medium fits like a small.",
            "The lamp shade was bent and damaged during shipping.",
            "Sound only works in one ear after two days of use. Poor quality.",
            "These running shoes are not comfortable at all. The sole is too hard.",
            "The stitching on the sleeve came undone after the first wash.",
            "The color faded drastically after one wash. Very disappointed.",
            "The product description said it was wood, but it feels like cheap plastic."
        ],
        'image_url': [
            'https://i.imgur.com/vDAy68u.jpeg',
            'https://i.imgur.com/3bcz1ga.jpeg',
            'https://i.imgur.com/b94U5QW.jpeg',
            'https://i.imgur.com/vDAy68u.jpeg',
            'https://i.imgur.com/D4xT2vN.jpeg',
            'https://i.imgur.com/UY3S2oA.jpeg',
            'https://i.imgur.com/tHVf65h.jpeg',
            'https://i.imgur.com/eNmGk21.jpeg',
            'https://i.imgur.com/vDAy68u.jpeg',
            'https://i.imgur.com/8LpOSwt.jpeg'
        ]
    }
    return pd.DataFrame(data)

# Sentiment analysis
def analyze_sentiment(df):
    sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    df['sentiment_result'] = df['return_reason_text'].apply(lambda x: sentiment_analyzer(x)[0])
    df['sentiment'] = df['sentiment_result'].apply(lambda x: x['label'])
    df['sentiment_score'] = df['sentiment_result'].apply(lambda x: x['score'])
    return df

# Reason classification
def classify_reasons(df):
    reason_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    candidate_labels = ['Sizing Issue', 'Damaged Product', 'Wrong Item Sent', 'Poor Quality', 'Not as Described']
    def classify_reason(text):
        result = reason_classifier(text, candidate_labels)
        return result['labels'][0]
    df['classified_reason'] = df['return_reason_text'].apply(classify_reason)
    return df

# VLM analysis
def analyze_vlm(df):
    vqa_analyzer = pipeline("visual-question-answering", model="dandelin/vilt-b32-finetuned-vqa")
    def analyze_image_with_vlm(row):
        image_url = row['image_url']
        reason = row['classified_reason']
        text = row['return_reason_text']
        try:
            response = requests.get(image_url, stream=True)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
        except requests.exceptions.RequestException as e:
            return f"Error loading image: {e}"
        question = ""
        if reason == 'Damaged Product':
            question = "Is there any damage, crack, or defect in this image?"
        elif reason == 'Wrong Item Sent':
            if 'green' in text and 'blue' in text:
                question = "What color is the dress in the image?"
            else:
                return "N/A - Question logic not specific enough."
        elif reason == 'Not as Described':
            if 'wood' in text and 'plastic' in text:
                question = "What material is the object made of?"
            else:
                return "N/A - Question logic not specific enough."
        else:
            return "N/A - No VLM analysis needed for this reason."
        result = vqa_analyzer(image=image, question=question)
        return result[0]['answer']
    logging.info("Running VLM analysis... (this may take a moment)")
    df['vlm_analysis_result'] = df.apply(analyze_image_with_vlm, axis=1)
    return df

# Automated tagging
def generate_tags(df):
    def generate_automated_tag(row):
        reason = row['classified_reason']
        sentiment = row['sentiment']
        vlm_result = row['vlm_analysis_result']
        if sentiment == 'NEGATIVE':
            if reason == 'Sizing Issue':
                return 'Action: Review Sizing Chart'
            if reason == 'Damaged Product':
                return 'Action: Quality Control Flag'
            if reason == 'Poor Quality':
                return 'Action: Supplier Quality Review'
            if reason == 'Wrong Item Sent' and 'green' in vlm_result.lower():
                return 'Action: Fulfillment Error'
            if reason == 'Not as Described' and 'plastic' in vlm_result.lower():
                return 'Action: Update Product Description'
        return 'General Return'
    df['automated_tag'] = df.apply(generate_automated_tag, axis=1)
    return df

# Visualization
def visualize(df):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6))
    sns.countplot(y='automated_tag', data=df, order=df['automated_tag'].value_counts().index)
    plt.title('Distribution of Automated Action Tags', fontsize=16)
    plt.xlabel('Number of Returns', fontsize=12)
    plt.ylabel('Automated Tag', fontsize=12)
    plt.show()
    problematic_products = df[df['automated_tag'] != 'General Return']
    plt.figure(figsize=(12, 6))
    sns.countplot(y='product_id', data=problematic_products, hue='automated_tag', dodge=True)
    plt.title('Problematic Products by Action Tag', fontsize=16)
    plt.xlabel('Number of Returns', fontsize=12)
    plt.ylabel('Product ID', fontsize=12)
    plt.legend(title='Action Tag')
    plt.show()
    plt.figure(figsize=(12, 6))
    sns.countplot(y='product_category', data=df, hue='classified_reason')
    plt.title('Return Reasons by Product Category', fontsize=16)
    plt.xlabel('Number of Returns', fontsize=12)
    plt.ylabel('Product Category', fontsize=12)
    plt.show()

# Main pipeline
def main():
    logging.info("Simulating data...")
    df = simulate_data()
    logging.info("Analyzing sentiment...")
    df = analyze_sentiment(df)
    logging.info("Classifying reasons...")
    df = classify_reasons(df)
    logging.info("Analyzing images with VLM...")
    df = analyze_vlm(df)
    logging.info("Generating automated tags...")
    df = generate_tags(df)
    logging.info("Visualizing results...")
    visualize(df)
    print("\n✅ Analysis Complete!\n--- Key Insights ---")
    tag_summary = df['automated_tag'].value_counts()
    print("Tag Summary:")
    print(tag_summary)
    problem_products = df[df['automated_tag'] != 'General Return']['product_id'].value_counts()
    print("\nMost Flagged Products:")
    print(problem_products)
    print("\n--- Next Steps ---")
    print("1. Catalog Team: Review sizing charts for PROD_A based on 'Action: Review Sizing Chart' tags.")
    print("2. Quality Control: Investigate PROD_B and PROD_D for damage and quality issues.")
    print("3. Fulfillment Team: Check processes related to PROD_C to prevent sending wrong items.")
    print("4. Product Description Team: Update the description for PROD_D to accurately reflect its material.")

if __name__ == "__main__":
    main()

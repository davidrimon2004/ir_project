import cloudscraper
from bs4 import BeautifulSoup
import urllib.robotparser
import json
import time
import random
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Ensure NLTK packages are ready
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# ==========================================
# PART 1: Data Collection & Storage
# ==========================================
print("--- Starting Part 1: Scraping ---")
BASE_URL = "https://www.jumia.com.eg/laptops/?page={}#catalog-listing"
ROBOTS_URL = "https://www.jumia.com.eg/robots.txt"

# 1. Robots.txt Compliance Check
def check_robots_txt(site_url, robots_url):
    print("Checking robots.txt compliance...")
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
        is_allowed = rp.can_fetch("*", site_url)
        print(f"Scraping allowed by robots.txt: {is_allowed}")
        return is_allowed
    except Exception as e:
        print(f"Could not read robots.txt ({e}), proceeding with caution (Ethical Crawling).")
        return True

if not check_robots_txt(BASE_URL.format(1), ROBOTS_URL):
    print("robots.txt forbids scraping. Exiting to comply with ethical crawling standards.")
    exit()

# 2. Multi-page Scraping
scraper = cloudscraper.create_scraper(
    browser={'browser': 'chrome', 'platform': 'windows', 'desktop': True}
)

all_products = []
max_pages = 10  

for page in range(1, max_pages + 1):
    print(f"Scraping page {page}...")
    url = BASE_URL.format(page)
    
    try:
        response = scraper.get(url, timeout=15)
        if response.status_code != 200:
            break
            
        soup = BeautifulSoup(response.text, 'html.parser')
        items = soup.find_all('article', class_='prd _fb col c-prd') 
        
        for item in items:
            try:
                name = item.find('h3', class_='name').text.strip()
                price_str = item.find('div', class_='prc').text.strip()
                
                product = {
                    "product_name": name,
                    "price_raw": price_str,
                    "category": "Laptops",
                    "source": "Jumia"
                }
                all_products.append(product)
            except AttributeError:
                continue 
            
    except Exception as e:
        print(f"Request failed: {e}")
        break
        
    time.sleep(random.uniform(3.5, 6.5)) # Ethical randomized delay

# 3. Data Storage (JSON)
with open('jumia_laptops.json', 'w', encoding='utf-8') as f:
    json.dump(all_products, f, indent=4)
print(f"Scraped and saved {len(all_products)} records to 'jumia_laptops.json'.\n")


# ==========================================
# PART 2: Data Cleaning & Preprocessing
# ==========================================
print("--- Starting Part 2: Data Cleaning ---")
df = pd.read_json('jumia_laptops.json')

# Data Quality: Remove duplicates
df = df.drop_duplicates(subset=['product_name'])

# Data Quality: Extract numerical price (e.g., "EGP 24,999.00" -> 24999.00)
df['price_cleaned'] = df['price_raw'].str.replace(',', '', regex=False).str.extract(r'(\d+\.?\d*)')[0].astype(float)

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower() # Normalization
    text = text.translate(str.maketrans('', '', string.punctuation)) # Clean noisy punctuation
    tokens = word_tokenize(text) # Tokenization
    clean_tokens = [word for word in tokens if word not in stop_words] # Stopword removal
    return " ".join(clean_tokens)

# Apply preprocessing pipeline
df['processed_name'] = df['product_name'].apply(preprocess_text)

df.to_csv('cleaned_jumia_data.csv', index=False)
print("Data cleaned and saved to 'cleaned_jumia_data.csv'.\n")


# ==========================================
# PART 3: Exploratory Data Analysis & Viz
# ==========================================
print("--- Starting Part 3: Exploratory Data Analysis ---")

# EDA: Statistical Summary
print("1. Statistical Summary of Prices (EGP):")
print(df['price_cleaned'].describe())

# EDA: Keyword Frequency Analysis 
all_words = " ".join(df['processed_name'].dropna()).split()
word_counts = Counter(all_words)
top_keywords = word_counts.most_common(10)

print("\n2. Top 10 Most Common Keywords in Laptop Names:")
for word, count in top_keywords:
    print(f"- {word}: {count}")

# Data Visualization & Interpretation
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.histplot(df['price_cleaned'].dropna(), bins=20, kde=True, color='purple')
plt.title('Jumia Laptop Price Distribution (EGP)')
plt.xlabel('Price (EGP)')
plt.ylabel('Number of Laptops')

plt.subplot(1, 2, 2)
keywords, counts = zip(*top_keywords)
sns.barplot(x=list(counts), y=list(keywords), palette='magma')
plt.title('Top 10 Keywords in Jumia Laptops')
plt.xlabel('Frequency')
plt.ylabel('Keyword')

plt.tight_layout()
plt.savefig('jumia_eda_visualizations.png')
print("\nSuccess! Saved visualizations as 'jumia_eda_visualizations.png'.")
plt.show()
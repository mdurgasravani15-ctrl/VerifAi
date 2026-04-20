"""
=============================================================
  VERIFAI — Model Training Script
  Trains: Logistic Regression, Random Forest, SVM
=============================================================

ISOT Dataset (44,000 articles, ~95% accuracy):
  1. Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  2. Place True.csv and Fake.csv inside the data/ folder
  3. Run: python train_model.py

Without ISOT: uses 40 built-in sample articles (lower accuracy, good for testing)
"""

import re, os, pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.calibration import CalibratedClassifierCV

os.makedirs('models', exist_ok=True)

STOPWORDS = set([
    "a","about","above","after","again","against","all","am","an","and","any",
    "are","as","at","be","because","been","before","being","below","between",
    "both","but","by","did","do","does","doing","down","during","each","few",
    "for","from","further","get","got","had","has","have","having","he","her",
    "here","hers","herself","him","himself","his","how","i","if","in","into",
    "is","it","its","itself","me","more","most","my","myself","no","nor","not",
    "of","off","on","once","only","or","other","our","ours","ourselves","out",
    "over","own","same","she","should","so","some","such","than","that","the",
    "their","theirs","them","themselves","then","there","these","they","this",
    "those","through","to","too","under","until","up","very","was","we","were",
    "what","when","where","which","while","who","whom","why","will","with",
    "you","your","yours","yourself","yourselves","said","says","also","just",
    "one","two","three","us","s","t","can","now","d","ll","m","o","re","ve"
])


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def get_sample_dataset():
    fake = [
        ("BREAKING: Scientists CONFIRM vaccines cause autism in 9 out of 10 children, government hiding truth!", "FAKE"),
        ("SHOCKING: Obama secretly funded ISIS with taxpayer money, whistleblower reveals explosive documents!", "FAKE"),
        ("Miracle cure: Drinking bleach DESTROYS cancer cells in minutes, doctors don't want you to know!", "FAKE"),
        ("ALERT: 5G towers spreading COVID-19 on purpose as part of globalist depopulation agenda!", "FAKE"),
        ("EXPOSED: NASA admits moon landing was FILMED in Hollywood studio by Stanley Kubrick!", "FAKE"),
        ("George Soros CAUGHT paying protestors $15/hour to riot across American cities, leaked memo shows!", "FAKE"),
        ("BOMBSHELL: Bill Gates microchip found inside COVID vaccine by independent researchers!", "FAKE"),
        ("URGENT: Deep state plotting to steal election using millions of fake mail-in ballots!", "FAKE"),
        ("Scientists CONFIRM: Earth is actually flat, globe theory is 500-year-old conspiracy!", "FAKE"),
        ("EXCLUSIVE: Hillary Clinton runs secret child trafficking ring from pizza restaurant basement!", "FAKE"),
        ("Doctors FURIOUS: This one weird trick cures diabetes overnight, big pharma suppressing it!", "FAKE"),
        ("PROOF: Climate change is hoax invented by China to destroy American manufacturing!", "FAKE"),
        ("REVEALED: Chemtrails contain mind-control chemicals to make population docile!", "FAKE"),
        ("Secret government document shows immigration plan to replace white Americans with foreigners!", "FAKE"),
        ("MASSIVE FRAUD: Dominion voting machines flipped millions of Trump votes to Biden!", "FAKE"),
        ("Scientists discover drinking coffee cures all cancers, pharmaceutical industry buries study!", "FAKE"),
        ("Hollywood elites sacrifice children in satanic rituals, insider finally speaks out!", "FAKE"),
        ("BREAKING: IRS confirms Bill Gates pays zero taxes due to secret offshore accounts!", "FAKE"),
        ("FBI whistleblower reveals Obama ordered assassination of journalist to hide scandals!", "FAKE"),
        ("Quantum scientists prove prayer literally changes physical reality, atheists in denial!", "FAKE"),
    ]
    real = [
        ("The Federal Reserve raised interest rates by 25 basis points, citing persistent inflation concerns.", "REAL"),
        ("Researchers at Johns Hopkins published findings showing immunotherapy reduced tumor size in 60% of participants.", "REAL"),
        ("The United Nations climate conference concluded with 195 nations agreeing to reduce carbon emissions by 43% before 2030.", "REAL"),
        ("Apple reported quarterly earnings of $97.3 billion, slightly below analyst expectations, with iPhone sales declining 3%.", "REAL"),
        ("The Supreme Court ruled 6-3 that states cannot impose additional restrictions on congressional candidates.", "REAL"),
        ("NASA's Perseverance rover collected its 23rd rock sample from Mars's Jezero Crater.", "REAL"),
        ("The Bureau of Labor Statistics reported the U.S. economy added 187,000 jobs in July, with unemployment at 3.5%.", "REAL"),
        ("WHO officials stated that global measles cases rose 18% in 2023, linked to pandemic-related vaccination disruptions.", "REAL"),
        ("Congressional negotiators reached a bipartisan agreement on a $1.2 trillion infrastructure bill.", "REAL"),
        ("A study in The Lancet found daily low-dose aspirin does not reduce cardiovascular events in healthy older adults.", "REAL"),
        ("European Union regulators fined Meta Platforms 1.2 billion euros for violating data protection rules.", "REAL"),
        ("The International Monetary Fund revised its global growth forecast downward to 2.8%.", "REAL"),
        ("Pentagon officials confirmed airstrikes on Islamic State infrastructure in northeastern Syria.", "REAL"),
        ("The CDC updated its guidelines on COVID-19 boosters for adults over 65 and immunocompromised individuals.", "REAL"),
        ("Amazon announced it would lay off approximately 9,000 employees across its cloud computing and advertising divisions.", "REAL"),
        ("Astronomers using James Webb Space Telescope detected water vapor in the atmosphere of exoplanet K2-18b.", "REAL"),
        ("The World Trade Organization reported global merchandise trade volumes grew 1.7% in 2023.", "REAL"),
        ("President Biden signed the Inflation Reduction Act, which includes $369 billion in clean energy investments.", "REAL"),
        ("South Korean authorities confirmed North Korea launched two ballistic missiles into the sea east of the Korean peninsula.", "REAL"),
        ("The FDA approved a new Alzheimer's drug shown to slow cognitive decline by 27% over 18 months.", "REAL"),
    ]
    data = fake + real
    df = pd.DataFrame(data, columns=["text", "label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def load_isot_dataset():
    true_path = os.path.join('data', 'True.csv')
    fake_path = os.path.join('data', 'Fake.csv')
    if not (os.path.exists(true_path) and os.path.exists(fake_path)):
        return None
    print("Loading ISOT dataset...")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)
    true_df['label'] = 'REAL'
    fake_df['label'] = 'FAKE'
    # Use 'text' column if exists, else combine title+text
    for df in [true_df, fake_df]:
        if 'text' not in df.columns and 'title' in df.columns:
            df['text'] = df['title']
        elif 'text' in df.columns and 'title' in df.columns:
            df['text'] = df['title'] + ' ' + df['text'].fillna('')
    combined = pd.concat([
        true_df[['text','label']],
        fake_df[['text','label']]
    ], ignore_index=True)
    combined = combined.dropna(subset=['text'])
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


def load_feedback_data():
    feedback_path = 'feedback.json'
    if not os.path.exists(feedback_path):
        return []
    with open(feedback_path) as f:
        return json.load(f)


def train_all(df):
    print(f"\n📊 Dataset: {len(df)} articles")
    df['clean_text'] = df['text'].apply(clean_text)
    df['label_num']  = df['label'].map({'FAKE': 0, 'REAL': 1})

    X = df['clean_text'].values
    y = df['label_num'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_defs = {
        'logistic_regression': {
            'name': 'Logistic Regression',
            'pipeline': Pipeline([
                ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1,2), sublinear_tf=True, min_df=1)),
                ('clf',   LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ])
        },
        'random_forest': {
            'name': 'Random Forest',
            'pipeline': Pipeline([
                ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2), sublinear_tf=True, min_df=1)),
                ('clf',   RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ])
        },
        'svm': {
            'name': 'SVM',
            'pipeline': Pipeline([
                ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1,2), sublinear_tf=True, min_df=1)),
                ('clf',   CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000))),
            ])
        },
    }

    print("\n🤖 Training models...\n")
    for key, info in model_defs.items():
        name = info['name']
        pipeline = info['pipeline']
        print(f"  ⏳ {name}...", end=' ', flush=True)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = round(accuracy_score(y_test, y_pred) * 100, 2)
        print(f"✅  Accuracy: {acc}%")
        with open(f'models/{key}.pkl', 'wb') as f:
            pickle.dump({'pipeline': pipeline, 'accuracy': acc, 'name': name, 'key': key}, f)

    print("\n✅  All models saved to models/\n")


if __name__ == '__main__':
    import json
    df = load_isot_dataset()
    if df is None:
        print("⚠️  ISOT dataset not found — using 40 sample articles.")
        print("    For 95%+ accuracy, download from Kaggle and place True.csv + Fake.csv in data/\n")
        df = get_sample_dataset()
    train_all(df)

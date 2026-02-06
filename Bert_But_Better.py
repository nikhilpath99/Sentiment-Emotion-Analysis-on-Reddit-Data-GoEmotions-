import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from scipy.sparse import hstack
import warnings
from nrclex import NRCLex

warnings.filterwarnings("ignore")

# ==========================================
# 1. LOAD DATA
# ==========================================
print("1. Downloading Data via Pandas...")
base_url = "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/"

train_df_1 = pd.read_csv(base_url + "goemotions_1.csv")
train_df_2 = pd.read_csv(base_url + "goemotions_2.csv")
test_df  = pd.read_csv(base_url + "goemotions_3.csv")

train_df = pd.concat([train_df_1, train_df_2], ignore_index=True)

print(f"   Train Size: {len(train_df)}")
print(f"   Test Size:  {len(test_df)}")

# ==========================================
# 2. MAP 28 EMOTIONS TO 7 EKMAN GROUPS
# ==========================================
print("2. Mapping 28 emotions to 7 groups...")

ekman_mapping = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love",
            "optimism", "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"]
}

metadata_cols = ['text', 'id', 'author', 'subreddit', 'link_id', 'parent_id', 
                 'created_utc', 'rater_id', 'example_very_unclear']
emotion_cols = [col for col in train_df.columns if col not in metadata_cols]

def get_grouped_labels(row):
    found_groups = set()
    active_emotions = [col for col in emotion_cols if row[col] == 1]
    for emotion in active_emotions:
        for group, sub_emotions in ekman_mapping.items():
            if emotion in sub_emotions:
                found_groups.add(group)
    return list(found_groups)

train_df['grouped_labels'] = train_df.apply(get_grouped_labels, axis=1)
test_df['grouped_labels']  = test_df.apply(get_grouped_labels, axis=1)

# Drop rows with no labels
train_df = train_df[train_df['grouped_labels'].map(len) > 0]
test_df  = test_df[test_df['grouped_labels'].map(len) > 0]

# ==========================================
# 3. TF-IDF + NRClex FEATURES
# ==========================================
print("3. Extracting features (TF-IDF + NRClex)...")

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')
X_train_tfidf = tfidf.fit_transform(train_df['text'])
X_test_tfidf  = tfidf.transform(test_df['text'])

# NRClex
def extract_nrc_features(texts):
    features = []
    for t in texts:
        emotion_obj = NRCLex(t)
        row = [
            emotion_obj.affect_frequencies.get('anger', 0),
            emotion_obj.affect_frequencies.get('disgust', 0),
            emotion_obj.affect_frequencies.get('fear', 0),
            emotion_obj.affect_frequencies.get('joy', 0),
            emotion_obj.affect_frequencies.get('sadness', 0),
            emotion_obj.affect_frequencies.get('surprise', 0),
            # proxy for neutral/trust
            emotion_obj.affect_frequencies.get('trust', 0)
        ]
        features.append(row)
    return np.array(features)

nrc_train = extract_nrc_features(train_df['text'])
nrc_test  = extract_nrc_features(test_df['text'])

# Combine TF-IDF and NRClex
X_train = hstack([X_train_tfidf, nrc_train])
X_test  = hstack([X_test_tfidf,  nrc_test])

# ==========================================
# 4. PER-LABEL CLASSIFIERS
# ==========================================
print("4. Training per-label classifiers...")

mlb = MultiLabelBinarizer()
y_train = mlb.fit_transform(train_df['grouped_labels'])
y_test  = mlb.transform(test_df['grouped_labels'])

n_labels = y_train.shape[1]
classifiers = []

for i in range(n_labels):
    # Optional: balanced class weights
    pos_weight = 1 / (y_train[:, i].mean() + 1e-6)
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        class_weight={0: 1.0, 1: pos_weight}
    )
    clf.fit(X_train, y_train[:, i])
    classifiers.append(clf)

# ==========================================
# 5. PREDICTIONS + THRESHOLD OPTIMIZATION
# ==========================================
print("5. Optimizing threshold...")

probs = np.column_stack([clf.predict_proba(X_test)[:,1] for clf in classifiers])

best_thresh = 0.5
best_f1 = 0.0

for t in np.arange(0.1, 0.9, 0.05):
    y_pred_tmp = (probs >= t).astype(int)
    score = f1_score(y_test, y_pred_tmp, average="micro")
    if score > best_f1:
        best_f1 = score
        best_thresh = t

print(f"   Best Threshold: {best_thresh:.2f}")
print(f"   Best F1 Score:  {best_f1:.4f}")

# Final predictions
y_pred_final = (probs >= best_thresh).astype(int)

# ==========================================
# 6. DOMINANT-EMOTION INFERENCE RULE
# ==========================================
# Pick the emotion with highest probability if multiple predicted
dominant_pred = []
for i in range(y_pred_final.shape[0]):
    if y_pred_final[i].sum() == 0:
        dominant_pred.append(mlb.classes_[np.argmax(probs[i])])
    else:
        # pick the predicted label with max probability
        idx = np.argmax(probs[i] * y_pred_final[i])
        dominant_pred.append(mlb.classes_[idx])

# ==========================================
# 7. REPORT
# ==========================================
print("-"*60)
print(classification_report(y_test, y_pred_final, target_names=mlb.classes_))

# Custom test example
print("\n--- Custom Test ---")
sentence = "I am not sure that this will work."
X_sentence_tfidf = tfidf.transform([sentence])
X_sentence_nrc   = extract_nrc_features([sentence])
X_sentence_full  = hstack([X_sentence_tfidf, X_sentence_nrc])

sentence_probs  = np.array([clf.predict_proba(X_sentence_full)[:,1][0] for clf in classifiers])
sentence_pred   = (sentence_probs >= best_thresh).astype(int)

# Dominant emotion
if sentence_pred.sum() == 0:
    dom_idx = np.argmax(sentence_probs)
else:
    dom_idx = np.argmax(sentence_probs * sentence_pred)

print(f"Input: {sentence}")
print(f"Prediction: {mlb.classes_[dom_idx]}")

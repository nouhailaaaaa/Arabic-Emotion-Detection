
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_features(X_train, X_dev, X_test):
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        max_features=None,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_dev_tfidf = vectorizer.transform(X_dev)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_dev_tfidf, X_test_tfidf, vectorizer

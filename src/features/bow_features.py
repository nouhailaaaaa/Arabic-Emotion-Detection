
from sklearn.feature_extraction.text import CountVectorizer


def create_bow_features(X_train, X_dev, X_test):
    vectorizer = CountVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2)
    )

    X_train_bow = vectorizer.fit_transform(X_train)
    X_dev_bow = vectorizer.transform(X_dev)
    X_test_bow = vectorizer.transform(X_test)

    return X_train_bow, X_dev_bow, X_test_bow, vectorizer


import re
from nltk.corpus import stopwords


def normalize_stopword(word):
    """Normaliser un mot arabe pour correspondre au texte prétraité."""
    word = re.sub(r"[إأآٱ]", "ا", word)
    word = re.sub(r"ى", "ي", word)
    word = re.sub(r"ؤ", "و", word)
    word = re.sub(r"ئ", "ي", word)
    word = re.sub(r"[\u064B-\u065F\u0670]", "", word)
    return word


# Charger les stopwords arabes
arabic_stopwords = set(stopwords.words("arabic"))

# Mots de négation à conserver
negation_words = {
    "لا", "لم", "لن", "ما", "ليس",
    "لست", "ليست", "لسنا", "لستم",
    "مش", "مو",
    "ابدا", "جدا"
}

# Normaliser les stopwords
arabic_stopwords = {
    normalize_stopword(word) for word in arabic_stopwords
}

# Normaliser également les négations protégées
negation_words = {
    normalize_stopword(word) for word in negation_words
}

# Retirer les négations de la liste des stopwords
arabic_stopwords -= negation_words


def remove_arabic_stopwords(tokens):
    """Supprimer les stopwords sans supprimer les négations."""
    return [
        token for token in tokens
        if normalize_stopword(token) not in arabic_stopwords
    ]

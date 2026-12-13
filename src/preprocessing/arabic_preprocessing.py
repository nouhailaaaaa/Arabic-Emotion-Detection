
import re
import unicodedata
import regex
from src.preprocessing.arabic_stopwords import remove_arabic_stopwords

def clean_arabic_text(text):
    """
    Nettoyage initial d'un tweet arabe.
    """

    # Vérifier que le texte est une chaîne
    if not isinstance(text, str):
        return ""

    # Normaliser les caractères Unicode
    text = unicodedata.normalize("NFKC", text)

    # Supprimer les URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Supprimer les mentions Twitter
    text = re.sub(r"@\w+", " ", text)

    # Conserver le mot du hashtag, supprimer seulement #
    text = text.replace("#", "")

    # Supprimer les caractères de contrôle invisibles
    text = re.sub(r"[\u200e\u200f\u202a-\u202e]", "", text)

    # Réduire les espaces multiples
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_arabic_text(text):
    """
    Normalisation légère de l'écriture arabe.
    """

    # Normaliser certaines variantes de lettres
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)

    # Supprimer les diacritiques arabes (tashkeel)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)

    # Réduire les répétitions excessives de lettres
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    return text


def preprocess_text(text):
    """
    Pipeline initial de prétraitement.
    """

    text = clean_arabic_text(text)
    text = normalize_arabic_text(text)

    return text




def tokenize_arabic_text(text):
    pattern = r'\p{Arabic}+|[A-Za-z0-9]+|\X'
    tokens = regex.findall(pattern, text)

    # Ignorer les espaces
    tokens = [token for token in tokens if not token.isspace()]

    return tokens



def full_preprocessing(text):
    # Nettoyage et normalisation
    text = preprocess_text(text)

    # Tokenisation
    tokens = tokenize_arabic_text(text)

    # Suppression des stopwords
    tokens = remove_arabic_stopwords(tokens)

    return " ".join(tokens)
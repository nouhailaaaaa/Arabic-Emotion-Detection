
from src.preprocessing.arabic_preprocessing import full_preprocessing

tweets = [
    "أنا لا أريد أن أحزن أبداً",
    "أشعر بالسعادة والحب اليوم ❤️",
    "لم أكن أتوقع هذا الخوف والتوتر",
    "مش قادر نتحمل هذا الوضع",
    "الحياة جميلة وأتمنى النجاح للجميع"
]

for tweet in tweets:
    print("Original :", tweet)
    print("Processed:", full_preprocessing(tweet))
    print("-" * 60)

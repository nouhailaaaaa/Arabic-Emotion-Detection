
import pandas as pd

# Les 11 émotions du dataset
EMOTION_COLUMNS = [
    "anger",
    "anticipation",
    "disgust",
    "fear",
    "joy",
    "love",
    "optimism",
    "pessimism",
    "sadness",
    "surprise",
    "trust"
]


def prepare_labels(train, dev, test):
    y_train = train[EMOTION_COLUMNS]
    y_dev = dev[EMOTION_COLUMNS]
    y_test = test[EMOTION_COLUMNS]

    return y_train, y_dev, y_test

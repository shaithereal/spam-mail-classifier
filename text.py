"""Text cleaning shared by training and prediction, so both see the same input."""
import re

URL = re.compile(r"(?:https?\s*:\s*/\s*/|www\s*\.)\s*\S+", re.I)
EMAIL = re.compile(r"\S+\s?@\s?\S+")
MONEY = re.compile(r"[$£€₹]\s?\d[\d,.]*")
NUMBER = re.compile(r"\d[\d,.]*")
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")

# The normal mail in the dataset all comes from one company. Left in, these words
# would teach the model "mentions Enron = not spam", which is useless elsewhere.
COMPANY_WORDS = re.compile(
    r"\b(enron\w*|ect|hou|vince|kaminski|daren|farmer|louise|kitchen|beck|sally|hpl|corp)\b", re.I
)


def clean(text: str) -> str:
    """Lowercase, and swap links, addresses, amounts and numbers for placeholder words."""
    text = TAG.sub(" ", text or "")
    text = URL.sub(" linktoken ", text)
    text = EMAIL.sub(" emailtoken ", text)
    text = MONEY.sub(" moneytoken ", text)
    text = NUMBER.sub(" numtoken ", text)
    text = COMPANY_WORDS.sub(" ", text)
    return SPACE.sub(" ", text.lower()).strip()

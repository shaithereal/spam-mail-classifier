import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import MAX_CHARS, app
from classifier import classify
from text import clean

SPAM = "Congratulations! You won a $5,000 cash prize. Click http://claim.example now for your free reward, limited offer!"
NORMAL = "Hi team, attached is the agenda for Monday's project meeting. Let me know if you want to add anything. Thanks"


@pytest.fixture
def client():
    return app.test_client()


def test_cleaning_replaces_links_amounts_and_addresses():
    out = clean("Pay $500 at http://x.example or mail me@x.example 42")
    assert out == "pay moneytoken at linktoken or mail emailtoken numtoken"


def test_company_words_are_removed():
    assert "enron" not in clean("Enron meeting with Vince")


def test_spam_and_normal():
    assert classify(SPAM)["label"] == "spam"
    assert classify(NORMAL)["label"] == "not spam"


def test_reasons_come_from_the_message():
    assert classify(SPAM)["reasons"]


def test_text_with_no_known_words_is_unknown():
    assert classify("!!! ???")["label"] == "unknown"


def test_page_loads(client):
    assert b"Spam Mail Classifier" in client.get("/").data


def test_api(client):
    assert client.post("/api/classify", json={"message": SPAM}).get_json()["label"] == "spam"


@pytest.mark.parametrize("body", [{}, {"message": "  "}, {"message": 5}, [1]])
def test_bad_input_is_refused(client, body):
    assert client.post("/api/classify", json=body).status_code == 400


def test_long_message_is_refused(client):
    assert client.post("/api/classify", json={"message": "a" * (MAX_CHARS + 1)}).status_code == 413

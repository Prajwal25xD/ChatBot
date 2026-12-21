import pytest

from app.services.overview import is_overview_request, is_why_question


@pytest.mark.parametrize("text", [
    "Explain me this document", "What can you explain from this docu,ent", "summarize the pdf",
    "can you find me important terms in this and summarize this entire pdf",
    "What is this document about?", "give me an overview of the uploaded files",
])
def test_overview_requests_are_detected(text):
    assert is_overview_request(text)


@pytest.mark.parametrize("text", [
    "What is the password length in this document?", "Explain the parental leave policy",
    "Explain backpropagation from the notes", "How long is the probation period?",
])
def test_specific_questions_are_not_overviews(text):
    assert not is_overview_request(text)


def test_why_questions_are_answered_about_the_assistant():
    assert is_why_question("The provided sources cover only 8 sections, so a summary is not possible. why this is not possible")
    assert is_why_question("why cant you")
    assert not is_why_question("Why does the vanishing gradient problem happen?")

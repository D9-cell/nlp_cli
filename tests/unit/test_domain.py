import pytest

from nlp_cli.domain.models import EntityResult


class TestEntityResult:
    def test_immutability(self):
        result = EntityResult("text", "label", 0, 5, 1.0)
        with pytest.raises(AttributeError):
            result.text = "new"

    def test_field_assignment(self):
        result = EntityResult("Apple", "ORG", 0, 5, 0.9)
        assert result.text == "Apple"
        assert result.label == "ORG"
        assert result.start == 0
        assert result.end == 5
        assert result.score == 0.9
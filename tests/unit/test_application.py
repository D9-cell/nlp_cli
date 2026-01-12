import pytest
from unittest.mock import Mock

from nlp_cli.domain.models import EntityResult
from nlp_cli.application.model_manager import ModelManager
from nlp_cli.application.ner_service import NERService
from nlp_cli.core.exceptions import ModelError


class TestModelManager:
    def test_raises_error_when_no_engine(self):
        manager = ModelManager()
        with pytest.raises(ModelError, match="No NER engine is set"):
            manager.extract("text", ["label"])

    def test_delegates_extract_correctly(self):
        manager = ModelManager()
        mock_engine = Mock()
        expected_result = [EntityResult("test", "LABEL", 0, 4, 1.0)]
        mock_engine.extract.return_value = expected_result
        manager.set_engine(mock_engine)
        
        result = manager.extract("test text", ["LABEL"])
        
        mock_engine.extract.assert_called_once_with("test text", ["LABEL"])
        assert result == expected_result

    def test_switching_engines_replaces_behavior(self):
        manager = ModelManager()
        
        # First engine
        mock_engine1 = Mock()
        mock_engine1.extract.return_value = [EntityResult("old", "OLD", 0, 3, 1.0)]
        manager.set_engine(mock_engine1)
        result1 = manager.extract("old", ["OLD"])
        assert result1[0].text == "old"
        
        # Switch to second engine
        mock_engine2 = Mock()
        mock_engine2.extract.return_value = [EntityResult("new", "NEW", 0, 3, 1.0)]
        manager.set_engine(mock_engine2)
        result2 = manager.extract("new", ["NEW"])
        assert result2[0].text == "new"
        
        # Verify both engines were called
        mock_engine1.extract.assert_called_once()
        mock_engine2.extract.assert_called_once()


class TestNERService:
    def test_delegates_calls_correctly(self):
        mock_manager = Mock()
        expected_result = [EntityResult("service", "SVC", 0, 7, 1.0)]
        mock_manager.extract.return_value = expected_result
        service = NERService(mock_manager)
        
        result = service.extract_entities("service test", ["SVC"])
        
        mock_manager.extract.assert_called_once_with("service test", ["SVC"])
        assert result == expected_result

    def test_does_not_mutate_inputs(self):
        mock_manager = Mock()
        mock_manager.extract.return_value = []
        service = NERService(mock_manager)
        
        text = "immutable"
        labels = ["TEST"]
        original_text = text
        original_labels = labels.copy()
        
        service.extract_entities(text, labels)
        
        assert text == original_text
        assert labels == original_labels
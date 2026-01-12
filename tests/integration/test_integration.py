import pytest
from numbers import Number

from nlp_cli.infrastructure.huggingface.gliner import GLiNEREngine
from nlp_cli.infrastructure.huggingface.bert import BERTNEREngine
from nlp_cli.domain.models import EntityResult


class TestGLiNERSmoke:
    def test_gliner_instantiation_and_extraction(self):
        """Smoke test for GLiNER engine instantiation and basic extraction."""
        try:
            engine = GLiNEREngine()
        except Exception as e:
            pytest.skip(f"GLiNER model load failed: {e}")
        
        # Test with short text
        text = "John works at Apple"
        labels = ["PERSON", "ORG"]
        
        try:
            results = engine.extract(text, labels)
            
            # Assert basic structure
            assert isinstance(results, list)
            for result in results:
                assert isinstance(result, EntityResult)
                assert isinstance(result.text, str)
                assert isinstance(result.label, str)
                assert isinstance(result.start, int)
                assert isinstance(result.end, int)
                assert isinstance(result.score, Number)
                assert result.start >= 0
                assert result.end > result.start
                assert 0.0 <= result.score <= 1.0
        except Exception as e:
            pytest.fail(f"GLiNER extraction failed: {e}")


class TestBERTSmoke:
    def test_bert_instantiation_and_extraction(self):
        """Smoke test for BERT engine instantiation and basic extraction."""
        try:
            engine = BERTNEREngine()
        except Exception as e:
            pytest.skip(f"BERT model load failed: {e}")
        
        # Test with short text
        text = "John works at Apple"
        
        try:
            results = engine.extract(text, [])  # BERT ignores labels
            
            # Assert basic structure
            assert isinstance(results, list)
            for result in results:
                assert isinstance(result, EntityResult)
                assert isinstance(result.text, str)
                assert isinstance(result.label, str)
                assert isinstance(result.start, int)
                assert isinstance(result.end, int)
                assert isinstance(result.score, Number)
                assert result.start >= 0
                assert result.end > result.start
                assert 0.0 <= result.score <= 1.0
        except Exception as e:
            pytest.fail(f"BERT extraction failed: {e}")
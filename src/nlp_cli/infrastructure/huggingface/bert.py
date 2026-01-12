from typing import List, Dict, Any

from ...domain.ner_engine import NEREngine
from ...domain.models import EntityResult
from ...core.exceptions import ModelError

import logging


class BERTNEREngine(NEREngine):
    """BERT-based NER engine implementation using Hugging Face transformers.
    
    Unlike GLiNER, BERT models use fixed label sets (typically PER, ORG, LOC, MISC)
    and ignore user-provided labels, returning all detected entities.
    """

    def __init__(self, model_name: str = "dslim/bert-base-NER") -> None:
        self.model_name = model_name
        self.pipeline = None
        self.logger = logging.getLogger(__name__)

    def _load_pipeline(self) -> None:
        """Lazy-load the BERT NER pipeline."""
        if self.pipeline is None:
            self.logger.debug(f"Loading BERT NER pipeline: {self.model_name}")
            try:
                from transformers import pipeline
                self.pipeline = pipeline("token-classification", model=self.model_name, device=-1)
                self.logger.info(f"Successfully loaded BERT NER pipeline: {self.model_name}")
            except Exception as e:
                self.logger.error(f"Failed to load BERT NER pipeline {self.model_name}: {e}")
                raise ModelError(f"Failed to load model {self.model_name}: {e}")

    def extract(self, text: str, labels: List[str]) -> List[EntityResult]:
        """Extract entities from text using BERT NER.
        
        Note: BERT models use fixed label sets. User-provided labels are ignored,
        and all detected entities are returned. Filtering should be done at a higher level if needed.
        """
        if not text:
            self.logger.debug("Empty text provided, returning empty results")
            return []
        self.logger.warning("BERT model uses fixed labels, ignoring user-provided labels and returning all detected entities")
        self.logger.debug(f"Extracting entities from text of length {len(text)}")
        self._load_pipeline()
        try:
            predictions = self.pipeline(text)
            results = self._aggregate_predictions(predictions)
            self.logger.debug(f"Extracted {len(results)} entities")
            return results
        except Exception as e:
            self.logger.error(f"Error during BERT NER extraction: {e}")
            raise ModelError(f"Extraction failed: {e}")

    def _aggregate_predictions(self, predictions: List[Dict[str, Any]]) -> List[EntityResult]:
        """Aggregate token predictions into span-level entities."""
        entities = []
        current_entity: Dict[str, Any] = {}
        
        for pred in predictions:
            label = pred['entity']
            # Normalize label: remove B-/I- prefixes
            if label.startswith('B-') or label.startswith('I-'):
                norm_label = label[2:]
            else:
                norm_label = label
            
            # For BERT, include all detected entities (no filtering by user labels)
            
            # Check if continuing current entity
            if (current_entity and 
                current_entity['label'] == norm_label and 
                pred['start'] == current_entity['end']):
                # Extend entity
                current_entity['text'] += pred['word']
                current_entity['end'] = pred['end']
                current_entity['score'] = max(current_entity['score'], pred['score'])
            else:
                # Start new entity
                if current_entity:
                    entities.append(current_entity)
                current_entity = {
                    'text': pred['word'],
                    'label': norm_label,
                    'start': pred['start'],
                    'end': pred['end'],
                    'score': pred['score']
                }
        
        if current_entity:
            entities.append(current_entity)
        
        # Convert to EntityResult
        results = []
        for ent in entities:
            results.append(EntityResult(
                text=ent['text'],
                label=ent['label'],
                start=ent['start'],
                end=ent['end'],
                score=ent['score']
            ))
        return results
from typing import List

from ...domain.ner_engine import NEREngine
from ...domain.models import EntityResult
from ...core.exceptions import ModelError

import logging


class GLiNEREngine(NEREngine):
    """GLiNER-based NER engine implementation.
    
    GLiNER supports zero-shot NER with user-defined labels, filtering output
    to match the provided label set.
    """

    def __init__(self, model_name: str = "urchade/gliner_mediumv2.1") -> None:
        self.model_name = model_name
        self.model = None
        self.logger = logging.getLogger(__name__)

    def _load_model(self) -> None:
        """Lazy-load the GLiNER model."""
        if self.model is None:
            self.logger.debug(f"Loading GLiNER model: {self.model_name}")
            try:
                from gliner import GLiNER
                self.model = GLiNER.from_pretrained(self.model_name)
                self.logger.info(f"Successfully loaded GLiNER model: {self.model_name}")
            except Exception as e:
                self.logger.error(f"Failed to load GLiNER model {self.model_name}: {e}")
                raise ModelError(f"Failed to load model {self.model_name}: {e}")

    def extract(self, text: str, labels: List[str]) -> List[EntityResult]:
        """Extract entities from text using GLiNER."""
        if not text:
            self.logger.debug("Empty text provided, returning empty results")
            return []
        if not labels:
            self.logger.debug("Empty labels provided, returning empty results")
            return []
        self.logger.debug(f"Extracting entities from text of length {len(text)} with {len(labels)} labels")
        self._load_model()
        try:
            predictions = self.model.predict_entities(text, labels, threshold=0.0)
            processed_predictions = self._post_process_predictions(predictions)
            results = []
            for pred in processed_predictions:
                results.append(EntityResult(
                    text=pred['text'],
                    label=pred['label'],
                    start=pred['start'],
                    end=pred['end'],
                    score=pred['score']
                ))
            self.logger.debug(f"Extracted {len(results)} entities")
            return results
        except Exception as e:
            self.logger.error(f"Error during entity extraction: {e}")
            raise ModelError(f"Extraction failed: {e}")
    
    def _post_process_predictions(self, predictions: List[dict]) -> List[dict]:
        """Post-process GLiNER predictions to clean up output."""
        # RULE A: Confidence threshold
        filtered = [pred for pred in predictions if pred['score'] >= 0.20]
        
        # RULE B: Best label per span (remove duplicates with same span)
        span_to_best = {}
        for pred in filtered:
            span_key = (pred['start'], pred['end'])
            if span_key not in span_to_best or pred['score'] > span_to_best[span_key]['score']:
                span_to_best[span_key] = pred
        
        candidates = list(span_to_best.values())
        
        # RULE C: Overlap resolution
        resolved = []
        candidates.sort(key=lambda x: x['start'])  # Sort by start position for processing
        
        for candidate in candidates:
            # Check for overlaps with already resolved entities
            overlaps = []
            for resolved_ent in resolved:
                if self._spans_overlap(candidate, resolved_ent):
                    overlaps.append(resolved_ent)
            
            if not overlaps:
                # No overlaps, add directly
                resolved.append(candidate)
            else:
                # Resolve overlaps
                best = candidate
                for overlap in overlaps:
                    winner = self._resolve_overlap(best, overlap)
                    if winner == overlap:
                        best = overlap
                        break
                    # If candidate wins, continue checking other overlaps
                
                # Only add if candidate is the best among all overlaps
                if best == candidate:
                    # Remove the overlapping entities that lost
                    resolved = [ent for ent in resolved if ent not in overlaps]
                    resolved.append(candidate)
        
        # Final sort by start position
        resolved.sort(key=lambda x: x['start'])
        
        self.logger.info(f"Post-processed {len(predictions)} raw predictions to {len(resolved)} clean entities")
        return resolved
    
    def _spans_overlap(self, span1: dict, span2: dict) -> bool:
        """Check if two spans overlap."""
        return not (span1['end'] <= span2['start'] or span2['end'] <= span1['start'])
    
    def _resolve_overlap(self, span1: dict, span2: dict) -> dict:
        """Resolve overlap between two spans. Returns the winning span."""
        score_diff = abs(span1['score'] - span2['score'])
        
        # If scores differ significantly, prefer higher score
        if score_diff > 0.05:
            return span1 if span1['score'] > span2['score'] else span2
        
        # If scores are similar, prefer longer span
        len1 = span1['end'] - span1['start']
        len2 = span2['end'] - span2['start']
        return span1 if len1 >= len2 else span2
#!/usr/bin/env python3
"""
Simple benchmarking utility for NER engines.
Compares GLiNER and BERT on latency for single and batch inference.
"""

import time
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from nlp_cli.infrastructure.huggingface.gliner import GLiNEREngine
from nlp_cli.infrastructure.huggingface.bert import BERTNEREngine


def benchmark_engine(engine_class, name, texts, labels):
    """Benchmark a single engine."""
    print(f"\n{name}:")
    
    # Load time
    start_time = time.time()
    try:
        engine = engine_class()
        load_time = time.time() - start_time
        print(".2f")
    except Exception as e:
        print(f"  Failed to load: {e}")
        return
    
    # Inference time
    for i, text in enumerate(texts):
        start_time = time.time()
        try:
            results = engine.extract(text, labels)
            inf_time = time.time() - start_time
            print(".4f")
        except Exception as e:
            print(f"  Text {i+1}: Failed - {e}")


def main():
    """Run benchmarks."""
    print("NER Engine Benchmark")
    print("=" * 50)
    
    # Test data
    texts = [
        "John works at Apple",
        "Microsoft was founded by Bill Gates in Seattle",
        "The Eiffel Tower is located in Paris, France"
    ]
    
    # GLiNER with labels
    benchmark_engine(GLiNEREngine, "GLiNER", texts, ["PERSON", "ORG", "LOC"])
    
    # BERT ignores labels
    benchmark_engine(BERTNEREngine, "BERT", texts, [])


if __name__ == "__main__":
    main()
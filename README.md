# NLP CLI: Production-Grade Named Entity Recognition

A clean architecture CLI for named entity recognition supporting multiple ML models with runtime switching.

## Project Overview

**What**: Command-line interface for extracting named entities from text using state-of-the-art ML models.

**Why**: Provides a production-ready, extensible foundation for NER tasks where model flexibility and performance matter. Enables easy comparison and switching between different NER approaches without code changes.

## Architecture

```
┌─────────────────┐
│      CLI        │  ← argparse interface
└─────────────────┘
         │
┌─────────────────┐
│   Application   │  ← business logic
│ - ModelManager  │     (thread-safe switching)
│ - NERService    │
└─────────────────┘
         │
┌─────────────────┐
│    Domain       │  ← core business rules
│ - EntityResult  │     (dataclass)
│ - NEREngine     │     (protocol)
└─────────────────┘
         │
┌─────────────────┐
│ Infrastructure  │  ← external concerns
│ - GLiNEREngine  │     (HuggingFace adapters)
│ - BERTNEREngine │
└─────────────────┘
```

Clean architecture ensures separation of concerns: domain logic isolated from infrastructure details, enabling easy testing and extension.

## GLiNER vs BERT

| Aspect | GLiNER | BERT |
|--------|--------|------|
| **Label Flexibility** | Zero-shot: accepts any labels at runtime | Fixed: trained on specific labels only |
| **Performance** | Slower inference (~0.3-0.4s/text) | Faster inference (~0.1-0.2s/text) |
| **Use Case** | Dynamic NER tasks, research | Production with known entities |
| **Memory** | Higher memory usage | Lower memory usage |

GLiNER excels in flexibility for ad-hoc NER tasks. BERT provides speed for production pipelines with predefined entity types.

## Model Switching

Runtime model switching is implemented via thread-safe lazy loading:

1. **ModelManager** maintains a registry of available engines
2. **Lazy Loading**: Models load only when first requested
3. **Thread Safety**: Uses locks to prevent race conditions during loading
4. **Memory Management**: Clears CUDA cache when switching models
5. **Bootstrap Wiring**: Dependency injection enables runtime engine selection

```python
# Thread-safe switching
manager = ModelManager()
manager.set_engine("gliner")  # Loads GLiNER on demand
results = manager.extract(text, labels)
manager.set_engine("bert")    # Switches to BERT, unloads GLiNER
```

## CLI Usage

### Basic Usage
```bash
# Extract entities with GLiNER
uv run nlp-cli "John works at Apple in California" --model gliner --labels PERSON,ORG,LOC

# Use BERT (ignores custom labels)
uv run nlp-cli "John works at Apple in California" --model bert
```

### Options
- `--model`: `gliner` or `bert` (default: gliner)
- `--labels`: Comma-separated labels for GLiNER (ignored by BERT)
- `--interactive`: Enter interactive mode for model switching
- `--verbose`: Enable debug logging

### Interactive Mode
```bash
uv run nlp-cli --interactive
```

```
NLP CLI Interactive Mode
Current model: gliner

> switch bert
Switched to bert

> extract "Microsoft was founded by Bill Gates"
Entity: PERSON(Bill Gates), ORG(Microsoft)

> switch gliner --labels PERSON,ORG,TECH
Switched to gliner with labels: PERSON, ORG, TECH

> extract "Elon Musk founded Tesla using AI"
Entity: PERSON(Elon Musk), ORG(Tesla), TECH(AI)

> quit
```

## Testing Strategy

### Unit Tests
- **Domain Layer**: EntityResult serialization, NEREngine protocol compliance
- **Application Layer**: ModelManager switching logic, NERService delegation
- **Coverage**: 100% line coverage with pytest-cov

### Integration Tests
- **End-to-End**: Full pipeline testing with actual model inference
- **Model Validation**: Ensures GLiNER/BERT produce expected outputs
- **Error Handling**: Network failures, invalid inputs

### Test Execution
```bash
# Run all tests
uv run pytest

# With coverage
uv run pytest --cov=src/nlp_cli --cov-report=html
```

## Design Tradeoffs

### Clean Architecture vs Simplicity
**Tradeoff**: Additional abstraction layers increase complexity.
**Rationale**: Enables model extensibility and testability. Domain logic remains isolated from ML framework changes.

### Thread Safety vs Performance
**Tradeoff**: Locks during model switching add latency.
**Rationale**: Prevents race conditions in concurrent environments. Lazy loading minimizes impact.

### Zero-Shot vs Fixed Labels
**Tradeoff**: GLiNER flexibility comes at performance cost.
**Rationale**: Supports both research (GLiNER) and production (BERT) use cases in single codebase.

## Extending with New Models

1. **Implement NEREngine Protocol**:
```python
from nlp_cli.domain.ner_engine import NEREngine

class NewEngine(NEREngine):
    def extract(self, text: str, labels: list[str]) -> list[EntityResult]:
        # Your implementation
        pass
```

2. **Add to Bootstrap**:
```python
# src/nlp_cli/bootstrap.py
def create_model_manager() -> ModelManager:
    manager = ModelManager()
    manager.register_engine("new", NewEngine)
    return manager
```

3. **Update CLI**:
```python
# src/nlp_cli/cli/main.py
parser.add_argument('--model', choices=['gliner', 'bert', 'new'])
```

4. **Add Tests**: Unit tests for new engine, integration tests for full pipeline.

## Production-Grade Features

- **Type Hints**: Full type coverage with mypy compliance
- **Error Handling**: Custom exceptions with meaningful messages
- **Logging**: Structured logging with configurable levels
- **Configuration**: Environment-based config (`.env` support)
- **Dependency Management**: uv for reproducible builds
- **Testing**: Comprehensive test suite with CI integration
- **Documentation**: Inline docstrings and this README
- **Performance**: Benchmarking utilities for latency tracking
- **Memory Management**: CUDA cache clearing, lazy loading
- **Thread Safety**: Concurrent model switching support
- **Extensibility**: Protocol-based design for new models
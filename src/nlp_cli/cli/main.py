import argparse
import sys

from ..bootstrap import create_app, switch_model
from ..domain.models import EntityResult
from ..core.exceptions import ConfigError


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP CLI")
    subparsers = parser.add_subparsers(dest='command')

    subparsers.add_parser('interactive')

    extract_parser = subparsers.add_parser('extract')
    extract_parser.add_argument('--text', required=True)
    extract_parser.add_argument('--labels', nargs='+', required=True)

    args = parser.parse_args()

    service = create_app()

    if args.command == 'interactive':
        interactive_mode(service)
    elif args.command == 'extract':
        results = service.extract_entities(args.text, args.labels)
        for result in results:
            print(f"{result.text} {result.label} {result.start} {result.end} {result.score}")
    else:
        parser.print_help()


def interactive_mode(service) -> None:
    print("Interactive mode. Type 'exit' to quit.")
    print("Commands: use <model>, extract <text>, labels <comma-separated-labels>")
    current_labels = None  # Session state for dynamic labels
    
    while True:
        try:
            line = input("> ").strip()
            if line == 'exit':
                break
            elif line.startswith('use '):
                model = line[4:].strip()
                try:
                    switch_model(service, model)
                    print(f"Switched to model: {model}")
                    # Warn if labels are set but model doesn't support them
                    if current_labels and model != 'gliner':
                        print("Warning: current model ignores custom labels")
                except ConfigError as e:
                    print(f"Error: {e}")
            elif line == 'labels' or line.startswith('labels '):
                if line == 'labels':
                    current_labels = None
                    print("Labels cleared")
                else:
                    labels_str = line[7:].strip()
                    if labels_str:
                        current_labels = [label.strip() for label in labels_str.split(',') if label.strip()]
                        print(f"Active labels set to: {current_labels}")
                    else:
                        current_labels = None
                        print("Labels cleared")
            elif line.startswith('extract '):
                text = line[8:].strip()
                labels = current_labels if current_labels else []
                results = service.extract_entities(text, labels)
                for result in results:
                    print(f"{result.text} {result.label} {result.start} {result.end} {result.score}")
            else:
                print("Unknown command. Available: use <model>, extract <text>, labels <comma-separated-labels>")
        except KeyboardInterrupt:
            break


if __name__ == '__main__':
    main()
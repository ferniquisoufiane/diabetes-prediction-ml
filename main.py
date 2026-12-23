"""Training entry point: runs the complete pipeline.

Load data -> preprocessing -> training -> saving models -> evaluation.

Usage (from the project root):
    python main.py
"""

from src import evaluate, train


def main():
    train.main()
    evaluate.run_evaluation()


if __name__ == "__main__":
    main()

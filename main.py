"""Single entry point.

    python main.py                 sample run on the bundled data (results/sample/)
    python main.py --full          full experiment on the complete dataset (results/full/)
    python main.py --full --test   also score the held-out test set (use once, for the final report)
"""
import argparse

from src.experiments import run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="use the full dataset in data/ instead of the sample")
    parser.add_argument("--test", action="store_true", help="also evaluate the held-out test set")
    args = parser.parse_args()
    run(full=args.full, final_test=args.test)


if __name__ == "__main__":
    main()

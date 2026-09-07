"""Run training followed by test evaluation: ``python run.py --model cnn_lstm``."""
import argparse

try:
    from .train import train
    from .evaluate import evaluate
except ImportError:
    from train import train
    from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Exercise form quality classifier")
    parser.add_argument("--model", choices=["3dcnn", "cnn_lstm", "transformer"],
                        default="cnn_lstm")
    parser.add_argument("--data_dir", default=None,
                        help="Dataset root containing exercise/good and exercise/bad")
    parser.add_argument("--checkpoint", default=None,
                        help="Optional checkpoint path to evaluate")
    args = parser.parse_args()
    checkpoint, _ = train(args.model, args.data_dir)
    evaluate(args.model, args.data_dir, args.checkpoint or str(checkpoint))


if __name__ == "__main__":
    main()
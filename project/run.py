"""Train and evaluate a skeleton model.

Example:
    python run.py --model bilstm --skeleton_dir ./processed_data
"""
import argparse

if __package__:
    from . import config
    from .evaluate import evaluate
    from .train import cross_validate, train
else:
    import config
    from evaluate import evaluate
    from train import cross_validate, train


def main():
    parser = argparse.ArgumentParser(description="Skeleton action-quality classifier")
    parser.add_argument("--model", choices=["bilstm", "cnn_lstm", "transformer", "all"],
                        default="bilstm")
    parser.add_argument("--skeleton_dir", default="./processed_data",
                        help="Directory containing normalized skeleton .npy files")
    parser.add_argument("--exercise", default=config.SKELETON_EXERCISE_FILTER,
                        help="Exercise substring filter; use 'all' to train jointly")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--accumulation_steps", type=int,
                        default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--overfit_one_batch", action="store_true",
                        help="Run the fixed-batch 50-step diagnostic and stop")
    parser.add_argument("--cross_validate", action="store_true",
                        help="Run 5-fold CV; use --model all to benchmark every model")
    args = parser.parse_args()
    exercise_filter = None if args.exercise.lower() == "all" else args.exercise
    if args.cross_validate or args.model == "all":
        models = ["bilstm", "cnn_lstm", "transformer"] if args.model == "all" else [args.model]
        cross_validate(models, args.skeleton_dir, args.batch_size, exercise_filter)
        return
    checkpoint, _ = train(
        model_name=args.model, data_dir=args.skeleton_dir,
        batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
        exercise_filter=exercise_filter, overfit_one_batch=args.overfit_one_batch)
    if not args.overfit_one_batch:
        evaluate(args.model, args.skeleton_dir, str(checkpoint),
                 args.batch_size, exercise_filter)


if __name__ == "__main__":
    main()

"""Run training followed by test evaluation: ``python run.py --model cnn_lstm``."""
import argparse

try:
    from . import config
    from .train import train
    from .evaluate import evaluate
except ImportError:
    import config
    from train import train
    from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Exercise form quality classifier")
    parser.add_argument("--model", choices=["skeleton_lstm", "3dcnn", "cnn_lstm", "transformer"],
                        default="cnn_lstm")
    parser.add_argument("--data_dir", default=None,
                        help="Dataset root containing exercise/good and exercise/bad")
    parser.add_argument("--skeleton_dir", default="./processed_data",
                        help="Root directory containing extracted skeleton .npy files")
    parser.add_argument("--input_type", choices=["video", "skeleton"], default="video",
                        help="Input representation used by the selected model")
    parser.add_argument("--checkpoint", default=None,
                        help="Optional checkpoint path to evaluate")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Physical batch size; lower this to reduce RAM usage")
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps for micro-batching")
    parser.add_argument("--num_frames", type=int, default=None,
                        help="Frames sampled per video, e.g. 16 instead of 32")
    parser.add_argument("--frame_size", type=int, default=None,
                        help="Square frame resolution, e.g. 112 instead of 224")
    parser.add_argument("--fast", action="store_true",
                        help="Use 16 frames at 112px with a physical batch size of 2")
    parser.add_argument("--overfit_one_batch", action="store_true",
                        help="Run a 50-step fixed-batch learning diagnostic and stop")
    parser.add_argument("--exercise", choices=config.EXERCISES, default=None,
                        help="Train and evaluate only one exercise")
    parser.add_argument("--scratch_3dcnn", action="store_true",
                        help="Use the lightweight 1.16M-parameter CNN instead of Kinetics weights")
    args = parser.parse_args()
    batch_size = 2 if args.fast else (args.batch_size or 8)
    num_frames = 16 if args.fast else (args.num_frames or 32)
    frame_size = 112 if args.fast else (args.frame_size or 224)
    pretrained_3dcnn = not args.scratch_3dcnn
    use_skeleton = args.input_type == "skeleton" or args.model == "skeleton_lstm"
    input_dir = args.skeleton_dir if use_skeleton else args.data_dir
    checkpoint, _ = train(
        model_name=args.model, data_dir=input_dir, batch_size=batch_size,
        accumulation_steps=args.accumulation_steps, num_frames=num_frames,
        frame_size=frame_size, overfit_one_batch=args.overfit_one_batch,
        pretrained_3dcnn=pretrained_3dcnn, exercise=args.exercise,
        skeleton_input=use_skeleton)
    if args.overfit_one_batch:
        return
    evaluate(args.model, input_dir, args.checkpoint or str(checkpoint),
             batch_size, num_frames, frame_size, pretrained_3dcnn, args.exercise,
             skeleton_input=use_skeleton)


if __name__ == "__main__":
    main()
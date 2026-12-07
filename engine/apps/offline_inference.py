"""Generate an MP4 with Avatar or Editing on four GPUs."""

import argparse
import os
from pathlib import Path
import sys

from .example_weights import resolve_weights
from ..timeline import load_avatar_reference_timeline, parse_prompt_timeline


_AVATAR_EXAMPLE_DURATION = 30
_BUNDLED_INPUTS = {
    "avatar": (
        ("--image", "avatar_example_image.png"),
        ("--audio", "avatar_example_audio.wav"),
        ("--prompt-file", "avatar_example_prompt.json"),
    ),
    "editing": (
        ("--video", "editing_example_source.mp4"),
        ("--reference-image", "editing_example_subject.webp"),
        ("--reference-image", "editing_example_background.png"),
        ("--prompt-file", "editing_example_prompt.txt"),
    ),
}


def input_files(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[bool, list[tuple[str, Path]]]:
    has_custom_input = any(value is not None for value in (
        args.image, args.audio, args.video, args.prompt, args.prompt_file, args.reference_image, args.reference_timeline,
    ))
    if not has_custom_input:
        return True, [(flag, Path("assets") / name) for flag, name in _BUNDLED_INPUTS[args.task]]

    required = [("--image", args.image), ("--audio", args.audio)] if args.task == "avatar" else [("--video", args.video)]
    missing = [flag for flag, path in required if path is None]
    if args.prompt is None and args.prompt_file is None:
        missing.append("--prompt or --prompt-file")
    if missing:
        parser.error(f"Custom {args.task.title()} inference requires {', '.join(missing)}")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must not be empty")

    media = [(flag, path) for flag, path in required if path is not None]
    if args.prompt_file is not None:
        media.append(("--prompt-file", args.prompt_file))
    if args.reference_timeline is not None:
        media.append(("--reference-timeline", args.reference_timeline))
    media.extend(("--reference-image", path) for path in args.reference_image or ())
    return False, media


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("avatar", "editing"))
    parser.add_argument("--variant", choices=("pro", "mini"), default="pro")
    parser.add_argument("--model-root", type=Path, help="Use a prepared local model directory")
    parser.add_argument("--duration", type=float,
                        help=f"Seconds to generate ({_AVATAR_EXAMPLE_DURATION} for the Avatar example, "
                             "60 for custom Avatar inputs, full video for Editing by default)")
    parser.add_argument("--output", type=Path, help="MP4 destination")
    parser.add_argument("--image", type=Path, help="Avatar first-frame portrait")
    parser.add_argument("--audio", type=Path, help="Avatar driving audio")
    parser.add_argument("--video", type=Path, help="Editing source video")
    parser.add_argument("--reference-image", type=Path, action="append",
                        help="Optional Editing reference image (repeat for a second image)")
    parser.add_argument("--reference-timeline", type=Path, help="Avatar reference image changes as a JSON file")
    captions = parser.add_mutually_exclusive_group()
    captions.add_argument("--prompt", help="Single caption as text")
    captions.add_argument("--prompt-file", type=Path, help="Caption text file or Avatar timeline JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true", help="Prepare this model in the shared Hugging Face cache")
    mode.add_argument("--check-only", action="store_true",
                        help="Check input paths, local component paths and export labels on CPU")
    args = parser.parse_args()

    if args.model_root and args.download_only:
        parser.error("--download-only prepares the shared cache; omit --model-root")
    duration = args.duration
    if args.task == "avatar":
        if args.video or args.reference_image:
            parser.error("--video and --reference-image are Editing inputs")
    else:
        if args.image or args.audio or args.reference_timeline is not None:
            parser.error("--image, --audio and --reference-timeline are Avatar inputs")
        if len(args.reference_image or ()) > 2:
            parser.error("Editing accepts at most two reference images")

    try:
        if not args.download_only:
            use_example, media = input_files(args, parser)
            if args.task == "avatar":
                if duration is None:
                    duration = _AVATAR_EXAMPLE_DURATION if use_example else 60
                elif use_example and duration > _AVATAR_EXAMPLE_DURATION:
                    parser.error(f"The official Avatar example is {_AVATAR_EXAMPLE_DURATION} seconds long. "
                                 "Use custom inputs for a longer video.")
            missing = [str(path) for _, path in media if not path.is_file()]
            if missing:
                parser.exit(1, "Missing input files:\n" + "\n".join(missing) + "\n")
            prompt_file = next((path for flag, path in media if flag == "--prompt-file"), None)
            if prompt_file is not None:
                prompt_text = prompt_file.read_text(encoding="utf-8")
                if not prompt_text.strip():
                    parser.error("--prompt-file must not be empty")
                segments = parse_prompt_timeline(
                    prompt_text, duration=duration if args.task == "avatar" else None,
                )
                if args.task == "editing" and len(segments) != 1:
                    raise ValueError(
                        "Editing uses one static prompt; multi-segment timelines are supported for Avatar"
                    )
            if args.reference_timeline is not None:
                load_avatar_reference_timeline(args.reference_timeline, duration)
            if use_example:
                print(f"Using the official {args.task.title()} example.", flush=True)
        weights = resolve_weights(args.task, args.variant, model_root=args.model_root,
                                  download_only=args.download_only, check_only=args.check_only)
    except (OSError, ValueError) as err:
        parser.exit(1, f"{err}\n")
    if args.download_only:
        print(f"{args.task} {args.variant} is ready in the Hugging Face cache.")
        return 0
    if args.check_only:
        print(f"{args.task} {args.variant}: input paths, component paths and export labels checked.")
        return 0

    output = args.output or Path("outputs") / f"{args.task}-{args.variant}.mp4"
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--local-addr=127.0.0.1", "--nproc_per_node=4",
               "-m", "engine.apps.validate_transformers", "--task", args.task, "--variant", args.variant,
               "--model-root", weights.root, "--backbone", weights.backbone(args.task, args.variant),
               "--refiner", weights.refiner(args.task), "--text-encoder", weights.text_encoder,
               "--video-vae", weights.video_vae,
               "--seed", "42", "--output", output]
    if weights.wav2vec:
        command.extend(["--wav2vec", weights.wav2vec])
    if duration is not None:
        command.extend(["--duration", str(duration)])
    if args.prompt is not None:
        command.extend(["--prompt", args.prompt])
    for flag, path in media:
        command.extend([flag, path])
    os.execv(sys.executable, [str(value) for value in command])


if __name__ == "__main__":
    raise SystemExit(main())

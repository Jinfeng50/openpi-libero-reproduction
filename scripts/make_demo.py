#!/usr/bin/env python3
"""Make a small, real-time GIF preview from an existing rollout video."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    if args.width <= 0 or args.fps <= 0:
        parser.error("width and fps must be positive")
    import imageio.v2 as imageio
    from PIL import Image

    frames = []
    with imageio.get_reader(args.input) as reader:
        source_fps = reader.get_meta_data()["fps"]
        next_sample = 0
        for index, frame in enumerate(reader):
            if index / source_fps + 1e-6 < next_sample:
                continue
            item = Image.fromarray(frame)
            height = round(item.height * args.width / item.width)
            frames.append(
                item.resize((args.width, height), Image.Resampling.LANCZOS).quantize(
                    colors=64, dither=Image.Dither.NONE
                )
            )
            next_sample += 1 / min(args.fps, source_fps)
    if not frames:
        raise ValueError("video has no decodable frames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / min(args.fps, source_fps)),
        loop=0,
        optimize=True,
    )
    print(args.output)


if __name__ == "__main__":
    main()

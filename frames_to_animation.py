from pathlib import Path

from PIL import Image


def get_frames(frames_dir="plot_frames"):
    frames = sorted(Path(frames_dir).glob("*.png"))
    if not frames:
        raise ValueError(f"В папке {frames_dir} нет png кадров")
    return frames


def create_gif(frames_dir="plot_frames", output_path="animation.gif", fps=10):
    frames = get_frames(frames_dir)
    duration_ms = int(1000 / fps)

    images = [Image.open(frame).convert("RGB") for frame in frames]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0
    )

    for image in images:
        image.close()


def create_mp4(frames_dir="plot_frames", output_path="animation.mp4", fps=10):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError("Для mp4 поставь imageio и imageio-ffmpeg") from exc

    frames = get_frames(frames_dir)

    with imageio.get_writer(output_path, fps=fps) as writer:
        for frame in frames:
            writer.append_data(imageio.imread(frame))


def create_animation(frames_dir="plot_frames", output_path="animation3.mp4", fps=10):
    if output_path.endswith(".mp4"):
        create_mp4(frames_dir, output_path, fps)
    else:
        create_gif(frames_dir, output_path, fps)


if __name__ == "__main__":
    create_animation()

import re
from pathlib import Path

from PIL import Image


PNG_FOLDER = Path(__file__).parent / "png_to_gif"
GIF_PATH = PNG_FOLDER / "animation_20.gif"
FRAME_DURATION_MS = 500


def natural_sort_key(path: Path) -> list:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def png_to_gif() -> None:
    png_paths = sorted(PNG_FOLDER.glob("*.png"), key=natural_sort_key)
    if not png_paths:
        raise FileNotFoundError(f"В папке {PNG_FOLDER} не найдены PNG-файлы")

    frames = []
    try:
        for path in png_paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGBA"))

        frames[0].save(
            GIF_PATH,
            save_all=True,
            append_images=frames[1:],
            duration=FRAME_DURATION_MS,
            loop=0,
            disposal=2,
        )
    finally:
        for frame in frames:
            frame.close()

    print(f"GIF сохранён: {GIF_PATH}")


if __name__ == "__main__":
    png_to_gif()

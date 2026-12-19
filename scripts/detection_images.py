from io import BytesIO
from random import Random

from PIL import Image, ImageOps


AUGMENTATION = {"scale_factors": [0.65, 0.8, 1.0, 1.2], "jpeg_qualities": [None, 70, 85, 95],
                "resize_filter": "Lanczos", "jpeg_subsampling": "4:4:4", "applications_per_image": 1,
                "seed_scope": "AIGC_picture/ + project_relative_image_path"}


def fit_square(image, size):
    return ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)


def encode_jpeg(image, quality):
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            return encoded.convert("RGB")


def augment_image(image, relative_path, seed):
    # Keep the path prefix recorded by the original mixed experiment.
    rng = Random(f"{seed}:AIGC_picture/{relative_path.as_posix()}")
    scale = rng.choice(AUGMENTATION["scale_factors"])
    quality = rng.choice(AUGMENTATION["jpeg_qualities"])
    if scale != 1.0:
        size = tuple(max(1, round(length * scale)) for length in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    return encode_jpeg(image, quality) if quality is not None else image

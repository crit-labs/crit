"""An image's bytes as the patches an encoder reads: decoded, resized as the checkpoint's processor config says, cut
into patches with each patch's place in the image. Host work, no weights: prepare()'s half of image-rows.

The processor config (the checkpoint folder's preprocessor_config.json, else processor_config.json's image_processor)
gives the patch size, the most rows an image takes (max_soft_tokens), the pooling kernel, the resampling filter, the
rescale factor and the normalisation; nothing here is a family's constant."""
import json
import math
from pathlib import Path
import struct
import zlib

PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
PROCESSOR = {"do_resize": True, "resample": 3, "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": False,
             "image_mean": (0.0, 0.0, 0.0), "image_std": (1.0, 1.0, 1.0)}
FILTERS = {2: "bilinear", 3: "bicubic"}   # the processors' resampling filters (PIL's numbers) torch interpolates
PNG = b"\x89PNG\r\n\x1a\n"
MOST_PIXELS = 1 << 26   # an image's decoded pixels: more is refused before it is unpacked


def processor_config(folder):
    """The image processor's settings of the checkpoint in `folder`, over the defaults every processor shares; None
    where the folder holds none (a checkpoint that takes no images)."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    for name in PROCESSOR_FILES:
        path = folder / name
        if path.is_file():
            found = json.loads(path.read_text(encoding="utf-8"))
            found = found.get("image_processor", found) if name == "processor_config.json" else found
            if isinstance(found, dict) and "patch_size" in found:
                return {**PROCESSOR, **{key: value for key, value in found.items() if value is not None}}
    return None


def _png(data):
    """An 8-bit, non-interlaced PNG as RGB rows ([height][width][3] uint8 bytes), alpha dropped, by the format's own
    rules (zlib and the five row filters): the one format decoded without an imaging library."""
    import torch
    at, header, palette, packed = len(PNG), None, None, []
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + length]
        at += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            packed.append(body)
        elif kind == b"IEND":
            break
    if header is None or not packed:
        raise ValueError("the PNG has no header or no image data")
    width, height, depth, colour, _, _, interlace = header
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(colour)
    if depth != 8 or interlace or channels is None or (colour == 3 and palette is None):
        raise ValueError("a PNG of 8 bits a channel without interlacing is decoded here; any other needs Pillow")
    if width < 1 or height < 1 or width * height > MOST_PIXELS:
        raise ValueError(f"the image is {width}x{height} pixels")
    stride = width * channels
    try:
        raw = zlib.decompressobj().decompress(b"".join(packed), height * (stride + 1))
    except zlib.error as error:
        raise ValueError(f"the PNG's image data is damaged ({error})") from None
    if len(raw) != height * (stride + 1):
        raise ValueError("the PNG's image data is cut short")
    rows, before = bytearray(height * stride), bytes(stride)
    for y in range(height):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 255
        elif kind == 2:
            line = bytearray((a + b) & 255 for a, b in zip(line, before))
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + before[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                above, corner = before[i], before[i - channels] if i >= channels else 0
                p = left + above - corner
                pa, pb, pc = abs(p - left), abs(p - above), abs(p - corner)
                line[i] = (line[i] + (left if pa <= pb and pa <= pc else above if pb <= pc else corner)) & 255
        elif kind:
            raise ValueError(f"the PNG has a row filter {kind}")
        rows[y * stride:(y + 1) * stride] = line
        before = bytes(line)
    found = torch.frombuffer(rows, dtype=torch.uint8).view(height, width, channels)
    if colour == 3:
        table = torch.frombuffer(bytearray(palette[:len(palette) // 3 * 3]), dtype=torch.uint8).view(-1, 3)
        return table[found[..., 0].long()]
    if channels < 3:
        return found[..., :1].expand(height, width, 3)
    return found[..., :3]


def decode(data, media_type=""):
    """The image's pixels as RGB, [3][height][width] uint8: through Pillow where it is installed (every format it
    reads, an alpha channel dropped as its RGB conversion drops it), else a plain PNG by the decoder here."""
    import torch
    data = bytes(data)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is not None:
        import io
        try:
            with Image.open(io.BytesIO(data)) as opened:
                if opened.width * opened.height > MOST_PIXELS:
                    raise ValueError(f"the image is {opened.width}x{opened.height} pixels")
                rgb = opened.convert("RGB")
                pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).view(rgb.height, rgb.width, 3)
        except ValueError:
            raise
        except Exception as error:  # noqa: BLE001 - re-raised as the image's ValueError
            raise ValueError(f"the image cannot be decoded ({type(error).__name__}: {error})") from None
    elif data.startswith(PNG):
        try:
            pixels = _png(data)
        except struct.error as error:
            raise ValueError(f"the PNG cannot be decoded ({error})") from None
    else:
        raise ValueError(f"an image of type {media_type or 'unknown'} is decoded by Pillow, which this environment "
                         "lacks (pip install pillow); a PNG of 8 bits a channel is decoded without it")
    return pixels.permute(2, 0, 1).contiguous()


def fitted(height, width, patch, most_patches, kernel):
    """(height, width) an image is resized to: its aspect ratio kept, at most `most_patches` patches of `patch`
    pixels, each side a whole number of pooled patches (kernel * patch)."""
    side = kernel * patch
    factor = math.sqrt(most_patches * patch * patch / (height * width))
    high, wide = int(math.floor(factor * height / side)) * side, int(math.floor(factor * width / side)) * side
    longest = (most_patches // kernel ** 2) * side
    if not high and not wide:
        raise ValueError(f"the image is {width}x{height} pixels: too few for one row of {side} pixels a side")
    if not high:
        high, wide = side, min(int(math.floor(width / height)) * side, longest)
    elif not wide:
        wide, high = side, min(int(math.floor(height / width)) * side, longest)
    return high, wide


def resized(image, size, resample):
    """`image` ([3][h][w] uint8) at `size`, by the processor's filter with antialiasing: torch's interpolation of
    the bytes themselves on the host (its fixed-point arithmetic, the imaging libraries')."""
    import torch
    if tuple(image.shape[-2:]) == tuple(size):
        return image
    if resample not in FILTERS:
        raise ValueError(f"the processor resamples by filter {resample}; bilinear (2) and bicubic (3) are computed")
    return torch.nn.functional.interpolate(image[None].cpu(), size=list(size), mode=FILTERS[resample],
                                           align_corners=False, antialias=True)[0]


def patches(image, patch):
    """([patches][patch * patch * 3] rows, [patches][2] int64 places (x, y)) of an image [3][h][w] whose sides are
    whole patches: each patch's pixels row by row with the channels last, the patches row by row."""
    import torch
    channels, height, width = image.shape
    high, wide = height // patch, width // patch
    rows = image.reshape(channels, high, patch, wide, patch).permute(1, 3, 2, 4, 0).reshape(high * wide, -1)
    ys, xs = torch.meshgrid(torch.arange(high), torch.arange(wide), indexing="ij")
    return rows, torch.stack((xs, ys), dim=-1).reshape(high * wide, 2)


def prepared(data, media_type, settings, kernel):
    """What the encoder reads of one image: {"pixels": [patches][patch * patch * 3] FP32 as the processor rescales
    and normalises them, "places": [patches][2] (x, y), "rows": the rows the image takes in the prompt}."""
    import torch
    patch, most = int(settings["patch_size"]), int(settings["max_soft_tokens"]) * kernel * kernel
    image = decode(data, media_type)
    if settings["do_resize"]:
        size = fitted(image.shape[1], image.shape[2], patch, most, kernel)
        image = resized(image, size, int(settings["resample"]))
    elif image.shape[1] % (patch * kernel) or image.shape[2] % (patch * kernel) or (
            image.shape[1] // patch) * (image.shape[2] // patch) > most:
        raise ValueError(f"the processor does not resize, and the image is {image.shape[2]}x{image.shape[1]} pixels: "
                         f"not whole pooled patches of {patch * kernel} pixels, or more than {most} patches")
    pixels = image.float()
    if settings["do_rescale"]:
        pixels = pixels * float(settings["rescale_factor"])
    if settings["do_normalize"]:
        mean = torch.tensor([float(v) for v in settings["image_mean"]]).view(3, 1, 1)
        std = torch.tensor([float(v) for v in settings["image_std"]]).view(3, 1, 1)
        pixels = (pixels - mean) / std
    rows, places = patches(pixels, patch)
    return {"pixels": rows, "places": places, "rows": rows.shape[0] // (kernel * kernel)}

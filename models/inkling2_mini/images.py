"""A picture on its way to Inkling 2 Mini's encoder (docs/images.md): tiles of 40 x 40 pixels, one token each, in reading order; an encoder makes a vector of every tile (ref/vision.py, vit/). framework/serve/images.py has what does not depend on
the model: ids, the pictures of a service, the encoder as a process."""
import numpy as np

from framework.serve import images as general
from framework.serve.images import FIRST, Files, Images, Worker, ids, of_part, place          # noqa: F401 (for those who take everything about pictures from here)

TILE = 40                                                               # pixels of a tile's side
LARGEST = 4096                                                          # pixels of a side: the model card recommends 40 to 4,096


def read(data: bytes):
    """a picture file as a PIL picture, upright"""
    return general.read(data, LARGEST)


def rgb(picture) -> np.ndarray:
    """[height][width][3] u8; transparent places show a grey checkerboard"""
    if not picture.has_transparency_data: return np.asarray(picture.convert("RGB"))
    x = np.asarray(picture.convert("RGBA")).astype(np.int32)
    r, c = np.ogrid[:x.shape[0], :x.shape[1]]
    ground = np.where((r // 8 + c // 8) % 2 == 0, 204, 153)[..., None]
    a = x[..., 3:]
    return ((x[..., :3] * a + ground * (255 - a) + 127) // 255).astype(np.uint8)


def shape(picture): return -(-picture.height // TILE), -(-picture.width // TILE)          # (rows, columns) of tiles


def tiles(picture, ground, dtype):
    """the picture without resizing, filled up to whole tiles with a ground -> [rows x columns][40][40][3], (rows, columns)"""
    x = rgb(picture)
    h, w = x.shape[:2]
    rows, columns = shape(picture)
    y = np.full((rows * TILE, columns * TILE, 3), ground, dtype)
    y[:h, :w] = x
    return y.reshape(rows, TILE, columns, TILE, 3).transpose(0, 2, 1, 3, 4).reshape(-1, TILE, TILE, 3), (rows, columns)


def prepare(picture):
    """as Transformers' Inkling2ImageProcessor -> tiles f32 in -1 .. 1, (rows, columns)"""
    y, shape = tiles(picture, -1, np.float32)                          # the filling is -1 on the scale 0 .. 255, not black
    return (y - np.float32(127.5)) / np.float32(127.5), shape

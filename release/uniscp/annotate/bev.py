"""Bird's-eye-view rendering of LiDAR / 4D radar point clouds.

The teacher VLM is applied to *aligned multimodal observations* (paper Section 4.1),
i.e. the front-view camera image together with a top-down rendering of the LiDAR and
4D radar returns of the same timestamp.  The rendering is dependency-free: a grayscale
density map encoded as PNG with the standard library only.
"""

import struct
import zlib

import numpy as np

SIZE = 256
MAX_RANGE = 40.0
LATERAL_RANGE = 20.0


def _png_bytes(gray):
    """Encode a 2-D uint8 array as an 8-bit grayscale PNG."""
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    height, width = gray.shape
    raw = b"".join(b"\x00" + gray[row].tobytes() for row in range(height))

    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render_bev(points, size=SIZE, max_range=MAX_RANGE, lateral_range=LATERAL_RANGE):
    """Render a point cloud as a top-down density map.

    The ego vehicle sits at the bottom centre, +x points up the image, +y to the left.
    One pixel covers ``max_range / size`` metres in both directions.
    """
    pts = np.asarray(points, dtype=np.float64)
    canvas = np.zeros((size, size), dtype=np.float64)
    if pts.size:
        pts = pts.reshape(-1, 3) if pts.ndim == 1 else pts
        x, y = pts[:, 0], pts[:, 1]
        keep = (x >= 0.0) & (x < max_range) & (np.abs(y) < lateral_range) & np.isfinite(x) & np.isfinite(y)
        if np.any(keep):
            row = np.clip(((max_range - x[keep]) / max_range * size).astype(int), 0, size - 1)
            col = np.clip(((y[keep] + lateral_range) / (2.0 * lateral_range) * size).astype(int), 0, size - 1)
            np.add.at(canvas, (row, col), 1.0)
    peak = float(canvas.max())
    if peak > 0.0:
        canvas = np.log1p(canvas) / np.log1p(peak) * 255.0
    return _png_bytes(np.clip(canvas, 0, 255).astype(np.uint8))


def bev_data_uri(points, **kwargs):
    """Same as :func:`render_bev`, wrapped as a base64 data URI for chat APIs."""
    import base64

    return "data:image/png;base64," + base64.b64encode(render_bev(points, **kwargs)).decode("ascii")

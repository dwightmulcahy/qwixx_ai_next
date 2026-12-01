"""Dependency-free, deterministic social preview artwork."""
import struct
import zlib

WIDTH, HEIGHT = 1200, 630
ALT = "Qwixx AI: colorful dice and scorecard"


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _preview():
    pixels = bytearray(bytes((19, 29, 48)) * WIDTH * HEIGHT)

    def rect(x, y, w, h, color):
        row = bytes(color) * w
        for j in range(y, y + h):
            offset = (j * WIDTH + x) * 3
            pixels[offset:offset + len(row)] = row

    colors = [(220, 55, 65), (245, 192, 50), (42, 160, 100), (55, 115, 220)]
    for i, color in enumerate(colors):
        rect(70, 70 + i * 122, 1060, 100, color)
        for j in range(11):
            rect(90 + j * 94, 88 + i * 122, 76, 64, (248, 250, 252))
    for i, color in enumerate([(248, 250, 252)] * 2 + colors):
        x = 300 + i * 100
        rect(x, 540, 72, 72, color)
        for dx, dy in [(18, 18), (46, 46), (32, 32)]:
            rect(x + dx, 540 + dy, 8, 8, (19, 29, 48))
    stride = WIDTH * 3
    raw = b"".join(b"\x00" + pixels[y:y + stride] for y in range(0, len(pixels), stride))
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b""))


SOCIAL_PREVIEW_PNG = _preview()

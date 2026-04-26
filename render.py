#!/usr/bin/env python3
"""
Render Hamid Naderi Yeganeh's "Mountains" procedurally from the equation panel.

No image model, no raster source image, no AI image generation. This evaluates the
mathematical functions per pixel.

The posted formula panel is compressed. The dense J_s and K_v lines below are transcribed
from the clearest readable crop of the social-media image, so this is a mathematical
reconstruction rather than a guaranteed byte-for-byte copy of the author's original renderer.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image


def gumbel(a: np.ndarray) -> np.ndarray:
    """exp(-exp(-a)), clipped for numerical stability."""
    return np.exp(-np.exp(-np.clip(a, -60.0, 60.0)))


def F_to_u8(h: np.ndarray) -> np.ndarray:
    """
    Stable implementation of the printed F(x):

        F(x) = floor(255 * exp(-exp(-1000x)) * |x|^(exp(-exp(1000(x-1)))))

    For normal in-range channel values this is floor(255*x). Outside [0,1],
    it behaves like a very sharp smooth clamp.
    """
    lower_gate = np.exp(-np.exp(-np.clip(1000.0 * h, -60.0, 60.0)))
    upper_power = np.exp(-np.exp(-np.clip(1000.0 * (1.0 - h), -60.0, 60.0)))
    value = 255.0 * lower_gate * np.power(np.maximum(np.abs(h), 1e-300), upper_power)
    return np.floor(np.clip(value, 0.0, 255.0)).astype(np.uint8)


def compute_E(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    E(x,y) = sum_{s=1}^{50} (24/25)^s N_s(x,y)
    """
    E = np.zeros_like(x, dtype=np.float64)

    for s in range(1, 51):
        sf = float(s)
        freq = (6.0 ** 5.0) * (5.0 ** (-sf))

        a1 = (
            freq * (np.cos(sf * sf) * x + np.sin(sf * sf) * y + 2.0 * np.cos(17.0 * sf))
            + 4.0 * np.cos(freq * (np.cos(9.0 * sf) * x + np.sin(9.0 * sf) * y))
            + 2.0 * np.cos(5.0 * sf * sf)
        )

        a2 = (
            freq * (np.cos(sf * sf) * y - np.sin(sf * sf) * x + 2.0 * np.cos(15.0 * sf))
            + 4.0 * np.cos(freq * (np.cos(8.0 * sf) * x + np.sin(8.0 * sf) * y))
            + 2.0 * np.cos(7.0 * sf * sf)
        )

        E += (24.0 / 25.0) ** sf * np.cos(a1) * np.cos(a2)

    return E


def compute_layer_fields(x: np.ndarray, y: np.ndarray, E: np.ndarray):
    """
    Compute Z_23, R, C, T, B, A from the 23 mountain indicator layers.
    """
    Z = np.ones_like(x, dtype=np.float64)
    R = np.zeros_like(x, dtype=np.float64)
    C = np.zeros_like(x, dtype=np.float64)
    T = np.zeros_like(x, dtype=np.float64)
    B = np.zeros_like(x, dtype=np.float64)
    A = np.zeros_like(x, dtype=np.float64)

    for s in range(1, 24):
        sf = float(s)

        center = x + 1.25 * np.cos(sf * sf)
        vertical = y + 0.5 - sf / 15.0

        # J_s: mountain shape indicator. This line is the most visually sensitive part.
        phi = (
            vertical
            + (2.0 / 5.0 + 9.0 / 20.0 * np.cos(12.0 * sf * sf) ** 2) * np.abs(center)
            + (np.cos(5.0 * x + np.cos(3.0 * x + 5.0 * sf * sf) + 3.0 * sf * sf) ** 2) / 25.0
            + (np.cos(17.0 * x + np.cos(8.0 * x + 7.0 * sf * sf) + 8.0 * sf * sf) ** 3) / 50.0
            + 7.0 * (np.cos(64.0 * x + np.cos(19.0 * x + 6.0 * sf * sf) + 28.0 * sf * sf) ** 3) / 1000.0
            + E / 1000.0
        )

        J = gumbel(-2000.0 * phi)
        active = Z * J

        R += active * (9.0 / 10.0 - sf / 28.0)
        C += active * gumbel(6.0 * (y + 13.0 / 20.0 - sf / 16.0 + E / 100.0))
        T += active * np.sqrt(center * center + vertical * vertical)

        with np.errstate(divide="ignore", invalid="ignore"):
            B += active * np.arctan(
                (300.0 * x + 375.0 * np.cos(sf * sf)) / (300.0 * y + 147.0 - 20.0 * sf)
            )

        A += active * ((15.0 + sf) / 30.0) * (7.0 / 10.0 - 3.0 * y / 5.0 + 3.0 * sf / 75.0)
        Z *= 1.0 - J

    return Z, R, C, T, B, A


def compute_K(v: int, y: np.ndarray, T: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Lighting / snow kernel K_v.
    """
    K = np.zeros_like(y, dtype=np.float64)
    envelope = gumbel(3.5 * T)
    yy = y + float(v) / 4000.0

    for s in range(1, 51):
        sf = float(s)
        a = 0.7 * (1.1 ** sf)
        rot = 3.0 * sf * sf

        arg1 = a * (
            (2.0 / 3.0) * np.cos(rot) * B
            + (4.0 / 5.0) * np.sin(rot) * yy
            + 2.0 * np.cos(15.0 * sf * sf)
        )

        arg2 = a * (
            (2.0 / 3.0) * np.sin(rot) * B
            - (4.0 / 5.0) * np.cos(rot) * yy
            + 2.0 * np.cos(31.0 * sf * sf)
        )

        K += (91.0 / 100.0) ** sf * envelope * ((np.cos(arg1) * np.cos(arg2) - 4.0 / 5.0) ** 5)

    return K


def render(width: int, height: int, tile_rows: int) -> np.ndarray:
    """
    Render the image. At width=2000 and height=1200 it uses the exact coordinate mapping:

        x = (m - 1000) / 600
        y = (601 - n) / 600
    """
    output = np.empty((height, width, 3), dtype=np.uint8)
    m = np.arange(1, width + 1, dtype=np.float64)

    if width == 2000:
        x_1d = (m - 1000.0) / 600.0
    else:
        x_1d = ((m - 0.5) / width * 2000.0 - 1000.0) / 600.0

    start = time.time()

    for y0 in range(0, height, tile_rows):
        y1 = min(height, y0 + tile_rows)
        n = np.arange(y0 + 1, y1 + 1, dtype=np.float64)

        if height == 1200:
            y_1d = (601.0 - n) / 600.0
        else:
            y_1d = (601.0 - ((n - 0.5) / height * 1200.0)) / 600.0

        x, y = np.meshgrid(x_1d, y_1d)

        E = compute_E(x, y)
        Z23, R, C, T, B, A = compute_layer_fields(x, y, E)
        K0 = compute_K(0, y, T, B)
        K1 = compute_K(1, y, T, B)

        texture_gate = gumbel(12000.0 * (K1 - K0 + (5.0 + 2.0 * E) / 50000.0))
        S = 9.0 * Z23 * (17.0 + 5.0 * y) / 20.0 + 9.0 * (1.0 - Z23) * (1.0 - R)

        for v in range(3):
            vf = float(v)
            H = (
                ((3.0 * vf * vf - 3.0 * vf) / 25.0) * R * A * C
                + ((168.0 - 6.0 * vf * vf + 6.0 * vf) / 100.0)
                * R
                * (1.0 - Z23)
                * C
                * texture_gate
                + ((7.0 * vf * vf - 5.0 * vf + 32.0) / 400.0) * S
            )
            output[y0:y1, :, v] = F_to_u8(H)

        print(f"rows {y0 + 1}-{y1}/{height}  elapsed {time.time() - start:.1f}s", flush=True)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Yeganeh-style mountains from equations.")
    parser.add_argument("--width", type=int, default=2000)
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--tile-rows", type=int, default=80)
    parser.add_argument("--out", type=Path, default=Path("yeganeh_mountains_formula_render_2000x1200.png"))
    args = parser.parse_args()

    image = render(args.width, args.height, args.tile_rows)
    Image.fromarray(image, "RGB").save(args.out, optimize=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

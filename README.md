# Yeganeh Mountains Formula Render

Procedural Python renderer for a mountain image based on Hamid Naderi Yeganeh's
"Mountains" mathematical artwork.

This project evaluates the transcribed mathematical functions per pixel. It does
not use an image model, a raster source image, or AI image generation.

## Source and Attribution

This work is based on Hamid Naderi Yeganeh's published "Mountains" formula image:

https://x.com/naderi_yeganeh/status/2047677439648960855

The formula panel in the social media image is compressed, so the implementation
in `render.py` should be treated as a mathematical reconstruction rather than a
guaranteed byte-for-byte copy of the author's original renderer.

Original artwork and formula concept: Hamid Naderi Yeganeh.

## Output

The repository includes a rendered 2000 x 1200 PNG:

![Rendered mountains](yeganeh_mountains_formula_render_2000x1200.png)

## Requirements

- Python 3.10+
- NumPy
- Pillow

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pillow
```

## Usage

Render the default 2000 x 1200 image:

```bash
python render.py
```

Render a smaller preview:

```bash
python render.py --width 1000 --height 600 --tile-rows 80 --out preview.png
```

Rendering the full image is CPU-intensive because the formula is evaluated over
every pixel.

## License

This repository is licensed under the Creative Commons Attribution-ShareAlike
4.0 International License. See `LICENSE`.

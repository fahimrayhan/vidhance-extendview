import argparse, os
from PIL import Image, ImageDraw

#comparison grid: one row per frame, columns hazy | model outputs | GT, with labels
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)                  #folder with hazy/ and GT/
p.add_argument("--outputs", nargs="+", required=True)    #name=folder pairs, e.g. v19a=outputs/b6/v19a
p.add_argument("--frames", nargs="+", required=True)     #file names, e.g. 0000.png 0140.png 0276.png
p.add_argument("--width", type=int, default=480)         #width of one tile
p.add_argument("--out", required=True)
args = p.parse_args()

cols = [("hazy", os.path.join(args.data, "hazy"))] + [tuple(o.split("=", 1)) for o in args.outputs] + [("GT", os.path.join(args.data, "GT"))]
tiles = []
for f in args.frames:
    row = []
    for name, d in cols:
        im = Image.open(os.path.join(d, f)).convert("RGB")
        im = im.resize((args.width, round(im.height * args.width / im.width)), Image.BICUBIC)
        ImageDraw.Draw(im).rectangle([0, 0, 8 * len(name) + 10, 18], fill="black")
        ImageDraw.Draw(im).text((5, 3), name, fill="white")
        row.append(im)
    tiles.append(row)
h = tiles[0][0].height
grid = Image.new("RGB", (args.width * len(cols), h * len(tiles)), "white")
for r, row in enumerate(tiles):
    for c, im in enumerate(row):
        grid.paste(im, (c * args.width, r * h))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
grid.save(args.out)
print("saved", args.out, grid.size)

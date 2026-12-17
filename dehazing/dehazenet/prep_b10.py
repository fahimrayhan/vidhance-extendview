import glob, json, os

#batch 10: link every clip's frames into one folder pair, named <clip>__<frame>, so infer / quick_eval run once
#hazy = visible_fog, GT = visible_no_fog_foglit (same GT as batch 9)
src, dst = "raw/batch_10", "data/b10_all"
for sub in ("hazy", "GT"):
    os.makedirs(f"{dst}/{sub}", exist_ok=True)
for clip in sorted(d for d in os.listdir(src) if os.path.isdir(f"{src}/{d}")):
    for sub, folder in (("hazy", "visible_fog"), ("GT", "visible_no_fog_foglit")):
        for f in sorted(glob.glob(f"{src}/{clip}/{folder}/*")):
            link = f"{dst}/{sub}/{clip}__{os.path.basename(f)}"
            if not os.path.exists(link):
                os.symlink(os.path.abspath(f), link)
    cj = json.load(open(f"{src}/{clip}/clip.json"))
    print(clip, {k: v for k, v in cj.items() if any(s in k.lower() for s in ("fps", "fog", "visib", "res", "width", "height"))})
print(len(os.listdir(f"{dst}/hazy")), "hazy,", len(os.listdir(f"{dst}/GT")), "GT")

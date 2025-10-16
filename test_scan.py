import os, json

data_root = "/cluster/project/cvg/data"
posed_root = os.path.join(data_root, "scannet/posed_images")

with open(os.path.join(data_root, "processed/sqa3d_test_llava_style.json")) as f:
    q = json.load(f)

print("Totale scene nel test:", len(q))
print("Esempi (prime 10):", [x["video"] for x in q[:10]], "\n")

available = set(os.listdir(posed_root))
print("Scene disponibili nel filesystem:", len(available))

missing = []
for s in q:
    vid = s["video"]
    scene_name = vid.split("/")[-1]
    if scene_name not in available:
        missing.append(scene_name)

print(f"Scene mancanti: {len(missing)} (prime 10):", missing[:10])

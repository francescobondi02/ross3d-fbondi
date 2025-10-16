import pickle, os

path = "/cluster/project/cvg/data/embodiedscan/embodiedscan_infos_train.pkl"
with open(path, "rb") as f:
    data = pickle.load(f)["data_list"]

scenes_in_pkl = {d["sample_idx"] for d in data}
print(f"Totale scene nel PKL: {len(scenes_in_pkl)}")
print("Esempi:", list(scenes_in_pkl)[:10])

# Verifica se una scena del tuo log è presente:
scene_check = "scannet/scene0050_00"
print(scene_check, "in pkl?", scene_check in scenes_in_pkl)
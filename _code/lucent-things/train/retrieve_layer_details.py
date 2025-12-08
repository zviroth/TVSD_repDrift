from lucent.modelzoo import inceptionv1

m = inceptionv1(pretrained=True)

layer_names = [name for name, _ in m.named_modules()]

# 空文字（トップの ""）は邪魔なら除外
layer_names = [n for n in layer_names if n != ""]

with open("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/model_configs/inceptionv1_layers.txt", "w", encoding="utf-8") as f:
    for n in layer_names:
        f.write(n + "\n")

print(f"saved {len(layer_names)} layer names")
# from lucent.modelzoo import inceptionv1

# m = inceptionv1(pretrained=True)

# layer_names = [name for name, _ in m.named_modules()]

# layer_names = [n for n in layer_names if n != ""]

# with open("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/model_configs/inceptionv1_layers.txt", "w", encoding="utf-8") as f:
#     for n in layer_names:
#         f.write(n + "\n")

# print(f"saved {len(layer_names)} layer names")

import torch
from lucent.modelzoo import inceptionv1

m = inceptionv1(pretrained=True).eval()

order = []
hooks = []

def hook_fn(name):
    def _fn(module, inp, out):
        order.append(name)
    return _fn

# attach hooks to all modules (except top "")
for name, module in m.named_modules():
    if name == "":
        continue
    hooks.append(module.register_forward_hook(hook_fn(name)))

# run one forward pass with a dummy image
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    _ = m(x)

# remove hooks
for h in hooks:
    h.remove()

# keep only unique names in first-seen order (many modules can run multiple times in containers)
seen = set()
exec_order = []
for n in order: #the list appended in orders of the model
    if n not in seen: #if it's shown at the first time, register the name
        seen.add(n)
        exec_order.append(n)


for layer in ['mixed3b_1x1_pre_relu_conv', 'mixed4a_3x3_pre_relu_conv', 'mixed4d_pool']:
    print(f"{layer} is at {exec_order.index(layer)} out of {len(exec_order)}")

# save all
out_path = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/model_configs/inceptionv1_layers_exec_order.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for i, n in enumerate(exec_order):
        f.write(f"{i}\t{n}\n")
print("saved:", out_path)

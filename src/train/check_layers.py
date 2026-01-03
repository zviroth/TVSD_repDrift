import torch

from lucent.modelzoo import inceptionv1, util

def filter_4d_layers(model, layers, dummy_img, device="cuda"):
    """
    Returns:
      layers_4d: 4D (N,C,H,W) の出力を返す層名リスト
      rejected: [(layer_name, reason, shape)] のリスト
    """
    model = model.to(device).eval()

    x = dummy_img
    if x.ndim == 3:
        x = x.unsqueeze(0)  # (1,C,H,W)
    x = x.to(device)

    name2mod = dict(model.named_modules())
    acts = {}
    handles = []
    rejected = []

    for l in layers:
        if l not in name2mod:
            rejected.append((l, "not_found", None))
            continue

        def hook(name):
            def _h(m, inp, out):
                if torch.is_tensor(out):
                    acts[name] = out
                elif isinstance(out, (tuple, list)) and len(out) and torch.is_tensor(out[0]):
                    acts[name] = out[0]
                else:
                    acts[name] = None
            return _h

        handles.append(name2mod[l].register_forward_hook(hook(l)))

    with torch.no_grad():
        model(x)

    for h in handles:
        h.remove()

    layers_4d = []
    for l in layers:
        if l in [r[0] for r in rejected]:  # not_found
            continue
        out = acts.get(l, None)
        if out is None:
            rejected.append((l, "no_tensor_output", None))
        elif out.ndim == 4:
            layers_4d.append(l)
        else:
            rejected.append((l, f"dim={out.ndim}", tuple(out.shape)))

    return layers_4d, rejected
"""Write the trained network as int8 weights and measure the accuracy of exactly those weights.
python3 -I export.py DATA CACHE APPDIR"""
import copy, io, json, os, sys
from multiprocessing import Pool
import numpy as np, torch, torch.nn as nn
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, NET
from net import pretrained, normalise, Block

DATA, CACHE, APP = sys.argv[1:4]
CUT = 9
items = json.load(open(f'{CACHE}/items.json'))
images = np.load(f'{CACHE}/images.npy', mmap_mode='r')
cid = {c: i for i, c in enumerate(CLASSES)}

orig = pretrained(f'{DATA}/mnv3/repo/pretrained/mobilenetv3-small-55df8e1f.pth')

class Tail(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks, self.conv = copy.deepcopy(orig.features[CUT:]), copy.deepcopy(orig.conv)
        self.head = nn.Linear(576, len(CLASSES))

tail = Tail()
tail.load_state_dict(torch.load(f'{CACHE}/tail.pt', weights_only=False)['tail'])
base = copy.deepcopy(orig.features[:CUT])
guard = copy.deepcopy(orig)

blob, manifest = bytearray(), {}

def put(name, weight, bias):
    """Per output channel int8 weights; returns the values the browser will actually use."""
    w = weight.detach().float()
    s = w.abs().flatten(1).max(1).values.clamp_min(1e-8) / 127
    shape = [-1] + [1] * (w.dim() - 1)
    q = torch.round(w / s.view(shape)).clamp(-127, 127)
    while len(blob) % 4:
        blob.append(0)
    manifest[name] = [list(w.shape), len(blob)]
    blob.extend(s.numpy().astype('<f4').tobytes())
    blob.extend(bias.detach().numpy().astype('<f4').tobytes())
    blob.extend(q.numpy().astype(np.int8).tobytes())
    return q * s.view(shape)

@torch.no_grad()
def conv_bn(name, conv, bn):
    k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = bn.bias - bn.running_mean * k
    conv.weight.copy_(put(name, conv.weight * k.view(-1, 1, 1, 1), b))
    bn.weight.fill_(1); bn.bias.copy_(b); bn.running_mean.zero_(); bn.running_var.fill_(1 - bn.eps)

@torch.no_grad()
def linear(name, fc):
    fc.weight.copy_(put(name, fc.weight, fc.bias))

def block(name, b):
    s = b.conv
    if len(s) == 9:
        conv_bn(name + '.expand', s[0], s[1])
        dw, se, pw = (s[3], s[4]), s[5], (s[7], s[8])
    else:
        dw, se, pw = (s[0], s[1]), s[3], (s[4], s[5])
    conv_bn(name + '.dw', *dw)
    if not isinstance(se, nn.Identity):
        linear(name + '.se1', se.fc[0])
        linear(name + '.se2', se.fc[2])
    conv_bn(name + '.project', *pw)

conv_bn('f0', base[0][0], base[0][1])
for i in range(1, CUT):
    block(f'f{i}', base[i])
for j, b in enumerate(tail.blocks):
    block(f't{CUT + j}', b)
conv_bn('tconv', tail.conv[0], tail.conv[1])
linear('head', tail.head)
for i in range(CUT, len(guard.features)):
    block(f'o{i}', guard.features[i])
conv_bn('oconv', guard.conv[0], guard.conv[1])
linear('fc1', guard.classifier[0])
linear('fc2', guard.classifier[3])

base.eval(); tail.eval(); guard.eval()
guard.features[:CUT].load_state_dict(base.state_dict())

def plain(i):
    return np.asarray(Image.fromarray(np.asarray(images[i])).resize((NET, NET), Image.BILINEAR), np.uint8)

def run(idx):
    out = []
    with torch.inference_mode():
        for s in range(0, len(idx), 64):
            x = torch.from_numpy(np.stack([plain(i) for i in idx[s:s + 64]]))
            out.append(tail.head(tail.conv(tail.blocks(base(normalise(x)))).mean((2, 3))))
    return torch.cat(out)

torch.set_num_threads(2)
val = [i for i, e in enumerate(items) if e['split'] == 'val']
test = [i for i, e in enumerate(items) if e['split'] == 'test']
lv, lt = run(val), run(test)
yv = torch.tensor([cid[items[i]['cls']] for i in val])
yt = torch.tensor([cid[items[i]['cls']] for i in test])
T = min(np.arange(0.5, 3.01, 0.05), key=lambda t: nn.functional.cross_entropy(lv / float(t), yv).item())
T = round(float(T), 2)
pv, pt = (lv / T).softmax(1), (lt / T).softmax(1)
conf, pred = pv.max(1)
# Lowest threshold at which at least 93% of accepted validation answers are right, never below 0.5.
tau = 0.5
while tau < 0.9 and (pred[conf >= tau] == yv[conf >= tau]).float().mean().item() < 0.93:
    tau = round(tau + 0.01, 2)
conf, pred = pt.max(1)
groups = {'lab': ('pv',), 'rice': ('white', 'ricefield'), 'field': ('field',), 'notLeaf': ('thing',)}
report = {}
for name, srcs in groups.items():
    sel = torch.tensor([items[i]['src'] in srcs for i in test])
    if not sel.any():
        continue
    keep = sel & (conf >= tau)
    report[name] = {'n': int(sel.sum()), 'accuracy': round((pred[sel] == yt[sel]).float().mean().item(), 3),
                    'answered': round((keep.sum() / sel.sum()).item(), 3),
                    'accuracyWhenAnswered': round((pred[keep] == yt[keep]).float().mean().item(), 3)}
# The app knows which crop is on the plot. Same rule as src/ai.js.
def known_crop(p, crop):
    top = int(p.argmax())
    name = CLASSES[top]
    if name == 'not_a_leaf' and p[top] >= tau:
        return top, False
    ids = [i for i, c in enumerate(CLASSES) if c.startswith(crop + '_')]
    mass = float(p[ids].sum())
    other = name.split('_')[0]
    if other in CROPS and other != crop and p[top] >= tau and mass < 0.15:
        return top, False
    j = ids[int(p[ids].argmax())]
    return j, float(p[j]) / max(mass, 1e-9) < tau or mass < 0.3

CROPS = ('maize', 'rice', 'tomato', 'potato', 'capsicum')
with_crop = {}
for name, srcs in groups.items():
    rows = [k for k, i in enumerate(test) if items[i]['src'] in srcs and items[i]['cls'].split('_')[0] in CROPS]
    if not rows:
        continue
    out = [known_crop(pt[k], items[test[k]]['cls'].split('_')[0]) for k in rows]
    right = [j == int(yt[k]) for k, (j, u) in zip(rows, out)]
    kept = [r for r, (j, u) in zip(right, out) if not u]
    with_crop[name] = {'n': len(rows), 'accuracy': round(sum(right) / len(rows), 3), 'answered': round(len(kept) / len(rows), 3),
                       'accuracyWhenAnswered': round(sum(kept) / max(1, len(kept)), 3)}
per = {}
for c, i in cid.items():
    sel = yt == i
    if sel.any():
        per[c] = [int(sel.sum()), round((pred[sel] == i).float().mean().item(), 3)]
card = {'classes': CLASSES, 'temperature': T, 'threshold': tau, 'test': report, 'withCrop': with_crop, 'perClass': per,
        'trainImages': sum(1 for e in items if e['split'] == 'train'), 'valImages': len(val), 'testImages': len(test),
        'network': 'MobileNetV3-Small, last three blocks fine-tuned', 'bytes': len(blob)}
print(json.dumps(card, indent=1))

os.makedirs(f'{APP}/src/assets', exist_ok=True)
open(f'{APP}/src/assets/model.bin', 'wb').write(bytes(blob))
json.dump({'tensors': manifest, **card}, open(f'{APP}/src/assets/model.json', 'w'), separators=(',', ':'))

# Fixed inputs and the answers PyTorch gives, so the browser engine can be checked against them.
os.makedirs(f'{DATA}/parity', exist_ok=True)
rng = np.random.default_rng(5)
pick = sorted(rng.choice(len(test), 48, replace=False).tolist())
x = np.stack([plain(test[i]) for i in pick])
x.tofile(f'{DATA}/parity/x.bin')
with torch.inference_mode():
    g = guard(normalise(torch.from_numpy(x[:8])))
json.dump({'logits': lt[pick].tolist(), 'guard': g.topk(3).indices.tolist(), 'truth': [int(yt[i]) for i in pick]}, open(f'{DATA}/parity/expected.json', 'w'))

# Demo photos come from the test split only, so the model has never seen them.
os.makedirs(f'{APP}/src/assets/samples', exist_ok=True)
want = [('maize_northern_blight', 'pv'), ('maize_common_rust', 'pv'), ('tomato_late_blight', 'pv'), ('potato_early_blight', 'pv'),
        ('rice_blast', None), ('rice_brown_spot', None), ('tomato_leaf_curl', 'pv'), ('maize_healthy', 'pv')]
samples = []
for cls, src in want:
    rows = [k for k, i in enumerate(test) if items[i]['cls'] == cls and (src is None or items[i]['src'] == src)]
    good = [k for k in rows if int(pred[k]) == cid[cls] and float(conf[k]) >= max(tau, 0.8)]
    if not good:
        continue
    k = good[len(good) // 2]
    name = f'{cls}.jpg'
    Image.fromarray(np.asarray(images[test[k]])).save(f'{APP}/src/assets/samples/{name}', quality=82)
    samples.append({'file': name, 'cls': cls, 'src': items[test[k]]['src']})
# one field photo the model is unsure about, to show that it says so
rows = [k for k, i in enumerate(test) if items[i]['src'] == 'field' and float(conf[k]) < tau - 0.1 and items[i]['cls'].startswith('maize')]
if rows:
    k = rows[0]
    Image.fromarray(np.asarray(images[test[k]])).save(f'{APP}/src/assets/samples/field_unclear.jpg', quality=82)
    samples.append({'file': 'field_unclear.jpg', 'cls': items[test[k]]['cls'], 'src': 'field'})
json.dump(samples, open(f'{APP}/src/assets/samples.json', 'w'))
print('samples', [s['file'] for s in samples])

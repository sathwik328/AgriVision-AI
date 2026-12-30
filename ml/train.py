"""Fine-tune the last blocks of MobileNetV3-Small on cached features.  python3 -I train.py DATA CACHE"""
import io, json, os, random, sys, time
from multiprocessing import Pool
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, SIZE, NET
from net import pretrained, normalise

DATA, CACHE = sys.argv[1], sys.argv[2]
CUT = 9  # features[:9] stay frozen
items = json.load(open(f'{CACHE}/items.json'))
images = np.load(f'{CACHE}/images.npy', mmap_mode='r')
masks = np.load(f'{CACHE}/masks.npy')
hasmask = np.load(f'{CACHE}/hasmask.npy')
VIEWS = {'pv': 2, 'white': 4, 'ricefield': 8, 'field': 8, 'other': 3, 'thing': 3}
BG = [i for i, e in enumerate(items) if e['split'] == 'train' and e['src'] in ('thing', 'ricefield', 'field')]

def background(r):
    u = r.random()
    if u < 0.12:  # plain paper, cloth or soil colour
        base = np.array(r.choice([(235, 235, 240), (40, 44, 52), (120, 92, 66), (150, 140, 120), (90, 110, 60)]), np.float32)
        noise = np.random.default_rng(r.randrange(1 << 30)).normal(0, 9, (SIZE, SIZE, 3))
        return np.clip(base + noise, 0, 255)
    img = Image.fromarray(np.asarray(images[r.choice(BG)]))
    if items_src_blur(u):
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(2, 7)))
    s = r.randrange(140, SIZE + 1)
    x, y = r.randrange(SIZE - s + 1), r.randrange(SIZE - s + 1)
    return np.asarray(img.resize((SIZE, SIZE), box=(x, y, x + s, y + s)), np.float32)

def items_src_blur(u):
    return u < 0.75

def synthetic(r):
    g = np.random.default_rng(r.randrange(1 << 30))
    kind = r.randrange(4)
    a = np.zeros((NET, NET, 3), np.float32) + g.uniform(0, 255, 3)
    if kind == 1:
        a += g.normal(0, r.uniform(10, 60), a.shape)
    elif kind == 2:
        a += np.linspace(-1, 1, NET)[None, :, None] * g.uniform(-120, 120, 3)
    elif kind == 3:
        small = Image.fromarray(g.integers(0, 255, (r.randrange(3, 14),) * 2 + (3,), np.uint8).astype(np.uint8))
        a = np.asarray(small.resize((NET, NET)), np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)

def augment(job):
    idx, seed = job
    r = random.Random(seed)
    if idx < 0:
        return synthetic(r)
    a = np.asarray(images[idx], np.float32)
    if hasmask[idx] and r.random() < 0.7:
        m = np.unpackbits(masks[idx]).reshape(SIZE, SIZE)
        m = np.asarray(Image.fromarray(m * 255).filter(ImageFilter.GaussianBlur(0.8)), np.float32)[..., None] / 255
        a = a * m + background(r) * (1 - m)
    img = Image.fromarray(a.astype(np.uint8))
    if r.random() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if r.random() < 0.3: img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if r.random() < 0.6:
        fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
        img = img.rotate(r.uniform(-40, 40), Image.BILINEAR, fillcolor=fill)
    area, ratio = r.uniform(0.45, 1.0), r.uniform(0.8, 1.25)
    w, h = min(SIZE, int(SIZE * (area * ratio) ** 0.5)), min(SIZE, int(SIZE * (area / ratio) ** 0.5))
    x, y = r.randrange(SIZE - w + 1), r.randrange(SIZE - h + 1)
    img = img.resize((NET, NET), Image.BILINEAR, box=(x, y, x + w, y + h))
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = enh(img).enhance(r.uniform(0.65, 1.35))
    a = np.asarray(img, np.float32) * np.array([r.uniform(0.88, 1.12) for _ in range(3)], np.float32)
    if r.random() < 0.25:  # soft shadow across the leaf
        ramp = np.linspace(r.uniform(0.45, 0.8), 1.0, NET)
        a *= ramp[None, :, None] if r.random() < 0.5 else ramp[::-1][:, None, None]
    if r.random() < 0.2:
        a += np.random.default_rng(seed).normal(0, r.uniform(3, 12), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if r.random() < 0.2: img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.4, 1.6)))
    if r.random() < 0.25:
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=r.randrange(30, 90))
        img = Image.open(buf).convert('RGB')
    return np.asarray(img, np.uint8)

def plain(idx):
    return np.asarray(Image.fromarray(np.asarray(images[idx])).resize((NET, NET), Image.BILINEAR), np.uint8)

def extract(base, fn, jobs, pool, label):
    """Features are written to disk as they are made, so an interrupted run resumes."""
    path, mark = f'{CACHE}/f_{label}.npy', f'{CACHE}/f_{label}.done'
    shape = (len(jobs), 48, 14, 14)
    done = int(open(mark).read()) if os.path.exists(mark) and os.path.exists(path) else 0
    out = np.lib.format.open_memmap(path, 'r+' if done else 'w+', np.float16, shape)
    batch, t = 64, time.time()
    for s in range(done, len(jobs), batch):
        x = np.stack(pool.map(fn, jobs[s:s + batch], chunksize=8))
        with torch.inference_mode():
            out[s:s + len(x)] = base(normalise(torch.from_numpy(x))).half().numpy()
        if (s // batch) % 50 == 49 or s + batch >= len(jobs):
            out.flush()
            open(mark, 'w').write(str(min(s + batch, len(jobs))))
            print(f'{label} {min(s + batch, len(jobs))}/{len(jobs)}  {time.time() - t:.0f}s', flush=True)
    return np.load(path, mmap_mode='r')

class Tail(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.blocks, self.conv = m.features[CUT:], m.conv
        self.head = nn.Linear(576, len(CLASSES))
        nn.init.normal_(self.head.weight, 0, 0.01)
        nn.init.zeros_(self.head.bias)
    def forward(self, f):
        return self.head(self.conv(self.blocks(f)).mean((2, 3)))

def logits_of(tail, feats):
    tail.eval()
    with torch.inference_mode():
        return torch.cat([tail(torch.from_numpy(feats[s:s + 128].astype(np.float32))) for s in range(0, len(feats), 128)])

def balanced(logits, y):
    pred = logits.argmax(1)
    return float(np.mean([(pred[y == c] == c).float().mean().item() for c in y.unique().tolist()]))

if __name__ == '__main__':
    torch.manual_seed(1)
    random.seed(1)
    model = pretrained(f'{DATA}/mnv3/repo/pretrained/mobilenetv3-small-55df8e1f.pth')
    base = model.features[:CUT].eval()
    cid = {c: i for i, c in enumerate(CLASSES)}
    jobs, labels = [], []
    for i, e in enumerate(items):
        if e['split'] != 'train':
            continue
        n = VIEWS[e['src']] + (8 if e['cls'] == 'rice_bacterial_blight' else 0) + (6 if e['cls'] == 'potato_healthy' else 0)
        for k in range(n):
            jobs.append((i, i * 131 + k))
            labels.append(cid[e['cls']])
    for k in range(900):
        jobs.append((-1, 10_000_000 + k))
        labels.append(cid['not_a_leaf'])
    val = [i for i, e in enumerate(items) if e['split'] == 'val']
    test = [i for i, e in enumerate(items) if e['split'] == 'test']
    print('views', len(jobs), 'val', len(val), 'test', len(test), flush=True)
    torch.set_num_threads(2)
    with Pool(2) as pool:
        fva = np.asarray(extract(base, plain, val, pool, 'val'))
        fte = np.asarray(extract(base, plain, test, pool, 'test'))
        ftr = np.asarray(extract(base, augment, jobs, pool, 'train'))
    ytr = np.array(labels)
    yva = torch.tensor([cid[items[i]['cls']] for i in val])
    yte = torch.tensor([cid[items[i]['cls']] for i in test])

    tail = Tail(model)
    opt = torch.optim.AdamW([{'params': tail.head.parameters(), 'lr': 4e-3}, {'params': list(tail.blocks.parameters()) + list(tail.conv.parameters()), 'lr': 6e-4}], weight_decay=0.03)
    counts = np.bincount(ytr, minlength=len(CLASSES))
    prob = (1 / counts ** 0.7)[ytr]
    prob /= prob.sum()
    EPOCHS, PER, BS = 9, 26000, 96
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[4e-3, 6e-4], total_steps=EPOCHS * (PER // BS), pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)
    rng = np.random.default_rng(2)
    best, first = 0, 0
    ck = f'{CACHE}/resume.pt'
    if os.path.exists(ck):
        state = torch.load(ck, weights_only=False)  # written by this script, not a download
        tail.load_state_dict(state['tail'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        best, first = state['best'], state['epoch'] + 1
        rng.bit_generator.state = state['rng']
        print('resumed at epoch', first, flush=True)
    for ep in range(first, EPOCHS):
        tail.train()
        for m in tail.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.03
        order = rng.choice(len(ytr), PER, p=prob)
        t, seen, lsum, correct = time.time(), 0, 0, 0
        for s in range(0, PER // BS * BS, BS):
            ix = np.sort(order[s:s + BS])
            f = torch.from_numpy(ftr[ix].astype(np.float32))
            y = torch.from_numpy(ytr[ix])
            out = tail(f)
            loss = loss_fn(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            seen += BS
            lsum += loss.item() * BS
            correct += (out.argmax(1) == y).sum().item()
        lv = logits_of(tail, fva)
        score = balanced(lv, yva)
        print(f'epoch {ep} loss {lsum / seen:.3f} train {correct / seen:.3f} val_bal {score:.4f} val {(lv.argmax(1) == yva).float().mean():.4f} {time.time() - t:.0f}s', flush=True)
        lt = logits_of(tail, fte)
        for name, srcs in (('lab', ('pv',)), ('rice', ('white', 'ricefield')), ('field', ('field',))):
            sel = torch.tensor([items[i]['src'] in srcs for i in test])
            print(f'    test_{name} {(lt[sel].argmax(1) == yte[sel]).float().mean():.4f}', flush=True)
        if score >= best:
            best = score
            torch.save({'tail': tail.state_dict()}, f'{CACHE}/tail.pt')
        torch.save({'tail': tail.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': best, 'epoch': ep, 'rng': rng.bit_generator.state}, ck)
    print('done', best, flush=True)

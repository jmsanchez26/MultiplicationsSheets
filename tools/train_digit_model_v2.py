import sys, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(1); np.random.seed(1)
torch.set_num_threads(8)
d = np.load(sys.argv[1], allow_pickle=False)
xtr = torch.tensor(d['x_train'], dtype=torch.float32).div(255).unsqueeze(1); ytr = torch.tensor(d['y_train']).long()
xte = torch.tensor(d['x_test'], dtype=torch.float32).div(255).unsqueeze(1); yte = torch.tensor(d['y_test']).long()
C1, C2, F1 = 12, 24, 96

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, C1, 3); s.c2 = nn.Conv2d(C1, C2, 3); s.f1 = nn.Linear(C2 * 25, F1); s.f2 = nn.Linear(F1, 10); s.dp = nn.Dropout(0.2)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2)
        x = F.max_pool2d(F.relu(s.c2(x)), 2)
        x = s.dp(F.relu(s.f1(x.flatten(1))))
        return s.f2(x)

yy, xx = torch.meshgrid(torch.arange(28).float(), torch.arange(28).float(), indexing='ij')
def augment(x, strong=True):
    n = x.shape[0]
    a = (torch.rand(n) * 2 - 1) * math.radians(24)
    sx = 1 + (torch.rand(n) * 2 - 1) * 0.25; sy = 1 + (torch.rand(n) * 2 - 1) * 0.2
    sh = (torch.rand(n) * 2 - 1) * 0.4
    tx = (torch.rand(n) * 2 - 1) * 0.18; ty = (torch.rand(n) * 2 - 1) * 0.18
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = cos / sx; theta[:, 0, 1] = (-sin + sh) / sx; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin / sy; theta[:, 1, 1] = cos / sy; theta[:, 1, 2] = ty
    g = F.affine_grid(theta, x.shape, align_corners=False)
    # wobble: smooth random displacement (shaky hand)
    amp = (torch.rand(n, 1, 1, 1) * 0.10)
    wob = F.interpolate(torch.randn(n, 2, 4, 4), size=(28, 28), mode='bilinear', align_corners=False) * amp
    g = g + wob.permute(0, 2, 3, 1)
    x = F.grid_sample(x, g, align_corners=False)
    r = torch.rand(n, 1, 1, 1)
    thick = F.max_pool2d(x, 3, 1, 1); thin = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(r < 0.25, thick, torch.where(r < 0.45, thin, x))
    # small gaps in strokes
    gapm = torch.ones(n, 1, 28, 28)
    for _ in range(2):
        cxs = torch.rand(n) * 20 + 4; cys = torch.rand(n) * 20 + 4; rad = torch.rand(n) * 1.5 + 1.2; on = (torch.rand(n) < 0.18).float()
        dist = ((xx[None] - cxs[:, None, None]) ** 2 + (yy[None] - cys[:, None, None]) ** 2).sqrt()
        gapm = gapm * (1 - (dist < rad[:, None, None]).float().unsqueeze(1) * on[:, None, None, None])
    x = x * gapm
    x = torch.clamp(x * (0.8 + torch.rand(n, 1, 1, 1) * 0.5), 0, 1)
    return x

net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
EP = int(sys.argv[3]) if len(sys.argv) > 3 else 28
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=EP * (60000 // 256 + 1))
for ep in range(EP):
    perm = torch.randperm(60000); net.train()
    for i in range(0, 60000, 256):
        idx = perm[i:i + 256]; xb = augment(xtr[idx]); yb = ytr[idx]
        loss = F.cross_entropy(net(xb), yb, label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        acc = (net(xte).argmax(1) == yte).float().mean().item()
        torch.manual_seed(7); aacc = (net(augment(xte)).argmax(1) == yte).float().mean().item(); torch.manual_seed(ep + 100)
    print(ep, 'loss %.3f clean %.4f aug %.4f' % (loss.item(), acc, aacc), flush=True)

def r(t, k=3): return np.round(t.detach().numpy().astype(np.float64), k).flatten().tolist()
out = {'d': {'c1': C1, 'c2': C2, 'f1': F1}, 'c1w': r(net.c1.weight), 'c1b': r(net.c1.bias), 'c2w': r(net.c2.weight), 'c2b': r(net.c2.bias),
       'f1w': r(net.f1.weight), 'f1b': r(net.f1.bias), 'f2w': r(net.f2.weight), 'f2b': r(net.f2.bias)}
json.dump(out, open(sys.argv[2], 'w'), separators=(',', ':'))
print('saved', sys.argv[2])

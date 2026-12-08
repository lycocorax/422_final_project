"""Classifiers for the spectral and point-cloud inputs (PLAN.md, section 7).

Every model maps a batch to logits (B, classes). Point models take (B, N, 3)
coordinates; vector models take (B, D); the spectral token transformer takes
(B, k, 5) tokens (log eigenvalue, xyz coefficient, normalized energy).
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class Standardize(nn.Module):
    """Z-score inputs with statistics from the training split (stored in the state dict)."""

    def __init__(self, inputs):
        super().__init__()
        inputs = inputs.flatten(1)
        self.register_buffer("mean", inputs.mean(dim=0))
        self.register_buffer("std", inputs.std(dim=0).clamp_min(1e-6))

    def forward(self, x):
        return (x.flatten(1) - self.mean) / self.std


class MLP(nn.Module):
    """The lightweight model: standardize, then hidden layers with dropout."""

    def __init__(self, inputs, classes, width=256, depth=3, dropout=0.2):
        super().__init__()
        layers, d = [Standardize(inputs)], inputs[0].numel()
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, classes))

    def forward(self, x):
        return self.net(x)


class LinearProbe(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        self.net = nn.Sequential(Standardize(inputs), nn.Linear(inputs[0].numel(), classes))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer block with fused scaled-dot-product attention."""

    def __init__(self, width, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.dropout = dropout

    def forward(self, x, mask=None):
        B, N, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        # mask: (B, N) True for valid tokens; broadcast over heads and queries.
        attn_mask = None if mask is None else mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).reshape(B, N, C))
        return x + self.mlp(self.norm2(x))


class SpectralTokenTransformer(nn.Module):
    """One token per Laplacian mode: learned embedding of log(lambda_k) plus (c_k, E_k)."""

    def __init__(self, inputs, classes, width=128, depth=4, heads=4):
        super().__init__()
        values = inputs[..., 1:].reshape(-1, inputs.shape[-1] - 1)
        self.register_buffer("mean", values.mean(0))
        self.register_buffer("std", values.std(0).clamp_min(1e-6))
        self.value = nn.Linear(inputs.shape[-1] - 1, width)
        self.freq = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def forward(self, tokens):
        mask = tokens[..., 0] > -20  # padded modes carry log(lambda) = -30
        x = self.value((tokens[..., 1:] - self.mean) / self.std) + self.freq(tokens[..., :1])
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        m = mask[..., None].float()
        return self.head((x * m).sum(1) / m.sum(1).clamp_min(1))


class PointNetLite(nn.Module):
    """The repository's original shared-MLP + max-pool point classifier (PointNet-style)."""

    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, classes))

    def forward(self, points):
        return self.head(self.encoder(points).amax(dim=1))


class NaiveTransformer(nn.Module):
    """Points as tokens with full attention: MLP positional embedding of xyz, mean-pool head."""

    def __init__(self, classes, width=256, depth=6, heads=8):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def forward(self, points):
        x = self.embed(points)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(1))


# ---- PointNet++ (single-scale grouping, Qi et al. 2017 classification config)

def farthest_point_sample(xyz, npoint):
    B, N, _ = xyz.shape
    idx = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)  # deterministic start: first point
    batch = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        idx[:, i] = far
        d = ((xyz - xyz[batch, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(-1)
    return idx


def gather(points, idx):
    """points (B, N, C), idx (B, ...) -> (B, ..., C).

    Flattened index_select: on MPS it is about 20x faster than torch.gather here."""
    B, N, C = points.shape
    flat = (idx.reshape(B, -1) + torch.arange(B, device=idx.device)[:, None] * N).reshape(-1)
    return points.reshape(B * N, C).index_select(0, flat).view(*idx.shape, C)


def ball_query(radius, nsample, xyz, centers):
    d = torch.cdist(centers, xyz) ** 2  # (B, S, N)
    N = xyz.shape[1]
    idx = torch.arange(N, device=xyz.device).expand_as(d).clone()
    idx[d > radius**2] = N
    idx = idx.sort(-1).values[..., :nsample]
    first = idx[..., :1].expand_as(idx)
    return torch.where(idx == N, first, idx)  # the center itself is always within the ball


class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, c_in, widths):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        layers, c = [], c_in + 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 1), nn.BatchNorm2d(w), nn.ReLU()]
            c = w
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, feat):
        if self.npoint is None:  # group all
            centers = xyz.new_zeros(xyz.shape[0], 1, 3)
            grouped = xyz[:, None]
            g_feat = None if feat is None else feat[:, None]
        else:
            centers = gather(xyz, farthest_point_sample(xyz, self.npoint))
            idx = ball_query(self.radius, self.nsample, xyz, centers)
            grouped = gather(xyz, idx) - centers[:, :, None]
            g_feat = None if feat is None else gather(feat, idx)
        x = grouped if g_feat is None else torch.cat([grouped, g_feat], -1)
        x = self.mlp(x.permute(0, 3, 1, 2))  # (B, C, S, K)
        return centers, x.amax(-1).transpose(1, 2)


class PointNet2(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.sa1 = SetAbstraction(512, 0.2, 32, 0, [64, 64, 128])
        self.sa2 = SetAbstraction(128, 0.4, 64, 128, [128, 128, 256])
        self.sa3 = SetAbstraction(None, None, None, 256, [256, 512, 1024])
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, classes),
        )

    def forward(self, points):
        xyz, feat = self.sa1(points, None)
        xyz, feat = self.sa2(xyz, feat)
        _, feat = self.sa3(xyz, feat)
        return self.head(feat[:, 0])


# ---- DGCNN (Wang et al. 2019 classification config, k = 20)

def knn(x, k):
    """x (B, C, N) -> indices (B, N, k) of the k nearest neighbors in feature space (self included)."""
    sq = (x**2).sum(1)
    d = sq[:, :, None] - 2 * x.transpose(1, 2) @ x + sq[:, None, :]
    return d.topk(k, dim=-1, largest=False).indices


class EdgeConv(nn.Module):
    """EdgeConv with the 1x1 conv on [x_j - x_i, x_i] split as W1 x_j + (W2 - W1) x_i.

    Same function class as the original Conv2d(2C, C') without bias, but the projection
    runs once per point instead of once per edge, and only C' channels are gathered."""

    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.k = k
        self.neighbor = nn.Conv1d(c_in, c_out, 1, bias=False)
        self.center = nn.Conv1d(c_in, c_out, 1, bias=False)
        self.norm = nn.BatchNorm2d(c_out)

    def forward(self, x):
        idx = knn(x, self.k)  # (B, N, k)
        a = self.neighbor(x).transpose(1, 2)  # (B, N, C')
        edges = gather(a, idx) + self.center(x).transpose(1, 2)[:, :, None]  # (B, N, k, C')
        edges = F.leaky_relu(self.norm(edges.permute(0, 3, 1, 2)), 0.2)
        return edges.amax(-1)


class DGCNN(nn.Module):
    def __init__(self, classes, k=20, emb=1024):
        super().__init__()
        self.convs = nn.ModuleList([EdgeConv(3, 64, k), EdgeConv(64, 64, k), EdgeConv(64, 128, k), EdgeConv(128, 256, k)])
        self.fuse = nn.Sequential(nn.Conv1d(512, emb, 1, bias=False), nn.BatchNorm1d(emb), nn.LeakyReLU(0.2))
        self.head = nn.Sequential(
            nn.Linear(2 * emb, 512, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2), nn.Dropout(0.5),
            nn.Linear(256, classes),
        )

    def forward(self, points):
        x = points.transpose(1, 2)
        feats = []
        for conv in self.convs:
            x = conv(x)
            feats.append(x)
        x = self.fuse(torch.cat(feats, 1))
        return self.head(torch.cat([x.amax(-1), x.mean(-1)], 1))


# ---- Point Transformer V3 (point-transformer-v3 package, pure PyTorch), trained from scratch

def grid_batch(points, grid_size):
    """Pack (B, N, 3) clouds into PTv3's flat format, one point per occupied grid cell."""
    B, N, _ = points.shape
    cells = torch.floor(points / grid_size).long()
    cells = cells - cells.amin(1, keepdim=True)
    if cells.max() >= 2**20:
        raise ValueError("grid too fine for the key packing")
    b = torch.arange(B, device=points.device)[:, None].expand(B, N)
    key = ((b * 2**20 + cells[..., 0]) * 2**20 + cells[..., 1]) * 2**20 + cells[..., 2]
    key = key.reshape(-1)
    unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
    rows = torch.arange(B * N, device=points.device)
    first = torch.full((len(unique),), B * N, device=points.device).scatter_reduce(0, inverse, rows, "amin")
    coord = points.reshape(-1, 3)[first]
    batch = first // N
    return {
        "coord": coord, "feat": coord, "grid_coord": cells.reshape(-1, 3)[first],
        "batch": batch, "offset": torch.bincount(batch, minlength=B).cumsum(0),
    }


class PTv3Classifier(nn.Module):
    """PTv3 encoder (Pointcept PT-v3m1 recipe, encoder only) + mean/max pooling + linear head."""

    def __init__(self, classes, grid_size=0.02, channels=(32, 64, 128, 256, 512), depths=(2, 2, 2, 6, 2),
                 heads=(2, 4, 8, 16, 32), patch=128):
        super().__init__()
        from point_transformer_v3 import Config, PointTransformerV3
        from point_transformer_v3.presets import PTV3

        cfg = {**PTV3, "in_channels": 3, "enc_channels": channels, "enc_depths": depths,
               "enc_num_heads": heads, "enc_patch_sizes": (patch,) * len(channels),
               "dec_depths": (), "dec_channels": (), "dec_num_heads": (), "dec_patch_sizes": ()}
        self.grid_size = grid_size
        self.backbone = PointTransformerV3(config=Config.from_dict(cfg), precision="fp32")
        self.head = nn.Sequential(nn.LayerNorm(2 * channels[-1]), nn.Linear(2 * channels[-1], classes))

    def forward(self, points):
        B = points.shape[0]
        out = self.backbone(grid_batch(points, self.grid_size))
        feat, batch = out["feat"], out["batch"]
        count = torch.bincount(batch, minlength=B).clamp_min(1)[:, None]
        mean = feat.new_zeros(B, feat.shape[1]).index_add(0, batch, feat) / count
        mx = feat.new_full((B, feat.shape[1]), -1e4).scatter_reduce(
            0, batch[:, None].expand_as(feat), feat, "amax")
        return self.head(torch.cat([mean, mx], 1))


# ---- DiffusionNet (reference implementation, nmwsharp/diffusion-net)

def import_diffusion_net():
    src = Path(__file__).resolve().parent / ".deps" / "diffusion-net" / "src"
    if not src.is_dir():
        raise FileNotFoundError("clone https://github.com/nmwsharp/diffusion-net into .deps/diffusion-net")
    sys.path.insert(0, str(src))
    import diffusion_net

    return diffusion_net


class DiffusionNetClassifier(nn.Module):
    """DiffusionNet on the sampled point cloud: xyz input, mass-weighted global mean output."""

    def __init__(self, classes, width=128, blocks=4):
        super().__init__()
        dn = import_diffusion_net()
        self.net = dn.layers.DiffusionNet(
            C_in=3, C_out=classes, C_width=width, N_block=blocks, outputs_at="global_mean",
            dropout=True, with_gradient_rotations=False,  # point-cloud normals are not oriented
        )

    def forward(self, batch):
        return self.net(batch["x"], batch["mass"], evals=batch["evals"], evecs=batch["evecs"],
                        gradX=batch["gradX"], gradY=batch["gradY"])


POINT_MODELS = {"pointnet": PointNetLite, "pointnet2": PointNet2, "dgcnn": DGCNN,
                "transformer": NaiveTransformer, "ptv3": PTv3Classifier}


def build(name, classes, inputs):
    if name in POINT_MODELS:
        return POINT_MODELS[name](classes)
    if name == "mlp":
        return MLP(inputs, classes)
    if name == "linear":
        return LinearProbe(inputs, classes)
    if name == "tokens":
        return SpectralTokenTransformer(inputs, classes)
    if name == "diffusionnet":
        return DiffusionNetClassifier(classes)
    raise ValueError(f"unknown model {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def log_lambda(lam):
    """Token feature for eigenvalues; padded (missing) modes get -30 so the mask can find them."""
    return torch.where(lam > 0, torch.log(lam.clamp_min(1e-12)), torch.full_like(lam, -30.0))


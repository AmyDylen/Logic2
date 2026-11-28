"""
LOGIC2 v12 —— 在 v11 主干上增加小簇专家（门控 + 组内训练 + 验证集定权）
=================================================

v10 的主要问题（详见 LOGIC2_v10_诊断与改进.md）：
  P1 单流簇的 Zg 恒为零：单节点图 edge_index 为空 -> GATv2 无自环、无消息，
     单流簇图分支输出恒为 0，47% 的 benign 簇 / 23% 的 C2 簇图信息被丢弃。
  P2 实例集过窄：只有 "长流" 才是实例，而 71.9% 的 C2 簇没有任何长流，
     这些簇只剩 1 个实例（全局序列），MIL 退化成单实例分类器，mean-pool 无意义。
  P3 Transformer 无位置编码：Encoder 对 token 顺序不变，
     "逻辑序列" 的方向/时序模式无法被表达（CONV+AVGPool 也被全局均值抹平顺序）。
  P4 序列池化只有 avg：RF 基线靠分位数/极值统计拿到 0.96 F1，
     而模型只有均值，分布形状信息全部丢失。
  P5 输入未归一化：log1p(payload) 0~14、log1p(interval) 0~18 直接进 CNN，
     与 0/1 的 direction 通道量纲差 20 倍。
  P6 无簇级上下文：流数、块数、载荷分位数、突发性这类簇级观测完全没有入口。
  P7 优化不充分：batch=32 但逐样本 forward+backward，lr=1e-4，
     37 轮就早停，train_acc 只有 0.94 -> 明显欠拟合。
  P8 阈值在 176 条验证集上 49 档搜索并用于选模型：既噪声大又有验证集过拟合。

v11 对应修复：
  F1 图统一加自环（单节点图也能把节点特征传下去），节点特征 5 -> 10 维。
  F2 实例集改为 "按块数取 top-MAX_INST_FLOWS 的所有流 + 全局逻辑序列"，
     短流也能成为实例；单流簇仍用该流本身。
  F3 Transformer 加正弦位置编码。
  F4 序列池化改为 mean+max 拼接后线性投影。
  F5 序列三通道用训练集统计量标准化。
  F6 新增簇级上下文分支（66 维行为特征，与 RF 基线同源，不含端口/协议/文件名）。
  F7 批量向量化训练（同批所有实例一次过 CNN/Transformer，图用 PyG Batch），
     AdamW + 余弦退火 + warmup + grad clip + label smoothing，早停看 val AUC。
  F8 阈值只在验证集上调一次，同时报告固定 0.5 与调优阈值两套指标；
     支持 5 折交叉验证给出均值±标准差。
"""
import os, csv, math, json, random, argparse, pickle, hashlib
# 本机（Windows + 文件系统过滤驱动）上，torch 先起多线程后 importlib 扫描
# site-packages 会抛 WinError 6714。预导入 numpy/pandas 可稳定规避，勿删。
import numpy as np
import pandas  # noqa: F401  (仅用于预导入)
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data, Batch
from torch_geometric.utils import softmax as pyg_softmax
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, balanced_accuracy_score,
                             matthews_corrcoef, average_precision_score)

SIZE_MIN, SIZE_MAX = 1, 1000000
TIME_MIN, TIME_MAX = 1, 60000000
EPS = 1e-6
NODE_DIM = 10
N_SCAL = 6
EDGE_DIM = 4
MICRO_DIM = 11   # v12 小簇"微流签名"：前 4 块方向 + 前 4 块载荷 + 前 3 个间隔


# ============================ 数据结构 ============================
class Flow:
    __slots__ = ('session_id', 'blocks', 'duration', 'is_long_flow')

    def __init__(self, session_id):
        self.session_id = session_id
        self.blocks = []      # [(direction, payload, interval, ts), ...]
        self.duration = 0
        self.is_long_flow = False


class FlowCluster:
    def __init__(self, src_ip, dst_ip, dst_port, protocol, filename=None):
        self.src_ip, self.dst_ip = src_ip, dst_ip
        self.dst_port, self.protocol, self.filename = dst_port, protocol, filename
        self.csv_path = None
        self.flows = []
        self.logical_sequence = []
        self._graph = None
        self._feats = None
        self._inst = None

    @property
    def n_blocks(self):
        return sum(len(f.blocks) for f in self.flows)


def detect_protocol(filename):
    if any(p in filename for p in ['_tls1.0.csv', '_tls1.1.csv', '_tls1.2.csv', '_tls1.3.csv', '_ssl3.0.csv']):
        return 'TLS'
    if '_http.csv' in filename:
        return 'HTTP'
    if '_tcp.csv' in filename:
        return 'TCP'
    return 'Unknown'


def load_csv_as_cluster(csv_path, protocol, max_sessions, max_records, stats):
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    first = rows[0]
    fc = FlowCluster(first['Source IP'], first['Destination IP'],
                     int(float(first['Destination Port'])), protocol, os.path.basename(csv_path))
    fc.csv_path = csv_path
    sess, capped = {}, False
    for row in rows:
        sid = row['Session ID'].strip()
        if sid not in sess and len(sess) >= max_sessions:
            capped = True
            break
        sess.setdefault(sid, []).append(row)
    stats['csv_total'] += 1
    stats['csv_session_capped'] += int(capped)
    for sid, srows in sess.items():
        stats['sessions_total'] += 1
        if len(srows) > max_records:
            stats['sessions_record_capped'] += 1
            stats['records_dropped'] += len(srows) - max_records
        srows = srows[:max_records]
        flow = Flow(sid)
        prev = None
        for row in srows:
            ln = int(float(row['Length']))
            d = 0 if ln > 0 else 1
            pl = abs(ln)
            ts = int(float(row['Timestamp']))
            ti = 0 if prev is None else ts - prev
            flow.blocks.append((d, pl, ti, ts))
            prev = ts
        flow.duration = int(float(srows[0].get('Session Duration', 0) or 0))
        flow.is_long_flow = (len(flow.blocks) > 4) and (flow.duration > 3000000)
        fc.flows.append(flow)
    if not fc.flows:
        return None
    blks = sorted([(b[3], b) for f in fc.flows for b in f.blocks], key=lambda x: x[0])
    fc.logical_sequence = [b for _, b in blks]
    return fc


def _cache_name(folder, max_sessions, max_records):
    key = f"{os.path.abspath(folder)}|{max_sessions}|{max_records}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


def load_data(folder, label, max_sessions, max_records, cache_dir=None, stats=None):
    """带磁盘缓存的读取：第二次以后直接 unpickle，节省 ~1 分钟/轮实验"""
    snap = dict(stats) if stats is not None else {}
    files = []
    for root, _, fs in os.walk(folder):
        for fn in sorted(fs):
            if fn.lower().endswith('.csv'):
                files.append(os.path.join(root, fn))
    print(f"  扫描到 {len(files)} 个 CSV (每CSV≤{max_sessions} session, 每session≤{max_records} 条)")
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"cache_{_cache_name(folder, max_sessions, max_records)}.pkl")
        if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(folder):
            with open(cache_path, 'rb') as f:
                obj = pickle.load(f)
            if isinstance(obj, dict) and 'blob' in obj:
                blob, cstats = obj['blob'], obj.get('stats', {})
                for k, v in cstats.items():
                    stats[k] = stats.get(k, 0) + v
            else:
                blob = obj
            print(f"  [cache] {os.path.basename(folder)} -> {len(blob)} 簇 ({os.path.basename(cache_path)})")
            return [(raw_to_cluster(b), float(label)) for b in blob]
    samples, raw_blob = [], []
    for idx, fpath in enumerate(files):
        try:
            fc = load_csv_as_cluster(fpath, detect_protocol(os.path.basename(fpath)),
                                     max_sessions, max_records, stats)
            if fc:
                samples.append((fc, float(label)))
                raw_blob.append(cluster_to_raw(fc))
        except Exception as e:
            print(f"    跳过异常文件 [{idx+1}]: {os.path.basename(fpath)} - {e}")
        if (idx + 1) % 500 == 0:
            print(f"    处理中: {idx+1}/{len(files)} ...")
    if cache_path:
        delta = {k: stats[k] - snap.get(k, 0) for k in stats}
        with open(cache_path, 'wb') as f:
            pickle.dump(dict(blob=raw_blob, stats=delta), f, protocol=4)
        print(f"  [cache] 已写入 {len(raw_blob)} 簇 -> {cache_path}")
    return samples


def cluster_to_raw(fc):
    return dict(src=fc.src_ip, dst=fc.dst_ip, dport=fc.dst_port, proto=fc.protocol,
                fn=fc.filename, path=fc.csv_path,
                flows=[dict(sid=f.session_id, blocks=f.blocks, dur=f.duration, lg=f.is_long_flow)
                       for f in fc.flows])


def raw_to_cluster(b):
    fc = FlowCluster(b['src'], b['dst'], b['dport'], b['proto'], b['fn'])
    fc.csv_path = b['path']
    for fb in b['flows']:
        f = Flow(fb['sid'])
        f.blocks, f.duration, f.is_long_flow = fb['blocks'], fb['dur'], fb['lg']
        fc.flows.append(f)
    fc.logical_sequence = [x[1] for x in sorted(((blk[3], blk) for f in fc.flows for blk in f.blocks),
                                                key=lambda t: t[0])]
    return fc


# ============================ 簇级行为特征（66 维） ============================
def _stats8(vals):
    if len(vals) == 0:
        return [0.0] * 8
    a = np.asarray(vals, dtype=np.float64)
    return [float(a.mean()), float(a.std()), float(np.median(a)),
            float(np.percentile(a, 10)), float(np.percentile(a, 25)),
            float(np.percentile(a, 75)), float(np.percentile(a, 90)), float(a.max())]


def build_cluster_features(fc):
    """只用方向/载荷/时间/流结构，不使用端口、协议、文件名（避免元数据捷径）"""
    flows = [f.blocks for f in fc.flows]
    allb = [b for f in flows for b in f]
    if not allb:
        return np.zeros(66, dtype=np.float32)
    n_flows, n_blocks = len(flows), len(allb)
    dirs = np.array([b[0] for b in allb])
    lens = np.array([b[1] for b in allb], dtype=np.float64)
    ints = np.array([b[2] for b in allb], dtype=np.float64)
    up, dn = dirs == 0, dirs == 1

    feats = [math.log1p(n_flows), math.log1p(n_blocks), math.log1p(n_flows / max(n_blocks, 1))]
    up_pay = float(lens[up].sum()) if up.any() else 0.0
    dn_pay = float(lens[dn].sum()) if dn.any() else 0.0
    tot = up_pay + dn_pay + EPS
    feats += [float(up.mean()), up_pay / tot, dn_pay / tot]
    feats += _stats8(np.log1p(lens))
    feats += _stats8(np.log1p(lens[up])) if up.any() else [0.0] * 8
    feats += _stats8(np.log1p(lens[dn])) if dn.any() else [0.0] * 8
    ti_pos = ints[ints > 0]
    feats += _stats8(np.log1p(np.clip(ti_pos, TIME_MIN, TIME_MAX))) if len(ti_pos) else [0.0] * 8

    def rhythm(blks):
        if len(blks) < 2:
            return 1.0
        its = [blks[i][3] - blks[i - 1][3] for i in range(1, len(blks))]
        avg = sum(its) / len(its)
        if avg == 0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - float(np.std(its)) / avg))

    feats += [rhythm([b for b in allb if b[0] == 0]), rhythm([b for b in allb if b[0] == 1])]
    if n_blocks > 1:
        feats += [float(np.mean(dirs[1:] != dirs[:-1])),
                  float(np.mean(lens < 200)), float(np.mean(lens > 1000))]
    else:
        feats += [0.0, 0.0, 0.0]

    blkc = np.array([len(f) for f in flows], dtype=np.float64)
    durs = np.array([f.duration for f in fc.flows], dtype=np.float64)
    longs = np.array([1.0 if f.is_long_flow else 0.0 for f in fc.flows])
    feats += _stats8(np.log1p(blkc))
    feats += _stats8(np.log1p(np.clip(durs, 0, None)))
    feats += [float(longs.mean()),
              float(blkc[longs == 1].sum() / max(n_blocks, 1)) if longs.any() else 0.0]

    if n_flows >= 2:
        ov, bs, isim = [], [], []
        for i in range(n_flows):
            bi = flows[i]
            for j in range(i + 1, n_flows):
                bj = flows[j]
                s1, e1, s2, e2 = bi[0][3], bi[-1][3], bj[0][3], bj[-1][3]
                overlap = max(0, min(e1, e2) - max(s1, s2))
                span = (max(e1, e2) - min(s1, s2)) or 1
                ov.append(overlap / span)
                bs.append(min(len(bi), len(bj)) / (max(len(bi), len(bj)) + EPS))

                def _ai(bl):
                    its = [bl[k][3] - bl[k - 1][3] for k in range(1, len(bl))]
                    return sum(its) / len(its) if its else 0.0
                x, y = _ai(bi), _ai(bj)
                isim.append(max(0.0, min(1.0, 1.0 - abs(x - y) / (x + y + EPS))))
        o = np.asarray(ov)
        feats += [float(o.mean()), float(o.max()), float(np.mean(bs)), float(np.mean(isim)),
                  float(np.mean(o > 0.5))]
    else:
        feats += [0.0] * 5
    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# ============================ 流关系图 ============================
def _rhythm(blks):
    if len(blks) < 2:
        return 1.0
    its = [blks[i][3] - blks[i - 1][3] for i in range(1, len(blks))]
    avg = sum(its) / len(its)
    if avg == 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - float(np.std(its)) / avg))


def build_graph(fc):
    flows = fc.flows
    n = len(flows)
    node_feats, fstats = [], []
    for f in flows:
        bl = f.blocks
        upb = [b for b in bl if b[0] == 0]
        dnb = [b for b in bl if b[0] == 1]
        up_pay = sum(b[1] for b in upb)
        dn_pay = sum(b[1] for b in dnb)
        tot = up_pay + dn_pay + EPS
        lg = np.log1p(np.array([b[1] for b in bl], dtype=np.float64))
        node_feats.append([
            up_pay / tot,                              # 上行载荷比
            _rhythm(upb), _rhythm(dnb),                # 上下行节奏
            min(1.0, math.log1p(len(bl)) / math.log1p(100)),   # 规模(对数压缩)
            min(1.0, math.log1p(max(f.duration, 0)) / math.log1p(6e7)),  # 时长
            float(np.mean([bl[i][0] != bl[i - 1][0] for i in range(1, len(bl))])) if len(bl) > 1 else 0.0,
            min(1.0, float(lg.mean()) / 14.0) if len(lg) else 0.0,
            min(1.0, float(lg.std()) / 14.0) if len(lg) else 0.0,
            len(dnb) / (len(bl) + EPS),               # 下行块占比
            1.0 if f.is_long_flow else 0.0,
        ])
        fstats.append(dict(start=bl[0][3], end=bl[-1][3], count=len(bl), dur=f.duration))
    x = torch.tensor(node_feats, dtype=torch.float32)

    src, dst, attr = [], [], []
    for i in range(n):   # 自环：保证单节点图也有信息传递（v10 的 Zg=0 bug）
        src.append(i); dst.append(i); attr.append([2.0, 1.0, 1.0, 1.0])
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = fstats[i], fstats[j]
            span = (max(si['end'], sj['end']) - min(si['start'], sj['start'])) or 1
            ov_ratio = max(0, min(si['end'], sj['end']) - max(si['start'], sj['start'])) / span
            etype = 1.0 if ov_ratio > 0.5 else 0.0
            blk_sim = min(si['count'], sj['count']) / (max(si['count'], sj['count']) + EPS)

            def _ai(bl):
                its = [bl[k][3] - bl[k - 1][3] for k in range(1, len(bl))]
                return sum(its) / len(its) if its else 0.0
            ai_, aj_ = _ai(flows[i].blocks), _ai(flows[j].blocks)
            int_sim = max(0.0, min(1.0, 1.0 - abs(ai_ - aj_) / (ai_ + aj_ + EPS)))
            e = [etype * 2, ov_ratio, blk_sim, int_sim]
            src += [i, j]; dst += [j, i]; attr += [e, e]
    return Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long),
                edge_attr=torch.tensor(attr, dtype=torch.float32))


def get_graph(fc):
    if fc._graph is None:
        fc._graph = build_graph(fc)
    return fc._graph


# ============================ 模型 ============================
class SinusoidalPE(nn.Module):
    def __init__(self, d, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class SequenceEncoder(nn.Module):
    """CNN 抽局部模式 -> 位置编码 -> Transformer 建长程依赖 -> mean+max 双池化"""

    def __init__(self, in_dim=3, d=64, heads=4, layers=2, dropout=0.1, cnn_k=5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, d, cnn_k, padding=cnn_k // 2), nn.GELU(),
            nn.Conv1d(d, d, 3, padding=1), nn.GELU())
        self.pe = SinusoidalPE(d)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                         dropout=dropout, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, num_layers=layers)
        self.pool = nn.Linear(2 * d, d)

    def forward(self, x, keep_mask):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h = self.pe(h)
        h = self.tr(h, src_key_padding_mask=~keep_mask)
        m = keep_mask.float().unsqueeze(-1)
        h = h * m
        mean = h.sum(1) / m.sum(1).clamp(min=1.0)
        mx = h.masked_fill(~keep_mask.unsqueeze(-1), 0.0).max(1).values
        return self.pool(torch.cat([mean, mx], dim=-1))


class GraphEncoder(nn.Module):
    def __init__(self, node_dim=NODE_DIM, hidden=64, heads=4, layers=2, out_dim=64, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GATv2Conv(node_dim, hidden, heads=heads, concat=True,
                                    edge_dim=EDGE_DIM, dropout=dropout))
        for _ in range(layers - 1):
            self.convs.append(GATv2Conv(hidden * heads, hidden, heads=heads, concat=True,
                                        edge_dim=EDGE_DIM, dropout=dropout))
        self.out = nn.Linear(hidden * heads, out_dim)
        self.pool_score = nn.Sequential(nn.Linear(out_dim, out_dim // 2), nn.GELU(),
                                        nn.Linear(out_dim // 2, 1))

    def forward(self, batch_data):
        x, ei, ea = batch_data.x, batch_data.edge_index, batch_data.edge_attr
        for c in self.convs:
            x = F.gelu(c(x, ei, ea))
        x = self.out(x)
        w = pyg_softmax(self.pool_score(x).view(-1), batch_data.batch)
        g = torch.zeros(int(batch_data.batch.max()) + 1, x.size(1), device=x.device)
        g.index_add_(0, batch_data.batch, x * w.unsqueeze(-1))
        return g


class Logic2ModelV12(nn.Module):
    def __init__(self, d=64, heads=4, seq_layers=2, graph_layers=2, dropout=0.1,
                 pool='attention', use_graph=True, use_ctx=True, feat_dim=66,
                 n_types=4, topk_ratio=0.5, lse_temp=0.5, ctx_residual=True,
                 ctx_hidden=256, use_scal=True, zero_seq=False, ctx_bins=0,
                 expert=True, expert_k=2, expert_hidden=128, expert_micro=True):
        super().__init__()
        self.pool = pool
        self.use_graph = use_graph
        self.use_ctx = use_ctx
        self.use_scal = use_scal
        self.zero_seq = zero_seq
        self.expert_k = expert_k
        self.expert_on = expert
        self.register_buffer('blend_w', torch.tensor(0.5))
        self.ctx_bins = 0
        self.topk_ratio = topk_ratio
        self.lse_temp = lse_temp
        self.seq_enc = SequenceEncoder(3, d, heads, seq_layers, dropout)
        self.type_emb = nn.Embedding(n_types, d)
        if use_graph:
            self.graph_enc = GraphEncoder(out_dim=d, hidden=d, heads=heads, layers=graph_layers,
                                          dropout=dropout)
        if use_ctx:
            self.ctx_bins = ctx_bins
            if ctx_bins > 0:
                # 可微分"分箱"：把每维按训练集分位数离散化后 one-hot，
                # 近似树模型在阈值处的分裂能力（小簇上 RF 正是靠这个赢的），
                # 与连续值拼接后一起送进 ctx 编码器。
                self.register_buffer('ctx_edges', torch.zeros(feat_dim, ctx_bins - 1))
                ctx_in = feat_dim + feat_dim * ctx_bins
            else:
                ctx_in = feat_dim
            self.ctx_enc = nn.Sequential(nn.Linear(ctx_in, ctx_hidden), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(ctx_hidden, d))
            self.ctx_residual = ctx_residual
            if ctx_residual:
                # 簇级直连头：不经实例池化，给 66 维簇统计一条"旁路"，
                # 避免信息被注意力池化稀释。
                # 注：也试过"直接把 66 维喂进直连头"，5 折 CV 上反而略低（0.9585 vs 0.9613），
                # 故保留 d 维瓶颈版本；想复现那组实验用 run_logic2_v11b.py --ctx-aux 0.5。
                self.ctx_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
                self.ctx_gate = nn.Parameter(torch.tensor(0.5))
        else:
            self.ctx_residual = False
        fusion_in = d * (1 + int(use_graph) + int(use_graph) + int(use_ctx)) + N_SCAL
        self.context_mlp = nn.Sequential(nn.Linear(fusion_in, 128), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(128, d))
        self.inst_mlp = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1))
        self.attn_proj = nn.Linear(d, d)
        self.attn_score = nn.Linear(d, 1)
        # ---- v12：小簇专家 ----------------------------------------------------
        # 小簇（n_flows<=k）序列只有 2~4 个块、图退化成单节点，主干在这类样本上
        # 只能靠 66 维簇统计，而它与其它分支共享梯度被稀释。
        # 这里给它们一条独立 MLP 分支，并在训练时只对组内样本施加监督。
        if expert:
            self.expert_micro = expert_micro
            exp_in = feat_dim + (MICRO_DIM if expert_micro else 0)
            self.expert = nn.Sequential(
                nn.Linear(exp_in, expert_hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(expert_hidden, expert_hidden // 2), nn.GELU(),
                nn.Linear(expert_hidden // 2, 1))

    def _attn(self, u):
        return torch.softmax(self.attn_score(torch.tanh(self.attn_proj(u))).view(-1), dim=0)

    def _aggregate_logit(self, u, logits):
        if self.pool == 'mean':
            return logits.mean()
        if self.pool == 'max':
            return logits.max()
        if self.pool == 'topk':
            k = max(1, math.ceil(logits.numel() * self.topk_ratio))
            return torch.topk(logits, k).values.mean()
        if self.pool == 'attention':
            return (self._attn(u) * logits).sum()
        if self.pool == 'lse':
            a = torch.softmax(torch.log(self._attn(u) + EPS) / self.lse_temp, dim=0)
            return (a * logits).sum()
        if self.pool == 'noisy_or':
            q = torch.sigmoid(logits).clamp(EPS, 1 - EPS)
            p_no = (1.0 - torch.exp(torch.log1p(-q).sum())).clamp(EPS, 1 - EPS)
            return torch.log(p_no) - torch.log1p(-p_no)
        raise ValueError(self.pool)

    def forward(self, clusters, xs, keep_mask, type_ids, owner, scal):
        """clusters: 本批簇; xs/keep_mask/type_ids: 所有实例的序列; owner: 实例->簇 的归属"""
        zs = self.seq_enc(xs, keep_mask) + self.type_emb(type_ids)
        if self.zero_seq:   # 消融：抹掉序列证据，只留图 + 簇统计 + 实例标量
            zs = torch.zeros_like(zs)
        if not self.use_scal:
            scal = torch.zeros_like(scal)
        parts = [zs, scal]
        zg = zc = None
        if self.use_graph:
            zg = self.graph_enc(Batch.from_data_list([get_graph(c) for c in clusters]).to(zs.device))
            parts.append(zg[owner])
            parts.append((zs - zg[owner]).abs())
        Fctx = None
        if self.use_ctx:
            Fctx = torch.stack([c._feats for c in clusters]).to(zs.device)
            if getattr(self, 'ctx_bins', 0) > 0:
                # 每维各自一组分位边界 → 逐维比较计数得到 bin 索引（bucketize 只吃 1-D 边界）
                idx = (Fctx.unsqueeze(-1) > self.ctx_edges.unsqueeze(0)).sum(-1)
                oh = F.one_hot(idx.long(), self.ctx_bins).float()
                Fctx = torch.cat([Fctx, oh.view(Fctx.size(0), -1)], dim=-1)
            zc = self.ctx_enc(Fctx)
            parts.append(zc[owner])
        u = self.context_mlp(torch.cat(parts, dim=-1))
        logits_m = self.inst_mlp(u).view(-1)
        ctx_logit = self.ctx_head(zc).view(-1) if (self.use_ctx and self.ctx_residual) else None
        out_logits = []
        off = 0
        for ci, c in enumerate(clusters):
            m = len(c._inst)
            l = self._aggregate_logit(u[off:off + m], logits_m[off:off + m])
            if ctx_logit is not None:
                l = l + self.ctx_gate * ctx_logit[ci]
            out_logits.append(l)
            off += m
        main_logit = torch.stack(out_logits)
        exp_logit = None
        out = main_logit
        if self.expert_on:
            fctx_all = torch.stack([c._feats for c in clusters]).to(zs.device)
            if self.expert_micro:
                micro = torch.tensor(np.stack([c._micro for c in clusters]), dtype=torch.float32,
                                     device=zs.device)
                fctx_all = torch.cat([fctx_all, micro], dim=-1)
            exp_logit = self.expert(fctx_all).view(-1)
            g = torch.tensor([1.0 if len(c.flows) <= self.expert_k else 0.0
                              for c in clusters], device=zs.device)
            out = main_logit + g * self.blend_w * (exp_logit - main_logit)
        p_hat = torch.sigmoid(out)
        p_ctx = torch.sigmoid(ctx_logit) if ctx_logit is not None else None
        return p_hat, torch.sigmoid(logits_m), u, p_ctx, main_logit, exp_logit


# ============================ 实例构建与批处理 ============================
def _inst_scalars(blocks, n_blocks_full, dur):
    """实例级标量（6 维）：补上序列池化容易丢掉的绝对量
    很多难样本只有 1 条流 / 2 个包，纯 token 序列几乎没有信息，
    但"上下行字节数、包数、时长"仍可区分。"""
    up = sum(b[1] for b in blocks if b[0] == 0)
    dn = sum(b[1] for b in blocks if b[0] == 1)
    tot = up + dn
    return np.array([math.log1p(up) / 15.0, math.log1p(dn) / 15.0, math.log1p(tot) / 15.0,
                     up / (tot + EPS), math.log1p(n_blocks_full) / 5.0,
                     math.log1p(max(dur, 0)) / 16.0], dtype=np.float32)


def _reduce_blocks(blocks, k, mode='head'):
    """把块序列压到 ≤k 个 token。

    head   : 直接取前 k 块（v10/v11 原口径）。全局逻辑序列会因此只看到簇的"开头"。
    bucket : 按时间轴均匀分 k 桶，桶内聚合为 1 个 token（方向取主导、字节求和、间隔求和），
             保持全长覆盖，且总字节/总时长守恒。
    """
    if mode == 'head' or len(blocks) <= k:
        return blocks[:k]
    n = len(blocks)
    out = []
    for bi in range(k):
        s = bi * n // k
        e = max(s + 1, (bi + 1) * n // k)
        seg = blocks[s:e]
        up = sum(b[1] for b in seg if b[0] == 0)
        dn = sum(b[1] for b in seg if b[0] == 1)
        out.append((0 if up >= dn else 1, up + dn,
                    sum(b[2] for b in seg), seg[0][3]))
    return out


def micro_signature(fc):
    """小簇的微流签名（11 维）：前 4 个块的方向/载荷 + 前 3 个块间间隔。

    66 维簇统计只有聚合量，丢掉了"开头这几块长什么样"。对 2~4 块的 TLS 簇来说，
    握手块的大小与方向序列本身就是最强的判别信号，故单独给专家这一份输入。
    """
    blocks = fc.logical_sequence[:4] if len(fc.flows) > 1 else fc.flows[0].blocks[:4]
    dirs = [0.0] * 4
    sizes = [0.0] * 4
    gaps = [0.0] * 3
    for i, b in enumerate(blocks[:4]):
        dirs[i] = float(b[0])
        sizes[i] = math.log1p(max(b[1], SIZE_MIN)) / 15.0
        if i >= 1:
            gaps[i - 1] = math.log1p(max(b[2], TIME_MIN)) / 18.0
    return np.array(dirs + sizes + gaps, dtype=np.float32)


def build_instances(fc, max_blocks, max_flow_inst, mode='all', use_global=True,
                    reduce_mode='head', select_mode='topk'):
    """返回 [(arr[n,3], type_id, meta, scal[6]), ...]；type: 0=单流 1=普通流 2=长流 3=全局

    mode='all'   : 所有流按块数取前 max_flow_inst 条（不限长流）+ 全局序列  ← 默认
    mode='long'  : 只有"长流"才能当实例（= v10 口径）+ 全局序列
    mode='global_only' : 多流簇只用全局序列
    """
    if fc._inst is not None:
        return fc._inst
    flows = fc.flows
    inst = []
    if len(flows) == 1:
        f = flows[0]
        red = _reduce_blocks(f.blocks, max_blocks, reduce_mode)
        arr = np.array([[b[0], math.log1p(max(b[1], SIZE_MIN)), math.log1p(max(b[2], TIME_MIN))]
                        for b in red], dtype=np.float32)
        if len(arr):
            inst.append((arr, 0, dict(type='single_flow', session_id=f.session_id,
                                     n_blocks=len(f.blocks), used_blocks=len(arr),
                                     start_ts=f.blocks[0][3], end_ts=f.blocks[-1][3]),
                         _inst_scalars(f.blocks, len(f.blocks), f.duration)))
    else:
        if mode == 'all':
            if select_mode == 'strat' and len(flows) > max_flow_inst:
                # 分层选流：一半给"最大块数"，一半按时间轴均匀取样，
                # 避免只看最大 12 条而丢掉"很多小信标流"这类 C2 结构。
                big = sorted(flows, key=lambda f: (-len(f.blocks), f.session_id))[:max_flow_inst // 2]
                by_t = sorted(flows, key=lambda f: (f.blocks[0][3], f.session_id))
                stride = max(1, len(by_t) // max(1, max_flow_inst - len(big)))
                extra = [by_t[i] for i in range(0, len(by_t), stride)][:max_flow_inst - len(big)]
                ids = {id(f) for f in big}
                cand = big + [f for f in extra if id(f) not in ids]
                cand = cand[:max_flow_inst]
            else:
                cand = sorted(flows, key=lambda f: (-len(f.blocks), f.session_id))[:max_flow_inst]
        elif mode == 'long':
            cand = sorted([f for f in flows if f.is_long_flow],
                          key=lambda f: (-len(f.blocks), f.session_id))[:max_flow_inst]
        else:
            cand = []
        for f in cand:
            red = _reduce_blocks(f.blocks, max_blocks, reduce_mode)
            arr = np.array([[b[0], math.log1p(max(b[1], SIZE_MIN)), math.log1p(max(b[2], TIME_MIN))]
                            for b in red], dtype=np.float32)
            if not len(arr):
                continue
            inst.append((arr, 2 if f.is_long_flow else 1,
                         dict(type='long_flow' if f.is_long_flow else 'flow',
                              session_id=f.session_id, n_blocks=len(f.blocks),
                              used_blocks=len(arr), start_ts=f.blocks[0][3], end_ts=f.blocks[-1][3]),
                         _inst_scalars(f.blocks, len(f.blocks), f.duration)))
        if use_global or not inst:
            gb = _reduce_blocks(fc.logical_sequence, max_blocks, reduce_mode)
            arr = np.array([[b[0], math.log1p(max(b[1], SIZE_MIN)), math.log1p(max(b[2], TIME_MIN))]
                            for b in gb], dtype=np.float32)
            if len(arr):
                span = gb[-1][3] - gb[0][3] if len(gb) > 1 else 0
                inst.append((arr, 3, dict(type='global_sequence', session_id='GLOBAL',
                                         n_blocks=len(fc.logical_sequence), used_blocks=len(arr),
                                         start_ts=gb[0][3], end_ts=gb[-1][3]),
                             _inst_scalars(gb, len(fc.logical_sequence), span)))
    fc._inst = inst
    return inst


def collate(clusters, seq_mean, seq_std):
    xs, keep, tids, owner, scals = [], [], [], [], []
    for ci, fc in enumerate(clusters):
        for arr, tid, _, sc in fc._inst:
            x = (arr - seq_mean) / seq_std
            xs.append(torch.from_numpy(x))
            keep.append(torch.ones(len(x), dtype=torch.bool))
            tids.append(tid)
            owner.append(ci)
            scals.append(sc)
    L = max(len(x) for x in xs)
    B = len(xs)
    X = torch.zeros(B, L, 3)
    M = torch.zeros(B, L, dtype=torch.bool)
    for i, (x, k) in enumerate(zip(xs, keep)):
        X[i, :len(x)] = x
        M[i, :len(k)] = k
    return (X, M, torch.tensor(tids, dtype=torch.long), torch.tensor(owner, dtype=torch.long),
            torch.from_numpy(np.stack(scals)))


# ============================ 指标 ============================
def compute_metrics(labels, probs, threshold):
    pred = [1.0 if p > threshold else 0.0 for p in probs]
    m = dict(accuracy=accuracy_score(labels, pred),
             precision=precision_score(labels, pred, zero_division=0),
             recall=recall_score(labels, pred, zero_division=0),
             f1=f1_score(labels, pred, zero_division=0),
             balanced_accuracy=balanced_accuracy_score(labels, pred) if len(set(labels)) > 1 else 0.0,
             mcc=matthews_corrcoef(labels, pred) if len(set(labels)) > 1 and len(set(pred)) > 1 else 0.0,
             auc=roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.5,
             auprc=average_precision_score(labels, probs) if len(set(labels)) > 1 else 0.0)
    cm = confusion_matrix(labels, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    m.update(dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                  fpr=float(fp / (fp + tn)) if (fp + tn) else 0.0,
                  fnr=float(fn / (fn + tp)) if (fn + tp) else 0.0,
                  threshold=float(threshold)))
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in m.items()}


def tune_threshold(probs, labels, metric='f1'):
    if len(set(labels)) < 2:
        return 0.5, 0.0
    best_t, best_s = 0.5, -1e9
    for t in np.linspace(0.02, 0.98, 97):
        s = compute_metrics(labels, probs, t)[metric]
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_s = float(t), float(s)
    return best_t, best_s


# ============================ 训练 ============================
def fit_and_eval(args, tr, va, te, seq_mean, seq_std, feat_mean, feat_std, device,
                 log_prefix='', seed=None, feat_edges=None):
    seed = args.seed if seed is None else seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for fc, _ in tr + va + te:
        f = build_cluster_features(fc)
        fc._feats = torch.from_numpy((f - feat_mean) / feat_std)
        fc._micro = micro_signature(fc)
        build_instances(fc, args.max_blocks, args.max_flow_inst,
                        mode=args.inst_mode, use_global=not args.no_global,
                        reduce_mode=args.block_reduce, select_mode=args.inst_select)

    model = Logic2ModelV12(d=args.dim, heads=args.heads, seq_layers=args.seq_layers,
                           graph_layers=args.graph_layers, dropout=args.dropout, pool=args.pool,
                           use_graph=not args.no_graph, use_ctx=not args.no_ctx,
                           topk_ratio=args.topk_ratio,
                           ctx_residual=not args.no_ctx_residual,
                           ctx_hidden=args.ctx_hidden,
                           use_scal=not args.no_inst_scal,
                           zero_seq=args.zero_seq, ctx_bins=args.ctx_bins,
                           expert=(not args.no_expert), expert_k=args.expert_k,
                           expert_hidden=args.expert_hidden, expert_micro=args.expert_micro).to(device)
    if args.ctx_bins > 0 and feat_edges is not None:
        model.ctx_edges.copy_(torch.from_numpy(feat_edges).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, math.ceil(len(tr) / args.batch))
    total_steps = steps_per_epoch * args.epochs
    warmup = int(total_steps * 0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s / max(1, warmup)) if s < warmup else
        0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))) * (1 - args.min_lr_ratio) + args.min_lr_ratio)

    y = [l for _, l in tr]
    n_pos, n_neg = sum(1 for v in y if v == 1.0), sum(1 for v in y if v == 0.0)
    pos_weight = 1.0 if args.no_pos_weight else (n_neg / max(n_pos, 1))
    pw = torch.tensor([pos_weight], device=device)

    def run_eval(split, want_logits=False):
        model.eval()
        probs, labels, nf = [], [], []
        ml, el = [], []
        with torch.no_grad():
            for i in range(0, len(split), args.eval_batch):
                part = split[i:i + args.eval_batch]
                cs = [c for c, _ in part]
                X, M, T, O, SC = collate(cs, seq_mean, seq_std)
                p_hat, _, _, _, main_l, exp_l = model(cs, X.to(device), M.to(device), T.to(device),
                                                     O.to(device), SC.to(device))
                probs.extend(p_hat.cpu().tolist())
                labels.extend([l for _, l in part])
                nf.extend([len(c.flows) for c in cs])
                if want_logits:
                    ml.extend(main_l.cpu().tolist())
                    el.extend((exp_l if exp_l is not None else main_l).cpu().tolist())
        if want_logits:
            return probs, labels, np.array(nf), np.array(ml), np.array(el)
        return probs, labels, np.array(nf)

    best = dict(score=-1.0, state=None, epoch=-1)
    bad = 0
    for ep in range(args.epochs):
        model.train()
        order = np.random.permutation(len(tr))
        losses = 0.0
        for i in range(0, len(order), args.batch):
            part = [tr[j] for j in order[i:i + args.batch]]
            cs = [c for c, _ in part]
            X, M, T, O, SC = collate(cs, seq_mean, seq_std)
            p_hat, p_inst, _, p_ctx, main_l, exp_l = model(
                cs, X.to(device), M.to(device), T.to(device), O.to(device), SC.to(device))
            labels = torch.tensor([l for _, l in part], device=device)
            p_hat = p_hat.clamp(EPS, 1 - EPS)
            if args.label_smooth > 0:
                labels = labels * (1 - args.label_smooth) + 0.5 * args.label_smooth
            w = torch.where(labels > 0.5, pw, torch.ones_like(pw))
            loss = (F.binary_cross_entropy(p_hat, labels, weight=w)).mean()
            if args.inst_aux > 0:   # 实例级辅助损失（实例继承簇标签）
                lb_inst = labels[O]
                loss = loss + args.inst_aux * F.binary_cross_entropy(p_inst.clamp(EPS, 1 - EPS), lb_inst)
            if args.ctx_aux > 0 and p_ctx is not None:
                # 簇级辅助损失：强制 66 维统计分支自己就能判对，而不是靠融合"蹭"梯度。
                # 小簇（n_flows<=2，占测试集 53%）的判决几乎全靠这条分支。
                loss = loss + args.ctx_aux * F.binary_cross_entropy(p_ctx.clamp(EPS, 1 - EPS), labels)
            if exp_l is not None and args.exp_aux > 0:
                # v12 组内训练：小簇专家的监督只来自"小簇"这一组样本，
                # 不让大簇的梯度把它往"平均流量"方向拽。
                small = torch.tensor([len(c.flows) <= args.expert_k for c in cs], device=device)
                if small.any():
                    loss = loss + args.exp_aux * F.binary_cross_entropy(
                        torch.sigmoid(exp_l[small]).clamp(EPS, 1 - EPS), labels[small])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses += float(loss)
        vprob, vlab, _ = run_eval(va)
        auc = roc_auc_score(vlab, vprob) if len(set(vlab)) > 1 else 0.5
        t_best, f1_best = tune_threshold(vprob, vlab, args.threshold_metric)
        if auc > best['score'] + 1e-4:
            best = dict(score=auc, state={k: v.detach().clone() for k, v in model.state_dict().items()},
                        epoch=ep + 1, v_f1=f1_best, thr=t_best)
            bad = 0
        else:
            bad += 1
        if (ep + 1) % args.log_every == 0 or ep == 0:
            print(f"{log_prefix}  ep{ep+1:3d} loss={losses/steps_per_epoch:.4f} "
                  f"valAUC={auc:.4f} valF1@{t_best:.2f}={f1_best:.4f} bestAUC={best['score']:.4f}")
        if bad >= args.patience:
            print(f"{log_prefix}  早停 ep{ep+1}（{args.patience} 轮 valAUC 无提升）")
            break
    model.load_state_dict(best['state'])
    print(f"{log_prefix}  最优 epoch={best['epoch']} valAUC={best['score']:.4f} thr={best['thr']:.3f}")

    vprob, vlab, _, v_m, v_e = run_eval(va, want_logits=True)
    tprob, tlab, tnf, t_m, t_e = run_eval(te, want_logits=True)
    vlab_arr = np.asarray(vlab, dtype=float)
    tlab_arr = np.asarray(tlab, dtype=float)

    # ---- v12：验证集定权 ---------------------------------------------------
    # 专家只在 n_flows<=k 上生效；融合系数 w 在验证集上按 AUC 网格搜索选定，
    # 避免手写 0.5 或拿测试集调参。
    exp_w, exp_info = 1.0, None
    if model.expert_on:
        k = args.expert_k
        vsmall = np.array([len(c.flows) <= k for c, _ in va])
        tsmall = np.array([len(c.flows) <= k for c, _ in te])
        grid = np.arange(0.0, 1.01, 0.05)
        best_w, best_auc = 1.0, -1.0
        for w_ in grid:
            lg = np.where(vsmall, w_ * v_e + (1 - w_) * v_m, v_m)
            a = roc_auc_score(vlab_arr, 1 / (1 + np.exp(-lg))) if len(set(vlab)) > 1 else 0.5
            if a > best_auc + 1e-6:
                best_w, best_auc = float(w_), a
        exp_w = best_w
        model.blend_w.fill_(best_w)
        # 用同一个 w 重建验证/测试概率（与 forward 内的融合公式一致）
        vprob = (1 / (1 + np.exp(-np.where(vsmall, exp_w * v_e + (1 - exp_w) * v_m, v_m)))).tolist()
        tprob = (1 / (1 + np.exp(-np.where(tsmall, exp_w * t_e + (1 - exp_w) * t_m, t_m)))).tolist()
        base_auc = roc_auc_score(vlab_arr, 1 / (1 + np.exp(-v_m))) if len(set(vlab)) > 1 else 0.5
        exp_auc = roc_auc_score(vlab_arr[vsmall], 1 / (1 + np.exp(-v_e[vsmall]))) \
            if vsmall.sum() > 1 and len(set(vlab_arr[vsmall])) > 1 else 0.5
        main_auc = roc_auc_score(vlab_arr[vsmall], 1 / (1 + np.exp(-v_m[vsmall]))) \
            if vsmall.sum() > 1 and len(set(vlab_arr[vsmall])) > 1 else 0.5
        exp_info = dict(w=exp_w, val_auc_blend=float(best_auc), val_auc_main=float(base_auc),
                        val_auc_expert_small=float(exp_auc), val_auc_main_small=float(main_auc),
                        n_val_small=int(vsmall.sum()), n_test_small=int(tsmall.sum()))
        print(f"{log_prefix}  小簇专家: w={exp_w:.2f} (验证集定权)  "
              f"valAUC 主干={base_auc:.4f} → 融合={best_auc:.4f}  "
              f"| 小簇内 主干={main_auc:.4f} 专家={exp_auc:.4f}")

    res = dict(train_neg=n_neg, train_pos=n_pos, pos_weight=float(pos_weight),
               epochs_run=ep + 1, best_epoch=best['epoch'], val_auc=float(best['score']),
               val_probs=vprob, val_labels=vlab, test_probs=tprob, test_labels=tlab,
               test_nflows=tnf, expert_w=exp_w, expert_info=exp_info)
    return res, model


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibrate(vprob, vlab, tprob, mode='platt'):
    """在验证集上拟合 Platt（1 个温度 + 1 个偏置），比 97 档阈值网格搜索稳健得多"""
    if mode != 'platt' or len(set(vlab)) < 2:
        return np.asarray(vprob, float), np.asarray(tprob, float)
    from sklearn.linear_model import LogisticRegression
    z = _logit(vprob).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(z, np.asarray(vlab, float))
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    def f(p):
        return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))
    return f(vprob), f(tprob)


def finalize(r, args, use_calib=True):
    """把原始概率 -> 校准 -> 决策阈值 -> 全套指标

    校准后固定用 0.5 决策：Platt 只有 2 个参数，比在 176 条验证集上扫 97 档阈值稳得多
    （实测"验证集扫最优阈值"反而会把 F1 拉低约 1pp）。
    """
    if use_calib:
        vp, tp = calibrate(r['val_probs'], r['val_labels'], r['test_probs'], 'platt')
        thr_dec = 0.5
    else:
        vp, tp = np.asarray(r['val_probs'], float), np.asarray(r['test_probs'], float)
        thr_dec, _ = tune_threshold(list(vp), r['val_labels'], args.threshold_metric)
    vlab, tlab = r['val_labels'], r['test_labels']
    _, vf1 = tune_threshold(list(vp), vlab, args.threshold_metric)
    thr_sweep, _ = tune_threshold(list(vp), vlab, args.threshold_metric)
    out = dict(val_auc=float(roc_auc_score(vlab, vp)) if len(set(vlab)) > 1 else 0.5,
               val_f1=float(vf1), threshold=float(thr_dec), swept_threshold=float(thr_sweep),
               test_at_tuned=compute_metrics(tlab, list(tp), thr_dec),
               test_at_swept=compute_metrics(tlab, list(tp), thr_sweep),
               test_at_05=compute_metrics(tlab, list(tp), 0.5),
               session=session_weighted(tlab, list(tp), thr_dec, r['test_nflows']),
               val_probs=list(vp), val_labels=vlab, test_probs=list(tp), test_labels=tlab,
               test_nflows=r['test_nflows'], epochs_run=r['epochs_run'], best_epoch=r['best_epoch'],
               pos_weight=r['pos_weight'])
    return out


def session_weighted(labels, probs, threshold, nflows):
    pred = np.array([1.0 if p > threshold else 0.0 for p in probs])
    lb = np.array(labels)
    w = nflows.astype(float)
    tn = w[(lb == 0) & (pred == 0)].sum(); fp = w[(lb == 0) & (pred == 1)].sum()
    fn = w[(lb == 1) & (pred == 0)].sum(); tp = w[(lb == 1) & (pred == 1)].sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(accuracy=float((tn + tp) / max(tn + fp + fn + tp, 1)), precision=float(prec),
                recall=float(rec), f1=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                tn=float(tn), fp=float(fp), fn=float(fn), tp=float(tp))


# ============================ 主流程 ============================
def main():
    p = argparse.ArgumentParser(description='LOGIC2 v12')
    p.add_argument('--c2', default=r'C:\Users\lab207\Desktop\LYQ\CSV_MTA_clusters')
    p.add_argument('--benign', default=r'C:\Users\lab207\Desktop\LYQ\CSV_Stratosphere_clusters\2017-04-18')
    p.add_argument('--outdir', default=r'C:\Users\lab207\Desktop\LYQ\logic2_v11_results')
    p.add_argument('--tag', default='')
    p.add_argument('--cache-dir', default=r'C:\Users\lab207\Desktop\LYQ\.cache_clusters')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--max-session', type=int, default=50)
    p.add_argument('--max-records', type=int, default=100)
    p.add_argument('--max-blocks', type=int, default=100)
    p.add_argument('--max-flow-inst', type=int, default=12)
    p.add_argument('--inst-mode', default='all', choices=['all', 'long', 'global_only'],
                   help='all=所有流（不限长流）+全局序列；long=仅长流+全局（v10 口径）；'
                        'global_only=多流簇只用全局序列')
    p.add_argument('--no-global', action='store_true', help='多流簇不加入全局逻辑序列实例')
    p.add_argument('--zero-seq', action='store_true', help='消融：抹掉序列证据，只看图+簇统计')
    p.add_argument('--block-reduce', default='head', choices=['head', 'bucket'],
                   help='head=只取前 max_blocks 块（原口径）；bucket=按时间轴分桶聚合，保持全长覆盖')
    p.add_argument('--inst-select', default='topk', choices=['topk', 'strat'],
                   help='topk=按块数取最大若干条；strat=一半最大 + 一半按时间均匀')
    p.add_argument('--pool', default='mean',
                   choices=['mean', 'max', 'topk', 'noisy_or', 'attention', 'lse'])
    p.add_argument('--topk-ratio', type=float, default=0.5)
    p.add_argument('--no-graph', action='store_true')
    p.add_argument('--no-ctx', action='store_true')
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--seq-layers', type=int, default=2)
    p.add_argument('--graph-layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--eval-batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--min-lr-ratio', type=float, default=0.02)
    p.add_argument('--label-smooth', type=float, default=0.0)
    p.add_argument('--inst-aux', type=float, default=0.0)
    p.add_argument('--ctx-aux', type=float, default=0.0,
                   help='簇级分支的辅助 BCE 权重（0=关闭；0.5 会略微提高单次切分 F1，'
                        '但 5 折 CV 上略降，默认关闭）')
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--log-every', type=int, default=5)
    p.add_argument('--threshold-metric', default='f1', choices=['f1', 'balanced_accuracy', 'mcc'])
    p.add_argument('--no-pos-weight', action='store_true')
    p.add_argument('--no-ctx-residual', action='store_true', help='关闭簇级直连头（仅做融合）')
    p.add_argument('--ctx-hidden', type=int, default=256)
    p.add_argument('--no-inst-scal', action='store_true', help='关闭实例级 6 维标量')
    p.add_argument('--calib', default='platt', choices=['platt', 'none'],
                   help='验证集概率校准；platt 比阈值网格搜索稳健')
    p.add_argument('--ensemble', type=int, default=1, help='同划分下多个随机种子取平均概率')
    p.add_argument('--ctx-bins', type=int, default=0,
                   help='簇级特征的差分箱 one-hot 数（0=关闭）；近似树模型的分裂能力')
    p.add_argument('--no-expert', action='store_true', help='关闭小簇专家分支（退化为 v11）')
    p.add_argument('--expert-k', type=int, default=2,
                   help='多大簇算"小簇"：n_flows<=k 才走专家分支（默认 2）')
    p.add_argument('--expert-hidden', type=int, default=128)
    p.add_argument('--expert-micro', action='store_true', default=True,
                   help='专家额外吃 11 维微流签名（前 4 块方向/载荷 + 前 3 间隔），默认开启')
    p.add_argument('--no-expert-micro', dest='expert_micro', action='store_false',
                   help='关闭微流签名，专家只看 66 维簇统计')
    p.add_argument('--exp-aux', type=float, default=0.5,
                   help='小簇专家的组内辅助 BCE 权重（只在小簇样本上计算）')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--benign-extra', default='',
                   help='额外的 benign 目录，只追加到测试集（跨日泛化检验用；仅单次切分模式）')
    p.add_argument('--cv', type=int, default=0, help='>1 时做 K 折交叉验证；0 用 v10 的单次切分')
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 78)
    print(f"LOGIC2 v12  pool={args.pool} graph={not args.no_graph} ctx={not args.no_ctx} "
          f"ctx_res={not args.no_ctx_residual} calib={args.calib} ens={args.ensemble}")
    print(f"            dim={args.dim} epochs={args.epochs} lr={args.lr} cv={args.cv}")
    print("=" * 78)

    stats = dict(csv_total=0, csv_session_capped=0, sessions_total=0,
                 sessions_record_capped=0, records_dropped=0)
    cdir = None if args.no_cache else args.cache_dir
    c2 = load_data(args.c2, 1, args.max_session, args.max_records, cdir, stats)
    bn = load_data(args.benign, 0, args.max_session, args.max_records, cdir, stats)
    bn_extra = []
    if args.benign_extra:
        # 只进测试集：训练/验证完全看不到这一天的 benign → 真正的跨日泛化检验
        bn_extra = load_data(args.benign_extra, 0, args.max_session, args.max_records, cdir, stats)
        print(f"  [跨日] 额外 benign(仅测试): {len(bn_extra)} 簇  <- {args.benign_extra}")
    alld = c2 + bn
    y = np.array([l for _, l in alld])
    print(f"  C2={len(c2)} benign={len(bn)} total={len(alld)}")
    print(f"  读取截断: session 超限的 CSV={stats['csv_session_capped']}, "
          f"记录超限 session={stats['sessions_record_capped']}, 丢弃记录={stats['records_dropped']}")

    def fit_stats(train):
        """只用训练集拟合标准化参数，避免泄漏"""
        blocks = [b for fc, _ in train for f in fc.flows for b in f.blocks]
        payload = np.log1p(np.array([max(b[1], SIZE_MIN) for b in blocks], dtype=np.float64))
        inter = np.log1p(np.array([max(b[2], TIME_MIN) for b in blocks], dtype=np.float64))
        seq_mean = np.array([0.0, payload.mean(), inter.mean()], dtype=np.float32)
        seq_std = np.array([0.5, payload.std() + 1e-3, inter.std() + 1e-3], dtype=np.float32)
        F = np.stack([build_cluster_features(fc) for fc, _ in train])
        feat_mean = F.mean(0).astype(np.float32)
        feat_std = (F.std(0) + 1e-3).astype(np.float32)
        edges = None
        if args.ctx_bins > 0:
            q = np.linspace(0, 100, args.ctx_bins + 1)[1:-1]
            edges = np.percentile(F, q, axis=0).T.astype(np.float32)   # (66, bins-1)
        return seq_mean, seq_std, feat_mean, feat_std, edges

    def run_split(tr, va, te, prefix=''):
        """训练（可选多种子集成）并返回校准后的评估结果"""
        sm, ss, fm, fs, fe = fit_stats(tr)
        vals, tests, info = [], [], None
        for k in range(args.ensemble):
            r, _ = fit_and_eval(args, tr, va, te, sm, ss, fm, fs, device,
                                log_prefix=f"{prefix}[s{args.seed + k}]", seed=args.seed + k,
                                feat_edges=fe)
            vals.append(np.asarray(r['val_probs'], float))
            tests.append(np.asarray(r['test_probs'], float))
            info = r
        merged = dict(info)
        merged['val_probs'] = np.mean(vals, 0).tolist()
        merged['test_probs'] = np.mean(tests, 0).tolist()
        out = finalize(merged, args, use_calib=(args.calib == 'platt'))
        out['expert_w'] = float(merged.get('expert_w', 1.0))
        out['expert_info'] = merged.get('expert_info')
        return out

    if args.cv and args.cv > 1:
        if bn_extra:
            print('  [警告] --benign-extra 仅用于单次切分模式，CV 模式下被忽略')
            bn_extra = []
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
        fold_res, ov_p, ov_y, ot_p, ot_y, ot_nf = [], [], [], [], [], []
        for k, (trv, tev) in enumerate(skf.split(np.zeros(len(alld)), y)):
            tr_idx, va_idx = train_test_split(trv, test_size=1 / 8, random_state=args.seed,
                                              stratify=y[trv])
            tr = [alld[i] for i in tr_idx]; va = [alld[i] for i in va_idx]; te = [alld[i] for i in tev]
            print(f"\n--- Fold {k+1}/{args.cv}: train={len(tr)} val={len(va)} test={len(te)} ---")
            r = run_split(tr, va, te, prefix=f"[F{k+1}]")
            fold_res.append(dict(val_auc=r['val_auc'], val_f1=r['val_f1'],
                                 threshold=r['threshold'], expert_w=r.get('expert_w'),
                                 expert_info=r.get('expert_info'),
                                 test_at_tuned=r['test_at_tuned'],
                                 test_at_05=r['test_at_05']))
            ov_p += r['val_probs']; ov_y += r['val_labels']
            ot_p += r['test_probs']; ot_y += r['test_labels']; ot_nf.append(r['test_nflows'])
        f1s = [f['test_at_tuned']['f1'] for f in fold_res]
        aucs = [f['test_at_tuned']['auc'] for f in fold_res]
        print(f"\n各折 test F1 : {['%.4f' % x for x in f1s]}  → 均值 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
        print(f"各折 test AUC: {['%.4f' % x for x in aucs]}  → 均值 {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        vp_c, tp_c = calibrate(ov_p, ov_y, ot_p, 'platt') if args.calib == 'platt' else (ov_p, ot_p)
        gthr, _ = tune_threshold(list(vp_c), ov_y, args.threshold_metric)
        pooled = compute_metrics(ot_y, list(tp_c), gthr)
        pooled05 = compute_metrics(ot_y, list(tp_c), 0.5)
        sess = session_weighted(ot_y, list(tp_c), gthr, np.concatenate(ot_nf))
        print(f"\n[汇总] OOF 统一阈值={gthr:.3f}")
        print(f"  pooled test : Acc={pooled['accuracy']:.4f} F1={pooled['f1']:.4f} "
              f"Prec={pooled['precision']:.4f} Rec={pooled['recall']:.4f} "
              f"MCC={pooled['mcc']:.4f} AUC={pooled['auc']:.4f} AUPRC={pooled['auprc']:.4f}")
        print(f"  pooled @0.5 : F1={pooled05['f1']:.4f} Acc={pooled05['accuracy']:.4f} "
              f"MCC={pooled05['mcc']:.4f} AUC={pooled05['auc']:.4f}")
        print(f"  Session 级  : Acc={sess['accuracy']:.4f} F1={sess['f1']:.4f}")
        summary = dict(version='v12', mode=f'cv{args.cv}', config=vars(args), folds=fold_res,
                       fold_f1_mean=float(np.mean(f1s)), fold_f1_std=float(np.std(f1s)),
                       fold_auc_mean=float(np.mean(aucs)), fold_auc_std=float(np.std(aucs)),
                       pooled_threshold=float(gthr), pooled_test=pooled,
                       pooled_test_at_05=pooled05, pooled_session=sess, read_stats=stats)
    else:
        tr_raw, te = train_test_split(alld, test_size=0.2, random_state=args.seed, stratify=y)
        tr, va = train_test_split(tr_raw, test_size=1 / 8, random_state=args.seed,
                                  stratify=[l for _, l in tr_raw])
        print(f"  Train={len(tr)} Val={len(va)} Test={len(te)}")
        n_te = len(te)
        te_eval = te + bn_extra if bn_extra else te
        r = run_split(tr, va, te_eval)
        if bn_extra:
            # 追加的 benign 只参与前向，不参与训练/校准；主指标只用前 n_te 个样本重算
            p_all = np.asarray(r['test_probs'], float)
            l_all = np.asarray(r['test_labels'], float)
            nf_all = np.asarray(r['test_nflows'])
            p_main, l_main, nf_main = p_all[:n_te], l_all[:n_te], nf_all[:n_te]
            t = compute_metrics(list(l_main), list(p_main), r['threshold'])
            t5 = compute_metrics(list(l_main), list(p_main), 0.5)
            sess_main = session_weighted(list(l_main), list(p_main), r['threshold'], nf_main)
            p_ex = p_all[n_te:]
            fpr5 = float(np.mean(p_ex >= 0.5))
            fprt = float(np.mean(p_ex >= r['threshold']))
            print(f"\n[跨日 benign 仅测试] n={len(p_ex)}  FPR@0.5={fpr5:.4f}  "
                  f"FPR@{r['threshold']:.3f}={fprt:.4f}  （训练/验证从未见过这一天）")
            summary_extra = dict(n_clusters=int(len(p_ex)), fpr_at_05=fpr5, fpr_at_thr=fprt,
                                 threshold=float(r['threshold']),
                                 mean_prob=float(np.mean(p_ex)),
                                 frac_prob_gt_02=float(np.mean(p_ex > 0.2)))
        else:
            t = r['test_at_tuned']; t5 = r['test_at_05']; sess_main = r['session']
            summary_extra = None
        print("\n" + "=" * 78)
        print(f"测试集（校准={args.calib}，阈值={r['threshold']:.3f}，val AUC={r['val_auc']:.4f}）：")
        print(f"  Acc={t['accuracy']:.4f} Prec={t['precision']:.4f} Rec={t['recall']:.4f} "
              f"F1={t['f1']:.4f} BalAcc={t['balanced_accuracy']:.4f} MCC={t['mcc']:.4f}")
        print(f"  AUC={t['auc']:.4f} AUPRC={t['auprc']:.4f} FPR={t['fpr']:.4f} FNR={t['fnr']:.4f}")
        print(f"  CM: TN={t['tn']} FP={t['fp']} FN={t['fn']} TP={t['tp']}")
        print(f"  [固定0.5] F1={t5['f1']:.4f} Acc={t5['accuracy']:.4f} Rec={t5['recall']:.4f} "
              f"MCC={t5['mcc']:.4f} AUC={t5['auc']:.4f}")
        print(f"  Session 级: Acc={sess_main['accuracy']:.4f} Prec={sess_main['precision']:.4f} "
              f"Rec={sess_main['recall']:.4f} F1={sess_main['f1']:.4f}")
        summary = dict(version='v12', mode='single', config=vars(args),
                       val_auc=r['val_auc'], val_f1=r['val_f1'], threshold=r['threshold'],
                       epochs_run=r['epochs_run'], best_epoch=r['best_epoch'],
                       pos_weight=r['pos_weight'], test_at_tuned=t, test_at_05=t5,
                       session_level=sess_main, extra_benign=summary_extra,
                       expert_w=r.get('expert_w'), expert_info=r.get('expert_info'),
                       read_stats=stats)
        rows = []
        for (fc, lb), p_ in zip(te_eval, r['test_probs']):
            rows.append(dict(csv_path=fc.csv_path, label=int(lb), prob=float(p_),
                             pred=int(p_ > r['threshold']), n_flows=len(fc.flows),
                             n_blocks=fc.n_blocks, dst_port=fc.dst_port, proto=fc.protocol,
                             n_inst=len(fc._inst)))
        with open(os.path.join(args.outdir, f'v12_cluster_preds{args.tag}.json'), 'w', encoding='utf-8') as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1)

    tag = args.tag or (f"_{args.pool}{'_nog' if args.no_graph else ''}"
                       f"{'_noctx' if args.no_ctx else ''}")
    out = os.path.join(args.outdir, f'v12_summary{tag}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out}")


if __name__ == '__main__':
    main()

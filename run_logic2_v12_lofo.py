"""
LOGIC2 v12 LOFO (Leave-One-Family-Out) 实验
============================================

在 run_logic2_lofo.py 的 LOFO 协议上，换成 run_logic2_v12.py 的 v12 主干
（小簇专家 MoE + 位置编码 + 簇级 66 维上下文 + 自环图 + Platt 校准）。

与旧版 run_logic2_lofo.py 的对应关系
------------------------------------
| 项目            | 旧版 (v8 主干)                      | 本版 (v12 主干)                          |
|-----------------|------------------------------------|------------------------------------------|
| 模型            | Logic2ModelV7 (CNN+TF, 5维节点)    | Logic2ModelV12 (自环GAT+PE+双池化+MoE)   |
| 训练            | 逐样本 BCE, lr=1e-4, val-F1 早停   | 批量 AdamW+余弦退火, val-AUC 早停        |
| 类别不平衡      | 数据增强复制 C2                    | pos_weight (n_neg/n_pos)                 |
| 阈值/校准       | 固定 0.5                           | 验证集 Platt 校准后固定 0.5              |
| 小簇            | 无专门处理                         | 小簇专家 + 验证集定权                    |
| 指标            | CSV级 + Session级                  | CSV级 (含 AUC/AUPRC/MCC) + Session级     |

LOFO 协议保持不变：
  - RQ3 下 22 个家族子目录，每折留出 1 个家族做测试（从未参与训练/验证）
  - 其余 21 个家族做训练/验证
  - benign 按 70% train / 10% val / 20% test 固定划分，跨折复用

用法
----
  python run_logic2_v12_lofo.py                       # 完整 22 折
  python run_logic2_v12_lofo.py --epochs 3 --folds 2  # 冒烟测试（仅前 2 折）
"""

import os
import sys
import csv
import json
import time
import argparse
from argparse import Namespace

# 本机（Windows + 文件系统过滤驱动）上，torch 先起多线程后 importlib 扫描
# site-packages 会抛 WinError 6714。预导入 numpy/pandas 可稳定规避，勿删。
import numpy as np
import pandas  # noqa: F401

import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# 直接复用 v12 的全部核心实现，确保与 run_logic2_v12.py 完全同源
from run_logic2_v12 import (
    detect_protocol, load_data, build_cluster_features, micro_signature,
    build_instances, fit_and_eval, finalize, compute_metrics, session_weighted,
    Logic2ModelV12,
)


# ======================================================================
# 从 v12 的 main() 中抽出的标准化参数拟合（只用训练集，避免泄漏）
# ======================================================================
def fit_stats(train, ctx_bins=0):
    SIZE_MIN, TIME_MIN = 1, 1
    blocks = [b for fc, _ in train for f in fc.flows for b in f.blocks]
    payload = np.log1p(np.array([max(b[1], SIZE_MIN) for b in blocks], dtype=np.float64))
    inter = np.log1p(np.array([max(b[2], TIME_MIN) for b in blocks], dtype=np.float64))
    seq_mean = np.array([0.0, payload.mean(), inter.mean()], dtype=np.float32)
    seq_std = np.array([0.5, payload.std() + 1e-3, inter.std() + 1e-3], dtype=np.float32)
    F = np.stack([build_cluster_features(fc) for fc, _ in train])
    feat_mean = F.mean(0).astype(np.float32)
    feat_std = (F.std(0) + 1e-3).astype(np.float32)
    edges = None
    if ctx_bins > 0:
        q = np.linspace(0, 100, ctx_bins + 1)[1:-1]
        edges = np.percentile(F, q, axis=0).T.astype(np.float32)
    return seq_mean, seq_std, feat_mean, feat_std, edges


def family_protocols(samples):
    """从簇文件名推断该家族出现的协议集合（按 TLS/HTTP/TCP 顺序）"""
    ps = set()
    for fc, _ in samples:
        p = detect_protocol(os.path.basename(fc.csv_path or fc.filename or ''))
        if p != 'Unknown':
            ps.add(p)
    order = ['TLS', 'HTTP', 'TCP']
    return ', '.join([p for p in order if p in ps]) or 'Unknown'


def is_single_short(fc):
    """论文中提到的 '仅含单条短流的簇'（默认不过滤，见 --exclude-single-short）"""
    return len(fc.flows) == 1 and not fc.flows[0].is_long_flow


# ======================================================================
# LOFO 主流程
# ======================================================================
def run_lofo(args):
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 78)
    print(f"LOGIC2 v12 LOFO  |  pool={args.pool}  graph={not args.no_graph}  "
          f"ctx={not args.no_ctx}  expert={not args.no_expert}  calib={args.calib}")
    print(f"  设备={device}  epochs={args.epochs}  seed={args.seed}  "
          f"max_session={args.max_session}  max_records={args.max_records}")
    print(f"  C2={args.c2}")
    print(f"  benign={args.benign}")
    if args.exclude_single_short:
        print("  [过滤] 排除 '仅含单条短流' 的簇")
    else:
        print("  [不过滤] 保留全部簇（与已发表表格的 C2 Samples 计数一致）")
    print("=" * 78)

    os.makedirs(args.outdir, exist_ok=True)
    cdir = None if args.no_cache else args.cache_dir

    # ---------- 1. 枚举家族 ----------
    families = sorted([d for d in os.listdir(args.c2)
                       if os.path.isdir(os.path.join(args.c2, d))])
    if args.folds > 0:
        families = families[:args.folds]
    print(f"\n发现 {len(families)} 个 C2 家族（LOFO 折数）：{', '.join(families)}\n")

    # ---------- 2. benign 固定 70/10/20 划分（跨折复用） ----------
    print("加载 benign 数据（所有折共用同一划分）...")
    stats = dict(csv_total=0, csv_session_capped=0, sessions_total=0,
                 sessions_record_capped=0, records_dropped=0)
    bn_all = load_data(args.benign, 0, args.max_session, args.max_records, cdir, stats)
    if args.exclude_single_short:
        bn_all = [(fc, l) for fc, l in bn_all if not is_single_short(fc)]
    bn_pool, bn_test = train_test_split(bn_all, test_size=0.2,
                                        random_state=args.seed, shuffle=True)
    bn_train, bn_val = train_test_split(bn_pool, test_size=1 / 8,
                                        random_state=args.seed, shuffle=True)
    print(f"  benign: Train={len(bn_train)} Val={len(bn_val)} Test={len(bn_test)} "
          f"(共 {len(bn_all)})\n")

    # ---------- 3. 预加载所有家族的 C2 数据（带缓存） ----------
    fam_data = {}
    for fam in families:
        sub = os.path.join(args.c2, fam)
        smp = load_data(sub, 1, args.max_session, args.max_records, cdir, stats)
        if args.exclude_single_short:
            smp = [(fc, l) for fc, l in smp if not is_single_short(fc)]
        fam_data[fam] = smp
        print(f"  [{fam}] {len(smp)} 簇, 协议={family_protocols(smp)}")
    print()

    # ---------- 4. 逐折训练/测试 ----------
    all_results = []
    for fi, held in enumerate(families):
        fold_t0 = time.time()
        print("=" * 78)
        print(f"折 {fi + 1}/{len(families)}: 留出家族 = '{held}'")
        print("=" * 78)

        te_c2 = fam_data[held]
        tr_c2 = [s for f in families if f != held for s in fam_data[f]]
        protos = family_protocols(te_c2)

        # 训练家族内部再切 train/val（7/8 : 1/8），测试家族完全不参与
        pool = tr_c2 + bn_train
        labels = np.array([l for _, l in pool])
        tr_idx, va_idx = train_test_split(
            np.arange(len(pool)), test_size=1 / 8,
            random_state=args.seed, shuffle=True, stratify=labels)
        train = [pool[i] for i in tr_idx]
        val = [pool[i] for i in va_idx]
        test = te_c2 + bn_test

        print(f"  训练 C2={len(tr_c2)}  测试 C2={len(te_c2)} (协议: {protos})")
        print(f"  Train={len(train)} (良={sum(1 for _, l in train if l == 0)}, "
              f"恶={sum(1 for _, l in train if l == 1)})  "
              f"Val={len(val)}  Test={len(test)} "
              f"(良={len(bn_test)}, 恶={len(te_c2)})")

        # 只从训练集拟合标准化参数（v12 fit_stats，避免数据泄漏）
        sm, ss, fm, fs, fe = fit_stats(train, args.ctx_bins)

        # 用 v12 原生训练/评估流程（含小簇专家验证集定权 + Platt 校准）
        r, _ = fit_and_eval(args, train, val, test, sm, ss, fm, fs, device,
                            log_prefix=f"[LOFO-{held}]", seed=args.seed,
                            feat_edges=fe)
        out = finalize(r, args, use_calib=(args.calib == 'platt'))
        # finalize 不透传专家信息（v12 主流程在 run_split 后再补），这里同样补上
        out['expert_w'] = float(r.get('expert_w', 1.0))
        out['expert_info'] = r.get('expert_info')
        m = out['test_at_tuned']   # 校准后 + 验证集定阈值的主指标
        sess = out['session']

        result = dict(
            fold=fi + 1, family=held, protocols=protos,
            n_train_c2=len(tr_c2), n_test_c2=len(te_c2),
            n_train=len(train), n_val=len(val), n_test=len(test),
            n_test_benign=len(bn_test),
            accuracy=m['accuracy'], precision=m['precision'], recall=m['recall'],
            f1=m['f1'], balanced_accuracy=m['balanced_accuracy'], mcc=m['mcc'],
            auc=m['auc'], auprc=m['auprc'], fpr=m['fpr'], fnr=m['fnr'],
            tn=m['tn'], fp=m['fp'], fn=m['fn'], tp=m['tp'],
            threshold=m['threshold'],
            sess_f1=sess['f1'], sess_recall=sess['recall'], sess_fpr=0.0,
            val_auc=out['val_auc'], val_f1=out['val_f1'],
            epochs_run=out['epochs_run'], best_epoch=out['best_epoch'],
            pos_weight=out['pos_weight'],
            expert_w=out.get('expert_w'),
            expert_info=out.get('expert_info'),
        )
        all_results.append(result)

        print(f"  >>> 折 {fi + 1} ({held}) CSV级: Acc={m['accuracy']:.4f} "
              f"F1={m['f1']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} "
              f"AUC={m['auc']:.4f} FPR={m['fpr']:.4f} "
              f"CM=[TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}]")
        print(f"      Session级: F1={sess['f1']:.4f} Rec={sess['recall']:.4f}  "
              f"用时={time.time() - fold_t0:.1f}s\n")

    # ---------- 5. 汇总 ----------
    def col(key):
        return np.array([r[key] for r in all_results], dtype=float)

    f1s, recs, fprs, accs = col('f1'), col('recall'), col('fpr'), col('accuracy')
    # pooled（micro）口径：把 22 折的混淆矩阵先求和，再算一次总体指标。
    # 与 macro 的区别：macro 让 n=3 与 n=284 的家族等权，pooled 按实际样本量加权。
    TP, FP, FN, TN = (int(col(k).sum()) for k in ('tp', 'fp', 'fn', 'tn'))
    pooled_f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    pooled_recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    pooled_prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    pooled_fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    pooled_acc = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0.0
    # 样本量加权 macro（等价于按簇数加权的每折 F1 平均）
    ns = col('n_test_c2')
    weighted_f1 = float(np.average(f1s, weights=ns))
    # 仅 n>=10 家族的稳健子集统计
    sub = ns >= 10
    sub_f1 = f1s[sub]
    summary = dict(
        version='v12-lofo',
        config=vars(args),
        n_folds=len(all_results),
        # --- macro 口径（每折算完再平均，论文旧表口径）---
        avg_f1=float(f1s.mean()), std_f1=float(f1s.std()),
        worst_f1=float(f1s.min()), best_f1=float(f1s.max()),
        unseen_recall=float(recs.mean()), std_unseen_recall=float(recs.std()),
        fpr=float(fprs.mean()), std_fpr=float(fprs.std()),
        weighted_f1=weighted_f1,
        # --- pooled / micro 口径（全局混淆矩阵求和后计算，推荐口径）---
        pooled_tp=TP, pooled_fp=FP, pooled_fn=FN, pooled_tn=TN,
        pooled_f1=float(pooled_f1), pooled_recall=float(pooled_recall),
        pooled_precision=float(pooled_prec), pooled_fpr=float(pooled_fpr),
        pooled_accuracy=float(pooled_acc),
        # --- 稳健子集（n>=10）---
        n_folds_ge10=int(sub.sum()),
        sub_f1_mean=float(sub_f1.mean()) if len(sub_f1) else 0.0,
        sub_f1_worst=float(sub_f1.min()) if len(sub_f1) else 0.0,
        sub_unseen_recall=float(recs[sub].mean()) if len(sub_f1) else 0.0,
        avg_accuracy=float(accs.mean()),
        avg_auc=float(col('auc').mean()),
        avg_mcc=float(col('mcc').mean()),
        avg_sess_f1=float(col('sess_f1').mean()),
        elapsed_sec=float(time.time() - t0),
    )

    print("=" * 78)
    print("LOFO 汇总（用于论文 Table：Cross-Family Generalization）")
    print("=" * 78)
    print(f"  {'Metric':<22}{'macro':>10}{'pooled':>10}")
    print(f"  {'-' * 42}")
    print(f"  {'Avg F1':<22}{summary['avg_f1']:>10.4f}{summary['pooled_f1']:>10.4f}")
    print(f"  {'Unseen Recall':<22}{summary['unseen_recall']:>10.4f}{summary['pooled_recall']:>10.4f}")
    print(f"  {'FPR':<22}{summary['fpr']:>10.4f}{summary['pooled_fpr']:>10.4f}")
    print(f"  {'Precision':<22}{'—':>10}{summary['pooled_precision']:>10.4f}")
    print(f"  {'Avg F1 (sample-wt)':<22}{summary['weighted_f1']:>10.4f}{'—':>10}")
    print(f"  {'Worst F1':<22}{summary['worst_f1']:>10.4f}{'—':>10}")
    print(f"  {'Worst F1 (n>=10)':<22}{summary['sub_f1_worst']:>10.4f}{'—':>10}")
    print(f"  {'Avg F1 (n>=10)':<22}{summary['sub_f1_mean']:>10.4f}{'—':>10}")
    print(f"  {'Balanced Acc (macro)':<22}{(recs.mean() + (1 - fprs.mean())) / 2:>10.4f}{'—':>10}")
    print(f"  pooled CM: TP={TP} FP={FP} FN={FN} TN={TN}")
    print(f"  Avg Acc/AUC/MCC/SessF1 = {summary['avg_accuracy']:.4f} / "
          f"{summary['avg_auc']:.4f} / {summary['avg_mcc']:.4f} / {summary['avg_sess_f1']:.4f}")
    print(f"  总用时 = {summary['elapsed_sec'] / 60:.1f} 分钟")

    print("\n各家族明细（按 F1 降序）：")
    print(f"{'Family':<16} {'Acc':>7} {'F1':>7} {'FPR':>7} {'Rec':>7} {'#C2':>5} {'Protocols':<18} {'w':>5}")
    print("-" * 82)
    for r in sorted(all_results, key=lambda x: -x['f1']):
        ew = r['expert_w'] if r['expert_w'] is not None else float('nan')
        print(f"{r['family']:<16} {r['accuracy']:>7.4f} {r['f1']:>7.4f} "
              f"{r['fpr']:>7.4f} {r['recall']:>7.4f} {r['n_test_c2']:>5} "
              f"{r['protocols']:<18} {ew:>5.2f}")

    # ---------- 6. 落盘 ----------
    csv_path = os.path.join(args.outdir, 'v12_lofo_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fields = list(all_results[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_results:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
                        for k, v in r.items()})
    json_path = os.path.join(args.outdir, 'v12_lofo_summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(dict(summary=summary, folds=all_results), f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存:\n  {csv_path}\n  {json_path}")
    return summary, all_results


# ======================================================================
# CLI
# ======================================================================
def parse_args():
    p = argparse.ArgumentParser(description='LOGIC2 v12 LOFO (Leave-One-Family-Out)')
    # --- LOFO 专属 ---
    p.add_argument('--c2', default=r'C:\Users\lab207\Desktop\LYQ\RQ3')
    p.add_argument('--benign', default=r'C:\Users\lab207\Desktop\LYQ\CSV_Stratosphere_clusters\2017-05-02_kali-normal-repaied_output')
    p.add_argument('--outdir', default=r'C:\Users\lab207\Desktop\LYQ\logic2_v12_lofo_results')
    p.add_argument('--cache-dir', default=r'C:\Users\lab207\Desktop\LYQ\.cache_clusters2')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--exclude-single-short', action='store_true',
                   help='排除仅含单条短流的簇（默认关闭，与已发表表格的样本数一致）')
    p.add_argument('--folds', type=int, default=0, help='>0 时只跑前 N 折（调试用）')
    # --- v12 主干参数（默认值与 run_logic2_v12.py 完全一致）---
    p.add_argument('--max-session', type=int, default=50)
    p.add_argument('--max-records', type=int, default=100)
    p.add_argument('--max-blocks', type=int, default=100)
    p.add_argument('--max-flow-inst', type=int, default=12)
    p.add_argument('--inst-mode', default='all', choices=['all', 'long', 'global_only'])
    p.add_argument('--no-global', action='store_true')
    p.add_argument('--zero-seq', action='store_true')
    p.add_argument('--block-reduce', default='head', choices=['head', 'bucket'])
    p.add_argument('--inst-select', default='topk', choices=['topk', 'strat'])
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
    p.add_argument('--ctx-aux', type=float, default=0.0)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--log-every', type=int, default=5)
    p.add_argument('--threshold-metric', default='f1', choices=['f1', 'balanced_accuracy', 'mcc'])
    p.add_argument('--no-pos-weight', action='store_true')
    p.add_argument('--no-ctx-residual', action='store_true')
    p.add_argument('--ctx-hidden', type=int, default=256)
    p.add_argument('--no-inst-scal', action='store_true')
    p.add_argument('--calib', default='platt', choices=['platt', 'none'])
    p.add_argument('--ensemble', type=int, default=1)
    p.add_argument('--ctx-bins', type=int, default=0)
    p.add_argument('--no-expert', action='store_true')
    p.add_argument('--expert-k', type=int, default=2)
    p.add_argument('--expert-hidden', type=int, default=128)
    p.add_argument('--no-expert-micro', dest='expert_micro', action='store_false')
    p.set_defaults(expert_micro=True)
    p.add_argument('--exp-aux', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tag', default='')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    # v12 的 fit_and_eval 直接吃 argparse.Namespace，且依赖以下派生属性
    args.no_ctx_residual = bool(args.no_ctx_residual)
    args.no_inst_scal = bool(args.no_inst_scal)
    args.no_pos_weight = bool(args.no_pos_weight)
    args.no_expert = bool(args.no_expert)
    args.expert_micro = bool(args.expert_micro)
    run_lofo(args)

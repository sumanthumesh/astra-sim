"""Audit a STAGE-generated Chakra (.et) trace WITHOUT running AstraSim.

Reads one rank's .et file, decodes every node, and reports:
  * compute FLOP breakdown by operator family (attention core, projections,
    MLP, norm, ...), so you can sanity-check that e.g. attention is a sensible
    share of total FLOPs before committing to a long simulation;
  * total communication bytes by collective type.

How it works
------------
STAGE emits two node kinds AstraSim cares about:
  COMP_NODE (type 4)      -> attr "num_ops"  = MAC count for that op
  COMM_COLL_NODE (type 7) -> attr "comm_size"= bytes, "comm_type" = collective
Node .name encodes the operator, e.g. "mb0.transformer.5.mha.attn_kernel.qkv@0_COMP".
We bucket by substring. num_ops is MACs; FLOPs = 2 x MACs.

Usage
-----
  python inspect_trace.py <trace.et>
  python inspect_trace.py generated/nemo/llama3.0.et
  python inspect_trace.py generated/nemo/llama3 --all-ranks   # sum llama3.*.et
"""

import sys
import glob
import argparse
import collections

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node as ChakraNode
from chakra.src.third_party.utils.protolib import (
    decodeMessage as decode_message,
    openFileRd as open_file_rd,
)

COMP_NODE = 4
COMM_COLL_NODE = 7

# Collective enum (Chakra CollectiveCommType) -> human name
COMM_TYPE = {0: "ALL_REDUCE", 1: "REDUCE", 2: "ALL_GATHER", 5: "BROADCAST",
             6: "ALL_TO_ALL", 7: "REDUCE_SCATTER", 8: "REDUCE_SCATTER_BLOCK"}

# Operator families, matched in order against the node name (first hit wins).
# Tweak these substrings if your model names differ.
FAMILIES = [
    ("attention_core", ["attn_kernel"]),                 # QK^T / softmax*V  (should be quadratic in Seq)
    ("attn_projection", ["mha.", "mha_res"]),            # Wqkv / Wo GEMMs + attn residual
    ("mlp_ffn", ["ffn"]),                                # gate / up / down GEMMs
    ("norm", ["norm"]),                                  # RMSNorm / LayerNorm
    ("embedding_head", ["emb", "vocab", "lmhead", "logit"]),   # in_emb / out_emb (LM head)
    ("loss", ["loss"]),
    ("grad_sync", ["_sharded"]),                         # FSDP weight/grad reduce compute
]


def classify(name):
    for fam, keys in FAMILIES:
        if any(k in name for k in keys):
            return fam
    return "other"


def read_attrs(node):
    """Return {attr_name: value} pulling whichever scalar field is set."""
    out = {}
    for a in node.attr:
        for field in ("int64_val", "uint64_val", "int32_val", "uint32_val",
                      "double_val", "float_val", "bool_val", "string_val"):
            if a.HasField(field):
                out[a.name] = getattr(a, field)
                break
    return out


def scan(path, macs, comm_bytes, comm_counts, counts):
    f = open_file_rd(path)
    gm = GlobalMetadata()
    decode_message(f, gm)
    node = ChakraNode()
    while decode_message(f, node):
        attrs = read_attrs(node)
        if node.type == COMP_NODE:
            fam = classify(node.name)
            macs[fam] += int(attrs.get("num_ops", 0))
            counts[fam] += 1
        elif node.type == COMM_COLL_NODE:
            ct = COMM_TYPE.get(int(attrs.get("comm_type", -1)), "UNKNOWN")
            comm_bytes[ct] += int(attrs.get("comm_size", 0))
            comm_counts[ct] += 1
        node = ChakraNode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", help="Path to a .et file, or a prefix with --all-ranks")
    ap.add_argument("--all-ranks", action="store_true",
                    help="Treat 'trace' as a prefix and sum over <prefix>.*.et")
    args = ap.parse_args()

    if args.all_ranks:
        paths = sorted(glob.glob(args.trace + ".*.et"))
        if not paths:
            sys.exit(f"No files matched {args.trace}.*.et")
    else:
        paths = [args.trace]

    macs = collections.Counter()
    counts = collections.Counter()
    comm_bytes = collections.Counter()
    comm_counts = collections.Counter()
    for p in paths:
        scan(p, macs, comm_bytes, comm_counts, counts)

    total_macs = sum(macs.values())
    print(f"\n=== COMPUTE ({len(paths)} rank file(s)) ===")
    print(f"{'family':<18}{'nodes':>10}{'MACs':>16}{'GFLOP':>14}{'% compute':>12}")
    for fam, _ in FAMILIES + [("other", None)]:
        m = macs.get(fam, 0)
        pct = 100 * m / total_macs if total_macs else 0
        print(f"{fam:<18}{counts.get(fam,0):>10}{m:>16}{2*m/1e9:>14.2f}{pct:>11.1f}%")
    print(f"{'-'*70}")
    print(f"{'TOTAL':<18}{sum(counts.values()):>10}{total_macs:>16}"
          f"{2*total_macs/1e9:>14.2f}{100.0:>11.1f}%")
    print(f"\ntotal compute = {total_macs:.3e} MACs = {2*total_macs:.3e} FLOP"
          f"  ({2*total_macs/1e12:.1f} TFLOP)")

    total_comm = sum(comm_bytes.values())
    print(f"\n=== COMMUNICATION ===")
    print(f"{'collective':<18}{'count':>10}{'bytes':>18}{'GB':>12}{'% comm':>10}")
    for ct, b in comm_bytes.most_common():
        pct = 100 * b / total_comm if total_comm else 0
        print(f"{ct:<18}{comm_counts[ct]:>10}{b:>18}{b/1e9:>12.3f}{pct:>9.1f}%")
    print(f"{'-'*68}")
    print(f"{'TOTAL':<18}{sum(comm_counts.values()):>10}{total_comm:>18}{total_comm/1e9:>12.3f}")


if __name__ == "__main__":
    main()

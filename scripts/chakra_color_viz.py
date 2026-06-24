#!/usr/bin/env python3
"""Color-coded Chakra execution-trace visualizer.

Reads ONE Chakra .et file and emits a graph where:
  * compute nodes and communication nodes get distinct colors,
  * sub-types (matmul vs elementwise; all-gather vs reduce-scatter ...) are
    shaded/shaped distinctly (category + subtype coloring),
  * each node label states *what* it is plus size/FLOP info.

Two outputs are produced from a single base name:
  <base>.svg     -> graphviz render, color-filled, best for eyeballing/zoom
  <base>.graphml -> enriched GraphML (color/group/size attrs) for
                    yEd / Cytoscape / Gephi interactive exploration

Usage:
  python chakra_color_viz.py --input trace.0.et --output trace.0
  python chakra_color_viz.py --input trace.0.et --output trace.0 --format svg
"""
import argparse
import re

import networkx as nx

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import decodeMessage as decode_message
from chakra.src.third_party.utils.protolib import openFileRd as open_file_rd

# NodeType: 2 MEM_LOAD, 3 MEM_STORE, 4 COMP, 5 COMM_SEND, 6 COMM_RECV, 7 COMM_COLL
COLL_TYPE = {
    0: "ALL_REDUCE", 1: "REDUCE", 2: "ALL_GATHER", 3: "GATHER", 4: "SCATTER",
    5: "BROADCAST", 6: "ALL_TO_ALL", 7: "REDUCE_SCATTER", 8: "REDUCE_SCATTER_BLOCK",
    9: "BARRIER",
}

# --- Palette ---------------------------------------------------------------
# Compute = warm tones; matmul highlighted (heaviest FLOPs).
COMP_DEFAULT = "#FBE7C6"   # elementwise / misc compute (pale amber)
COMP_MATMUL = "#F6A623"    # matmul (strong amber)
COMP_OTHER = "#F9CB9C"     # slice / reshape / etc (mid amber)
# Communication collectives = blue family, one shade per collective type.
COLL_PALETTE = {
    "ALL_REDUCE": "#3B7DD8", "REDUCE": "#6FA8DC", "ALL_GATHER": "#76C7F2",
    "GATHER": "#9FC5E8", "SCATTER": "#A4C2F4", "BROADCAST": "#5B9BD5",
    "ALL_TO_ALL": "#2E5FB0", "REDUCE_SCATTER": "#00B0F0",
    "REDUCE_SCATTER_BLOCK": "#0098C7", "BARRIER": "#B7CDE8",
}
COLL_DEFAULT = "#A0D2EB"
COMM_P2P_COLOR = "#8FD9A8"  # send/recv (green)
MEM_COLOR = "#D9D9D9"       # memory ops (grey)
OTHER_COLOR = "#EEEEEE"


def clean_name(name):
    """Drop the redundant trailing type tag (_COMP, _X1COMM, ...); color/shape
    already convey the type, so the name can show *what part of the model* it is."""
    return re.sub(r"_(?:[A-Z0-9]*COMM|COMP)$", "", name)


def human(n):
    n = float(n or 0)
    for unit in ["", "K", "M", "G", "T", "P"]:
        if abs(n) < 1000:
            return f"{n:.1f}{unit}"
        n /= 1000
    return f"{n:.1f}E"


def attr_map(node):
    out = {}
    for a in node.attr:
        out[a.name] = (a.int64_val or a.uint64_val or a.int32_val
                       or a.string_val or a.bool_val or a.double_val)
    return out


def classify(node):
    """Return (color, shape, group, label, meta) for a node."""
    a = attr_map(node)
    t = node.type
    nm = clean_name(node.name)
    if t == 4:  # COMP
        op = str(a.get("op_type", "?"))
        flop = a.get("num_ops", 0) or 0
        ts = a.get("tensor_size", 0) or 0
        up = op.upper()
        if up.startswith("M"):
            color = COMP_MATMUL
        elif up in ("E", "A"):
            color = COMP_DEFAULT
        else:
            color = COMP_OTHER
        label = f"{nm}\\n[{op}]  {human(flop)}FLOP  ts={human(ts)}B"
        return color, "box", "compute", label, {"op_type": op, "num_ops": int(flop)}
    if t == 7:  # COMM_COLL
        ct = COLL_TYPE.get(a.get("comm_type", -1), f"COLL?{a.get('comm_type')}")
        sz = a.get("comm_size", 0) or 0
        pg = a.get("pg_name", "")
        color = COLL_PALETTE.get(ct, COLL_DEFAULT)
        label = f"{nm}\\n{ct}  {human(sz)}B  pg={pg}"
        return color, "ellipse", "comm_coll", label, {"comm_type": ct, "comm_size": int(sz)}
    if t in (5, 6):  # SEND / RECV
        kind = "SEND" if t == 5 else "RECV"
        sz = a.get("comm_size", 0) or 0
        label = f"{nm}\\n{kind}  {human(sz)}B"
        return COMM_P2P_COLOR, "ellipse", "comm_p2p", label, {"comm_size": int(sz)}
    if t in (2, 3):  # MEM
        kind = "MEM_LOAD" if t == 2 else "MEM_STORE"
        return MEM_COLOR, "box", "mem", f"{nm}\\n{kind}", {}
    return OTHER_COLOR, "box", "other", nm, {}


def read_nodes(path):
    et = open_file_rd(path)
    gm = GlobalMetadata()
    decode_message(et, gm)
    node = Node()
    while decode_message(et, node):
        yield node
        node = Node()
    et.close()


def build_graphviz(path, base, fmt):
    import graphviz
    g = graphviz.Digraph(graph_attr={"rankdir": "TB", "splines": "true"})
    g.attr("node", style="filled", fontname="Helvetica", fontsize="9")
    edges = []
    for node in read_nodes(path):
        color, shape, _grp, label, _meta = classify(node)
        g.node(str(node.id), label=label, fillcolor=color, shape=shape)
        for dep in node.data_deps:
            edges.append((str(dep), str(node.id), "data"))
        for dep in node.ctrl_deps:
            edges.append((str(dep), str(node.id), "ctrl"))
    for s, d, kind in edges:
        g.edge(s, d, style="dashed" if kind == "ctrl" else "solid",
               color="grey50" if kind == "ctrl" else "black")
    g.render(base, format=fmt, cleanup=True)
    print(f"wrote {base}.{fmt}")


def build_graphml(path, out):
    G = nx.DiGraph()
    for node in read_nodes(path):
        color, shape, group, label, meta = classify(node)
        G.add_node(
            node.id,
            label=label.replace("\\n", " | "),
            name=node.name,
            group=group,
            color=color,
            shape=shape,
            op_type=str(meta.get("op_type", "")),
            comm_type=str(meta.get("comm_type", "")),
            num_ops=int(meta.get("num_ops", 0)),
            comm_size=int(meta.get("comm_size", 0)),
        )
        for dep in node.data_deps:
            G.add_edge(dep, node.id, dependency="data")
        for dep in node.ctrl_deps:
            G.add_edge(dep, node.id, dependency="control")
    nx.write_graphml(G, out)
    print(f"wrote {out}  ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")


def main():
    p = argparse.ArgumentParser(description="Color-coded Chakra ET visualizer")
    p.add_argument("-i", "--input", required=True, help="Chakra .et file (one rank)")
    p.add_argument("-o", "--output", required=True,
                   help="output base name (extensions are appended)")
    p.add_argument("--format", choices=["svg", "pdf", "png"], default="svg",
                   help="raster/vector format for the graphviz render (default svg)")
    p.add_argument("--only", choices=["all", "comm", "compute"], default="all",
                   help="(reserved) currently always renders all nodes")
    args = p.parse_args()
    base = args.output
    for ext in (".svg", ".pdf", ".png", ".graphml"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    build_graphviz(args.input, base, args.format)
    build_graphml(args.input, base + ".graphml")


if __name__ == "__main__":
    main()

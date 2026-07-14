"""Parse per-rank statistics out of an ASTRA-sim run log.

ASTRA-sim emits one `[statistics]` line per metric per rank, e.g.:
    [...] [statistics] [info] sys[0], Wall time: 2678393895
    [...] [statistics] [info] sys[0], GPU time: 289665590
    [...] [statistics] [info] sys[0], Compute bound percentage: 96.996%
    ...
The utilization / operation-intensity lines are only present when the system
config has `roofline-enabled` set; those keys are simply omitted for a rank
when absent.
"""
import re

# metric label (as printed by Statistics::report) -> (output key, cast)
# integer metrics are in nanoseconds; percentages are floats already in %.
_METRICS = {
    "Wall time":                              ("wall_time_ns",          int),
    "GPU time":                               ("gpu_time_ns",           int),
    "Comm time":                              ("comm_time_ns",          int),
    "Total compute-communication overlap":    ("comp_comm_overlap_ns",  int),
    "Compute bound percentage":               ("compute_bound_pct",     float),
    "Average compute utilization":            ("compute_utilization_pct", float),
    "Average memory utilization":             ("memory_utilization_pct",  float),
    "Average operation intensity":            ("avg_operation_intensity", float),
}

# Matches: "sys[<id>], <label>: <value>" with an optional trailing '%'.
_LINE_RE = re.compile(
    r"sys\[(?P<rank>\d+)\],\s*(?P<label>[^:]+?):\s*(?P<value>[-+0-9.]+)%?"
)


def extract_stats(filename):
    """Parse an ASTRA-sim log and return per-rank statistics.

    Args:
        filename: path to the ASTRA-sim run log.

    Returns:
        dict mapping rank (int) -> dict of stats. Keys present per rank:
            wall_time_ns, gpu_time_ns, comm_time_ns, comp_comm_overlap_ns,
            compute_bound_pct, compute_utilization_pct,
            memory_utilization_pct, avg_operation_intensity
        (roofline-only keys are omitted when not present in the log).
    """
    stats = {}
    with open(filename) as f:
        for line in f:
            m = _LINE_RE.search(line)
            if not m:
                continue
            label = m.group("label").strip()
            if label not in _METRICS:
                continue
            key, cast = _METRICS[label]
            rank = int(m.group("rank"))
            stats.setdefault(rank, {})[key] = cast(m.group("value"))
    return stats


# Ratio metrics are reduced via a compute-weighted mean. Time metrics are
# reported for two distinct "critical" ranks (see reduce_stats).
_RATIO_KEYS = (
    "compute_bound_pct",
    "compute_utilization_pct",
    "memory_utilization_pct",
    "avg_operation_intensity",
)
# Raw per-rank time metrics copied verbatim into a rank's breakdown block.
_RANK_BLOCK_KEYS = ("wall_time_ns", "gpu_time_ns", "comm_time_ns",
                    "comp_comm_overlap_ns")


def _rank_block(rank, s):
    """Build one rank's full time breakdown, including derived exposed times.

    Exposed time is what compute/communication could NOT be hidden behind the
    other on this rank:
        exposed compute = Wall - Comm        exposed comm = Wall - GPU
    Clamped at 0 to absorb tiny negative rounding artifacts.
    """
    block = {"critical_rank": rank}
    for key in _RANK_BLOCK_KEYS:
        if key in s:
            block[key] = s[key]
    wall = s.get("wall_time_ns")
    if wall is not None:
        if "comm_time_ns" in s:
            block["exposed_compute_ns"] = max(0, wall - s["comm_time_ns"])
        if "gpu_time_ns" in s:
            block["exposed_comm_ns"] = max(0, wall - s["gpu_time_ns"])
    return block


def reduce_stats(stats):
    """Collapse per-rank stats into one value per metric for the whole run.

    Two "critical" ranks are reported, each with its own full time breakdown
    (wall/gpu/comm/overlap + derived exposed compute & comm):
      * e2e_*       -> end-to-end critical rank = argmax(wall_time); the run's
                       latency bottleneck.
      * commcrit_*  -> communication critical rank = argmax(exposed comm)
                       = argmax(wall_time - gpu_time); the rank where
                       communication is least hidden behind compute (hurts the
                       critical path most).
    (These can be the same rank.) The four ratio metrics are reduced once,
    globally, via a mean over ranks weighted by each rank's gpu_time_ns (plain
    mean when total compute time is zero / unavailable).

    Args:
        stats: output of extract_stats() (dict rank -> metrics).

    Returns:
        dict with prefixed per-critical-rank metrics, the global ratio metrics,
        and 'num_ranks'. Returns {} for empty input.
    """
    if not stats:
        return {}

    e2e_rank = max(stats, key=lambda r: stats[r].get("wall_time_ns", 0))
    # exposed comm = wall - gpu; the rank where comm is least hidden by compute.
    comm_rank = max(
        stats,
        key=lambda r: stats[r].get("wall_time_ns", 0) - stats[r].get("gpu_time_ns", 0),
    )

    out = {"num_ranks": len(stats)}
    for prefix, rank in (("e2e_", e2e_rank), ("commcrit_", comm_rank)):
        for key, value in _rank_block(rank, stats[rank]).items():
            out[f"{prefix}{key}"] = value

    for key in _RATIO_KEYS:
        pairs = [(s[key], s.get("gpu_time_ns", 0))
                 for s in stats.values() if key in s]
        if not pairs:
            continue
        total_w = sum(w for _, w in pairs)
        if total_w > 0:
            out[key] = sum(v * w for v, w in pairs) / total_w
        else:  # no compute-time weights available -> plain mean
            out[key] = sum(v for v, _ in pairs) / len(pairs)

    return out


_PARALLEL_DIMS = ("tp", "pp", "cp", "dp")
_LOG_NAME = "astrasim_run.log"


def parse_config(dirname):
    """Pull parallelism dims out of a run-directory name.

    e.g. "llama_tp4_pp4_cp2_dp8" -> {"tp": 4, "pp": 4, "cp": 2, "dp": 8}.
    Dims not present in the name are omitted.
    """
    import os
    base = os.path.basename(os.path.normpath(dirname))
    cfg = {}
    for dim in _PARALLEL_DIMS:
        m = re.search(rf"(?:^|_){dim}(\d+)(?=$|_)", base)
        if m:
            cfg[dim] = int(m.group(1))
    return cfg


def summarize_run(run_dir):
    """Parse one run directory: config from its name + reduced log stats.

    Returns a flat dict (config + summary + bookkeeping), or None if the
    directory has no readable log.
    """
    import os
    log_path = os.path.join(run_dir, _LOG_NAME)
    if not os.path.isfile(log_path):
        return None

    cfg = parse_config(run_dir)
    summary = reduce_stats(extract_stats(log_path))

    num_npus = 1
    for dim in _PARALLEL_DIMS:
        num_npus *= cfg.get(dim, 1)

    row = {"name": os.path.basename(os.path.normpath(run_dir))}
    row.update({dim: cfg.get(dim, "") for dim in _PARALLEL_DIMS})
    row["num_npus"] = num_npus if cfg else ""
    row["num_ranks"] = summary.get("num_ranks", 0)
    # a run is complete only if every expected NPU reported finishing stats
    row["complete"] = bool(cfg) and summary.get("num_ranks", 0) == num_npus
    for key in _SUMMARY_KEYS:
        row[key] = summary.get(key, "")
    return row


# Per-critical-rank breakdown columns, emitted once per prefix.
_BLOCK_COLUMNS = ("critical_rank", "wall_time_ns", "gpu_time_ns", "comm_time_ns",
                  "comp_comm_overlap_ns", "exposed_compute_ns", "exposed_comm_ns")
_RATIO_COLUMNS = ("compute_bound_pct", "compute_utilization_pct",
                  "memory_utilization_pct", "avg_operation_intensity")

# Keys pulled from reduce_stats() output into each summary row.
_SUMMARY_KEYS = [
    *(f"e2e_{k}" for k in _BLOCK_COLUMNS),
    *(f"commcrit_{k}" for k in _BLOCK_COLUMNS),
    *_RATIO_COLUMNS,
]

_CSV_COLUMNS = [
    "name", *_PARALLEL_DIMS, "num_npus", "num_ranks", "complete",
    *_SUMMARY_KEYS,
]


def write_csv(run_dirs, out):
    """Summarize each run dir and write a CSV (one row per run) to `out`."""
    import csv
    writer = csv.DictWriter(out, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    n = 0
    for run_dir in run_dirs:
        row = summarize_run(run_dir)
        if row is None:
            print(f"warning: no {_LOG_NAME} in {run_dir}, skipping",
                  file=__import__("sys").stderr)
            continue
        writer.writerow(row)
        n += 1
    return n


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        description="Summarize ASTRA-sim runs into a CSV (one row per run dir).")
    ap.add_argument("run_dirs", nargs="+",
                    help="run directories (named like llama_tp4_pp4_cp2_dp8)")
    ap.add_argument("-o", "--output", default="-",
                    help="output CSV path (default: stdout)")
    args = ap.parse_args()

    if args.output == "-":
        n = write_csv(args.run_dirs, sys.stdout)
    else:
        with open(args.output, "w", newline="") as f:
            n = write_csv(args.run_dirs, f)
    print(f"wrote {n} run(s)", file=sys.stderr)

import math
import os
import sys

if __name__ == "__main__":

    npu_counts = [6]
    comm_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    # npu_counts = [8, 16, 32, 64, 128, 256, 512]
    # comm_sizes = [1, 8, 64, 256]

    cmds = []

    for npus_count in npu_counts:
        for coll_size in comm_sizes:
            cmds.append(f"python /data1/sumanthu/astra-sim/examples/workload/microbenchmarks/generator_scripts/all_gather.py --npus-count {npus_count} --coll-size {math.ceil(coll_size/npus_count)}")
            # cmds.append(f"python /data1/sumanthu/astra-sim/examples/workload/microbenchmarks/generator_scripts/all_reduce.py --npus-count {npus_count} --coll-size {coll_size}")
            # cmds.append(f"python /data1/sumanthu/astra-sim/examples/workload/microbenchmarks/generator_scripts/all_to_all.py --npus-count {npus_count} --coll-size {coll_size}")
            # cmds.append(f"python /data1/sumanthu/astra-sim/examples/workload/microbenchmarks/generator_scripts/reduce_scatter.py --npus-count {npus_count} --coll-size {coll_size}")

    for cmd in cmds:
        print(cmd)
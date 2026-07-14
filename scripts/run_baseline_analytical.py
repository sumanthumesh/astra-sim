import os
import sys
import argparse
import json
import subprocess
import yaml
import shutil

from typing import Dict,List,Tuple,Set,Optional

def run_cmd(cmd:str):
    print(f"Running command: {cmd}")
    result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        print(result.stderr)

def load_model_parameters(config_filename:str)->Dict[str, int]:
    with open(config_filename, 'r') as f:
        config_hierarchical = json.load(f)
    flattened_config:Dict[str,int] = {}
    for category, params in config_hierarchical.items():
        for key, value in params.items():
            flattened_config[key] = value
    return flattened_config

def generate_stage_trace(config:Dict[str, int], stage_root:str, output_dir:str, trace_name:str):
    cmd = (
        f"cd {stage_root} && python main.py "
        f"--output_dir {output_dir} "
        f"--output_name {trace_name}.%d.et "
        f"--model_type llama "
        f"--dvocal {config['V']} "
        f"--dmodel {config['D']} "
        f"--dff {config['D_ff']} "
        f"--num_stacks {config['L']} "
        f"--head {config['H_q']} "
        f"--kvhead {config['H_k']} "
        f"--seq {config['S']} "
        f"--batch {config['B']} "
        f"--micro_batch {config['M']} "
        f"--dp {config['dp']} "
        f"--tp {config['tp']} "
        f"--pp {config['pp']} "
        f"--sp {config['cp']} "
        f"--weight_sharded 1 "
        f"--chakra_schema_version v0.04"
    )

    print(cmd)
    run_cmd(cmd)

    #Verify if the trace files and comm group files are generated
    trace_files = [f for f in os.listdir(output_dir) if f.startswith(trace_name) and f.endswith('.et')]
    comm_group_files = [f for f in os.listdir(output_dir) if f.startswith(trace_name) and f.endswith('.json')]

    assert len(trace_files) == config['dp'] * config['tp'] * config['pp'] * config['cp'], f"Expected {config['dp'] * config['tp'] * config['pp'] * config['cp']} trace files, but found {len(trace_files)}"
    assert len(comm_group_files) == 1, f"Expected 1 comm group file, but found {len(comm_group_files)}"

    print(f"Generated {len(trace_files)} trace files and 1 comm group file in {output_dir}")

    return [os.path.join(output_dir, f) for f in trace_files], os.path.join(output_dir, comm_group_files[0])

def create_system_file(npu_counts:List[int], output_filename:str, astrasim_root:str):
    total_npu_count = 1
    for count in npu_counts:
        total_npu_count *= count

    template_path = f"{astrasim_root}/inputs/system/analytical/hgx_h100_32gpu.json"
    template_json = json.load(open(template_path, 'r'))

    #Disable per-NPU local memory trace dumps (avoids local_mem_trace.<id>.json files)
    template_json["track-local-mem"] = 0
    # template_json["trace-enabled"] = 1
    template_json.pop("local-mem-trace-filename", None)
    
    template_json["active-chunks-per-dimension"] = 1

    #Replace the following fields
    fields_to_replace = ["all-reduce-implementation", "all-gather-implementation", "reduce-scatter-implementation", "all-to-all-implementation"]

    values_to_replace_with = ["ring"] * len(npu_counts) #For now, we can hardcode this to ring. In the future, we can make this configurable.

    for i, field in enumerate(fields_to_replace):
        template_json[field] = values_to_replace_with

    with open(output_filename, 'w') as f:
        json.dump(template_json, f, indent=4)

def create_network_file(npu_counts:List[int], output_filename:str, astrasim_root:str):
    template_path = f"{astrasim_root}/inputs/network/hgx_h100_32gpu.yml"
    template_yaml = yaml.safe_load(open(template_path, 'r'))

    #Replace the following fields
    fields_to_replace = ["npus_count", "bandwidth"]

    values_to_replace_with = [npu_counts, [900, 25]] 

    for i, field in enumerate(fields_to_replace):
        template_yaml[field] = values_to_replace_with[i]

    with open(output_filename, 'w') as f:
        # default_flow_style=None -> inline [a, b] lists like the template;
        # sort_keys=False -> keep template key order (topology, npus_count, ...)
        yaml.dump(template_yaml, f, default_flow_style=None, sort_keys=False)

def generate_astrasim_cmd_script(
    script_path: str,
    astrasim_root: str,
    workload_prefix: str,
    comm_group_file: str,
    system_file: str,
    network_file: str,
    remote_memory_file: str,
    num_npus: int,
    log_file: Optional[str] = None,
) -> str:
    """Generate a runnable bash script that invokes the AstraSim analytical
    (congestion-unaware) backend on an already-generated workload.

    Mirrors run_stage_workload.sh: AstraSim's analytical backend aborts in its
    teardown (malloc_consolidate / unaligned fastbin) AFTER the simulation
    completes and all statistics are printed. That crash is harmless, so the
    generated script keys success off the output (num_npus "finished" lines)
    rather than the process exit code.
    """
    astra_sim = (
        f"{astrasim_root}/build/astra_analytical/build/bin/"
        f"AstraSim_Analytical_Congestion_Unaware"
    )
    if log_file is None:
        log_file = os.path.join(os.path.dirname(script_path), "astrasim_run.log")

    script = (
        "#!/bin/bash\n"
        "# Auto-generated by run_baseline_analytical.py -- do not edit by hand.\n"
        "# No `set -e`: AstraSim's analytical backend aborts in its teardown\n"
        "# (malloc_consolidate / unaligned fastbin) AFTER the simulation completes\n"
        "# and all statistics are printed. That crash is harmless: results are\n"
        "# already valid. We therefore key success off the output, not the exit code.\n"
        "\n"
        f'ASTRA_SIM="{astra_sim}"\n'
        f'WORKLOAD="{workload_prefix}"\n'
        f'COMM_GROUP="{comm_group_file}"\n'
        f'SYSTEM="{system_file}"\n'
        f'NETWORK="{network_file}"\n'
        f'REMOTE_MEMORY="{remote_memory_file}"\n'
        f'NUM_NPUS={num_npus}\n'
        f'LOG="{log_file}"\n'
        "\n"
        'echo "[ASTRA-sim] Running workload (${NUM_NPUS} NPUs)..."\n'
        "\n"
        '"${ASTRA_SIM}" \\\n'
        '    --workload-configuration="${WORKLOAD}" \\\n'
        '    --comm-group-configuration="${COMM_GROUP}" \\\n'
        '    --system-configuration="${SYSTEM}" \\\n'
        '    --remote-memory-configuration="${REMOTE_MEMORY}" \\\n'
        '    --network-configuration="${NETWORK}" \\\n'
        '    > "${LOG}" 2>&1\n'
        "rc=$?\n"
        "\n"
        'finished=$(grep -c "finished," "${LOG}")\n'
        "\n"
        'if [ "${finished}" -eq "${NUM_NPUS}" ]; then\n'
        '    echo "[ASTRA-sim] Simulation completed: all ${NUM_NPUS} NPUs finished."\n'
        '    echo "[ASTRA-sim] (A teardown abort after this point is a known harmless ASTRA-sim cleanup bug.)"\n'
        '    echo ""\n'
        '    grep -E "Wall time|Comm time|GPU time|compute-communication overlap" "${LOG}"\n'
        "    exit 0\n"
        "else\n"
        '    echo "[ASTRA-sim] FAILED: only ${finished}/${NUM_NPUS} NPUs finished (exit code ${rc})." >&2\n'
        '    echo "[ASTRA-sim] See ${LOG} for details." >&2\n'
        "    exit 1\n"
        "fi\n"
    )

    with open(script_path, "w") as f:
        f.write(script)
    os.chmod(script_path, 0o755)

    print(f"Generated AstraSim run script: {script_path}")
    return script_path

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Run baseline analytical model')
    parser.add_argument("mode",choices=['tracegen','run'], help="Mode to run the script in. tracegen: Only generate traces. run: Run astrasim on already generated traces.")
    parser.add_argument("config_filename", help="Path to the config file containing model parameters, parallelism settings and training settings.")
    parser.add_argument("--stage-root", help="Path to the root directory of the stage trace generator.", default=os.path.abspath("../../stage"))
    parser.add_argument("--astrasim-root", help="Path to the astrasim root directory.", default=os.path.abspath("../"))
    parser.add_argument("-o", "--output_dir", help="Path to the output directory where to either dump the generated traces or to run astrasim.", required=True)
    parser.add_argument("-t","--trace_name", help="Name of the trace to be generated. It will look like <NAME>.0.et, <NAME>.1.et etc.", required=True)
    parser.add_argument("--trace-dir", help="Directory where the trace files will be generated.", required=False)

    args = parser.parse_args()

    config_filename = os.path.abspath(args.config_filename)
    stage_root = os.path.abspath(args.stage_root)
    astrasim_root = os.path.abspath(args.astrasim_root)
    output_dir = os.path.abspath(args.output_dir)
    trace_name = args.trace_name

    print(f"ASTRASIM ROOT: {astrasim_root}")
    print(f"STAGE ROOT: {stage_root}")

    config = load_model_parameters(config_filename)
    num_npus = config['dp'] * config['tp'] * config['pp'] * config['cp']
    
    if args.mode == 'tracegen':
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        trace_files, comm_group_file = generate_stage_trace(config, stage_root, output_dir, trace_name)
        #Copy the config to this new location
        shutil.copy(config_filename, os.path.join(output_dir, os.path.basename(config_filename)))
    else:    
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        #Need to create a system file
        #Since we are using GPU system, we will have two levels of hierarchy
        #Within a node the number of NPUs is the min of tp and 8
        intra_node_npu_count = min(config['tp'], 8)
        inter_node_npu_count = num_npus // intra_node_npu_count

        system_file_path = os.path.join(output_dir, "system.json")
        
        create_system_file([intra_node_npu_count, inter_node_npu_count], system_file_path, astrasim_root)

        #Now create network file
        network_file_path = os.path.join(output_dir, "network.yaml")
        create_network_file([intra_node_npu_count, inter_node_npu_count], network_file_path, astrasim_root)

        #Reuse existing remote memory file
        remote_memory_file_path = f"{astrasim_root}/examples/remote_memory/analytical/no_memory_expansion.json"

        #Resolve to an absolute path so the generated script works from any cwd
        trace_dir = os.path.abspath(args.trace_dir)

        #Verify workload exists
        trace_files = [f for f in os.listdir(trace_dir) if f.startswith(trace_name) and f.endswith('.et')]
        assert len(trace_files) == num_npus, f"Number of trace files found in {trace_dir} does not match the expected number of NPUs. Expected {num_npus}, but found {len(trace_files)}"
        #Verify comm group file exists
        comm_group_files = [f for f in os.listdir(trace_dir) if f.startswith(trace_name) and f.endswith('.json')]
        assert len(comm_group_files) == 1, f"Expected exactly one comm group file in {trace_dir}, but found {len(comm_group_files)}"

        comm_group_file_path = os.path.join(trace_dir, comm_group_files[0])

        #AstraSim takes the workload as a prefix; it appends ".<rank>.et" per NPU
        workload_prefix = os.path.join(trace_dir, trace_name)

        #Generate the run script and execute it
        script_path = os.path.join(output_dir, "run_astrasim.sh")
        generate_astrasim_cmd_script(
            script_path=script_path,
            astrasim_root=astrasim_root,
            workload_prefix=workload_prefix,
            comm_group_file=comm_group_file_path,
            system_file=system_file_path,
            network_file=network_file_path,
            remote_memory_file=remote_memory_file_path,
            num_npus=num_npus,
            log_file=os.path.join(output_dir, "astrasim_run.log"),
        )

        # run_cmd(script_path)
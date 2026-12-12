import os
import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
import time
import random

# ---------------------------------------------------------------------------
# Placeholders for your environment-specific scripts:
# ---------------------------------------------------------------------------
from extract_coherence_stats import parse_stats          # Should return {core_id -> core_features} or (cores, core_features)
from runner_canneal import ICN_env                               # Function that runs gem5 with a given rcS
from generate_canneal_rcs import generate_rcs               # Generates rcS script from task->core mapping
from plot_results import save_progress_to_csv, plot_optimization_progress
from extract_network_stats import parse_performance_stats, save_performance_to_csv

# ---------------------------------------------------------------------------
# Constants and Output Paths
# ---------------------------------------------------------------------------
#MAX_ITERATIONS = 35
MAX_ITERATIONS = 10
CONVERGENCE_THRESHOLD = 0.03

#parse_stats_path = "/data/guochu/gem5/3paper/16c/coherence-aware/add_NoC_metrcis/canneal/stats.txt"
#CSV_OUTPUT_PATH = "/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/add_NoC_metrcis/canneal"

parse_stats_path = "/data/guochu/gem5/3paper/16c/coherence-aware/refined/penalty_3/canneal/stats.txt"
CSV_OUTPUT_PATH = "/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/refined/penalty_3/canneal"


os.makedirs(CSV_OUTPUT_PATH, exist_ok=True)

#PERFORMANCE_OUTPUT_DIR = "/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/add_NoC_metrcis/canneal"
PERFORMANCE_OUTPUT_DIR = "/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/refined/penalty_3/canneal"
os.makedirs(PERFORMANCE_OUTPUT_DIR, exist_ok=True)

num_cores = 16
num_tasks = 25

# ---------------------------------------------------------------------------
# Optional: Self-Attention Model for Weights
# ---------------------------------------------------------------------------
class AttentionModule(nn.Module):
    def __init__(self, input_dim, output_dim=1):
        super().__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        attn = self.softmax(scores)
        attended = torch.matmul(attn, V)
        # Average across cores (dim=0) and apply final linear + sigmoid
        return torch.sigmoid(self.fc(attended.mean(dim=0)))

def train_attention(core_features, output_dim=1):
    """
    Simple demonstration: tries to train the attention to produce ~0.5 for each output dimension.
    core_features: shape (num_cores, num_features)
    """
    import torch.optim as optim

    input_dim = core_features.shape[1]
    model = AttentionModule(input_dim, output_dim=output_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    for _ in range(100):
        optimizer.zero_grad()
        out_vals = model(core_features)           # shape: (output_dim,)
        target_vals = torch.ones_like(out_vals) * 0.5
        loss = criterion(out_vals, target_vals)
        loss.backward()
        optimizer.step()

    return out_vals.detach().numpy()

# ---------------------------------------------------------------------------
# Build Coherence-Aware Dependency Graph using actual task->core mapping
# ---------------------------------------------------------------------------
def build_coherence_dependency_graph(
    tasks,
    task_core_mapping,
    core_metrics,
    strong_thresh=0.75,   #strong_thresh=0.75,
    weak_thresh=0.35   #weak_thresh=0.35
):
    """
    Builds a coherence-aware dependency graph among tasks, based on the metrics
    stored in 'core_metrics' for each core. This method supports multiple tasks
    on the same core.

    :param tasks: list of task IDs
    :param task_core_mapping: dict { task_id -> core_id }
    :param core_metrics: dict { core_id -> { "coherence_time", "execution_time", ... } }
    :param strong_thresh: threshold for "strong" dependency
    :param weak_thresh: threshold for "weak" dependency
    :return: adjacency dict: adjacency[t] = set(...) of tasks
    """

    adjacency = defaultdict(set)

    # 1) Extract each metric into a dict { core_id -> float }
    coh_time_dict   = {}
    exec_time_dict  = {}
    coh_ratio_dict  = {}
    hit_ratio_dict  = {}
    l1msgs_dict     = {}
    comp_time_dict  = {}
    #hop_dict = {}

    for c in core_metrics:
        coh_time_dict[c]  = core_metrics[c]["coherence_time"]
        exec_time_dict[c] = core_metrics[c]["execution_time"]
        coh_ratio_dict[c] = core_metrics[c]["coherence_ratio"]
        hit_ratio_dict[c] = core_metrics[c]["cache_hit_ratio"]
        l1msgs_dict[c]    = core_metrics[c]["num_l1_l1_messages"]
        comp_time_dict[c] = core_metrics[c]["computation_time"]
        #hop_dict[c] = core_metrics[c]["average_hop_count"]

    # 2) Normalize each metric
    def normalize_dict(d):
        if not d:
            return d
        max_val = max(d.values())
        if max_val > 0:
            return {k: v / max_val for k, v in d.items()}
        return d

    n_cohT  = normalize_dict(coh_time_dict)
    n_exec  = normalize_dict(exec_time_dict)
    n_cohR  = normalize_dict(coh_ratio_dict)
    n_hitR  = normalize_dict(hit_ratio_dict)
    n_l1m   = normalize_dict(l1msgs_dict)
    n_comp  = normalize_dict(comp_time_dict)
    #n_hop = normalize_dict(hop_dict)

    def dependency_score(coreA, coreB):
        # 6 metrics from each => 12 total values
        vals = [
            n_cohT[coreA], n_exec[coreA], n_cohR[coreA], n_hitR[coreA], n_l1m[coreA], n_comp[coreA],
            n_cohT[coreB], n_exec[coreB], n_cohR[coreB], n_hitR[coreB], n_l1m[coreB], n_comp[coreB]
            #n_cohT[coreA], n_cohR[coreA], n_hitR[coreA], n_l1m[coreA],
            #n_cohT[coreB], n_cohR[coreB], n_hitR[coreB], n_l1m[coreB]
            
        ]
        return sum(vals) / len(vals)

    # 3) Compare every pair of tasks
    for i in range(len(tasks)):
        t_i = tasks[i]
        c_i = task_core_mapping[t_i]

        for j in range(i+1, len(tasks)):
            t_j = tasks[j]
            c_j = task_core_mapping[t_j]

            score = dependency_score(c_i, c_j)
            # Optional: boost if same core
            if c_i == c_j:
                score *= 1.2

            # Mark strong/weak dependencies
            if score > strong_thresh:
                adjacency[t_i].add(t_j)
                adjacency[t_j].add(t_i)
            elif score > weak_thresh:
                adjacency[t_i].add(t_j)
                adjacency[t_j].add(t_i)

    return adjacency

# ---------------------------------------------------------------------------
# Example Dependency-Aware Mapping
# ---------------------------------------------------------------------------
def dependency_aware_task_mapping(
    tasks,
    task_core_mapping,
    core_metrics,
    learned_p_same_core,
    learned_weights
):
    """
    A basic demonstration of how you might use the coherence-aware adjacency to refine a mapping.
    :param tasks: list of all task IDs
    :param task_core_mapping: dict { task -> core } describing the current assignment
    :param core_metrics: dict { core_id -> { "coherence_time", "execution_time", ... } }
    :param learned_p_same_core: (unused here, placeholder)
    :param learned_weights: array from attention, e.g. shape (6,)
    :return: updated task_core_mapping, total_exec_time, total_penalty_score
    """

    # 1) Build adjacency
    adjacency = build_coherence_dependency_graph(tasks, task_core_mapping, core_metrics)

    # 2) We can define a simple cost function or penalty for each task
    #    For demonstration, let's assume each core has a "computation_time" metric
    #    that grows if multiple tasks are assigned. We'll do a naive approach.

    # Gather the "computation_time" for each core
    comp_time = {c: core_metrics[c]["computation_time"] for c in core_metrics}
    # We'll store how many tasks are assigned to each core
    core_loads = defaultdict(int)
    for t in task_core_mapping:
        c = task_core_mapping[t]
        core_loads[c] += 1

    # For a more sophisticated approach, you'd combine all metrics or do local search.
    # Here, we'll just "nudge" tasks that have a strong adjacency to the same core if possible.
    # We also keep track of "overload_threshold" to avoid too many tasks on one core.

    # Example: set an overload threshold of 3 tasks
    overload_threshold = 3

    # Sort tasks by some heuristic, e.g., how large their adjacency set is
    tasks_sorted = sorted(tasks, key=lambda x: len(adjacency[x]), reverse=True)

    for t in tasks_sorted:
        current_core = task_core_mapping[t]
        # If adjacency is large, we might want to place it near its largest neighbor
        # This is just a demonstration:
        best_core = current_core
        best_load = core_loads[current_core]

        for neighbor in adjacency[t]:
            neighbor_core = task_core_mapping[neighbor]
            # If that neighbor's core is not overloaded, we might move t there
            if core_loads[neighbor_core] < overload_threshold and core_loads[neighbor_core] < best_load:
                best_core = neighbor_core
                best_load = core_loads[neighbor_core]

        # If we found a better core, move t
        if best_core != current_core:
            core_loads[current_core] -= 1
            core_loads[best_core] += 1
            task_core_mapping[t] = best_core

    # Compute a simple total_execution_time or penalty
    # E.g., sum up each core's "computation_time" * (# tasks assigned)
    final_core_task_count = defaultdict(int)
    for t in tasks:
        final_core_task_count[ task_core_mapping[t] ] += 1

    total_exec_time = 0.0
    total_penalty = 0.0
    for c in final_core_task_count:
        count = final_core_task_count[c]
        # e.g. each core's time * count
        total_exec_time += core_metrics[c]["execution_time"] * count
        #total_penalty   += core_metrics[c]["coherence_time"] * count
        
        #strategy 3:Includes both coherence overhead and communication distance
        total_penalty += (core_metrics[c]["coherence_time"] + core_metrics[c]["average_hop_count"]) * count

    return task_core_mapping, total_exec_time, total_penalty

# ---------------------------------------------------------------------------
# Convert
# ---------------------------------------------------------------------------

def build_core_metrics_dict(cores_parsed, core_features):
    """
    Convert the (cores, core_features) from parse_stats into a dictionary:
    {
      core_id: {
        "coherence_time": float,
        "computation_time": float,
        "execution_time": float,
        "coherence_ratio": float,
        "num_l1_l1_messages": float,
        "average_hop_count": float,
        "cache_hit_ratio": float
      },
      ...
    }
    """
    core_metrics = {}
    for i, c in enumerate(cores_parsed):
        row = core_features[i]  # row is a 1D tensor of length 7
        # row[0] -> coherence_time
        # row[1] -> computation_time
        # row[2] -> execution_time
        # row[3] -> coherence_ratio
        # row[4] -> num_l1_l1_messages
        # row[5] -> average_hop_count
        # row[6] -> l1_hit_ratio (or cache_hit_ratio)
        core_metrics[c] = {
            "coherence_time":     float(row[0]),
            "computation_time":   float(row[1]),
            "execution_time":     float(row[2]),
            "coherence_ratio":    float(row[3]),
            "num_l1_l1_messages": float(row[4]),
            "average_hop_count":  float(row[5]),
            "cache_hit_ratio":    float(row[6])  # or rename to "l1_hit_ratio"
        }
    return core_metrics
# ---------------------------------------------------------------------------
# Main Iteration
# ---------------------------------------------------------------------------
def main():
    # We'll define an initial mapping for iteration 0
    # e.g. tasks = [0..5], we place them arbitrarily
    '''
    task_core_mapping = {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
        4: 1,
        5: 2,
    }
    '''
    tasks = list(range(num_tasks))
    iteration_stats = []
    previous_total_execution_time = None
    previous_penalty_score = None
    
    # Initialize a random mapping BEFORE the loop starts
    task_core_mapping = {}
    for t in tasks:
        task_core_mapping[t] = random.randint(0, num_cores - 1)

    for iteration in range(MAX_ITERATIONS + 1):
        print(f"Iteration {iteration}...")
        
        # Measure iteration start
        iteration_start = time.time()

        if iteration == 0:  #iteration is for round robin
            # Parse the stats once
            # parse_stats should return a dictionary { core_id: {...} }
            #core_metrics = parse_stats("/data/guochu/gem5/3paper/4c/vips/os/stats.txt", num_cores=num_cores)
            optimized_rcs_path = generate_rcs(num_tasks, num_cores, task_core_mapping, iteration)
            ICN_env(optimized_rcs_path)
            cores_parsed, core_features = parse_stats(parse_stats_path, num_cores=num_cores)
            # 2) convert to dict
            core_metrics = build_core_metrics_dict(cores_parsed, core_features)
            # Train attention
            # If parse_stats is returning a torch tensor, adapt accordingly
            # For now, assume we do something like:
            dummy_core_features = torch.rand(num_cores, 8)  # e.g. shape (4, 8)
            learned_p_same_core = train_attention(dummy_core_features, output_dim=1)[0]
            learned_weights = train_attention(dummy_core_features, output_dim=6)
            # Evaluate performance
            performance_data = parse_performance_stats(parse_stats_path, num_cores=num_cores)
            save_performance_to_csv(iteration, performance_data, PERFORMANCE_OUTPUT_DIR)

            # Do a first pass of "dependency aware" mapping
            task_core_mapping, total_exec_time, total_penalty = dependency_aware_task_mapping(
                tasks, task_core_mapping, core_metrics, learned_p_same_core, learned_weights
            )
            # Generate rcS
            optimized_rcs_path = generate_rcs(num_tasks, num_cores, task_core_mapping, iteration + 1)

        else:
            # 1) run gem5 with the new rcS
            print(f"Running gem5 with {optimized_rcs_path}")
            ICN_env(optimized_rcs_path)
            # 2) parse new stats
            #core_metrics = parse_stats(parse_stats_path, num_cores=num_cores)
            cores_parsed, core_features = parse_stats(parse_stats_path, num_cores=num_cores)
            # 2) convert to dict
            core_metrics = build_core_metrics_dict(cores_parsed, core_features)
            # 3) re-train attention (dummy)
            dummy_core_features = torch.rand(num_cores, 8)
            learned_p_same_core = train_attention(dummy_core_features, output_dim=1)[0]
            learned_weights = train_attention(dummy_core_features, output_dim=6)
            # 4) performance
            performance_data = parse_performance_stats(parse_stats_path, num_cores=num_cores)
            save_performance_to_csv(iteration, performance_data, PERFORMANCE_OUTPUT_DIR)
            # 5) re-map
            task_core_mapping, total_exec_time, total_penalty = dependency_aware_task_mapping(
                tasks, task_core_mapping, core_metrics, learned_p_same_core, learned_weights
            )
            optimized_rcs_path = generate_rcs(num_tasks, num_cores, task_core_mapping, iteration + 1)
            
        # measure iteration end
        iteration_end = time.time()
        iteration_time = iteration_end - iteration_start

        iteration_stats.append({
            "iteration": iteration,
            "execution_time": total_exec_time,
            "penalty_score": total_penalty,
            "task_mapping": task_core_mapping,
            "iteration_time": iteration_time  # store how long this iteration took
        })
        save_progress_to_csv(iteration_stats, CSV_OUTPUT_PATH)

        if previous_total_execution_time is not None:
            if abs(previous_total_execution_time - total_exec_time) < CONVERGENCE_THRESHOLD and \
               abs(previous_penalty_score - total_penalty) < CONVERGENCE_THRESHOLD:
                print(f"Converged at iteration {iteration}")
                break

        previous_total_execution_time = total_exec_time
        previous_penalty_score = total_penalty

    # Finally plot, add ignore_system
    #parse_stats(parse_stats_path, num_cores, output_file="/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/add_NoC_metrcis/coherence_metrics.txt")
    parse_stats(parse_stats_path, num_cores, output_file="/home/guochu/gem5/output/task_mapping/Tables/16c/coherence-aware/refined/penalty_3/canneal/coherence_metrics.txt")
    plot_optimization_progress(iteration_stats, 'task_mapping_progress.jpg')

if __name__ == "__main__":
    main()
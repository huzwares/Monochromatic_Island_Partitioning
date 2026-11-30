import csv
import random
import signal
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tabulate import tabulate

from solvers.beta_skeleton_heuristic import beta_skeleton_heuristic
from solvers.delaunay_heuristic import delaunay_heuristic
from solvers.disjoint_greedy import disjoint_greedy

RESULTS_DIR = Path("results")
RUN_DIR = RESULTS_DIR / str(int(time.time()))
SUMMARY_TXT = RUN_DIR / f"summary_{int(time.time())}.txt"
SUMMARY_CSV = RUN_DIR / f"summary_{int(time.time())}.csv"
AVAILABLE_SOLVERS = {
    "beta_skeleton_heuristic": ("Beta Skeleton Heuristic", beta_skeleton_heuristic),
    "delaunay_heuristic": ("Delaunay Heuristic", delaunay_heuristic),
    "disjoint_greedy": ("Disjoint Greedy", disjoint_greedy),
}
MAX_TIMEOUT_SECONDS = 300


def generate_cluster(
    n_red=(10, 15),
    n_blue=(10, 15),
    clusters_red=(3, 5),
    clusters_blue=(3, 5),
    spread=0.5,
    seed=None,
    dataset_number=1,
) -> list[np.ndarray]:
    """Generate (n, 3) array(s) with columns [x, y, color]. 1 = red, 0 = blue"""

    scale = 100
    rng = np.random.default_rng(seed)
    if dataset_number > 1:
        rng = np.random.default_rng()

    datasets = []
    for _ in range(dataset_number):
        dataset = []
        n_red_tmp = random.randint(n_red[0], n_red[1])
        n_blue_tmp = random.randint(n_blue[0], n_blue[1])
        clusters_red_tmp = random.randint(clusters_red[0], clusters_red[1])
        clusters_blue_tmp = random.randint(clusters_blue[0], clusters_blue[1])

        angle_red = np.linspace(0, 2 * np.pi, clusters_red_tmp + 1)[:-1]
        angle_blue = np.linspace(0, 2 * np.pi, clusters_blue_tmp + 1)[:-1] + 0.2
        center_radius = 4.0
        red_centers = [
            (center_radius * np.cos(a), center_radius * np.sin(a) + 1.0)
            for a in angle_red
        ]
        blue_centers = [
            (center_radius * np.cos(a), center_radius * np.sin(a) - 1.0)
            for a in angle_blue
        ]
        for i in range(n_red_tmp):
            x, y = rng.normal(
                loc=red_centers[i % clusters_red_tmp], scale=spread, size=2
            )
            dataset.append([int(x * scale), int(y * scale), 1])
        for i in range(n_blue_tmp):
            x, y = rng.normal(
                loc=blue_centers[i % clusters_blue_tmp], scale=spread, size=2
            )
            dataset.append([int(x * scale), int(y * scale), 0])

        datasets.append(np.asarray(dataset, dtype=int))
    return datasets


class TimeoutException(Exception):
    """Custom exception raised when a solver exceeds time limit."""


def timeout_handler(_signum, _frame):
    raise TimeoutException("Solver execution timed out")


def run_and_compare(
    n_red=(10, 15),
    n_blue=(10, 15),
    clusters_red=(2, 4),
    clusters_blue=(2, 4),
    spread=0.35,
    seed=None,
    dataset_path=None,
    methods=None,
    show_plot=True,
    dataset_number=1,
) -> list:
    """Benchmarking Harness: Executes algorithms side-by-side, visualizes output convex hulls, and displays timing summary."""

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    datasets = []
    if dataset_path:
        loaded_data = np.load(dataset_path)
        datasets.extend(np.asarray(item, dtype=int) for item in loaded_data)
        print(f"Loaded {len(datasets)} datasets from {dataset_path}")
    else:
        dataset = generate_cluster(
            n_red, n_blue, clusters_red, clusters_blue, spread, seed, dataset_number
        )
        datasets.extend(dataset)
        print(f"Generated {len(datasets)} synthetic dataset(s)")

    results_table = []

    if methods is None:
        methods = [
            "delaunay_heuristic",
            "beta_skeleton_heuristic",
            "disjoint_greedy",
        ]

    for idx, dataset in enumerate(datasets):
        dataset_idx = idx + 1
        print(f"\n--- Processing Dataset {dataset_idx}/{len(datasets)} ---")
        red_points = dataset[dataset[:, 2] == 1, :2]
        blue_points = dataset[dataset[:, 2] == 0, :2]
        run_result = {}
        for solver_name in methods:
            if solver_name in AVAILABLE_SOLVERS:
                label, solver_fn = AVAILABLE_SOLVERS[solver_name]
                print(f"--- {label} start ---")
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(int(MAX_TIMEOUT_SECONDS))
                try:
                    count, selected, time = solver_fn(dataset)
                    print(f"--- {label}: {count} in {time:0.6f}s ---")
                except TimeoutException:
                    print(f"--- {label} TIMEOUT (>{MAX_TIMEOUT_SECONDS}s) ---")
                    count, selected, time = "TIMEOUT", [], -1.0
                except Exception as e:
                    print(f"--- {label} ERROR: {e} --- {traceback.format_exc()}")
                    count, selected, time = "ERROR", [], -1.0
                finally:
                    signal.alarm(0)
            else:
                print(f"--- Unknown solver '{solver_name}' skipped ---")
                count, selected, time = "SKIPPED", [], -1.0

            run_result[f"{solver_name}_time"] = time
            run_result[f"{solver_name}_count"] = count
            run_result[f"{solver_name}_islands"] = selected

        results_table.append(
            {
                "dataset_idx": dataset_idx,
                "total_points": len(dataset),
                **run_result,
            }
        )

        n_methods = len(methods)
        ncols = min(3, max(1, n_methods))
        nrows = int(np.ceil(n_methods / ncols))

        pt_red = "#ff9595"
        pt_blue = "#a4c9d9"
        fill_red = "#fce8e8"
        fill_blue = "#eaf2f5"
        edge_color = "#000000"
        cmap = {
            "red": fill_red,
            "blue": fill_blue,
        }
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4.5 * ncols, 4 * nrows),
            sharey=True,
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes.flatten()

        for i, method in enumerate(methods):
            ax = axes_flat[i]
            label = AVAILABLE_SOLVERS.get(method, (method,))[0]
            selected_islands = run_result[f"{method}_islands"]
            count = run_result[f"{method}_count"]
            time = run_result[f"{method}_time"]

            ax.scatter(
                red_points[:, 0],
                red_points[:, 1],
                c=pt_red,
                s=20,
                edgecolors=edge_color,
                linewidths=1,
                zorder=3,
            )
            ax.scatter(
                blue_points[:, 0],
                blue_points[:, 1],
                c=pt_blue,
                s=20,
                edgecolors=edge_color,
                linewidths=1,
                zorder=3,
            )

            for isl in selected_islands:
                hull = isl.get("hull", [])
                if not hull:
                    continue
                if len(hull) >= 3:
                    poly = plt.Polygon(
                        hull,
                        closed=True,
                        facecolor=cmap[isl["color"]],
                        edgecolor=edge_color,
                        linewidth=1,
                    )
                    ax.add_patch(poly)
                elif len(hull) == 2:
                    ax.plot(
                        [hull[0][0], hull[1][0]],
                        [hull[0][1], hull[1][1]],
                        color=edge_color,
                        linewidth=1,
                    )
                else:
                    ax.scatter(
                        hull[0][0],
                        hull[0][1],
                        s=100,
                        facecolors="none",
                        edgecolors=edge_color,
                        linewidths=1,
                    )
                xs = [p[0] for p in hull]
                ys = [p[1] for p in hull]
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
                ax.text(
                    cx,
                    cy,
                    str(len(isl["indices"])),
                    ha="center",
                    va="center",
                    fontsize=8,
                )

            time_str = f"{time:.4f}s" if float(time) >= 0.0 else "N/A"
            ax.set_title(f"{label}\nIslands: {count} | Time: {time_str}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

        for j in range(n_methods, len(axes_flat)):
            fig.delaxes(axes_flat[j])

        fig.suptitle(f"Dataset #{dataset_idx} | {len(dataset)} points", fontsize=13)
        plt.tight_layout()

        out_plot_path = RUN_DIR / f"plot_dataset_{dataset_idx:04d}.png"
        plt.savefig(out_plot_path, dpi=200, bbox_inches="tight")

        if show_plot:
            plt.show()

        plt.close(fig)

    headers = ["#Dataset", "Points"] + [
        AVAILABLE_SOLVERS[m][0] for m in methods if m in AVAILABLE_SOLVERS
    ]
    pretty_res = []
    csv_rows = []
    for item in results_table:
        row = [f"#{item['dataset_idx']}", f"{item['total_points']} pts"]
        row_csv = {
            "dataset_idx": f"#{item['dataset_idx']}",
            "total_points": f"{item['total_points']}",
        }
        for m in methods:
            cnt = item.get(f"{m}_count", "SKIPPED")
            t = item.get(f"{m}_time", -1.0)
            if cnt == "TIMEOUT":
                row.append("TIMEOUT")
                row_csv[f"{m}_count"] = "TIMEOUT"
                row_csv[f"{m}_time"] = f">{MAX_TIMEOUT_SECONDS}"
            elif cnt in ("SKIPPED", "ERROR"):
                row.append(str(cnt))
                row_csv[f"{m}_count"] = "SKIPPED"
                row_csv[f"{m}_time"] = "0"
            else:
                row.append(f"{cnt} ({t:.6f}s)")
                row_csv[f"{m}_count"] = cnt
                row_csv[f"{m}_time"] = f"{t:.6f}"
        pretty_res.append(row)
        csv_rows.append(row_csv)
    formatted_table = tabulate(pretty_res, headers=headers, tablefmt="simple_outline")
    print("\n" + formatted_table)
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write(formatted_table)

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nAll outputs saved successfully to '{RUN_DIR}/'")

    return results_table


if __name__ == "__main__":
    final_results = run_and_compare(
        n_red=(100, 150),
        n_blue=(100, 150),
        clusters_red=(3, 5),
        clusters_blue=(3, 5),
        spread=0.6,
        seed=33,
        methods=[
            "disjoint_greedy",
            "beta_skeleton_heuristic",
            "delaunay_heuristic",
        ],
        show_plot=False,
        dataset_number=10,
        # dataset_path="synthetic_point_datasets_350point_20261116_134825.npy",
    )

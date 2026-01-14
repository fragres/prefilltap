"""Make a heatmap of p50 TTFT vs (input_len, concurrency)."""
import csv
import sys

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("pip install prefilltap[plot]"); sys.exit(1)


def main(path):
    rows = list(csv.DictReader(open(path)))
    inputs = sorted({int(r["input_tokens"]) for r in rows})
    conc   = sorted({int(r["concurrency"])  for r in rows})
    grid = np.zeros((len(conc), len(inputs)))
    for r in rows:
        i = inputs.index(int(r["input_tokens"]))
        j = conc.index(int(r["concurrency"]))
        grid[j, i] = float(r["p50_ttft_ms"])

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(inputs)), [str(x) for x in inputs])
    ax.set_yticks(range(len(conc)),   [str(x) for x in conc])
    ax.set_xlabel("input tokens")
    ax.set_ylabel("concurrency")
    ax.set_title("p50 TTFT (ms)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig("ttft_heatmap.png", dpi=120)
    print("wrote ttft_heatmap.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sweep.csv")

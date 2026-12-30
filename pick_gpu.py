"""Pick the GPU with the most free memory, waiting until one has enough room.

PARAM Shavak's 2 GPUs are shared with other users, and how much memory is free
changes all the time. So instead of always using GPU 0 or 1, we ask nvidia-smi
before each GPU step and print the number of the emptiest GPU:

    export CUDA_VISIBLE_DEVICES=$(python pick_gpu.py --need-gb 10)

If no GPU has enough free memory, it checks again every 5 minutes.
"""
import argparse
import subprocess
import sys
import time


def free_memory_per_gpu():
    """Returns {gpu index: free memory in GB}."""
    output = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True).stdout
    free = {}
    for line in output.strip().splitlines():
        index, mib = line.split(",")
        free[int(index)] = int(mib) / 1024
    return free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--need-gb", type=float, default=10)
    parser.add_argument("--max-wait-hours", type=float, default=24)
    args = parser.parse_args()

    deadline = time.time() + args.max_wait_hours * 3600
    while True:
        try:
            free = free_memory_per_gpu()
        except (OSError, subprocess.CalledProcessError):
            free = {}
        if not free:
            sys.exit("No GPU visible. Inside a SLURM job, add the line  #SBATCH --gres=gpu:1  to the job script.")
        best = max(free, key=free.get)
        summary = ", ".join(f"GPU {i}: {gb:.1f} GB free" for i, gb in free.items())
        if free[best] >= args.need_gb:
            print(f"{summary} -> using GPU {best}", file=sys.stderr)   # message goes to the log
            print(best)                                                 # the number goes to the caller
            return
        if time.time() > deadline:
            sys.exit(f"No GPU had {args.need_gb} GB free for {args.max_wait_hours} hours ({summary})")
        print(f"{summary}; need {args.need_gb} GB, checking again in 5 minutes", file=sys.stderr, flush=True)
        time.sleep(300)


if __name__ == "__main__":
    main()

import sys

from simulations.maze import load_maze_trajectories
from visualizations.replay import generation_files, episode_rows


# How much a recorded generation doubles back, over all agents and episodes: share of moves that undo
# the previous move (split into penalized ones and free dead-end turnarounds), share of A-B-A-B
# ping-pong moves (two reversals in a row), illegal attempts per move, and episodes that reached the exit.
def movement_statistics(table, metadata):
    totals = {"moves": 0, "reversals": 0, "penalized": 0, "ping_pong": 0, "illegal": 0, "reached": 0, "episodes": 0}
    for agent in range(len(metadata["fitnesses"])):
        for episode in range(int(metadata["num_episodes"])):
            rows = episode_rows(table, agent, episode)
            moves = rows["move"][:-1]
            reversed_moves = moves[1:] == (moves[:-1] ^ 1)
            totals["moves"] += len(moves)
            totals["reversals"] += reversed_moves.sum()
            totals["penalized"] += rows["reversed"][1:-1].sum() if "reversed" in rows else 0
            totals["ping_pong"] += (reversed_moves[1:] & reversed_moves[:-1]).sum()
            totals["illegal"] += rows["illegal_attempts"].sum()
            totals["reached"] += (rows["row"][-1], rows["column"][-1]) == tuple(metadata["exits"][episode])
            totals["episodes"] += 1
    moves = max(totals["moves"], 1)
    return {"reversal_share": totals["reversals"] / moves, "penalized_share": totals["penalized"] / moves,
            "ping_pong_share": totals["ping_pong"] / moves, "illegal_per_move": totals["illegal"] / moves,
            "reached_exit_share": totals["reached"] / totals["episodes"]}


# usage: python -m experiments.maze_movement_stats RUN_DIR [RUN_DIR ...]   (runs recorded with --record-trajectories)
def main():
    for run_directory in sys.argv[1:]:
        print(run_directory)
        print("  gen   best fit  reached exit  reversals (penalized)  ping-pong  illegal/move")
        for path in generation_files(run_directory):
            table, metadata = load_maze_trajectories(path)
            stats = movement_statistics(table, metadata)
            print(f"  {metadata['generation']:4d}  {metadata['fitnesses'].max():8.1f}  {stats['reached_exit_share']:11.1%}  "
                  f"{stats['reversal_share']:9.1%} ({stats['penalized_share']:5.1%})  {stats['ping_pong_share']:8.1%}  "
                  f"{stats['illegal_per_move']:11.2f}")


if __name__ == "__main__":
    main()

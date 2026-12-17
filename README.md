# Galaxies Puzzle

A playable version of the **Galaxies** logic puzzle in Python, used to compare how different algorithm design techniques choose their moves.

The board is a 7×7 grid with a set of dots. The aim is to draw walls that split the grid into regions, each containing exactly one dot. The concept follows the Galaxies game in [Simon Tatham's Portable Puzzle Collection](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/).

![Galaxies board part-way through a game](assets/screenshot.png)

## Solvers

Each file in `solvers/` is a complete, standalone game with its own computer player.

| File | Technique | How it picks a move | Mode |
|---|---|---|---|
| `graph_bfs.py` | Graph traversal | Scores each wall by the BFS detour it creates between the two cells it separates | You vs computer |
| `greedy.py` | Greedy | Works on the galaxy with the fewest walls left, preferring walls that complete it | You vs computer |
| `divide_and_conquer.py` | Divide and conquer + greedy | Splits the missing walls into independent clusters, solves each, then merges the results | You vs computer |
| `backtracking_interactive.py` | Backtracking + memoisation | Searches move orders, remembering board states already visited | You vs computer |
| `backtracking.py` | Depth-limited backtracking | Tries a wall, checks region validity with BFS, and undoes it if invalid | Computer only |
| `dynamic_programming.py` | Dynamic programming | Keeps a table of per-galaxy progress and scores every remaining wall from it | Computer only |

Shared building blocks are implemented from scratch: a cell adjacency graph, BFS for components and shortest paths, and merge sort.

## Run it

Requires Python 3.8+ with Tkinter. There are no third-party packages to install.

```bash
git clone https://github.com/siddartha-ai/galaxies-puzzle.git
cd galaxies-puzzle
python solvers/divide_and_conquer.py
```

On Debian or Ubuntu, install Tkinter with `sudo apt install python3-tk`.

## Design notes

- **Puzzle generation:** the grid is split at random into rectangles, and a dot is placed at the centre of each. Every region is therefore a rectangle, which is simpler than the general Galaxies puzzle.
- **What the solvers solve:** the target walls are known once a puzzle is generated. The solvers decide the *order* in which to place them; they do not deduce the solution from the dots alone.

## Project structure

```
solvers/   One standalone game per algorithm
docs/      Algorithm explainers, slides and design report
assets/    Images used in this README
```

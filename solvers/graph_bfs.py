"""
Random Galaxies (Simon Tatham style - robust generator) with Tkinter

Game features:
- New Game (random puzzle)
- Restart
- Undo / Redo
- Solve (draw full solution)
- Hint (Computer makes one move)
- Alternating turns: Player move -> Computer move

DAA requirements included:
- Graph data structure: cell adjacency graph
- Traversal: BFS connected components
- Shortest path: BFS shortest path (used in computer move scoring)
- Sorting: custom Merge Sort implementation

"""

import tkinter as tk
from tkinter import messagebox
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import random


# ---------------------------
# Custom sorting (Merge Sort)
# ---------------------------

def merge_sort(arr: List, key=lambda x: x, reverse: bool = False) -> List:
    """Return a new list sorted by key using Merge Sort (no built-in sorting)."""
    n = len(arr)
    if n <= 1:
        return arr[:]

    mid = n // 2
    left = merge_sort(arr[:mid], key=key, reverse=reverse)
    right = merge_sort(arr[mid:], key=key, reverse=reverse)

    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        a = key(left[i])
        b = key(right[j])
        if reverse:
            take_left = a >= b
        else:
            take_left = a <= b
        if take_left:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    while i < len(left):
        merged.append(left[i])
        i += 1
    while j < len(right):
        merged.append(right[j])
        j += 1

    return merged


# ---------------------------
# Graph helpers (DAA)
# ---------------------------

def bfs_shortest_path(adj: Dict[int, List[int]], start: int, goal: int) -> Optional[int]:
    """Unweighted shortest path length using BFS. Returns distance or None."""
    if start == goal:
        return 0
    q = deque([start])
    dist = {start: 0}
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                if v == goal:
                    return dist[v]
                q.append(v)
    return None


def bfs_components(adj: Dict[int, List[int]], total_nodes: int) -> List[List[int]]:
    """Connected components using BFS traversal."""
    seen = set()
    comps = []
    for s in range(total_nodes):
        if s in seen:
            continue
        q = deque([s])
        seen.add(s)
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(comp)
    return comps


# ---------------------------
# Robust generator: rectangle tiling
# ---------------------------

Rect = Tuple[int, int, int, int]  # (x, y, w, h) in cell units


class GalaxiesPuzzle:
    """
    Puzzle:
      - N x N cells
      - rectangles tile the grid (each is one galaxy)
      - one dot at the geometric center of each rectangle (0.5 step allowed)
      - solution edges are rectangle borders
    """

    def __init__(self, n: int = 7, rng: Optional[random.Random] = None):
        self.N = n
        self.rng = rng or random.Random()
        self.rects: List[Rect] = []
        self.owner: List[int] = [-1] * (n * n)
        self.dots: List[Tuple[float, float]] = []
        self.solution_edges: Set[Tuple[str, int, int]] = set()

    def cell_id(self, x: int, y: int) -> int:
        return y * self.N + x

    def generate(self, target_rects: Optional[int] = None) -> None:
        """
        Always succeeds:
        - Start with one rectangle covering whole grid.
        - Repeatedly split random rectangles until reaching target_rects.
        """
        n = self.N
        if target_rects is None:
            target_rects = self.rng.randint(9, 14)

        rects: List[Rect] = [(0, 0, n, n)]

        def can_split(r: Rect) -> bool:
            _, _, w, h = r
            return (w >= 2) or (h >= 2)

        tries = 0
        while len(rects) < target_rects and tries < 5000:
            tries += 1
            candidates = [r for r in rects if can_split(r)]
            if not candidates:
                break

            r = self.rng.choice(candidates)
            rects.remove(r)
            x, y, w, h = r

            if w >= 2 and h >= 2:
                vertical = (w >= h and self.rng.random() < 0.65) or (self.rng.random() < 0.35)
            elif w >= 2:
                vertical = True
            else:
                vertical = False

            if vertical:
                k = self.rng.randint(1, w - 1)
                r1 = (x, y, k, h)
                r2 = (x + k, y, w - k, h)
            else:
                k = self.rng.randint(1, h - 1)
                r1 = (x, y, w, k)
                r2 = (x, y + k, w, h - k)

            rects.append(r1)
            rects.append(r2)

        self.rects = rects

        # Build owner grid
        self.owner = [-1] * (n * n)
        for idx, (x, y, w, h) in enumerate(self.rects):
            for yy in range(y, y + h):
                for xx in range(x, x + w):
                    self.owner[self.cell_id(xx, yy)] = idx

        # Dots at rectangle centers
        self.dots = []
        for (x, y, w, h) in self.rects:
            self.dots.append((x + w / 2.0, y + h / 2.0))

        self.solution_edges = self.compute_solution_edges()

    def compute_solution_edges(self) -> Set[Tuple[str, int, int]]:
        """Walls between different owners + outer border."""
        n = self.N
        edges: Set[Tuple[str, int, int]] = set()

        # outer border
        for x in range(n):
            edges.add(('h', x, 0))
            edges.add(('h', x, n))
        for y in range(n):
            edges.add(('v', 0, y))
            edges.add(('v', n, y))

        # internal borders between different rectangles
        for y in range(n):
            for x in range(n):
                o = self.owner[self.cell_id(x, y)]
                if x + 1 < n:
                    o2 = self.owner[self.cell_id(x + 1, y)]
                    if o2 != o:
                        edges.add(('v', x + 1, y))
                if y + 1 < n:
                    o2 = self.owner[self.cell_id(x, y + 1)]
                    if o2 != o:
                        edges.add(('h', x, y + 1))
        return edges


# ---------------------------
# Game state
# ---------------------------

@dataclass
class Move:
    edge: Tuple[str, int, int]
    added: bool
    who: str


class GalaxiesGame:
    def __init__(self, n: int = 7, seed: Optional[int] = None):
        self.N = n
        self.rng = random.Random(seed)
        self.new_puzzle()

    @staticmethod
    def border_edges(n: int) -> Set[Tuple[str, int, int]]:
        edges = set()
        for x in range(n):
            edges.add(('h', x, 0))
            edges.add(('h', x, n))
        for y in range(n):
            edges.add(('v', 0, y))
            edges.add(('v', n, y))
        return edges

    def new_puzzle(self):
        self.puzzle = GalaxiesPuzzle(n=self.N, rng=self.rng)
        self.puzzle.generate()
        self.fixed = self.border_edges(self.N)
        self.solution = set(self.puzzle.solution_edges) - set(self.fixed)
        self.reset()

    def reset(self):
        self.edges: Set[Tuple[str, int, int]] = file_edges_copy(self.fixed)
        self.history: List[Move] = []
        self.redo_stack: List[Move] = []
        self.turn = "player"

    def toggle_edge(self, edge: Tuple[str, int, int], who: str) -> bool:
        if edge in self.fixed:
            return False
        if edge in self.edges:
            self.edges.remove(edge)
            self.history.append(Move(edge=edge, added=False, who=who))
        else:
            self.edges.add(edge)
            self.history.append(Move(edge=edge, added=True, who=who))
        self.redo_stack.clear()
        return True

    def undo(self) -> bool:
        if not self.history:
            return False
        mv = self.history.pop()
        if mv.added:
            self.edges.discard(mv.edge)
        else:
            self.edges.add(mv.edge)
        self.redo_stack.append(mv)
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        mv = self.redo_stack.pop()
        if mv.added:
            self.edges.add(mv.edge)
        else:
            self.edges.discard(mv.edge)
        self.history.append(mv)
        return True

    def is_solved(self) -> bool:
        return (self.edges - self.fixed) == self.solution

    def cell_adj_graph(self, extra_block: Optional[Tuple[str, int, int]] = None) -> Dict[int, List[int]]:
        adj: Dict[int, List[int]] = defaultdict(list)
        n = self.N
        blocked = set(self.edges)
        if extra_block is not None:
            blocked.add(extra_block)

        def cid(x: int, y: int) -> int:
            return y * n + x

        for y in range(n):
            for x in range(n):
                u = cid(x, y)
                if x + 1 < n:
                    w = ('v', x + 1, y)
                    if w not in blocked:
                        v = cid(x + 1, y)
                        adj[u].append(v)
                        adj[v].append(u)
                if y + 1 < n:
                    w = ('h', x, y + 1)
                    if w not in blocked:
                        v = cid(x, y + 1)
                        adj[u].append(v)
                        adj[v].append(u)
        return adj

    def computer_move(self) -> Optional[Tuple[str, int, int]]:
        missing = list(self.solution - (self.edges - self.fixed))
        if not missing:
            return None

        def score_edge(e: Tuple[str, int, int]) -> int:
            t, x, y = e
            n = self.N
            if t == 'h':
                if y <= 0 or y >= n:
                    return 0
                a = (x, y - 1)
                b = (x, y)
            else:
                if x <= 0 or x >= n:
                    return 0
                a = (x - 1, y)
                b = (x, y)

            a_id = a[1] * n + a[0]
            b_id = b[1] * n + b[0]

            adj_blocked = self.cell_adj_graph(extra_block=e)
            d = bfs_shortest_path(adj_blocked, a_id, b_id)
            return (n * n + 10) if d is None else d

        scored = [(score_edge(e), e) for e in missing]
        scored_sorted = merge_sort(scored, key=lambda p: p[0], reverse=True)
        best = scored_sorted[0][1]
        self.toggle_edge(best, who="computer")
        return best


def file_edges_copy(s: Set[Tuple[str, int, int]]) -> Set[Tuple[str, int, int]]:
    # tiny helper to keep code readable without using built-in sorting
    return set(s)


# ---------------------------
# Tkinter UI
# ---------------------------

class GalaxiesUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Random Galaxies - Player vs Computer (No built-in sorting)")

        self.game = GalaxiesGame(n=7)

        self.cell = 60
        self.margin = 30
        self.wall_w = 6
        self.grid_w = 1
        self.dot_r = 9
        self.snap_tol = 0.18

        n = self.game.N
        w = self.margin * 2 + self.cell * n
        h = self.margin * 2 + self.cell * n

        self.canvas = tk.Canvas(self, width=w, height=h, bg="#d8d8d8", highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=7, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.on_click)

        self.status = tk.StringVar(value="New random puzzle generated. Your turn.")
        tk.Label(self, textvariable=self.status, anchor="w").grid(row=1, column=0, columnspan=7, sticky="we", padx=10)

        tk.Button(self, text="New Game", command=self.on_new_game).grid(row=2, column=0, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Restart", command=self.on_restart).grid(row=2, column=1, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Undo", command=self.on_undo).grid(row=2, column=2, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Redo", command=self.on_redo).grid(row=2, column=3, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Solve", command=self.on_solve).grid(row=2, column=4, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Hint (Computer Move)", command=self.on_hint).grid(row=2, column=5, padx=5, pady=8, sticky="we")
        tk.Button(self, text="Quit", command=self.destroy).grid(row=2, column=6, padx=5, pady=8, sticky="we")

        self.redraw()

    def gx(self, x: float) -> float:
        return self.margin + x * self.cell

    def gy(self, y: float) -> float:
        return self.margin + y * self.cell

    def redraw(self):
        self.canvas.delete("all")
        n = self.game.N

        for i in range(n + 1):
            x = self.gx(i)
            self.canvas.create_line(x, self.gy(0), x, self.gy(n), width=self.grid_w, fill="#9a9a9a")
            y = self.gy(i)
            self.canvas.create_line(self.gx(0), y, self.gx(n), y, width=self.grid_w, fill="#9a9a9a")

        for (dx, dy) in self.game.puzzle.dots:
            cx = self.gx(dx)
            cy = self.gy(dy)
            self.canvas.create_oval(cx - self.dot_r, cy - self.dot_r, cx + self.dot_r, cy + self.dot_r,
                                    outline="black", width=2, fill="white")

        # stable draw order without built-in sorting
        edges_list = list(self.game.edges)

        def edge_key(e: Tuple[str, int, int]) -> Tuple[int, int, int]:
            t, x, y = e
            tval = 0 if t == 'h' else 1
            return (tval, x, y)

        edges_sorted = merge_sort(edges_list, key=edge_key, reverse=False)

        for (t, x, y) in edges_sorted:
            if t == 'h':
                x0, y0 = self.gx(x), self.gy(y)
                x1, y1 = self.gx(x + 1), self.gy(y)
            else:
                x0, y0 = self.gx(x), self.gy(y)
                x1, y1 = self.gx(x), self.gy(y + 1)
            self.canvas.create_line(x0, y0, x1, y1, width=self.wall_w, fill="black", capstyle=tk.ROUND)

        self.canvas.create_rectangle(self.gx(0), self.gy(0), self.gx(n), self.gy(n),
                                     outline="black", width=8)

        adj = self.game.cell_adj_graph()
        comps = bfs_components(adj, n * n)
        user_edges = len(self.game.edges - self.game.fixed)

        msg = ("Your turn" if self.game.turn == "player" else "Computer's turn")
        msg += f" | Lines placed: {user_edges} | Open regions: {len(comps)}"
        if self.game.is_solved():
            msg = "Solved! 🎉 (Lines match the generated solution.)"
        self.status.set(msg)

    def edge_from_click(self, px: int, py: int) -> Optional[Tuple[str, int, int]]:
        n = self.game.N
        gx = (px - self.margin) / self.cell
        gy = (py - self.margin) / self.cell
        if gx < -0.2 or gy < -0.2 or gx > n + 0.2 or gy > n + 0.2:
            return None

        rx, ry = round(gx), round(gy)
        dx, dy = abs(gx - rx), abs(gy - ry)
        if min(dx, dy) > self.snap_tol:
            return None

        if dx < dy:
            x = int(rx)
            y = int(gy)
            if 0 <= x <= n and 0 <= y < n:
                return ('v', x, y)
        else:
            x = int(gx)
            y = int(ry)
            if 0 <= x < n and 0 <= y <= n:
                return ('h', x, y)
        return None

    def on_click(self, event):
        if self.game.is_solved() or self.game.turn != "player":
            return

        edge = self.edge_from_click(event.x, event.y)
        if edge is None:
            return

        if not self.game.toggle_edge(edge, who="player"):
            return

        self.game.turn = "computer"
        self.redraw()
        self.after(120, self.do_computer_turn)

    def do_computer_turn(self):
        if not self.game.is_solved():
            self.game.computer_move()
        self.game.turn = "player"
        self.redraw()
        if self.game.is_solved():
            messagebox.showinfo("Galaxies", "Solved! 🎉")

    def on_new_game(self):
        self.game.new_puzzle()
        self.redraw()

    def on_restart(self):
        self.game.reset()
        self.redraw()

    def on_solve(self):
        self.game.edges = set(self.game.fixed) | set(self.game.solution)
        self.game.turn = "player"
        self.redraw()
        messagebox.showinfo("Galaxies", "Random puzzle generated and solution drawn.")

    def on_hint(self):
        if self.game.is_solved() or self.game.turn != "player":
            return
        self.game.turn = "computer"
        self.redraw()
        self.after(120, self.do_computer_turn)

    def on_undo(self):
        if self.game.undo():
            self.game.turn = "player"
            self.redraw()

    def on_redo(self):
        if self.game.redo():
            self.game.turn = "player"
            self.redraw()


if __name__ == "__main__":
    GalaxiesUI().mainloop()

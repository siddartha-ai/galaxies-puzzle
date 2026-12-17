"""
Galaxies Puzzle — COMPUTER ONLY (Dynamic Programming)
The computer automatically plays all moves using a DP scoring table.
Press ▶ Start to watch it solve step by step.
"""

import tkinter as tk
from tkinter import messagebox
from collections import deque, defaultdict
from typing import Dict, List, Optional, Set, Tuple
import random


# ── helpers ──────────────────────────────────────────────────────────────────

def merge_sort(arr: List, key=lambda x: x, reverse: bool = False) -> List:
    n = len(arr)
    if n <= 1:
        return arr[:]
    mid   = n // 2
    left  = merge_sort(arr[:mid],  key=key, reverse=reverse)
    right = merge_sort(arr[mid:],  key=key, reverse=reverse)
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = key(left[i]), key(right[j])
        if (a >= b) if reverse else (a <= b):
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def bfs_components(adj: Dict[int, List[int]], total_nodes: int) -> List[List[int]]:
    seen, comps = set(), []
    for s in range(total_nodes):
        if s in seen:
            continue
        q, comp = deque([s]), []
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj.get(u, []):
                if v not in seen:
                    seen.add(v); q.append(v)
        comps.append(comp)
    return comps


Rect = Tuple[int, int, int, int]


# ── puzzle generation ─────────────────────────────────────────────────────────

class GalaxiesPuzzle:
    def __init__(self, n: int = 7, rng: Optional[random.Random] = None):
        self.N   = n
        self.rng = rng or random.Random()
        self.rects:  List[Rect] = []
        self.owner:  List[int]  = [-1] * (n * n)
        self.dots:   List[Tuple[float, float]] = []
        self.solution_edges: Set[Tuple[str, int, int]] = set()

    def cell_id(self, x, y): return y * self.N + x

    def generate(self, target_rects=None):
        n = self.N
        if target_rects is None:
            target_rects = self.rng.randint(9, 14)
        rects: List[Rect] = [(0, 0, n, n)]

        def can_split(r): _, _, w, h = r; return w >= 2 or h >= 2

        tries = 0
        while len(rects) < target_rects and tries < 5000:
            tries += 1
            cands = [r for r in rects if can_split(r)]
            if not cands: break
            r = self.rng.choice(cands); rects.remove(r)
            x, y, w, h = r
            if w >= 2 and h >= 2:
                vertical = (w >= h and self.rng.random() < 0.65) or (self.rng.random() < 0.35)
            elif w >= 2: vertical = True
            else:        vertical = False
            if vertical:
                k = self.rng.randint(1, w - 1)
                rects += [(x, y, k, h), (x+k, y, w-k, h)]
            else:
                k = self.rng.randint(1, h - 1)
                rects += [(x, y, w, k), (x, y+k, w, h-k)]
        self.rects = rects
        self.owner = [-1] * (n * n)
        for idx, (x, y, w, h) in enumerate(self.rects):
            for yy in range(y, y+h):
                for xx in range(x, x+w):
                    self.owner[self.cell_id(xx, yy)] = idx
        self.dots = [(x + w/2.0, y + h/2.0) for (x, y, w, h) in self.rects]
        self.solution_edges = self._compute_solution_edges()

    def _compute_solution_edges(self):
        n, edges = self.N, set()
        for x in range(n):
            edges.add(('h', x, 0)); edges.add(('h', x, n))
        for y in range(n):
            edges.add(('v', 0, y)); edges.add(('v', n, y))
        for y in range(n):
            for x in range(n):
                o = self.owner[self.cell_id(x, y)]
                if x+1 < n and self.owner[self.cell_id(x+1, y)] != o:
                    edges.add(('v', x+1, y))
                if y+1 < n and self.owner[self.cell_id(x, y+1)] != o:
                    edges.add(('h', x, y+1))
        return edges


# ── game logic ────────────────────────────────────────────────────────────────

class GalaxiesGame:
    def __init__(self, n: int = 7, seed: Optional[int] = None):
        self.N   = n
        self.rng = random.Random(seed)
        self.new_puzzle()

    @staticmethod
    def border_edges(n):
        edges = set()
        for x in range(n):
            edges.add(('h', x, 0)); edges.add(('h', x, n))
        for y in range(n):
            edges.add(('v', 0, y)); edges.add(('v', n, y))
        return edges

    def new_puzzle(self):
        self.puzzle   = GalaxiesPuzzle(n=self.N, rng=self.rng)
        self.puzzle.generate()
        self.fixed    = self.border_edges(self.N)
        self.solution = set(self.puzzle.solution_edges) - self.fixed
        self.reset()

    def reset(self):
        self.edges: Set[Tuple[str, int, int]] = set(self.fixed)

    def is_solved(self):
        return (self.edges - self.fixed) == self.solution

    def edge_hits_dot(self, edge):
        t, x, y = edge
        eps = 1e-9
        for dx, dy in self.puzzle.dots:
            if t == 'h':
                if abs(dy - y) < eps and (x-eps) <= dx <= (x+1+eps):
                    return True
            else:
                if abs(dx - x) < eps and (y-eps) <= dy <= (y+1+eps):
                    return True
        return False

    def cell_adj_graph(self):
        adj, n = defaultdict(list), self.N
        blocked = set(self.edges)
        def cid(x, y): return y*n + x
        for y in range(n):
            for x in range(n):
                u = cid(x, y)
                if x+1 < n and ('v', x+1, y) not in blocked:
                    v = cid(x+1, y); adj[u].append(v); adj[v].append(u)
                if y+1 < n and ('h', x, y+1) not in blocked:
                    v = cid(x, y+1); adj[u].append(v); adj[v].append(u)
        return adj

    # ── DP helpers ────────────────────────────────────────────────────────────

    def _galaxy_for_edge(self, edge) -> Optional[int]:
        t, x, y = edge
        cells = [(x, y-1), (x, y)] if t == 'h' else [(x-1, y), (x, y)]
        for cx, cy in cells:
            if 0 <= cx < self.N and 0 <= cy < self.N:
                gid = self.puzzle.owner[cy * self.N + cx]
                if gid >= 0:
                    return gid
        return None

    def _build_dp_table(self) -> Dict[int, int]:
        """
        DP sub-problem: dp[g] = number of solution edges for galaxy g
        already placed. Computed once per turn and reused for all candidates.
        """
        dp: Dict[int, int] = defaultdict(int)
        for e in self.solution:
            if e in self.edges:
                gid = self._galaxy_for_edge(e)
                if gid is not None:
                    dp[gid] += 1
        return dp

    def _edge_neighbours(self, edge) -> List[Tuple[str, int, int]]:
        t, x, y = edge
        endpoints = {(x, y),
                     (x + (1 if t == 'h' else 0),
                      y + (1 if t == 'v' else 0))}
        neighbours = []
        for e2 in self.solution:
            t2, x2, y2 = e2
            ep2 = {(x2, y2),
                   (x2 + (1 if t2 == 'h' else 0),
                    y2 + (1 if t2 == 'v' else 0))}
            if endpoints & ep2:
                neighbours.append(e2)
        return neighbours

    # ── DYNAMIC PROGRAMMING computer move ────────────────────────────────────

    def computer_move(self) -> Optional[Tuple[str, int, int]]:
        """
        Build DP table once, score every remaining edge, pick the best.
        score(e) = dp[galaxy(e)]
                 + 2 * placed_neighbours
                 + almost_complete_bonus
        """
        remaining = list(self.solution - self.edges)
        if not remaining:
            return None

        dp = self._build_dp_table()

        total: Dict[int, int] = defaultdict(int)
        for e in self.solution:
            gid = self._galaxy_for_edge(e)
            if gid is not None:
                total[gid] += 1

        def score(e):
            gid = self._galaxy_for_edge(e)
            if gid is None:
                return (0, 0, 0)
            placed    = dp[gid]
            tot       = total[gid]
            adj_bonus = sum(1 for nb in self._edge_neighbours(e) if nb in self.edges)
            almost    = 1 if (tot > 0 and placed == tot - 1) else 0
            return (placed + 2 * adj_bonus + almost, placed, adj_bonus)

        best = merge_sort(remaining, key=score, reverse=True)[0]
        self.edges.add(best)
        return best


# ── UI ────────────────────────────────────────────────────────────────────────

class GalaxiesUI(tk.Tk):
    STEP_MS = 280

    def __init__(self):
        super().__init__()
        self.title("Galaxies — Computer Only  •  DYNAMIC PROGRAMMING")
        self.game    = GalaxiesGame(n=7)
        self.running = False
        self._job    = None

        self.cell     = 60
        self.margin   = 30
        self.wall_w   = 6
        self.grid_w   = 1
        self.dot_r    = 9

        n    = self.game.N
        size = self.margin * 2 + self.cell * n

        self.canvas = tk.Canvas(self, width=size, height=size,
                                bg="#d8d8d8", highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=5, padx=10, pady=10)

        self.status = tk.StringVar(value="Press  ▶ Start  to watch the computer solve.")
        tk.Label(self, textvariable=self.status, anchor="w",
                 font=("Helvetica", 11)).grid(
            row=1, column=0, columnspan=5, sticky="we", padx=10)

        self.btn_start = tk.Button(self, text="▶ Start",   command=self.on_start,   width=12)
        self.btn_pause = tk.Button(self, text="⏸ Pause",   command=self.on_pause,   width=12, state="disabled")
        self.btn_start.grid(row=2, column=0, padx=5, pady=8)
        self.btn_pause.grid(row=2, column=1, padx=5, pady=8)
        tk.Button(self, text="⟳ New Game", command=self.on_new,     width=12).grid(row=2, column=2, padx=5, pady=8)
        tk.Button(self, text="↺ Restart",  command=self.on_restart,  width=12).grid(row=2, column=3, padx=5, pady=8)
        tk.Button(self, text="✕ Quit",     command=self.destroy,     width=12).grid(row=2, column=4, padx=5, pady=8)

        self.redraw()

    def gx(self, x): return self.margin + x * self.cell
    def gy(self, y): return self.margin + y * self.cell

    def redraw(self):
        self.canvas.delete("all")
        n = self.game.N

        for i in range(n+1):
            self.canvas.create_line(self.gx(i), self.gy(0), self.gx(i), self.gy(n),
                                    width=self.grid_w, fill="#9a9a9a")
            self.canvas.create_line(self.gx(0), self.gy(i), self.gx(n), self.gy(i),
                                    width=self.grid_w, fill="#9a9a9a")

        for (t, x, y) in merge_sort(list(self.game.edges),
                                     key=lambda e: (0 if e[0]=='h' else 1, e[1], e[2])):
            color = "#1a1a1a"
            if t == 'h':
                self.canvas.create_line(self.gx(x), self.gy(y), self.gx(x+1), self.gy(y),
                                        width=self.wall_w, fill=color, capstyle=tk.ROUND)
            else:
                self.canvas.create_line(self.gx(x), self.gy(y), self.gx(x), self.gy(y+1),
                                        width=self.wall_w, fill=color, capstyle=tk.ROUND)

        for (dx, dy) in self.game.puzzle.dots:
            cx, cy = self.gx(dx), self.gy(dy)
            self.canvas.create_oval(cx-self.dot_r, cy-self.dot_r,
                                    cx+self.dot_r, cy+self.dot_r,
                                    outline="black", width=2, fill="white")

        self.canvas.create_rectangle(self.gx(0), self.gy(0), self.gx(n), self.gy(n),
                                     outline="black", width=8)

        placed = len(self.game.edges - self.game.fixed)
        total  = len(self.game.solution)
        comps  = bfs_components(self.game.cell_adj_graph(), n*n)

        if self.game.is_solved():
            msg = "✅  Solved!  DP finished the puzzle."
        elif self.running:
            msg = f"🤖  DP scoring…  Edges: {placed}/{total}  |  Regions: {len(comps)}"
        else:
            msg = f"⏸  Paused  |  Edges: {placed}/{total}  |  Regions: {len(comps)}"
        self.status.set(msg)

    def _step(self):
        if not self.running:
            return
        if self.game.is_solved():
            self.running = False
            self.btn_start.config(state="disabled")
            self.btn_pause.config(state="disabled")
            self.redraw()
            messagebox.showinfo("Galaxies – Dynamic Programming", "✅  Computer solved the puzzle!")
            return
        self.game.computer_move()
        self.redraw()
        self._job = self.after(self.STEP_MS, self._step)

    def on_start(self):
        if self.game.is_solved(): return
        self.running = True
        self.btn_start.config(state="disabled", text="▶ Start")
        self.btn_pause.config(state="normal")
        self._step()

    def on_pause(self):
        self.running = False
        if self._job: self.after_cancel(self._job); self._job = None
        self.btn_start.config(state="normal", text="▶ Resume")
        self.btn_pause.config(state="disabled")
        self.redraw()

    def on_new(self):
        self.running = False
        if self._job: self.after_cancel(self._job); self._job = None
        self.game.new_puzzle()
        self.btn_start.config(state="normal", text="▶ Start")
        self.btn_pause.config(state="disabled")
        self.redraw()

    def on_restart(self):
        self.running = False
        if self._job: self.after_cancel(self._job); self._job = None
        self.game.reset()
        self.btn_start.config(state="normal", text="▶ Start")
        self.btn_pause.config(state="disabled")
        self.redraw()


if __name__ == "__main__":
    GalaxiesUI().mainloop()

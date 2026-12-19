"""Route-level navigation on a hand-made building graph (spec §5.2 MVP).

Nodes: entrances, corridor junctions, stairs, elevators, rooms — in a local metric
frame (metres) defined when the floor is mapped. The pose comes from ARKit VIO
(or any device pose) after the user sets the start node (QR marker / manual).

This module never looks at camera pixels: "floor is visible" ≠ "on the right route".
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Node:
    id: str
    x: float
    y: float
    floor: int = 1
    kind: str = "junction"  # entrance / junction / stairs / elevator / room / door
    name: str = ""


@dataclass
class RouteGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    adj: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "RouteGraph":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        g = cls()
        for n in d["nodes"]:
            g.nodes[n["id"]] = Node(**n)
            g.adj.setdefault(n["id"], {})
        for e in d["edges"]:
            a, b = e["from"], e["to"]
            w = e.get("cost") or math.dist((g.nodes[a].x, g.nodes[a].y), (g.nodes[b].x, g.nodes[b].y))
            g.adj[a][b] = w
            if not e.get("oneway"):
                g.adj[b][a] = w
        return g

    def shortest_path(self, src: str, dst: str, avoid_stairs: bool = False) -> list[str]:
        dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                break
            if d > dist.get(u, math.inf):
                continue
            for v, w in self.adj[u].items():
                if avoid_stairs and self.nodes[v].kind == "stairs" and v != dst:
                    continue
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            return []
        path, u = [dst], dst
        while u != src:
            u = prev[u]
            path.append(u)
        return path[::-1]


@dataclass
class RouteTrackerConfig:
    waypoint_radius_m: float = 1.5
    corridor_halfwidth_m: float = 2.0
    heading_tol_deg: float = 35.0


class RouteTracker:
    def __init__(self, graph: RouteGraph, route: list[str], cfg: RouteTrackerConfig | None = None):
        self.g, self.route, self.cfg = graph, route, cfg or RouteTrackerConfig()
        self.idx = 1 if len(route) > 1 else 0

    @property
    def next_node(self) -> Optional[Node]:
        return self.g.nodes[self.route[self.idx]] if self.idx < len(self.route) else None

    def update(self, x: float, y: float, heading_rad: float, tracking_ok: bool) -> dict:
        """heading_rad: yaw in the map frame (0 = +x, CCW positive)."""
        if not tracking_ok:
            return {"status": None, "localization_ok": False}
        nxt = self.next_node
        if nxt is None:
            return {"status": "ARRIVED", "localization_ok": True}
        if math.dist((x, y), (nxt.x, nxt.y)) <= self.cfg.waypoint_radius_m:
            self.idx += 1
            return {"status": "WAYPOINT", "localization_ok": True, "reached": nxt.id}

        prev = self.g.nodes[self.route[self.idx - 1]]
        # cross-track distance from the current segment
        sx, sy = nxt.x - prev.x, nxt.y - prev.y
        seg_len = math.hypot(sx, sy) or 1e-6
        cross = ((x - prev.x) * sy - (y - prev.y) * sx) / seg_len  # + = right of segment
        bearing = math.atan2(nxt.y - y, nxt.x - x)
        err = math.degrees((bearing - heading_rad + math.pi) % (2 * math.pi) - math.pi)  # + = target left

        status = "ON_ROUTE"
        if abs(cross) > self.cfg.corridor_halfwidth_m or abs(err) > self.cfg.heading_tol_deg:
            status = "OFF_LEFT" if err > 0 else "OFF_RIGHT"  # instruction: turn toward target
        return {"status": status, "localization_ok": True, "cross_track_m": round(cross, 2),
                "heading_error_deg": round(err, 1), "next": nxt.id,
                "dist_to_next_m": round(math.dist((x, y), (nxt.x, nxt.y)), 2)}

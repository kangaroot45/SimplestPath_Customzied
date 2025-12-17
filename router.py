#!/usr/bin/env python3
"""
Route finding implementation with multiple algorithms.

Implements four routing algorithms:
- Dijkstra's Algorithm
- A* Algorithm  
- Simplest Path Algorithm (Default)
- Simplest Path Algorithm (Customized)

Based on router_specification.md requirements.
"""

import heapq
import math
import time
import psycopg2
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
import os

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

@dataclass
class RouteMetrics:
    """Metrics for route evaluation"""
    geometric_cost: float  # Total distance
    intersections_count: int  # Number of intersections
    cumulative_directional_affinity: float
    cumulative_angular_confusion: float
    runtime_ms: float  # Computational time

@dataclass
class Edge:
    """Road network edge representation"""
    id: int
    source: int
    target: int
    length: float
    cost: float

@dataclass
class Node:
    """Road network node representation"""
    id: int
    degree: int
    intersection_type: str
    lat: float = 0.0
    lng: float = 0.0

class Graph:
    """Graph representation for routing algorithms"""
    
    def __init__(self):
        self.edges: Dict[int, Edge] = {}
        self.nodes: Dict[int, Node] = {}
        self.adjacency: Dict[int, List[int]] = {}  # node_id -> list of edge_ids
        self.segment_angles: Dict[Tuple[int, int, int], float] = {}  # (node_id, entering_id, exiting_id) -> angle
        self.directional_affinities: Dict[Tuple[int, int, int], float] = {}  # (node_id, entering_id, exiting_id) -> directional_affinity  
        self.angular_confusions: Dict[Tuple[int, int, int], float] = {}  # (node_id, entering_id, exiting_id) -> angular_confusion
        self.cognitive_scores: Dict[Tuple[int, int, int], float] = {}  # (node_id, entering_id, exiting_id) -> cognitive_score
        self.default_costs: Dict[Tuple[int, int, int], float] = {}  # (node_id, entering_id, exiting_id) -> default_cost
        self.angular_similarities: Dict[Tuple[int, int, int], float] = {}  # (node_id, edge_i, edge_j) -> angular_similarity b_ij
        
        # GPU mode flag
        self.gpu_mode = False
        
        # Lazy loading mode and cache
        self.lazy_loading = False
        self.db_conn = None
        self.db_cur = None
        self.transition_cache: Dict[int, bool] = {}  # node_id -> loaded flag
        self.cache_hits = 0
        self.cache_misses = 0
        
    def add_edge(self, edge: Edge):
        """Add edge to graph"""
        self.edges[edge.id] = edge
        
        # Add to adjacency lists
        if edge.source not in self.adjacency:
            self.adjacency[edge.source] = []
        if edge.target not in self.adjacency:
            self.adjacency[edge.target] = []
            
        self.adjacency[edge.source].append(edge.id)
        if edge.source != edge.target:  # Avoid duplicates for self-loops
            self.adjacency[edge.target].append(edge.id)
    
    def add_node(self, node: Node):
        """Add node to graph"""
        self.nodes[node.id] = node
    
    def add_segment_angle(self, node_id: int, entering_id: int, exiting_id: int, angle_normalized: float, 
                         directional_affinity: float = None, angular_confusion: float = None, 
                         cognitive_score: float = None, default_cost: float = None, angular_similarity: float = None):
        """Add directional transition angle and cognitive information"""
        # Store as directional transition (entering -> exiting)
        key = (node_id, entering_id, exiting_id)
        self.segment_angles[key] = angle_normalized
        if directional_affinity is not None:
            self.directional_affinities[key] = directional_affinity
        if angular_confusion is not None:
            self.angular_confusions[key] = angular_confusion
        if cognitive_score is not None:
            self.cognitive_scores[key] = cognitive_score
        if default_cost is not None:
            self.default_costs[key] = default_cost
        if angular_similarity is not None:
            self.angular_similarities[key] = angular_similarity
    
    def get_neighbors(self, node_id: int) -> List[Tuple[int, Edge]]:
        """Get neighboring nodes and connecting edges"""
        neighbors = []
        if node_id in self.adjacency:
            for edge_id in self.adjacency[node_id]:
                edge = self.edges[edge_id]
                neighbor_id = edge.target if edge.source == node_id else edge.source
                neighbors.append((neighbor_id, edge))
        return neighbors
    
    def get_segment_angle(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get normalized angle for directional transition (entering -> exiting)"""
        return self.segment_angles.get((node_id, entering_id, exiting_id))
    
    def get_directional_affinity(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get pre-calculated directional affinity for transition (entering -> exiting)"""
        return self.directional_affinities.get((node_id, entering_id, exiting_id))
    
    def get_angular_confusion(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get pre-calculated angular confusion for transition (entering -> exiting)"""
        return self.angular_confusions.get((node_id, entering_id, exiting_id))
    
    def get_cognitive_score(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get pre-calculated cognitive score for transition (entering -> exiting)"""
        return self.cognitive_scores.get((node_id, entering_id, exiting_id))
    
    def get_default_cost(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get pre-calculated default algorithm cost for transition (entering -> exiting)"""
        return self.default_costs.get((node_id, entering_id, exiting_id))
    
    def get_angular_similarity(self, node_id: int, edge_i: int, edge_j: int) -> Optional[float]:
        """Get pre-calculated angular similarity b_ij between any two edges at a node"""
        return self.angular_similarities.get((node_id, edge_i, edge_j))
    
    def enable_lazy_loading(self, db_conn, db_cur):
        """Enable lazy loading mode with database connection"""
        self.lazy_loading = True
        self.db_conn = db_conn
        self.db_cur = db_cur
        self.transition_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def load_node_transitions(self, node_id: int):
        """Load all transitions for a specific node from database"""
        if not self.lazy_loading or not self.db_cur:
            return
        
        # Check if already loaded
        if node_id in self.transition_cache:
            self.cache_hits += 1
            return
        
        self.cache_misses += 1
        
        # Batch load: get neighbors and load their transitions too
        # This improves cache locality for routing algorithms
        neighbors = set([node_id])
        if node_id in self.adjacency:
            for edge_id in self.adjacency[node_id][:5]:  # Limit to 5 neighbors to avoid huge queries
                edge = self.edges.get(edge_id)
                if edge:
                    neighbor_id = edge.target if edge.source == node_id else edge.source
                    if neighbor_id not in self.transition_cache:
                        neighbors.add(neighbor_id)
        
        # Load transitions for this node and nearby neighbors
        neighbor_list = list(neighbors)
        self.db_cur.execute("""
            SELECT node_id, entering_id, exiting_id, angle_normalized,
                   directional_affinity, angular_confusion, cognitive_score, default_cost
            FROM segment_angles
            WHERE node_id = ANY(%s) AND directional_affinity IS NOT NULL
        """, (neighbor_list,))
        
        for row in self.db_cur.fetchall():
            node_id_row, entering_id, exiting_id, angle_norm, dir_aff, ang_conf, cog_score, def_cost = row
            key = (node_id_row, entering_id, exiting_id)
            
            self.segment_angles[key] = angle_norm
            if dir_aff is not None:
                self.directional_affinities[key] = dir_aff
            if ang_conf is not None:
                self.angular_confusions[key] = ang_conf
            if cog_score is not None:
                self.cognitive_scores[key] = cog_score
            if def_cost is not None:
                self.default_costs[key] = def_cost
        
        # Mark all loaded nodes as cached
        for n_id in neighbors:
            self.transition_cache[n_id] = True
    
    def get_cognitive_score_lazy(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get cognitive score with lazy loading"""
        if self.lazy_loading:
            self.load_node_transitions(node_id)
        return self.cognitive_scores.get((node_id, entering_id, exiting_id))
    
    def get_default_cost_lazy(self, node_id: int, entering_id: int, exiting_id: int) -> Optional[float]:
        """Get default cost with lazy loading"""
        if self.lazy_loading:
            self.load_node_transitions(node_id)
        return self.default_costs.get((node_id, entering_id, exiting_id))
    
    def calculate_angular_confusion(self, node_id: int, entering_id: int, exiting_id: int) -> float:
        """Calculate angular confusion by summing similarities of alternatives to exiting edge
        
        Args:
            node_id: The intersection node
            entering_id: The entering edge (i)  
            exiting_id: The exiting edge (j)
            
        Returns:
            Angular confusion value using formula: sum(e^(-beta * |angle_j_k|^kappa))
            where angle_j_k is calculated from existing i->j and i->k transitions
        """
        import math
        
        # Get the main transition angle i->j
        angle_i_j = self.get_segment_angle(node_id, entering_id, exiting_id)
        if angle_i_j is None:
            return 0.0
        
        confusion_sum = 0.0
        alternative_count = 0
        if node_id in self.adjacency:
            for alt_edge_id in self.adjacency[node_id]:
                if alt_edge_id != entering_id and alt_edge_id != exiting_id:  # Exclude entering and exiting edges
                    # Get angle i->k for alternative edge k
                    angle_i_k = self.get_segment_angle(node_id, entering_id, alt_edge_id)
                    if angle_i_k is not None:
                        # Calculate angle j->k using the user's formula for normalized angles
                        angle_diff = abs(angle_i_j - angle_i_k)
                        if angle_diff <= 1.0:
                            angle_j_k_normalized = angle_diff
                        else:
                            angle_j_k_normalized = 2.0 - angle_diff
                        
                        # Ensure we have a positive value and use math.pow for safety
                        angle_magnitude = abs(angle_j_k_normalized)
                        # Sum of exponentials: sum(e^(-beta * |angle_j_k|^kappa))
                        confusion_sum += math.exp(-self.beta * math.pow(angle_magnitude, self.kappa))
                        alternative_count += 1
        
        # Return the sum directly (sum of exponentials, not exponential of sum)
        return confusion_sum if alternative_count > 0 else 0.0

class Router:
    """Main routing class implementing multiple algorithms"""
    
    def __init__(self, kappa: float = 1.0, alpha: float = 1.0, beta: float = 1.0, 
                 C: float = 1.0, a: float = 1.0, b: float = 1.0, verbose: bool = True,
                 lazy_loading: bool = False, force_cpu: bool = False):
        """
        Initialize router with customizable parameters.
        
        Args:
            kappa: Directional deviation exponent
            alpha: Directional affinity decay rate
            beta: Angular confusion decay rate  
            C: Base transition cost
            a: Directional affinity weight
            b: Angular confusion weight
            verbose: Enable debug output
        """
        self.graph = Graph()
        self.verbose = verbose
        self.lazy_loading = lazy_loading
        self.force_cpu = force_cpu
        
        # Algorithm parameters as class variables
        self.kappa = kappa
        self.alpha = alpha
        self.beta = beta
        self.C = C
        self.a = a
        self.b = b
        
        # Load graph with timing
        if verbose:
            import time
            init_start_time = time.time()
        
        self._load_graph_from_db()
        
        if verbose:
            init_total_time = time.time() - init_start_time
            print(f"L Router initialization completed in {init_total_time:.3f}s")
    
    def _load_graph_from_db(self):
        """Load graph data from PostgreSQL database"""
        if self.verbose:
            print("=> Loading graph from database...")
        
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        try:
            # Load nodes with coordinates
            cur.execute("""
                SELECT node_id, degree, intersection_type, 
                       ST_Y(geom) as lat, ST_X(geom) as lng
                FROM node_features
                WHERE geom IS NOT NULL
            """)
            
            for node_id, degree, intersection_type, lat, lng in cur.fetchall():
                node = Node(
                    id=node_id,
                    degree=degree or 0,
                    intersection_type=intersection_type or 'unknown',
                    lat=lat or 0.0,
                    lng=lng or 0.0
                )
                self.graph.add_node(node)
            
            # Load edges
            cur.execute("""
                SELECT id, source, target, length_m, cost
                FROM road_network
                WHERE source IS NOT NULL AND target IS NOT NULL
            """)
            
            for edge_id, source, target, length, cost in cur.fetchall():
                edge = Edge(
                    id=edge_id,
                    source=source,
                    target=target,
                    length=length or 0.0,
                    cost=cost or length or 0.0
                )
                self.graph.add_edge(edge)
            
            # Check if we have the angular_confusion column (updated schema)
            cur.execute("""
                SELECT column_name FROM information_schema.columns 
                WHERE table_name='segment_angles' AND column_name='angular_confusion'
            """)
            has_angular_confusion = cur.fetchone() is not None
            
            # Load segment angles - choose efficient loading strategy
            angles_start_time = time.time()
            
            # Check if we have pre-calculated values
            cur.execute("SELECT COUNT(*) FROM segment_angles WHERE directional_affinity IS NOT NULL LIMIT 1")
            has_precalc_values = cur.fetchone()[0] > 0
            
            if has_precalc_values and has_angular_confusion and not self.force_cpu:
                if self.lazy_loading:
                    # Lazy loading mode: Don't load all transitions, just enable lazy loading
                    self.graph.gpu_mode = True
                    self.graph.enable_lazy_loading(conn, cur)
                    query_time = time.time() - angles_start_time
                    if self.verbose:
                        print(f"L Lazy loading mode: Ready to load transitions on-demand ({query_time:.2f}s)")
                else:
                    # Load all pre-calculated directional affinity and angular confusion
                    self.graph.gpu_mode = True
                    cur.execute("""
                        SELECT node_id, entering_id, exiting_id, angle_normalized, 
                               directional_affinity, angular_confusion, cognitive_score, default_cost
                        FROM segment_angles
                        WHERE directional_affinity IS NOT NULL AND angular_confusion IS NOT NULL
                    """)
                    
                    segment_data = cur.fetchall()
                    for node_id, entering_id, exiting_id, angle_norm, dir_aff, ang_conf, cog_score, def_cost in segment_data:
                        self.graph.add_segment_angle(node_id, entering_id, exiting_id, angle_norm, 
                                                   dir_aff, ang_conf, cog_score, def_cost)
                    
                    query_time = time.time() - angles_start_time
                    if self.verbose:
                        print(f"L GPU mode: Loaded {len(segment_data):,} transitions with pre-calculated values ({query_time:.2f}s)")
            else:
                # CPU mode: Load only basic angles for on-the-fly calculation
                cur.execute("""
                    SELECT node_id, entering_id, exiting_id, angle_normalized
                    FROM segment_angles
                """)
                
                segment_data = cur.fetchall()
                for node_id, entering_id, exiting_id, angle_norm in segment_data:
                    self.graph.add_segment_angle(node_id, entering_id, exiting_id, angle_norm)
                
                query_time = time.time() - angles_start_time
                if self.verbose:
                    print(f"L CPU mode: Loaded {len(segment_data):,} transitions for on-the-fly calculation ({query_time:.2f}s)")
            
            if self.verbose:
                print(f"L Loaded {len(self.graph.nodes):,} nodes, {len(self.graph.edges):,} edges, {len(self.graph.segment_angles):,} directional transitions")
            
        except Exception as e:
            if self.verbose:
                print(f"L Error loading graph: {e}")
            raise
        finally:
            if not self.lazy_loading:
                # Only close connection if not using lazy loading
                cur.close()
                conn.close()
            # For lazy loading, keep connection open for on-demand queries
    
    def heuristic_distance(self, node1: int, node2: int) -> float:
        """Haversine distance heuristic for A* using geographic coordinates"""
        node1_obj = self.graph.nodes.get(node1)
        node2_obj = self.graph.nodes.get(node2)
        
        if not node1_obj or not node2_obj:
            return 0.0
        
        # Haversine formula for great circle distance
        lat1, lng1 = math.radians(node1_obj.lat), math.radians(node1_obj.lng)
        lat2, lng2 = math.radians(node2_obj.lat), math.radians(node2_obj.lng)
        
        dlat = lat2 - lat1
        dlng = lng2 - lng1
        
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng/2)**2
        c = 2 * math.asin(math.sqrt(a))
        
        # Earth radius in meters
        return 6371000 * c
    
    def dijkstra(self, start_node: int, end_node: int) -> Tuple[List[int], List[int], RouteMetrics]:
        """Dijkstra's shortest path algorithm"""
        start_time = time.time()
        
        # Priority queue: (cost, current_node, node_path, edge_path)  
        pq = [(0.0, start_node, [start_node], [])]
        visited = set()
        distances = {start_node: 0.0}
        
        while pq:
            current_cost, current_node, node_path, edge_path = heapq.heappop(pq)
            
            if current_node in visited:
                continue
                
            visited.add(current_node)
            
            if current_node == end_node:
                runtime = (time.time() - start_time) * 1000
                metrics = self._calculate_metrics(node_path, runtime)
                return node_path, edge_path, metrics
            
            for neighbor_id, edge in self.graph.get_neighbors(current_node):
                if neighbor_id not in visited:
                    new_cost = current_cost + edge.cost
                    
                    if neighbor_id not in distances or new_cost < distances[neighbor_id]:
                        distances[neighbor_id] = new_cost
                        new_node_path = node_path + [neighbor_id]
                        new_edge_path = edge_path + [edge.id]
                        heapq.heappush(pq, (new_cost, neighbor_id, new_node_path, new_edge_path))
        
        # No path found
        runtime = (time.time() - start_time) * 1000
        return [], [], RouteMetrics(0, 0, 0, 0, runtime)
    
    def a_star(self, start_node: int, end_node: int) -> Tuple[List[int], List[int], RouteMetrics]:
        """A* pathfinding algorithm"""
        start_time = time.time()
        
        # Priority queue: (f_score, current_node, g_score, node_path, edge_path)
        pq = [(0.0, start_node, 0.0, [start_node], [])]
        visited = set()
        g_scores = {start_node: 0.0}
        
        while pq:
            f_score, current_node, g_score, node_path, edge_path = heapq.heappop(pq)
            
            if current_node in visited:
                continue
                
            visited.add(current_node)
            
            if current_node == end_node:
                runtime = (time.time() - start_time) * 1000
                metrics = self._calculate_metrics(node_path, runtime)
                return node_path, edge_path, metrics
            
            for neighbor_id, edge in self.graph.get_neighbors(current_node):
                if neighbor_id not in visited:
                    tentative_g = g_score + edge.cost
                    
                    if neighbor_id not in g_scores or tentative_g < g_scores[neighbor_id]:
                        g_scores[neighbor_id] = tentative_g
                        h_score = self.heuristic_distance(neighbor_id, end_node)
                        f_score = tentative_g + h_score
                        new_node_path = node_path + [neighbor_id]
                        new_edge_path = edge_path + [edge.id]
                        heapq.heappush(pq, (f_score, neighbor_id, tentative_g, new_node_path, new_edge_path))
        
        # No path found
        runtime = (time.time() - start_time) * 1000
        return [], [], RouteMetrics(0, 0, 0, 0, runtime)
    
    def simplest_path_default(self, start_node: int, end_node: int) -> Tuple[List[int], List[int], RouteMetrics]:
        """Default simplest path algorithm with fixed costs"""
        start_time = time.time()
        
        # Edge transition costs based on specification
        def get_transition_cost(from_edge: Optional[int], to_edge: int, via_node: int) -> float:
            if from_edge is None:  # Starting edge
                return 1.0
            
            # Get pre-calculated default cost from database (with lazy loading)
            default_cost = self.graph.get_default_cost_lazy(via_node, from_edge, to_edge)
            if default_cost is not None:
                # Use pre-calculated cost directly - fastest!
                return default_cost
            
            # Fallback: calculate on-the-fly using default algorithm logic
            # This happens when using force_cpu mode or when pre-calculated values are missing
            angle = self.graph.get_segment_angle(via_node, from_edge, to_edge)
            if angle is None:
                return 5.0
            
            node = self.graph.nodes.get(via_node)
            degree = node.degree if node else 4
            
            # Convert normalized angle (-1 to 1) to actual angle (0 to π)
            actual_angle = abs(angle) * math.pi
            
            if actual_angle < math.pi / 6:  # < 30°, straight
                return 1.0
            elif degree == 2:  # Not at intersection
                return 4.0
            elif degree == 3:  # T-junction
                return 6.0
            else:  # Other junction
                return 5.0 + degree
        
        # Modified Dijkstra on edge transitions
        # State: (cost, current_node, previous_edge, node_path, edge_path)
        pq = [(0.0, start_node, None, [start_node], [])]
        visited = set()  # (node, prev_edge)
        
        while pq:
            current_cost, current_node, prev_edge, node_path, edge_path = heapq.heappop(pq)
            
            state = (current_node, prev_edge)
            if state in visited:
                continue
                
            visited.add(state)
            
            if current_node == end_node:
                runtime = (time.time() - start_time) * 1000
                metrics = self._calculate_metrics(node_path, runtime)
                return node_path, edge_path, metrics
            
            for neighbor_id, edge in self.graph.get_neighbors(current_node):
                new_state = (neighbor_id, edge.id)
                if new_state not in visited:
                    transition_cost = get_transition_cost(prev_edge, edge.id, current_node)
                    new_cost = current_cost + transition_cost
                    new_node_path = node_path + [neighbor_id]
                    new_edge_path = edge_path + [edge.id]
                    heapq.heappush(pq, (new_cost, neighbor_id, edge.id, new_node_path, new_edge_path))
        
        # No path found
        runtime = (time.time() - start_time) * 1000
        return [], [], RouteMetrics(0, 0, 0, 0, runtime)
    
    def simplest_path_customized(self, start_node: int, end_node: int) -> Tuple[List[int], List[int], RouteMetrics]:
        """Customized simplest path algorithm with parameterized costs"""
        start_time = time.time()
        
        def get_customized_cost(from_edge: Optional[int], to_edge: int, via_node: int) -> float:
            if from_edge is None:  # Starting edge
                return self.C
            
            # First try to get pre-calculated cognitive score directly (with lazy loading)
            cognitive_score = self.graph.get_cognitive_score_lazy(via_node, from_edge, to_edge)
            if cognitive_score is not None:
                # Use pre-calculated cognitive score directly - fastest!
                return cognitive_score
            
            # If no cognitive score, calculate on-the-fly
            # This happens when using force_cpu mode or when pre-calculated values are missing
            angle_normalized = self.graph.get_segment_angle(via_node, from_edge, to_edge)
            if angle_normalized is None:
                return self.C
            
            # Calculate directional affinity: A_ij = e^(-α * |angle_normalized|^κ)
            # CORRECTED FORMULA (original was backwards):
            # - Straight paths (angle≈0) should have HIGH affinity (≈1.0) = easier to navigate
            # - Sharp turns (angle≈±1) should have LOW affinity (≈0) = harder to navigate
            # 
            # angle_normalized ranges from -1 (180° right) to +1 (180° left), with 0 = straight
            turn_magnitude = abs(angle_normalized)  # 0 for straight, 1 for U-turn
            D_ij = math.pow(turn_magnitude, self.kappa)
            A_ij = math.exp(-self.alpha * D_ij)
            # Result: straight (turn=0) → A_ij≈1.0, U-turn (turn=1) → A_ij≈e^(-α)
            
            # Calculate angular confusion: sum(e^(-β * |angle_j_k|^κ)) for alternatives
            angular_confusion = 0.0
            if via_node in self.graph.adjacency:
                for alt_edge_id in self.graph.adjacency[via_node]:
                    if alt_edge_id != from_edge and alt_edge_id != to_edge:
                        # Get angle i->k for alternative
                        angle_i_k = self.graph.get_segment_angle(via_node, from_edge, alt_edge_id)
                        if angle_i_k is not None:
                            # Calculate angle j->k
                            angle_diff = abs(angle_normalized - angle_i_k)
                            if angle_diff <= 1.0:
                                angle_j_k_normalized = angle_diff
                            else:
                                angle_j_k_normalized = 2.0 - angle_diff
                            
                            # Sum of exponentials
                            angle_magnitude = abs(angle_j_k_normalized)
                            angular_confusion += math.exp(-self.beta * math.pow(angle_magnitude, self.kappa))
            
            # Final cost: C - a*A_ij + b*angular_confusion
            # With corrected affinity:
            # - Straight paths: HIGH A_ij → large subtraction → LOWER cost → preferred
            # - Sharp turns: LOW A_ij → small subtraction → HIGHER cost → avoided
            # Angular confusion always adds cost (more alternatives = more confusion)
            return self.C - self.a * A_ij + self.b * angular_confusion
        
        # Modified Dijkstra with customized costs
        pq = [(0.0, start_node, None, [start_node], [])]
        visited = set()
        
        while pq:
            current_cost, current_node, prev_edge, node_path, edge_path = heapq.heappop(pq)
            
            state = (current_node, prev_edge)
            if state in visited:
                continue
                
            visited.add(state)
            
            if current_node == end_node:
                runtime = (time.time() - start_time) * 1000
                metrics = self._calculate_metrics(node_path, runtime)
                return node_path, edge_path, metrics
            
            for neighbor_id, edge in self.graph.get_neighbors(current_node):
                new_state = (neighbor_id, edge.id)
                if new_state not in visited:
                    transition_cost = get_customized_cost(prev_edge, edge.id, current_node)
                    new_cost = current_cost + transition_cost
                    new_node_path = node_path + [neighbor_id]
                    new_edge_path = edge_path + [edge.id]
                    heapq.heappush(pq, (new_cost, neighbor_id, edge.id, new_node_path, new_edge_path))
        
        # No path found
        runtime = (time.time() - start_time) * 1000
        return [], [], RouteMetrics(0, 0, 0, 0, runtime)
    
    def _calculate_metrics(self, path: List[int], runtime_ms: float) -> RouteMetrics:
        """Calculate route metrics"""
        if len(path) < 2:
            return RouteMetrics(0, 0, 0, 0, runtime_ms)
        
        geometric_cost = 0.0
        intersections_count = 0
        directional_affinity = 0.0
        angular_confusion = 0.0
        
        # Store edges for transition analysis
        edges_in_path = []
        
        # Calculate metrics along the path
        for i in range(len(path) - 1):
            current_node = path[i]
            next_node = path[i + 1]
            
            # Find edge between nodes
            edge = None
            for neighbor_id, e in self.graph.get_neighbors(current_node):
                if neighbor_id == next_node:
                    edge = e
                    break
            
            if edge:
                geometric_cost += edge.length
                edges_in_path.append(edge)
            
            # Count intersections (nodes with degree > 2)
            node = self.graph.nodes.get(current_node)
            if node and node.degree > 2:
                intersections_count += 1
        
        # Calculate cumulative directional affinity and angular confusion
        # Using class parameters for consistency
        
        for i in range(1, len(edges_in_path)):
            prev_edge = edges_in_path[i-1]
            curr_edge = edges_in_path[i]
            via_node = path[i]  # The connecting node
            
            # Get pre-calculated directional affinity
            dir_aff = self.graph.get_directional_affinity(via_node, prev_edge.id, curr_edge.id)
            if dir_aff is not None:
                directional_affinity += dir_aff
            
            # Get pre-calculated angular confusion
            ang_conf = self.graph.get_angular_confusion(via_node, prev_edge.id, curr_edge.id)
            if ang_conf is not None:
                angular_confusion += ang_conf
        
        return RouteMetrics(
            geometric_cost=geometric_cost,
            intersections_count=intersections_count,
            cumulative_directional_affinity=directional_affinity,
            cumulative_angular_confusion=angular_confusion,
            runtime_ms=runtime_ms
        )
    
    def find_routes(self, start_node: int, end_node: int, 
                   algorithms: List[str] = None, verbose: bool = True) -> Dict[str, Tuple[List[int], List[int], RouteMetrics]]:
        """Find routes using specified algorithms"""
        if algorithms is None:
            algorithms = ['dijkstra', 'a_star', 'simplest_default', 'simplest_custom']
        
        results = {}
        
        if verbose:
            print(f"=> Finding routes from node {start_node} to node {end_node}")
        
        for algorithm in algorithms:
            if verbose:
                print(f"=> Running {algorithm}...")
            
            if algorithm == 'dijkstra':
                node_path, edge_path, metrics = self.dijkstra(start_node, end_node)
            elif algorithm == 'a_star':
                node_path, edge_path, metrics = self.a_star(start_node, end_node)
            elif algorithm == 'simplest_default':
                node_path, edge_path, metrics = self.simplest_path_default(start_node, end_node)
            elif algorithm == 'simplest_custom':
                node_path, edge_path, metrics = self.simplest_path_customized(start_node, end_node)
            else:
                if verbose:
                    print(f"    L Unknown algorithm: {algorithm}")
                continue
            
            results[algorithm] = (node_path, edge_path, metrics)
            
            if verbose:
                if node_path:
                    print(f"    L {algorithm}: {len(node_path)} nodes, {metrics.geometric_cost:.1f}m, {metrics.runtime_ms:.1f}ms")
                else:
                    print(f"    L {algorithm}: No path found")
        
        return results

def main():
    """Example usage with real node data"""
    router = Router()
    
    # Test with real node IDs from the Seoul walking network
    start_node = 1  # Real node from the database
    end_node = 50001  # Real node from the database
    
    print(f"🎯 Testing routing between real nodes: {start_node} → {end_node}")
    
    results = router.find_routes(start_node, end_node)
    
    # Print comparison
    print(f"\n=� Route Comparison:")
    print(f"{'Algorithm':<15} {'Distance':<10} {'Intersections':<12} {'Runtime':<10}")
    print("-" * 50)
    
    for algo_name, (node_path, edge_path, metrics) in results.items():
        if node_path:
            print(f"{algo_name:<15} {metrics.geometric_cost:<10.1f} {metrics.intersections_count:<12} {metrics.runtime_ms:<10.1f}")
        else:
            print(f"{algo_name:<15} {'No path':<10} {'-':<12} {metrics.runtime_ms:<10.1f}")

if __name__ == "__main__":
    main()
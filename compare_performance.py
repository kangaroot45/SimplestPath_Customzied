from router import Router
import time
import math

class OnTheFlyRouter(Router):
    """Router that calculates everything on the fly for comparison"""
    
    def simplest_path_default_on_fly(self, start_node, end_node):
        """Default algorithm with on-the-fly calculation"""
        start_time = time.time()
        
        def get_transition_cost_on_fly(from_edge, to_edge, via_node):
            if from_edge is None:
                return 1.0
            
            # Calculate on the fly instead of lookup
            angle = self.graph.get_segment_angle(via_node, from_edge, to_edge)
            if angle is None:
                return 5.0
            
            node = self.graph.nodes.get(via_node)
            degree = node.degree if node else 4
            
            # Calculate cost based on angle and degree
            actual_angle = abs(angle) * math.pi
            
            if actual_angle < math.pi / 6:  # < 30°
                return 1.0
            elif degree == 2:
                return 4.0
            elif degree == 3:
                return 6.0
            else:
                return 5.0 + degree
        
        import heapq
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
                    transition_cost = get_transition_cost_on_fly(prev_edge, edge.id, current_node)
                    new_cost = current_cost + transition_cost
                    new_node_path = node_path + [neighbor_id]
                    new_edge_path = edge_path + [edge.id]
                    heapq.heappush(pq, (new_cost, neighbor_id, edge.id, new_node_path, new_edge_path))
        
        runtime = (time.time() - start_time) * 1000
        return [], [], None

# Test both versions
print("Loading router...")
router = OnTheFlyRouter(verbose=False)

# Warm up Python's optimizer
print("\nWarm-up runs...")
for _ in range(2):
    router.simplest_path_default(1, 100)
    router.simplest_path_default_on_fly(1, 100)

# Test database lookup version
print("\nTesting database lookup version (5 runs):")
times_db = []
for i in range(5):
    start = time.time()
    path1, _, _ = router.simplest_path_default(1, 1000)
    elapsed = (time.time() - start) * 1000
    times_db.append(elapsed)
    print(f"  Run {i+1}: {elapsed:.1f}ms")

# Test on-the-fly calculation version  
print("\nTesting on-the-fly calculation version (5 runs):")
times_fly = []
for i in range(5):
    start = time.time()
    path2, _, _ = router.simplest_path_default_on_fly(1, 1000)
    elapsed = (time.time() - start) * 1000
    times_fly.append(elapsed)
    print(f"  Run {i+1}: {elapsed:.1f}ms")

# Compare
avg_db = sum(times_db) / len(times_db)
avg_fly = sum(times_fly) / len(times_fly)

print(f"\nAverage times:")
print(f"  Database lookup: {avg_db:.1f}ms")
print(f"  On-the-fly calc: {avg_fly:.1f}ms")
print(f"  Difference: {avg_db - avg_fly:.1f}ms ({(avg_db/avg_fly - 1)*100:.1f}% {'slower' if avg_db > avg_fly else 'faster'})")

# Now let's profile the actual operations
print("\n\nProfiling operations...")

# Profile database lookup
test_keys = list(router.graph.default_costs.keys())[:10000]
start = time.time()
for key in test_keys:
    cost = router.graph.default_costs[key]
lookup_time = (time.time() - start) * 1000

# Profile calculation
angles = [0.5] * 10000
start = time.time()  
for angle in angles:
    actual_angle = abs(angle) * math.pi
    if actual_angle < math.pi / 6:
        cost = 1.0
    else:
        cost = 5.0
calc_time = (time.time() - start) * 1000

print(f"10,000 operations:")
print(f"  Dictionary lookup: {lookup_time:.3f}ms ({lookup_time/10:.3f}μs each)")
print(f"  Math calculation: {calc_time:.3f}ms ({calc_time/10:.3f}μs each)")

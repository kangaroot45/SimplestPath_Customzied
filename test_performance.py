from router import Router
import time

class InstrumentedRouter(Router):
    """Router with instrumentation to count operations"""
    
    def simplest_path_default(self, start_node, end_node):
        """Instrumented version to count operations"""
        start_time = time.time()
        
        # Counters
        heap_ops = 0
        lookup_ops = 0
        states_visited = 0
        
        # Edge transition costs based on specification  
        def get_transition_cost(from_edge, to_edge, via_node):
            nonlocal lookup_ops
            lookup_ops += 1
            
            if from_edge is None:  # Starting edge
                return 1.0
            
            # Get pre-calculated default cost from database
            default_cost = self.graph.get_default_cost(via_node, from_edge, to_edge)
            if default_cost is not None:
                return default_cost
            
            return 5.0  # Default cost
        
        import heapq
        pq = [(0.0, start_node, None, [start_node], [])]
        visited = set()
        
        while pq:
            heap_ops += 1
            current_cost, current_node, prev_edge, node_path, edge_path = heapq.heappop(pq)
            
            state = (current_node, prev_edge)
            if state in visited:
                continue
                
            visited.add(state)
            states_visited += 1
            
            if current_node == end_node:
                runtime = (time.time() - start_time) * 1000
                print(f"Stats: {heap_ops} heap ops, {lookup_ops} lookups, {states_visited} states visited")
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
                    heap_ops += 1
        
        runtime = (time.time() - start_time) * 1000
        print(f"No path found. Stats: {heap_ops} heap ops, {lookup_ops} lookups, {states_visited} states visited")
        return [], [], None

# Test
router = InstrumentedRouter(verbose=False)
print("Testing with instrumentation...")
path, edges, metrics = router.simplest_path_default(1, 1000)
if path:
    print(f"Path found: {len(path)} nodes, {metrics.runtime_ms:.1f}ms")

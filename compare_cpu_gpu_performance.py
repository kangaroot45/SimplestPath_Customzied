from router import Router
import time
import math

class CPUOnTheFlyRouter(Router):
    """Router that calculates everything on the fly (CPU mode)"""
    
    def __init__(self, **kwargs):
        # Force CPU mode by setting lazy_loading=False and clearing pre-calculated values
        super().__init__(**kwargs, lazy_loading=False, verbose=False)
        
        # Clear pre-calculated values to force on-the-fly calculation
        self.graph.directional_affinities.clear()
        self.graph.angular_confusions.clear()
        self.graph.cognitive_scores.clear()
        self.graph.default_costs.clear()
        self.graph.gpu_mode = False
    
    def simplest_path_default_cpu(self, start_node, end_node):
        """Default algorithm with CPU on-the-fly calculation"""
        start_time = time.time()
        
        def get_transition_cost_cpu(from_edge, to_edge, via_node):
            if from_edge is None:
                return 1.0
            
            # Calculate on the fly - DEFAULT ALGORITHM LOGIC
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
                    transition_cost = get_transition_cost_cpu(prev_edge, edge.id, current_node)
                    new_cost = current_cost + transition_cost
                    new_node_path = node_path + [neighbor_id]
                    new_edge_path = edge_path + [edge.id]
                    heapq.heappush(pq, (new_cost, neighbor_id, edge.id, new_node_path, new_edge_path))
        
        runtime = (time.time() - start_time) * 1000
        return [], [], None
    
    def simplest_path_custom_cpu(self, start_node, end_node):
        """Custom algorithm with CPU on-the-fly calculation"""
        start_time = time.time()
        
        def get_customized_cost_cpu(from_edge, to_edge, via_node):
            if from_edge is None:
                return self.C
            
            # Calculate on the fly - CUSTOM ALGORITHM LOGIC
            angle_normalized = self.graph.get_segment_angle(via_node, from_edge, to_edge)
            if angle_normalized is None:
                return self.C
            
            # Calculate directional affinity: A_ij = e^(-α * (1 - |angle_normalized|)^κ)
            deviation = max(0.0, 1 - abs(angle_normalized))
            D_ij = math.pow(deviation, self.kappa)
            A_ij = math.exp(-self.alpha * D_ij)
            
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
            return self.C - self.a * A_ij + self.b * angular_confusion
        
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
                    transition_cost = get_customized_cost_cpu(prev_edge, edge.id, current_node)
                    new_cost = current_cost + transition_cost
                    new_node_path = node_path + [neighbor_id]
                    new_edge_path = edge_path + [edge.id]
                    heapq.heappush(pq, (new_cost, neighbor_id, edge.id, new_node_path, new_edge_path))
        
        runtime = (time.time() - start_time) * 1000
        return [], [], None

def test_performance():
    """Test all 4 combinations: CPU vs GPU × Default vs Custom"""
    
    # Test parameters
    params = {
        'kappa': 0.8,
        'alpha': 1.6, 
        'beta': 1.6,
        'C': 1.0,
        'a': 1.0,
        'b': 1.0
    }
    
    print("🚀 CPU vs GPU Performance Comparison")
    print("=" * 80)
    print(f"Parameters: κ={params['kappa']}, α={params['alpha']}, β={params['beta']}")
    print(f"           C={params['C']}, a={params['a']}, b={params['b']}")
    print()
    
    # Test routes
    test_routes = [
        (1, 1000),
        (100, 2000), 
        (500, 1500),
        (1000, 3000),
        (2000, 4000)
    ]
    
    print("Creating routers...")
    
    # GPU Router (with pre-calculated values)
    print("  Loading GPU router (pre-calculated values)...")
    start_time = time.time()
    gpu_router = Router(**params, verbose=False)
    gpu_load_time = time.time() - start_time
    print(f"    GPU router loaded in {gpu_load_time:.2f}s")
    print(f"    Pre-calculated values: {len(gpu_router.graph.default_costs):,} default costs, {len(gpu_router.graph.cognitive_scores):,} cognitive scores")
    
    # CPU Router (on-the-fly calculation)
    print("  Loading CPU router (on-the-fly calculation)...")
    start_time = time.time()
    cpu_router = CPUOnTheFlyRouter(**params)
    cpu_load_time = time.time() - start_time
    print(f"    CPU router loaded in {cpu_load_time:.2f}s")
    print(f"    Pre-calculated values: {len(cpu_router.graph.default_costs):,} default costs, {len(cpu_router.graph.cognitive_scores):,} cognitive scores")
    
    print("\n" + "=" * 80)
    print("PERFORMANCE TESTING")
    print("=" * 80)
    
    results = {
        'cpu_default': [],
        'gpu_default': [], 
        'cpu_custom': [],
        'gpu_custom': []
    }
    
    # Header
    print(f"{'Route':<12} {'CPU Default':<12} {'GPU Default':<12} {'CPU Custom':<12} {'GPU Custom':<12} {'Speedup':<20}")
    print("-" * 95)
    
    for start_node, end_node in test_routes:
        route_name = f"{start_node}->{end_node}"
        
        # CPU Default
        start_time = time.time()
        cpu_def_path, _, _ = cpu_router.simplest_path_default_cpu(start_node, end_node)
        cpu_def_time = (time.time() - start_time) * 1000
        
        # GPU Default
        start_time = time.time()
        gpu_def_path, _, _ = gpu_router.simplest_path_default(start_node, end_node)
        gpu_def_time = (time.time() - start_time) * 1000
        
        # CPU Custom
        start_time = time.time()
        cpu_cust_path, _, _ = cpu_router.simplest_path_custom_cpu(start_node, end_node)
        cpu_cust_time = (time.time() - start_time) * 1000
        
        # GPU Custom
        start_time = time.time()
        gpu_cust_path, _, _ = gpu_router.simplest_path_customized(start_node, end_node)
        gpu_cust_time = (time.time() - start_time) * 1000
        
        # Calculate speedups
        def_speedup = cpu_def_time / gpu_def_time if gpu_def_time > 0 else 0
        cust_speedup = cpu_cust_time / gpu_cust_time if gpu_cust_time > 0 else 0
        
        # Store results
        results['cpu_default'].append(cpu_def_time)
        results['gpu_default'].append(gpu_def_time)
        results['cpu_custom'].append(cpu_cust_time)
        results['gpu_custom'].append(gpu_cust_time)
        
        print(f"{route_name:<12} {cpu_def_time:<11.1f}ms {gpu_def_time:<11.1f}ms {cpu_cust_time:<11.1f}ms {gpu_cust_time:<11.1f}ms {def_speedup:.1f}x / {cust_speedup:.1f}x")
        
        # Verify paths are found
        if not cpu_def_path:
            print(f"    ⚠️  CPU Default: No path found")
        if not gpu_def_path:
            print(f"    ⚠️  GPU Default: No path found")
        if not cpu_cust_path:
            print(f"    ⚠️  CPU Custom: No path found")
        if not gpu_cust_path:
            print(f"    ⚠️  GPU Custom: No path found")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    avg_cpu_def = sum(results['cpu_default']) / len(results['cpu_default'])
    avg_gpu_def = sum(results['gpu_default']) / len(results['gpu_default'])
    avg_cpu_cust = sum(results['cpu_custom']) / len(results['cpu_custom'])
    avg_gpu_cust = sum(results['gpu_custom']) / len(results['gpu_custom'])
    
    print(f"Average Times:")
    print(f"  CPU Default:  {avg_cpu_def:.1f}ms")
    print(f"  GPU Default:  {avg_gpu_def:.1f}ms")
    print(f"  CPU Custom:   {avg_cpu_cust:.1f}ms")
    print(f"  GPU Custom:   {avg_gpu_cust:.1f}ms")
    print()
    print(f"Average Speedups (CPU → GPU):")
    print(f"  Default Algorithm: {avg_cpu_def/avg_gpu_def:.2f}x")
    print(f"  Custom Algorithm:  {avg_cpu_cust/avg_gpu_cust:.2f}x")
    print()
    print(f"Loading Time Comparison:")
    print(f"  CPU Loading: {cpu_load_time:.2f}s")
    print(f"  GPU Loading: {gpu_load_time:.2f}s")
    print(f"  GPU Loading Overhead: {gpu_load_time - cpu_load_time:.2f}s")

if __name__ == "__main__":
    test_performance()

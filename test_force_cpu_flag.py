#!/usr/bin/env python3
"""Test script to verify that force_cpu parameter properly forces on-the-fly calculation"""

import sys
import os
import time

# Add the current directory to sys.path so we can import modules
sys.path.insert(0, '/home/jkchoi/Programming/Graduation')

from router import Router

def test_force_cpu_flag():
    """Test if force_cpu parameter properly forces on-the-fly calculation"""
    
    print("🔧 Testing force_cpu flag behavior")
    print("=" * 60)
    
    params = {
        'kappa': 0.8,
        'alpha': 1.6, 
        'beta': 1.6,
        'C': 1.0,
        'a': 1.0,
        'b': 1.0
    }
    
    # Test 1: Normal router (should load pre-calculated values)
    print("1. Creating normal router (should load pre-calculated values)...")
    start_time = time.time()
    normal_router = Router(**params, verbose=True, force_cpu=False)
    normal_load_time = time.time() - start_time
    
    print(f"   Load time: {normal_load_time:.2f}s")
    print(f"   GPU mode: {normal_router.graph.gpu_mode}")
    print(f"   Force CPU: {normal_router.force_cpu}")
    print(f"   Default costs loaded: {len(normal_router.graph.default_costs):,}")
    print(f"   Cognitive scores loaded: {len(normal_router.graph.cognitive_scores):,}")
    
    # Test 2: Force CPU router (should NOT load pre-calculated values)
    print("\n2. Creating force_cpu router (should NOT load pre-calculated values)...")
    start_time = time.time()
    cpu_router = Router(**params, verbose=True, force_cpu=True)
    cpu_load_time = time.time() - start_time
    
    print(f"   Load time: {cpu_load_time:.2f}s")
    print(f"   GPU mode: {cpu_router.graph.gpu_mode}")
    print(f"   Force CPU: {cpu_router.force_cpu}")
    print(f"   Default costs loaded: {len(cpu_router.graph.default_costs):,}")
    print(f"   Cognitive scores loaded: {len(cpu_router.graph.cognitive_scores):,}")
    
    # Test 3: Verify loading behavior differences
    print("\n3. Verification:")
    gpu_has_precalc = len(normal_router.graph.default_costs) > 0
    cpu_has_precalc = len(cpu_router.graph.default_costs) > 0
    
    print(f"   Normal router loaded pre-calculated values: {gpu_has_precalc}")
    print(f"   Force CPU router loaded pre-calculated values: {cpu_has_precalc}")
    print(f"   Correct behavior: {gpu_has_precalc and not cpu_has_precalc}")
    
    # Test 4: Performance comparison on a route
    print("\n4. Performance comparison...")
    test_route = (1, 1000)
    
    # Normal router (should use pre-calculated values)
    start_time = time.time()
    gpu_path, _, gpu_metrics = normal_router.simplest_path_customized(*test_route)
    gpu_time = (time.time() - start_time) * 1000
    
    # Force CPU router (should calculate on-the-fly)
    start_time = time.time()  
    cpu_path, _, cpu_metrics = cpu_router.simplest_path_customized(*test_route)
    cpu_time = (time.time() - start_time) * 1000
    
    print(f"   Normal router (pre-calculated): {gpu_time:.1f}ms, {len(gpu_path) if gpu_path else 0} nodes")
    print(f"   Force CPU router (on-the-fly):   {cpu_time:.1f}ms, {len(cpu_path) if cpu_path else 0} nodes")
    
    if gpu_time > 0:
        speedup = cpu_time / gpu_time
        print(f"   CPU to GPU ratio: {speedup:.2f}x")
        
        # Expect CPU to be slower due to on-the-fly calculation
        if speedup > 1.5:
            print("   ✅ CPU mode is significantly slower (good - indicates on-the-fly calculation)")
        elif speedup > 1.1:
            print("   ⚠️  CPU mode is slightly slower (may be calculating on-the-fly)")
        else:
            print("   ❌ CPU mode is not slower (may still be using cached values)")
    
    # Test 5: Direct cost function verification
    print("\n5. Cost function verification...")
    if gpu_path and len(gpu_path) > 2:
        # Find a valid transition in the path
        for i in range(1, len(gpu_path) - 1):
            via_node = gpu_path[i]
            # Get edges from the path
            neighbors_prev = normal_router.graph.get_neighbors(gpu_path[i-1])
            neighbors_curr = normal_router.graph.get_neighbors(via_node)
            
            prev_edge_id = None
            curr_edge_id = None
            
            # Find the edge from prev to current node
            for neighbor_id, edge in neighbors_prev:
                if neighbor_id == via_node:
                    prev_edge_id = edge.id
                    break
            
            # Find the edge from current to next node
            for neighbor_id, edge in neighbors_curr:
                if neighbor_id == gpu_path[i+1]:
                    curr_edge_id = edge.id
                    break
            
            if prev_edge_id and curr_edge_id:
                # Test cost functions
                gpu_cog_score = normal_router.graph.get_cognitive_score(via_node, prev_edge_id, curr_edge_id)
                cpu_cog_score = cpu_router.graph.get_cognitive_score(via_node, prev_edge_id, curr_edge_id)
                
                gpu_def_cost = normal_router.graph.get_default_cost(via_node, prev_edge_id, curr_edge_id)
                cpu_def_cost = cpu_router.graph.get_default_cost(via_node, prev_edge_id, curr_edge_id)
                
                print(f"   Testing transition at node {via_node}:")
                print(f"     Normal router cognitive score: {gpu_cog_score}")
                print(f"     Force CPU cognitive score: {cpu_cog_score}")
                print(f"     Normal router default cost: {gpu_def_cost}")
                print(f"     Force CPU default cost: {cpu_def_cost}")
                
                if gpu_cog_score is not None and cpu_cog_score is None:
                    print("     ✅ Correct: Normal has pre-calculated, CPU does not")
                elif gpu_cog_score is None and cpu_cog_score is None:
                    print("     ⚠️  Both routers have no pre-calculated values")
                else:
                    print("     ❌ Unexpected: CPU router has pre-calculated values")
                break
    
    print("\n" + "=" * 60)
    print("SUMMARY:")
    print(f"  Normal router loads pre-calculated values: {gpu_has_precalc}")
    print(f"  Force CPU router skips pre-calculated values: {not cpu_has_precalc}")
    print(f"  Force CPU flag working correctly: {gpu_has_precalc and not cpu_has_precalc}")
    
    return gpu_has_precalc and not cpu_has_precalc

if __name__ == "__main__":
    success = test_force_cpu_flag()
    if success:
        print("\n🎉 force_cpu flag is working correctly!")
    else:
        print("\n❌ force_cpu flag is NOT working correctly!")
        sys.exit(1)
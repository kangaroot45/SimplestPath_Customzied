from router import Router
import time

def test_router_performance(lazy_loading=False, description=""):
    print(f"\n{description}")
    print("=" * 60)
    
    # Create router
    print("Creating router...")
    start = time.time()
    router = Router(verbose=True, lazy_loading=lazy_loading)
    load_time = time.time() - start
    print(f"Router loading time: {load_time:.2f}s")
    
    # Check memory usage
    if hasattr(router.graph, 'default_costs'):
        print(f"Default costs in memory: {len(router.graph.default_costs):,}")
        print(f"Cognitive scores in memory: {len(router.graph.cognitive_scores):,}")
    
    # Test routing performance
    test_pairs = [(1, 1000), (100, 2000), (500, 1500)]
    
    for start_node, end_node in test_pairs:
        print(f"\nTesting route {start_node} -> {end_node}:")
        
        # Test default algorithm
        start_time = time.time()
        path, edges, metrics = router.simplest_path_default(start_node, end_node)
        default_time = (time.time() - start_time) * 1000
        
        if path:
            print(f"  Default: {default_time:.1f}ms, {len(path)} nodes")
        else:
            print(f"  Default: {default_time:.1f}ms, no path")
        
        # Test custom algorithm  
        start_time = time.time()
        path2, edges2, metrics2 = router.simplest_path_customized(start_node, end_node)
        custom_time = (time.time() - start_time) * 1000
        
        if path2:
            print(f"  Custom:  {custom_time:.1f}ms, {len(path2)} nodes")
        else:
            print(f"  Custom:  {custom_time:.1f}ms, no path")
    
    # Print cache statistics for lazy loading
    if lazy_loading and hasattr(router.graph, 'cache_hits'):
        print(f"\nLazy loading statistics:")
        print(f"  Cache hits: {router.graph.cache_hits}")
        print(f"  Cache misses: {router.graph.cache_misses}")
        print(f"  Nodes loaded: {len(router.graph.transition_cache)}")
        hit_rate = router.graph.cache_hits / (router.graph.cache_hits + router.graph.cache_misses) * 100 if router.graph.cache_misses > 0 else 100
        print(f"  Cache hit rate: {hit_rate:.1f}%")
    
    return load_time

# Test both modes
full_load_time = test_router_performance(False, "FULL LOADING MODE")
lazy_load_time = test_router_performance(True, "LAZY LOADING MODE")

print(f"\n\nSUMMARY:")
print(f"  Full loading time: {full_load_time:.2f}s")
print(f"  Lazy loading time: {lazy_load_time:.2f}s")
print(f"  Speedup: {full_load_time/lazy_load_time:.1f}x faster loading")

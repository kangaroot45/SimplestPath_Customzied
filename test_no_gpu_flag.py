import sys
import os

# Add the current directory to sys.path so we can import modules
sys.path.insert(0, '/home/jkchoi/Programming/Graduation')

from router import Router
import time

def test_no_gpu_behavior():
    """Test if --no-gpu option properly forces on-the-fly calculation"""
    
    print("🧪 Testing --no-gpu behavior")
    print("=" * 50)
    
    # Test 1: Normal router (should load pre-calculated values)
    print("1. Creating normal router (should load pre-calculated values)...")
    start_time = time.time()
    normal_router = Router(kappa=0.8, alpha=1.6, beta=1.6, verbose=True)
    normal_load_time = time.time() - start_time
    
    print(f"   Load time: {normal_load_time:.2f}s")
    print(f"   GPU mode: {normal_router.graph.gpu_mode}")
    print(f"   Default costs loaded: {len(normal_router.graph.default_costs):,}")
    print(f"   Cognitive scores loaded: {len(normal_router.graph.cognitive_scores):,}")
    
    # Test 2: Force CPU mode (clear pre-calculated values)
    print("\n2. Creating CPU-only router (should NOT load pre-calculated values)...")
    start_time = time.time()
    cpu_router = Router(kappa=0.8, alpha=1.6, beta=1.6, verbose=True)
    # Manually clear pre-calculated values to simulate --no-gpu behavior
    cpu_router.graph.directional_affinities.clear()
    cpu_router.graph.angular_confusions.clear() 
    cpu_router.graph.cognitive_scores.clear()
    cpu_router.graph.default_costs.clear()
    cpu_router.graph.gpu_mode = False
    cpu_load_time = time.time() - start_time
    
    print(f"   Load time: {cpu_load_time:.2f}s")
    print(f"   GPU mode: {cpu_router.graph.gpu_mode}")
    print(f"   Default costs loaded: {len(cpu_router.graph.default_costs):,}")
    print(f"   Cognitive scores loaded: {len(cpu_router.graph.cognitive_scores):,}")
    
    # Test 3: Compare routing performance
    print("\n3. Comparing routing performance...")
    test_route = (1, 1000)
    
    # Normal router (GPU/pre-calculated)
    start_time = time.time()
    gpu_path, _, gpu_metrics = normal_router.simplest_path_customized(*test_route)
    gpu_time = (time.time() - start_time) * 1000
    
    # CPU router (on-the-fly)  
    start_time = time.time()
    cpu_path, _, cpu_metrics = cpu_router.simplest_path_customized(*test_route)
    cpu_time = (time.time() - start_time) * 1000
    
    print(f"   GPU route (pre-calculated): {gpu_time:.1f}ms, {len(gpu_path) if gpu_path else 0} nodes")
    print(f"   CPU route (on-the-fly):     {cpu_time:.1f}ms, {len(cpu_path) if cpu_path else 0} nodes")
    print(f"   Speedup: {cpu_time/gpu_time:.2f}x")
    
    # Test 4: Check if cost functions are working differently
    print("\n4. Testing cost function behavior...")
    test_transition = (gpu_path[1] if gpu_path and len(gpu_path) > 1 else 100, 200, 300)  # (node, from_edge, to_edge)
    
    # GPU router should find pre-calculated value
    gpu_cog_score = normal_router.graph.get_cognitive_score(*test_transition)
    cpu_cog_score = cpu_router.graph.get_cognitive_score(*test_transition)
    
    print(f"   GPU router cognitive score: {gpu_cog_score}")
    print(f"   CPU router cognitive score: {cpu_cog_score}")
    print(f"   Are they different? {gpu_cog_score != cpu_cog_score}")
    
    return gpu_time, cpu_time

if __name__ == "__main__":
    test_no_gpu_behavior()

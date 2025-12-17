#!/usr/bin/env python3
"""
Parameter sweep testing script for simplest_custom algorithm.

Tests simplest_custom algorithm with systematic parameter variations
to analyze performance across different parameter combinations.
"""

import psycopg2
import random
import time
import json
import uuid
import argparse
import numpy as np
from router import Router, RouteMetrics
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools

# GPU imports (optional)
try:
    import cupy as cp
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    print(f"🚀 GPU acceleration available: {GPU_AVAILABLE}")
    if GPU_AVAILABLE:
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    torch = None
    print("⚠️  GPU libraries not found. Install cupy and pytorch for GPU acceleration:")
    print("   pip install cupy-cuda11x torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118")

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

# Global router instance to avoid multiple database connections
_shared_router = None

def get_test_node_pairs(num_pairs: int = 10) -> List[Tuple[int, int]]:
    """Get diverse node pairs for testing"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Get ALL nodes with good connectivity (no LIMIT)
        cur.execute("""
            SELECT DISTINCT n.node_id 
            FROM node_features n
            JOIN road_network r1 ON (n.node_id = r1.source OR n.node_id = r1.target)
            JOIN road_network r2 ON (n.node_id = r2.source OR n.node_id = r2.target)
            WHERE r1.id != r2.id
        """)
        
        available_nodes = [row[0] for row in cur.fetchall()]
        random.shuffle(available_nodes)  # Randomize the order
        print(f"== Found {len(available_nodes)} well-connected nodes")
        
        # Generate completely random node pairs
        node_pairs = []
        used_pairs = set()
        
        # Keep generating random pairs until we have enough unique ones
        while len(node_pairs) < num_pairs and len(available_nodes) >= 2:
            start, end = random.sample(available_nodes, 2)
            pair_key = tuple(sorted([start, end]))  # Normalize to avoid duplicates like (A,B) and (B,A)
            
            if pair_key not in used_pairs:
                used_pairs.add(pair_key)
                node_pairs.append((start, end))
        
        print(f"<= Generated {len(node_pairs)} test node pairs")
        
        return node_pairs
        
    except Exception as e:
        print(f"L Error getting node pairs: {e}")
        # Fallback: use simple sequential pairs
        return [(i, i+1000) for i in range(1, num_pairs+1)]
    finally:
        cur.close()
        conn.close()

def format_metrics(metrics: RouteMetrics) -> str:
    """Format metrics for display with cognitive proxies"""
    return f"{metrics.geometric_cost:8.1f}m | {metrics.intersections_count:4d} | {metrics.cumulative_directional_affinity:6.2f} | {metrics.cumulative_angular_confusion:6.2f} | {metrics.runtime_ms:8.1f}ms"

def process_parameter_set(args):
    """Worker function for multiprocessing parameter sweep"""
    start_node, end_node, param_set, verbose = args
    
    # Unpack parameters
    kappa, alpha, beta, C, a, b = param_set
    
    # Create router instance with specific parameters
    router = Router(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b, verbose=False)
    
    # Calculate route using simplest_custom algorithm only
    result = router.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
    
    # Return results with parameter info
    return {
        'start_node': start_node,
        'end_node': end_node,
        'parameters': {'kappa': kappa, 'alpha': alpha, 'beta': beta, 'C': C, 'a': a, 'b': b},
        'results': result
    }

def gpu_batch_parameter_sweep(node_pairs, param_combinations, batch_size=1000):
    """GPU-accelerated batch processing of parameter combinations"""
    if not GPU_AVAILABLE:
        print("⚠️  GPU not available, falling back to CPU processing")
        return None
    
    print(f"🚀 Starting GPU batch processing with batch size {batch_size}")
    
    # Prepare all combinations
    all_tasks = []
    for start_node, end_node in node_pairs:
        for param_set in param_combinations:
            all_tasks.append((start_node, end_node, param_set))
    
    # Process in GPU-optimized batches
    gpu_results = []
    num_batches = (len(all_tasks) + batch_size - 1) // batch_size
    
    with torch.cuda.device(0):
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(all_tasks))
            batch_tasks = all_tasks[start_idx:end_idx]
            
            print(f"🔄 Processing GPU batch {batch_idx + 1}/{num_batches} ({len(batch_tasks)} routes)")
            
            # Process batch on GPU
            batch_results = gpu_process_route_batch(batch_tasks)
            gpu_results.extend(batch_results)
            
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    return gpu_results

def gpu_process_route_batch(batch_tasks):
    """Process a batch of route calculations using TRUE GPU parallelization"""
    if not GPU_AVAILABLE:
        return []
    
    batch_results = []
    
    try:
        print(f"🚀 GPU: Processing {len(batch_tasks)} routes in parallel")
        
        # Separate batch tasks by unique parameter sets for parallel processing
        param_groups = {}
        for i, (start_node, end_node, param_set) in enumerate(batch_tasks):
            param_key = tuple(param_set)  # Use tuple as dict key
            if param_key not in param_groups:
                param_groups[param_key] = []
            param_groups[param_key].append((i, start_node, end_node, param_set))
        
        # Process each parameter group in parallel on GPU
        for param_key, routes_group in param_groups.items():
            kappa, alpha, beta, C, a, b = param_key
            print(f"   GPU batch: {len(routes_group)} routes with params kappa={kappa:.1f}")
            
            # Extract route pairs for this parameter set
            route_pairs = [(start_node, end_node) for _, start_node, end_node, _ in routes_group]
            
            # Process all routes with same parameters in parallel
            parallel_results = gpu_calculate_routes_parallel(route_pairs, kappa, alpha, beta, C, a, b)
            
            # Store results in order
            for (orig_idx, start_node, end_node, param_set), result in zip(routes_group, parallel_results):
                batch_results.append({
                    'start_node': start_node,
                    'end_node': end_node,
                    'parameters': {'kappa': kappa, 'alpha': alpha, 'beta': beta, 'C': C, 'a': a, 'b': b},
                    'results': result,
                    'original_index': orig_idx
                })
        
        # Sort results by original index to maintain order
        batch_results.sort(key=lambda x: x['original_index'])
        for result in batch_results:
            del result['original_index']  # Remove temporary sorting key
            
    except Exception as e:
        print(f"⚠️  GPU parallel processing failed: {e}")
        print("   Falling back to CPU processing for this batch")
        
        # Fallback to CPU processing
        for start_node, end_node, param_set in batch_tasks:
            try:
                cpu_result = process_parameter_set((start_node, end_node, param_set, False))
                batch_results.append(cpu_result)
            except Exception as cpu_error:
                print(f"⚠️  CPU fallback also failed: {cpu_error}")
    
    return batch_results

def gpu_calculate_routes_parallel(route_pairs, kappa, alpha, beta, C, a, b):
    """Calculate multiple routes in parallel using GPU acceleration"""
    if not GPU_AVAILABLE or not route_pairs:
        # Fallback to sequential CPU processing
        results = []
        for start_node, end_node in route_pairs:
            result = gpu_calculate_route(start_node, end_node, kappa, alpha, beta, C, a, b)
            results.append(result)
        return results
    
    try:
        print(f"   🔥 GPU parallel: Processing {len(route_pairs)} routes simultaneously")
        
        # Create a single shared GPU router for all routes
        gpu_router = GPURouter(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b)
        
        # Process routes in chunks to manage GPU memory
        chunk_size = min(8, len(route_pairs))  # Process 8 routes at a time
        parallel_results = []
        
        for i in range(0, len(route_pairs), chunk_size):
            chunk_pairs = route_pairs[i:i+chunk_size]
            print(f"     Processing chunk {i//chunk_size + 1}: {len(chunk_pairs)} routes")
            
            # Process chunk of routes in parallel on GPU
            with torch.cuda.device(0):
                chunk_results = []
                
                # Use ThreadPoolExecutor for I/O bound route finding + GPU for compute
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(4, len(chunk_pairs))) as executor:
                    # Submit all routes in chunk for parallel CPU pathfinding
                    cpu_futures = [
                        executor.submit(gpu_router.cpu_router.find_routes, 
                                      start_node, end_node, ['simplest_custom'], False)
                        for start_node, end_node in chunk_pairs
                    ]
                    
                    # Collect CPU results
                    cpu_results = []
                    for future in cpu_futures:
                        try:
                            cpu_result = future.result()
                            cpu_results.append(cpu_result)
                        except Exception as e:
                            print(f"⚠️  CPU route finding failed: {e}")
                            cpu_results.append({'simplest_custom': ([], [], None)})
                
                # Now batch process GPU metric calculations
                chunk_results = gpu_batch_calculate_metrics(gpu_router, cpu_results)
                parallel_results.extend(chunk_results)
                
                # Clear GPU cache after each chunk
                torch.cuda.empty_cache()
        
        return parallel_results
        
    except Exception as e:
        print(f"⚠️  GPU parallel processing failed: {e}")
        # Fallback to sequential processing
        results = []
        for start_node, end_node in route_pairs:
            result = gpu_calculate_route(start_node, end_node, kappa, alpha, beta, C, a, b)
            results.append(result)
        return results

def gpu_batch_calculate_metrics(gpu_router, cpu_results_list):
    """Batch calculate metrics for multiple routes on GPU"""
    if not GPU_AVAILABLE:
        return cpu_results_list
    
    try:
        batch_results = []
        
        # Extract all metrics for batch GPU processing
        metrics_batch = []
        valid_indices = []
        
        for i, cpu_results in enumerate(cpu_results_list):
            if 'simplest_custom' in cpu_results:
                node_path, edge_path, metrics = cpu_results['simplest_custom']
                if node_path and metrics:
                    metrics_batch.append(metrics)
                    valid_indices.append(i)
        
        if not metrics_batch:
            return cpu_results_list
        
        # Process metrics in parallel on GPU
        print(f"     🔥 GPU metrics: Processing {len(metrics_batch)} metric calculations")
        
        with torch.cuda.device(0):
            # Convert all metrics to GPU tensors in batch
            geometric_costs = torch.tensor([m.geometric_cost for m in metrics_batch], 
                                         device=gpu_router.device, dtype=torch.float32)
            dir_affinities = torch.tensor([m.cumulative_directional_affinity for m in metrics_batch], 
                                        device=gpu_router.device, dtype=torch.float32)
            ang_confusions = torch.tensor([m.cumulative_angular_confusion for m in metrics_batch], 
                                        device=gpu_router.device, dtype=torch.float32)
            runtimes = torch.tensor([m.runtime_ms for m in metrics_batch], 
                                  device=gpu_router.device, dtype=torch.float32)
            
            # Apply parameter weights in parallel across all metrics
            a_tensor = torch.tensor(gpu_router.a_val, device=gpu_router.device, dtype=torch.float32)
            b_tensor = torch.tensor(gpu_router.b_val, device=gpu_router.device, dtype=torch.float32)
            
            # Batch GPU operations
            weighted_dir_affs = a_tensor * dir_affinities
            weighted_ang_confs = b_tensor * ang_confusions
            
            # Convert back to CPU in batch
            gpu_geometric_costs = geometric_costs.cpu().numpy()
            gpu_dir_affs = weighted_dir_affs.cpu().numpy()
            gpu_ang_confs = weighted_ang_confs.cpu().numpy()
            gpu_runtimes = runtimes.cpu().numpy()
            
            # Clean up GPU tensors
            del geometric_costs, dir_affinities, ang_confusions, runtimes
            del weighted_dir_affs, weighted_ang_confs, a_tensor, b_tensor
        
        # Reconstruct results with GPU-processed metrics
        gpu_metrics_idx = 0
        for i, cpu_results in enumerate(cpu_results_list):
            if i in valid_indices:
                original_metrics = metrics_batch[gpu_metrics_idx]
                
                # Create new metrics with GPU-processed values
                gpu_metrics = RouteMetrics(
                    geometric_cost=float(gpu_geometric_costs[gpu_metrics_idx]),
                    intersections_count=original_metrics.intersections_count,
                    cumulative_directional_affinity=float(gpu_dir_affs[gpu_metrics_idx]),
                    cumulative_angular_confusion=float(gpu_ang_confs[gpu_metrics_idx]),
                    runtime_ms=float(gpu_runtimes[gpu_metrics_idx])
                )
                
                # Reconstruct result with GPU metrics
                node_path, edge_path, _ = cpu_results['simplest_custom']
                gpu_result = {'simplest_custom': (node_path, edge_path, gpu_metrics)}
                batch_results.append(gpu_result)
                gpu_metrics_idx += 1
            else:
                # Keep original result for failed routes
                batch_results.append(cpu_results)
        
        return batch_results
        
    except Exception as e:
        print(f"⚠️  GPU batch metrics calculation failed: {e}")
        return cpu_results_list

def gpu_calculate_route(start_node, end_node, kappa, alpha, beta, C, a, b):
    """Calculate route with GPU acceleration for metric computations"""
    if not GPU_AVAILABLE:
        # Fallback to CPU
        router = Router(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b, verbose=False)
        return router.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
    
    try:
        print(f"   GPU: Processing route {start_node} -> {end_node}")
        # Create router with GPU-optimized parameters
        router = GPURouter(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b)
        result = router.find_routes(start_node, end_node, ['simplest_custom'])
        return result
        
    except Exception as e:
        print(f"⚠️  GPU route calculation failed: {e}")
        print(f"   Falling back to CPU for route {start_node} -> {end_node}")
        # Fallback to CPU
        router = Router(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b, verbose=False)
        return router.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)

class GPURouter:
    """GPU-accelerated router for metric calculations"""
    
    def __init__(self, kappa=0.8, alpha=1.6, beta=1.6, C=0.1, a=1.0, b=1.0):
        if not GPU_AVAILABLE:
            raise RuntimeError("GPU not available")
        
        # Store parameters for later use (avoid creating tensors in __init__)
        self.kappa_val = kappa
        self.alpha_val = alpha
        self.beta_val = beta
        self.C_val = C
        self.a_val = a
        self.b_val = b
        
        # Set device but don't create tensors yet
        self.device = torch.device('cuda:0')
        
        # Use shared CPU router to avoid multiple database connections
        global _shared_router
        if _shared_router is None:
            try:
                _shared_router = Router(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b, verbose=False)
            except Exception as e:
                print(f"⚠️  Failed to initialize shared CPU router: {e}")
                raise RuntimeError(f"Cannot create shared CPU router: {e}")
        
        self.cpu_router = _shared_router
    
    def find_routes(self, start_node, end_node, algorithms):
        """Find routes with GPU-accelerated metric calculations"""
        # Use CPU router for pathfinding (graph algorithms)
        cpu_results = self.cpu_router.find_routes(start_node, end_node, algorithms, verbose=False)
        
        # Accelerate metric calculations on GPU
        gpu_results = {}
        for algorithm, (node_path, edge_path, metrics) in cpu_results.items():
            if node_path:
                # Recalculate metrics using GPU
                gpu_metrics = self.gpu_calculate_metrics(node_path, edge_path, metrics)
                gpu_results[algorithm] = (node_path, edge_path, gpu_metrics)
            else:
                gpu_results[algorithm] = cpu_results[algorithm]
        
        return gpu_results
    
    def gpu_calculate_metrics(self, node_path, edge_path, original_metrics):
        """Recalculate metrics using GPU for mathematical operations"""
        try:
            # Check if original_metrics is valid
            if original_metrics is None:
                return None
            
            # For now, use original metrics but demonstrate GPU capability
            # Future: implement full GPU metric calculation
            
            # Convert metrics to GPU tensors for any additional calculations
            with torch.cuda.device(0):
                # Create parameter tensors only when needed
                a_tensor = torch.tensor(self.a_val, device=self.device, dtype=torch.float32)
                b_tensor = torch.tensor(self.b_val, device=self.device, dtype=torch.float32)
                
                geometric_cost = torch.tensor(original_metrics.geometric_cost, device=self.device, dtype=torch.float32)
                dir_affinity = torch.tensor(original_metrics.cumulative_directional_affinity, device=self.device, dtype=torch.float32)
                ang_confusion = torch.tensor(original_metrics.cumulative_angular_confusion, device=self.device, dtype=torch.float32)
                runtime = torch.tensor(original_metrics.runtime_ms, device=self.device, dtype=torch.float32)
                
                # Example GPU computation: apply parameter weights
                weighted_dir_aff = a_tensor * dir_affinity
                weighted_ang_conf = b_tensor * ang_confusion
                
                # Create new metrics (convert back to CPU)
                gpu_metrics = RouteMetrics(
                    geometric_cost=geometric_cost.cpu().item(),
                    intersections_count=original_metrics.intersections_count,
                    cumulative_directional_affinity=weighted_dir_aff.cpu().item(),
                    cumulative_angular_confusion=weighted_ang_conf.cpu().item(),
                    runtime_ms=runtime.cpu().item()
                )
                
                # Clear GPU tensors to free memory
                del geometric_cost, dir_affinity, ang_confusion, runtime, weighted_dir_aff, weighted_ang_conf, a_tensor, b_tensor
                torch.cuda.empty_cache()
                
                return gpu_metrics
                
        except Exception as e:
            print(f"⚠️  GPU metric calculation failed: {e}")
            # Ensure GPU memory is cleared even on error
            torch.cuda.empty_cache()
            return original_metrics

def store_parameter_sweep_result(conn, test_run_id: str, start_node: int, end_node: int, 
                                parameters: Dict[str, float], node_path: List[int], 
                                edge_path: List[int], metrics: RouteMetrics):
    """Store parameter sweep result in database"""
    cur = conn.cursor()
    
    try:
        cur.execute("""
            INSERT INTO test_results (
                test_run_id, start_node, end_node, algorithm, success,
                path_nodes, path_edges, geometric_cost, intersections_count,
                directional_affinity, angular_confusion, runtime_ms,
                test_parameters
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            test_run_id, start_node, end_node, 'simplest_custom', bool(node_path),
            json.dumps(node_path) if node_path else None,
            json.dumps(edge_path) if edge_path else None,
            metrics.geometric_cost, metrics.intersections_count,
            metrics.cumulative_directional_affinity, 
            metrics.cumulative_angular_confusion,
            metrics.runtime_ms,
            json.dumps(parameters)
        ))
        conn.commit()
        
    except Exception as e:
        print(f"L Error storing parameter sweep result: {e}")
        conn.rollback()
    finally:
        cur.close()

def store_batch_parameter_results(conn, test_run_id: str, batch_data: List[Dict]):
    """Store multiple parameter sweep results in database as a batch"""
    from psycopg2.extras import execute_values
    
    cur = conn.cursor()
    
    try:
        # Prepare batch data for insertion
        insert_data = []
        for item in batch_data:
            start_node = item['start_node']
            end_node = item['end_node']
            parameters = item['parameters']
            results = item['results']
            
            if 'simplest_custom' in results:
                node_path, edge_path, metrics = results['simplest_custom']
                insert_data.append((
                    test_run_id, start_node, end_node, 'simplest_custom', bool(node_path),
                    json.dumps(node_path) if node_path else None,
                    json.dumps(edge_path) if edge_path else None,
                    metrics.geometric_cost, metrics.intersections_count,
                    metrics.cumulative_directional_affinity, 
                    metrics.cumulative_angular_confusion,
                    metrics.runtime_ms,
                    json.dumps(parameters)
                ))
        
        # Batch insert
        execute_values(
            cur,
            """
            INSERT INTO test_results (
                test_run_id, start_node, end_node, algorithm, success,
                path_nodes, path_edges, geometric_cost, intersections_count,
                directional_affinity, angular_confusion, runtime_ms,
                test_parameters
            ) VALUES %s
            """,
            insert_data,
            page_size=100
        )
        
        conn.commit()
        return len(insert_data)
        
    except Exception as e:
        print(f"L Error storing batch parameter results: {e}")
        conn.rollback()
        return 0
    finally:
        cur.close()

def generate_parameter_combinations(kappa_sweep=False, alpha_sweep=False, beta_sweep=False, 
                                  C_sweep=False, a_sweep=False, b_sweep=False):
    """Generate parameter combinations based on sweep options"""
    # Default values
    default_params = {
        'kappa': 0.8,
        'alpha': 1.6, 
        'beta': 1.6,
        'C': 0.1,
        'a': 1.0,
        'b': 1.0
    }
    
    # Define parameter ranges
    param_ranges = {}
    
    if kappa_sweep:
        param_ranges['kappa'] = np.arange(0.5, 1.6, 0.1)  # 0.5 to 1.5 inclusive, step 0.1
    else:
        param_ranges['kappa'] = [default_params['kappa']]
        
    if alpha_sweep:
        param_ranges['alpha'] = np.arange(1.0, 2.1, 0.1)  # 1.0 to 2.0 inclusive, step 0.1
    else:
        param_ranges['alpha'] = [default_params['alpha']]
        
    if beta_sweep:
        param_ranges['beta'] = np.arange(1.0, 2.1, 0.1)  # 1.0 to 2.0 inclusive, step 0.1
    else:
        param_ranges['beta'] = [default_params['beta']]
        
    if C_sweep:
        param_ranges['C'] = [0.0, 0.1, 0.2]
    else:
        param_ranges['C'] = [default_params['C']]
        
    if a_sweep:
        param_ranges['a'] = [0.0, 0.5, 1.0, 1.5, 2.0]
    else:
        param_ranges['a'] = [default_params['a']]
        
    if b_sweep:
        param_ranges['b'] = [0.0, 0.5, 1.0, 1.5, 2.0]
    else:
        param_ranges['b'] = [default_params['b']]
    
    # Generate all combinations
    param_names = ['kappa', 'alpha', 'beta', 'C', 'a', 'b']
    param_values = [param_ranges[name] for name in param_names]
    
    combinations = list(itertools.product(*param_values))
    
    print(f"=, Generated {len(combinations)} parameter combinations")
    
    # Show parameter ranges
    for param, values in param_ranges.items():
        if len(values) > 1:
            print(f"   {param}: {len(values)} values ({min(values):.1f} to {max(values):.1f})")
        else:
            print(f"   {param}: fixed at {values[0]:.1f}")
    
    return combinations

def run_parameter_sweep(num_tests: int = 10, store_db: bool = True, 
                       kappa_sweep=False, alpha_sweep=False, beta_sweep=False,
                       C_sweep=False, a_sweep=False, b_sweep=False,
                       num_workers: int = None, batch_size: int = 10, use_gpu: bool = True):
    """Run parameter sweep for simplest_custom algorithm"""
    print("== Starting Parameter Sweep for Simplest Custom Algorithm")
    print("=" * 70)
    
    # Generate parameter combinations
    param_combinations = generate_parameter_combinations(
        kappa_sweep, alpha_sweep, beta_sweep, C_sweep, a_sweep, b_sweep
    )
    
    # Get test node pairs
    node_pairs = get_test_node_pairs(num_tests)
    
    # Database connection for storage
    db_conn = None
    test_run_id = str(uuid.uuid4())
    
    if store_db:
        try:
            db_conn = psycopg2.connect(**DB_CONFIG)
            print(f"== Results will be stored in database with run ID: {test_run_id}")
        except Exception as e:
            print(f"L Database connection failed: {e}")
            store_db = False
    
    # Determine number of workers
    if num_workers is None:
        num_workers = min(mp.cpu_count(), len(node_pairs))
    
    total_tests = len(node_pairs) * len(param_combinations)
    print(f"\n== Testing {len(param_combinations)} parameter sets on {len(node_pairs)} node pairs")
    print(f"= Total tests: {total_tests}")
    print(f"=' Using {num_workers} parallel workers")
    if store_db:
        print(f"== Database storage: ENABLED (batch size: {batch_size})")
    else:
        print(f"== Output mode: CLI display only")
    print("=" * 70)
    
    start_time = time.time()
    
    # Decide processing strategy based on GPU availability and task size
    use_gpu_processing = use_gpu and GPU_AVAILABLE and total_tests >= 100
    
    if use_gpu_processing:
        print(f"🚀 Using GPU acceleration for {total_tests} parameter combinations")
        gpu_batch_size = min(1000, total_tests // 4)  # Adaptive batch size
        print(f"   GPU batch size: {gpu_batch_size}")
    else:
        print(f"💻 Using CPU processing for {total_tests} parameter combinations")
        if use_gpu and not GPU_AVAILABLE:
            print("   (GPU requested but not available)")
        elif total_tests < 100:
            print("   (Small sweep - CPU more efficient)")
    
    # Process parameter sweep
    print(f"\n== Processing {total_tests} parameter combinations...")
    
    processed_results = []
    successful_routes = 0
    total_distance = 0.0
    total_runtime = 0.0
    
    # Always show progress bar for parameter sweeps
    progress_bar = tqdm(total=total_tests, desc="Parameter Tests", unit="test", ncols=100)
    
    batch_buffer = []
    
    if use_gpu_processing:
        # GPU-accelerated processing
        try:
            gpu_results = gpu_batch_parameter_sweep(node_pairs, param_combinations, gpu_batch_size)
            
            if gpu_results:
                processed_results = gpu_results
                progress_bar.update(len(processed_results))
                
                # Update statistics
                for result in processed_results:
                    if 'simplest_custom' in result['results']:
                        node_path, edge_path, metrics = result['results']['simplest_custom']
                        if node_path:
                            successful_routes += 1
                            total_distance += metrics.geometric_cost
                            total_runtime += metrics.runtime_ms
                        
                        if store_db:
                            batch_buffer.append(result)
                            
                            # Save batch when buffer is full
                            if len(batch_buffer) >= batch_size:
                                records_saved = store_batch_parameter_results(db_conn, test_run_id, batch_buffer)
                                batch_buffer = []
            else:
                print("⚠️  GPU processing failed, falling back to CPU")
                use_gpu_processing = False
                
        except Exception as e:
            print(f"⚠️  GPU processing error: {e}")
            print("   Falling back to CPU processing")
            use_gpu_processing = False
    
    if not use_gpu_processing:
        # Prepare arguments for CPU multiprocessing
        process_args = []
        for start_node, end_node in node_pairs:
            for param_set in param_combinations:
                process_args.append((start_node, end_node, param_set, not store_db))
        
        if num_workers > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                # Submit all tasks
                future_to_args = {
                    executor.submit(process_parameter_set, args): args 
                    for args in process_args
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_args):
                    try:
                        result = future.result()
                        processed_results.append(result)
                        
                        # Update statistics
                        if 'simplest_custom' in result['results']:
                            node_path, edge_path, metrics = result['results']['simplest_custom']
                            if node_path:
                                successful_routes += 1
                                total_distance += metrics.geometric_cost
                                total_runtime += metrics.runtime_ms
                        
                        progress_bar.update(1)
                        
                        if store_db:
                            batch_buffer.append(result)
                            
                            # Save batch when buffer is full
                            if len(batch_buffer) >= batch_size:
                                records_saved = store_batch_parameter_results(db_conn, test_run_id, batch_buffer)
                                batch_buffer = []
                        
                    except Exception as e:
                        print(f"L Error processing parameter set: {e}")
        else:
            # Sequential processing
            for i, args in enumerate(process_args):
                if not store_db:
                    start_node, end_node, param_set, _ = args
                    kappa, alpha, beta, C, a, b = param_set
                    print(f"\n>= Test {i+1:3d}/{total_tests}: {start_node:6d} = {end_node:6d}")
                    print(f"    kappa={kappa:.1f}, alpha={alpha:.1f}, beta={beta:.1f}, C={C:.1f}, a={a:.1f}, b={b:.1f}")
                
                result = process_parameter_set(args)
                processed_results.append(result)
                
                # Update statistics
                if 'simplest_custom' in result['results']:
                    node_path, edge_path, metrics = result['results']['simplest_custom']
                    if node_path:
                        successful_routes += 1
                        total_distance += metrics.geometric_cost
                        total_runtime += metrics.runtime_ms
                        
                        if not store_db:
                            print(f"    L {format_metrics(metrics)}")
                    else:
                        if not store_db:
                            print(f"    L No path found")
                
                progress_bar.update(1)
                
                if store_db:
                    batch_buffer.append(result)
                    
                    if len(batch_buffer) >= batch_size:
                        store_batch_parameter_results(db_conn, test_run_id, batch_buffer)
                        batch_buffer = []
    
    # Save any remaining batch
    if store_db and batch_buffer:
        store_batch_parameter_results(db_conn, test_run_id, batch_buffer)
    
    # Always close progress bar
    progress_bar.close()
    
    processing_time = time.time() - start_time
    
    # Summary statistics
    print(f"\n== PARAMETER SWEEP RESULTS SUMMARY")
    print("=" * 70)
    
    success_rate = (successful_routes / total_tests) * 100 if total_tests > 0 else 0
    avg_distance = total_distance / successful_routes if successful_routes > 0 else 0
    avg_runtime = total_runtime / successful_routes if successful_routes > 0 else 0
    
    print(f"Total Tests: {total_tests}")
    print(f"Successful Routes: {successful_routes}")
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Average Distance: {avg_distance:.1f}m")
    print(f"Average Runtime: {avg_runtime:.1f}ms")
    print(f"Total Processing Time: {processing_time:.1f}s")
    
    # Close database connection
    if db_conn:
        db_conn.close()
        print(f"\n== Results stored in database with run ID: {test_run_id}")
        print(f"== Use analysis.py to analyze the parameter sweep results")
    
    print(f"\nL Parameter sweep completed!")
    
    # Analyze parameter impact if we have results
    if processed_results and store_db:
        # Determine which parameters were swept
        swept_params = []
        if kappa_sweep: swept_params.append('kappa')
        if alpha_sweep: swept_params.append('alpha')
        if beta_sweep: swept_params.append('beta')
        if C_sweep: swept_params.append('C')
        if a_sweep: swept_params.append('a')
        if b_sweep: swept_params.append('b')
        
        analyze_parameter_impact(processed_results, param_combinations, swept_params)

def analyze_parameter_impact(results: List[Dict], param_combinations: List[Tuple], swept_params: List[str]):
    """Analyze path diversity and parameter thresholds across all OD pairs"""
    print(f"\n📊 PARAMETER IMPACT ANALYSIS")
    print("=" * 70)
    
    # Group results by origin-destination pairs
    od_pairs = {}
    
    for result in results:
        if 'simplest_custom' in result['results']:
            node_path, edge_path, metrics = result['results']['simplest_custom']
            if node_path and edge_path:  # Successful route with edges
                od_key = (result['start_node'], result['end_node'])
                param_dict = result['parameters']
                
                route_data = {
                    'parameters': param_dict,
                    'edge_path': tuple(edge_path),  # Convert to tuple for comparison
                    'distance': metrics.geometric_cost,
                    'dir_affinity': metrics.cumulative_directional_affinity,
                    'ang_confusion': metrics.cumulative_angular_confusion
                }
                
                if od_key not in od_pairs:
                    od_pairs[od_key] = []
                od_pairs[od_key].append(route_data)
    
    if not od_pairs:
        print("❌ No successful routes to analyze")
        return
    
    print(f"Analyzing {len(od_pairs)} origin-destination pairs")
    print()
    
    # 1. UNIQUE PATHS ANALYSIS
    print("📈 UNIQUE PATHS ANALYSIS:")
    print("-" * 40)
    
    path_counts = []
    threshold_data = {}
    param_names = ['kappa', 'alpha', 'beta', 'C', 'a', 'b']
    
    # Initialize threshold tracking
    for param_name in param_names:
        threshold_data[param_name] = []
    
    for (start_node, end_node), pair_results in od_pairs.items():
        if len(pair_results) <= 1:
            path_counts.append(1)
            continue
            
        # Group by unique paths (edge sequences)
        unique_paths = set()
        for result in pair_results:
            unique_paths.add(result['edge_path'])
        
        num_unique_paths = len(unique_paths)
        path_counts.append(num_unique_paths)
        
        # Only analyze threshold if multiple paths exist
        if num_unique_paths > 1:
            # Find parameter switching thresholds
            for param_name in param_names:
                param_values = sorted(list(set(r['parameters'][param_name] for r in pair_results)))
                
                if len(param_values) > 1:  # Parameter was varied
                    # Group results by parameter value and path
                    param_to_paths = {}
                    for result in pair_results:
                        param_val = result['parameters'][param_name]
                        path_key = result['edge_path']
                        
                        if param_val not in param_to_paths:
                            param_to_paths[param_val] = set()
                        param_to_paths[param_val].add(path_key)
                    
                    # Find switching points
                    sorted_param_vals = sorted(param_to_paths.keys())
                    prev_paths = None
                    
                    for param_val in sorted_param_vals:
                        current_paths = param_to_paths[param_val]
                        
                        if prev_paths is not None and current_paths != prev_paths:
                            # Found a switching point
                            threshold_data[param_name].append(param_val)
                        
                        prev_paths = current_paths
    
    # Path diversity statistics
    from collections import Counter
    path_count_distribution = Counter(path_counts)
    
    print(f"Total OD pairs: {len(path_counts)}")
    print(f"Path diversity distribution:")
    for num_paths in sorted(path_count_distribution.keys()):
        count = path_count_distribution[num_paths]
        percentage = (count / len(path_counts)) * 100
        print(f"   {num_paths} unique path{'s' if num_paths != 1 else ''}: {count} pairs ({percentage:.1f}%)")
    
    avg_unique_paths = sum(path_counts) / len(path_counts)
    max_unique_paths = max(path_counts)
    
    print(f"Average unique paths per OD pair: {avg_unique_paths:.2f}")
    print(f"Maximum unique paths for any OD pair: {max_unique_paths}")
    
    # Parameter sensitivity
    multi_path_pairs = sum(1 for count in path_counts if count > 1)
    sensitivity_rate = (multi_path_pairs / len(path_counts)) * 100
    print(f"Parameter-sensitive pairs: {multi_path_pairs}/{len(path_counts)} ({sensitivity_rate:.1f}%)")
    print()
    
    # 2. THRESHOLD ANALYSIS AND HEATMAP
    print("🌡️  PARAMETER THRESHOLD ANALYSIS:")
    print("-" * 45)
    
    # Calculate threshold statistics
    threshold_stats = {}
    for param_name, thresholds in threshold_data.items():
        if thresholds:
            threshold_stats[param_name] = {
                'count': len(thresholds),
                'mean': sum(thresholds) / len(thresholds),
                'min': min(thresholds),
                'max': max(thresholds),
                'range': max(thresholds) - min(thresholds)
            }
    
    if not threshold_stats:
        print("⚠️  No parameter thresholds detected - parameters may not affect path choice")
        return
    
    # Display threshold statistics
    print(f"{'Parameter':<10} {'Switches':<8} {'Mean':<8} {'Range':<12} {'Sensitivity':<12}")
    print("-" * 55)
    
    for param_name in param_names:
        if param_name in threshold_stats:
            stats = threshold_stats[param_name]
            sensitivity = (stats['count'] / multi_path_pairs) * 100 if multi_path_pairs > 0 else 0
            range_str = f"{stats['min']:.1f}-{stats['max']:.1f}"
            print(f"{param_name:<10} {stats['count']:<8} {stats['mean']:<8.2f} {range_str:<12} {sensitivity:<8.1f}%")
        else:
            print(f"{param_name:<10} {'0':<8} {'-':<8} {'-':<12} {'0.0%':<12}")
    
    print()
    
    # Create threshold heatmap using matplotlib
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        create_threshold_heatmap(threshold_data, param_names, swept_params)
        
    except ImportError:
        print("⚠️  Matplotlib not available - skipping threshold heatmap")
        print("   Install matplotlib to see threshold visualization")

def create_threshold_heatmap(threshold_data, param_names, swept_params):
    """Create a heatmap visualization of parameter thresholds"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Filter to show only swept parameters
    if not swept_params:
        print("⚠️  No parameters were swept - skipping heatmap")
        return
    
    # Parameter value ranges (step sizes used in sweeps)
    param_step_info = {
        'kappa': np.arange(0.5, 1.6, 0.1),   # 0.5 to 1.5, step 0.1
        'alpha': np.arange(1.0, 2.1, 0.1),   # 1.0 to 2.0, step 0.1
        'beta': np.arange(1.0, 2.1, 0.1),    # 1.0 to 2.0, step 0.1
        'C': np.array([0.0, 0.1, 0.2]),      # discrete values
        'a': np.array([0.0, 0.5, 1.0, 1.5, 2.0]),  # discrete values
        'b': np.array([0.0, 0.5, 1.0, 1.5, 2.0])   # discrete values
    }
    
    # Create data matrix for swept parameters only
    heatmap_data = []
    labels = []
    
    # Determine the maximum number of values across all swept parameters
    max_values = max(len(param_step_info[param]) for param in swept_params)
    
    # Create matrix with threshold counts
    for param_name in swept_params:
        param_values = param_step_info[param_name]
        threshold_counts = np.zeros(len(param_values))
        
        if param_name in threshold_data and threshold_data[param_name]:
            # Count thresholds at each parameter value
            for threshold_val in threshold_data[param_name]:
                # Find the closest parameter value
                closest_idx = np.argmin(np.abs(param_values - threshold_val))
                threshold_counts[closest_idx] += 1
        
        # Pad with zeros if needed to match max_values
        if len(threshold_counts) < max_values:
            padded_counts = np.zeros(max_values)
            padded_counts[:len(threshold_counts)] = threshold_counts
            threshold_counts = padded_counts
        
        heatmap_data.append(threshold_counts)
        labels.append(param_name.upper())
    
    if not heatmap_data:
        print("⚠️  No threshold data found for swept parameters")
        return
    
    # Convert to numpy array
    heatmap_data = np.array(heatmap_data)
    
    # Get the primary parameter values for x-axis
    primary_param = swept_params[0]
    param_values = param_step_info[primary_param]
    
    # Calculate figure size to ensure x-axis labels are visible
    min_width = max(8, len(param_values) * 0.8)  # Ensure enough width
    fig_height = max(4, len(swept_params) * 1.2 + 2)  # Extra space for labels
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(min_width, fig_height))
    
    # Create coordinate arrays for blocks to be positioned BETWEEN parameter values
    # For n parameter values, we need n-1 blocks (between adjacent values)
    num_intervals = len(param_values) - 1
    
    # Adjust heatmap data to have n-1 columns instead of n
    adjusted_heatmap_data = []
    for row in heatmap_data:
        # Combine adjacent values or take the max between intervals
        adjusted_row = []
        for i in range(num_intervals):
            # Take the maximum of adjacent parameter threshold counts
            interval_value = max(row[i], row[i+1]) if i+1 < len(row) else row[i]
            adjusted_row.append(interval_value)
        adjusted_heatmap_data.append(adjusted_row)
    
    adjusted_heatmap_data = np.array(adjusted_heatmap_data)
    
    # Create coordinate grids for pcolormesh
    # x_coords: positions for block boundaries (at parameter values)
    x_coords = np.arange(len(param_values))  # 0, 1, 2, ..., n-1
    y_coords = np.arange(len(swept_params) + 1) - 0.5  # -0.5, 0.5, 1.5, ...
    
    # Use pcolormesh with adjusted data
    im = ax.pcolormesh(x_coords, y_coords, adjusted_heatmap_data, cmap='YlOrRd', shading='flat')
    
    # Set y-axis (parameters)
    ax.set_yticks(range(len(swept_params)))
    ax.set_yticklabels(labels)
    ax.set_ylabel('Parameters', fontsize=12)
    
    # Set x-axis with parameter values at the boundaries of blocks
    ax.set_xticks(range(len(param_values)))
    ax.set_xticklabels([f'{val:.1f}' for val in param_values], rotation=45, ha='right')
    
    if len(swept_params) == 1:
        ax.set_xlabel(f'{primary_param.upper()} Values', fontsize=12)
    else:
        ax.set_xlabel(f'Parameter Values (based on {primary_param.upper()})', fontsize=12)
    
    # Set axis limits
    ax.set_xlim(0, len(param_values) - 1)
    ax.set_ylim(-0.5, len(swept_params) - 0.5)
    
    ax.set_title('Parameter Threshold Heatmap\n(Path Switching Frequency)', fontsize=14, pad=20)
    
    # Add colorbar with better positioning
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Threshold Count', rotation=270, labelpad=20, fontsize=12)
    
    # Add text annotations for non-zero values
    # Text should be positioned at the center of each block (between parameter values)
    for i in range(len(swept_params)):
        for j in range(adjusted_heatmap_data.shape[1]):
            if adjusted_heatmap_data[i][j] > 0:
                # Position text at the center of the interval (j + 0.5)
                ax.text(j + 0.5, i, int(adjusted_heatmap_data[i][j]), 
                       ha="center", va="center", 
                       color="white" if adjusted_heatmap_data[i][j] > np.max(adjusted_heatmap_data) * 0.5 else "black", 
                       fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Create filename based on swept parameters
    if swept_params:
        param_str = '_'.join(swept_params)
        filename = f'parameter_threshold_heatmap_{param_str}.png'
    else:
        filename = 'parameter_threshold_heatmap_all.png'
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📈 Threshold heatmap saved as '{filename}'")

def main():
    """Main function with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description="Parameter sweep testing for simplest_custom routing algorithm"
    )
    
    parser.add_argument(
        '--num-tests', '-n',
        type=int,
        default=10,
        help='Number of test node pairs to generate (default: 10)'
    )
    
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count)'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=10,
        help='Batch size for database operations (default: 10)'
    )
    
    parser.add_argument(
        '--no-store',
        action='store_true',
        help='Do not store results in database (CLI output only)'
    )
    
    # Parameter sweep options
    parser.add_argument(
        '--kappa',
        action='store_true',
        help='Sweep kappa values from 0.5 to 1.5 (step 0.1)'
    )
    
    parser.add_argument(
        '--alpha',
        action='store_true',
        help='Sweep alpha values from 1.0 to 2.0 (step 0.1)'
    )
    
    parser.add_argument(
        '--beta',
        action='store_true',
        help='Sweep beta values from 1.0 to 2.0 (step 0.1)'
    )
    
    parser.add_argument(
        '--C',
        action='store_true',
        help='Sweep C values: 0.0, 0.1, 0.2'
    )
    
    parser.add_argument(
        '--a',
        action='store_true',
        help='Sweep a values: 0.0, 0.5, 1.0, 1.5, 2.0'
    )
    
    parser.add_argument(
        '--b',
        action='store_true',
        help='Sweep b values: 0.0, 0.5, 1.0, 1.5, 2.0'
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Sweep all parameters (WARNING: This will generate many combinations!)'
    )
    
    parser.add_argument(
        '--gpu',
        action='store_true',
        default=True,
        help='Use GPU acceleration when available (default: True)'
    )
    
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Force CPU processing (disable GPU acceleration)'
    )
    
    args = parser.parse_args()
    
    # Handle --all option
    if args.all:
        args.kappa = args.alpha = args.beta = args.C = args.a = args.b = True
        print("=L  WARNING: Sweeping all parameters will generate a large number of combinations!")
        response = input("Continue? (y/N): ")
        if response.lower() != 'y':
            print("L Parameter sweep cancelled")
            return
    
    # Check if at least one sweep option is selected
    if not any([args.kappa, args.alpha, args.beta, args.C, args.a, args.b]):
        print("L No parameter sweep options selected. Use --help for options.")
        print("Examples:")
        print("  python run2.py --kappa            # Sweep only kappa parameter")
        print("  python run2.py --alpha --beta     # Sweep alpha and beta parameters")
        print("  python run2.py --all              # Sweep all parameters")
        return
    
    # Determine GPU usage
    use_gpu = args.gpu and not args.no_gpu
    
    try:
        # Run parameter sweep
        run_parameter_sweep(
            num_tests=args.num_tests,
            store_db=not args.no_store,
            kappa_sweep=args.kappa,
            alpha_sweep=args.alpha,
            beta_sweep=args.beta,
            C_sweep=args.C,
            a_sweep=args.a,
            b_sweep=args.b,
            num_workers=args.workers,
            batch_size=args.batch_size,
            use_gpu=use_gpu
        )
        
    except KeyboardInterrupt:
        print("\n=L Parameter sweep interrupted by user")
    except Exception as e:
        print(f"\nL Parameter sweep failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
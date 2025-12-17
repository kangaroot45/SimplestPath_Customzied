#!/usr/bin/env python3
"""
Validation script to test that path edges comply with path nodes.

This script validates that:
1. Each edge connects consecutive nodes in the path
2. Edge count = node count - 1 for valid paths
3. Edge source/target nodes match the node sequence
4. All algorithms produce consistent edge-node relationships
"""

import psycopg2
import json
import os
from router import Router
from typing import List, Tuple, Dict, Any

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

def get_edge_details(cur, edge_id: int) -> Tuple[int, int]:
    """Get source and target nodes for an edge"""
    cur.execute("SELECT source, target FROM road_network WHERE id = %s", (edge_id,))
    result = cur.fetchone()
    return result if result else (None, None)

def validate_path_compliance(node_path: List[int], edge_path: List[int], cur) -> Dict[str, Any]:
    """
    Validate that edge path complies with node path.
    
    Returns validation results with details about any issues found.
    """
    validation = {
        'valid': True,
        'issues': [],
        'details': {
            'node_count': len(node_path),
            'edge_count': len(edge_path),
            'expected_edge_count': max(0, len(node_path) - 1)
        }
    }
    
    # Check basic counts
    expected_edge_count = len(node_path) - 1 if len(node_path) > 0 else 0
    if len(edge_path) != expected_edge_count:
        validation['valid'] = False
        validation['issues'].append(
            f"Edge count mismatch: got {len(edge_path)}, expected {expected_edge_count}"
        )
    
    if len(node_path) < 2:
        if len(edge_path) != 0:
            validation['valid'] = False
            validation['issues'].append("Empty/single node path should have 0 edges")
        return validation
    
    # Validate each edge connects consecutive nodes
    edge_details = []
    for i, edge_id in enumerate(edge_path):
        if i >= len(node_path) - 1:
            validation['valid'] = False
            validation['issues'].append(f"Edge {i} beyond valid node range")
            continue
            
        current_node = node_path[i]
        next_node = node_path[i + 1]
        
        # Get edge source and target
        source, target = get_edge_details(cur, edge_id)
        if source is None or target is None:
            validation['valid'] = False
            validation['issues'].append(f"Edge {edge_id} not found in database")
            continue
        
        edge_details.append({
            'edge_id': edge_id,
            'source': source,
            'target': target,
            'expected_nodes': (current_node, next_node)
        })
        
        # Check if edge connects the consecutive nodes
        connects_correctly = (
            (source == current_node and target == next_node) or
            (source == next_node and target == current_node)  # Undirected edge
        )
        
        if not connects_correctly:
            validation['valid'] = False
            validation['issues'].append(
                f"Edge {edge_id} ({source}→{target}) doesn't connect nodes {current_node}→{next_node}"
            )
    
    validation['details']['edge_details'] = edge_details
    return validation

def test_algorithm_consistency(start_node: int, end_node: int) -> Dict[str, Any]:
    """Test all algorithms for edge-node path consistency"""
    print(f"\n🧪 Testing path consistency for route {start_node} → {end_node}")
    
    router = Router(verbose=False)
    results = router.find_routes(start_node, end_node)
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    algorithm_validations = {}
    
    try:
        for algorithm, (node_path, edge_path, metrics) in results.items():
            print(f"  📋 Validating {algorithm}...")
            
            if not node_path:
                print(f"    ❌ {algorithm}: No path found")
                algorithm_validations[algorithm] = {
                    'valid': True,  # No path is valid
                    'no_path': True,
                    'issues': []
                }
                continue
            
            validation = validate_path_compliance(node_path, edge_path, cur)
            algorithm_validations[algorithm] = validation
            
            if validation['valid']:
                print(f"    ✅ {algorithm}: Path valid ({len(node_path)} nodes, {len(edge_path)} edges)")
            else:
                print(f"    ❌ {algorithm}: Path invalid - {len(validation['issues'])} issues")
                for issue in validation['issues']:
                    print(f"       • {issue}")
                    
                # Show first few edge details for debugging
                if 'edge_details' in validation['details']:
                    print(f"       Edge details (first 3):")
                    for i, detail in enumerate(validation['details']['edge_details'][:3]):
                        print(f"         {i}: Edge {detail['edge_id']} ({detail['source']}→{detail['target']}) for nodes {detail['expected_nodes']}")
    
    finally:
        cur.close()
        conn.close()
    
    return algorithm_validations

def test_database_stored_paths(limit: int = 5) -> Dict[str, Any]:
    """Test paths stored in database for compliance"""
    print(f"\n🗄️  Testing {limit} stored paths from database...")
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    stored_validations = {}
    
    try:
        # Get recent test results with both node and edge paths
        cur.execute("""
            SELECT test_run_id, start_node, end_node, algorithm, path_nodes, path_edges
            FROM test_results 
            WHERE path_nodes IS NOT NULL AND path_edges IS NOT NULL
            AND success = true
            ORDER BY created_at DESC
            LIMIT %s
        """, (limit,))
        
        stored_results = cur.fetchall()
        
        if not stored_results:
            print("  ⚠️  No stored paths found in database")
            return {}
        
        for i, (run_id, start_node, end_node, algorithm, path_nodes_json, path_edges_json) in enumerate(stored_results):
            # Parse JSON paths
            if isinstance(path_nodes_json, str):
                node_path = json.loads(path_nodes_json)
            else:
                node_path = path_nodes_json
                
            if isinstance(path_edges_json, str):
                edge_path = json.loads(path_edges_json)
            else:
                edge_path = path_edges_json
            
            key = f"{algorithm}_{start_node}_{end_node}"
            print(f"  📋 Validating stored path {i+1}: {algorithm} {start_node}→{end_node}")
            
            validation = validate_path_compliance(node_path, edge_path, cur)
            stored_validations[key] = validation
            
            if validation['valid']:
                print(f"    ✅ Stored path valid ({len(node_path)} nodes, {len(edge_path)} edges)")
            else:
                print(f"    ❌ Stored path invalid - {len(validation['issues'])} issues")
                for issue in validation['issues'][:3]:  # Show first 3 issues
                    print(f"       • {issue}")
    
    finally:
        cur.close()
        conn.close()
    
    return stored_validations

def run_comprehensive_validation():
    """Run comprehensive path validation tests"""
    print("🚀 Starting Comprehensive Path Edge-Node Validation")
    print("=" * 60)
    
    # Test with a few sample node pairs
    test_pairs = [
        (1, 100),
        (1000, 2000),
        (50000, 60000)
    ]
    
    all_validations = {}
    total_tests = 0
    failed_tests = 0
    
    # Test fresh algorithm runs
    for start_node, end_node in test_pairs:
        validations = test_algorithm_consistency(start_node, end_node)
        all_validations[f"fresh_{start_node}_{end_node}"] = validations
        
        for algorithm, validation in validations.items():
            if 'no_path' in validation and validation['no_path']:
                continue  # Skip no-path results
            total_tests += 1
            if not validation['valid']:
                failed_tests += 1
    
    # Test stored database paths
    stored_validations = test_database_stored_paths(10)
    all_validations['stored_paths'] = stored_validations
    
    for validation in stored_validations.values():
        total_tests += 1
        if not validation['valid']:
            failed_tests += 1
    
    # Summary
    print(f"\n📊 VALIDATION SUMMARY")
    print("=" * 30)
    print(f"Total tests: {total_tests}")
    print(f"Failed tests: {failed_tests}")
    print(f"Success rate: {((total_tests - failed_tests) / total_tests * 100):.1f}%" if total_tests > 0 else "No tests")
    
    if failed_tests == 0:
        print("🎉 ALL TESTS PASSED - Edge paths comply perfectly with node paths!")
    else:
        print(f"⚠️  {failed_tests} tests failed - Edge-node compliance issues detected")
        
        # Show summary of failure types
        issue_types = {}
        for test_group, validations in all_validations.items():
            if isinstance(validations, dict):
                for test_name, validation in validations.items():
                    if not validation.get('valid', True):
                        for issue in validation.get('issues', []):
                            issue_type = issue.split(':')[0] if ':' in issue else issue
                            issue_types[issue_type] = issue_types.get(issue_type, 0) + 1
        
        print(f"\n📋 Issue Types:")
        for issue_type, count in sorted(issue_types.items(), key=lambda x: x[1], reverse=True):
            print(f"  • {issue_type}: {count} occurrences")
    
    return all_validations

if __name__ == "__main__":
    try:
        run_comprehensive_validation()
    except KeyboardInterrupt:
        print("\n⏹️  Validation interrupted by user")
    except Exception as e:
        print(f"\n❌ Validation failed with error: {e}")
        import traceback
        traceback.print_exc()
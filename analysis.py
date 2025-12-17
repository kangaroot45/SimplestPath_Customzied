#!/usr/bin/env python3
"""
Analysis script for routing algorithm performance comparison.

Creates scatterplots comparing two variables from the test results:
- geometric_cost
- intersections_count  
- directional_affinity
- angular_confusion
- runtime_ms

Data is categorized by four algorithms in different colors.
"""

import psycopg2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
from typing import Dict, List, Tuple, Optional

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

# Available variables for analysis
AVAILABLE_VARIABLES = {
    'geometric_cost': 'Distance (m)',
    'intersections_count': 'Intersections Count',
    'directional_affinity': 'Directional Affinity',
    'angular_confusion': 'Angular Confusion',
    'runtime_ms': 'Runtime (ms)',
    'directional_affinity_per_intersection': 'Dir. Affinity / Intersection',
    'angular_confusion_per_intersection': 'Ang. Confusion / Intersection',
    'cognitive_score': 'Cognitive Score',
    'total_cognitive_score': 'Total Cognitive Score (C-a*DirAff+b*AngConf)',
    'relative_geometric_cost': 'Relative Distance (vs Dijkstra)',
    'relative_intersections_count': 'Relative Intersections (vs Dijkstra)',
    'relative_directional_affinity': 'Relative Dir.Affinity (vs Dijkstra)',
    'relative_angular_confusion': 'Relative Ang.Confusion (vs Dijkstra)',
    'relative_runtime_ms': 'Relative Runtime (vs Dijkstra)',
    'relative_cognitive_score': 'Relative Cognitive Score (vs Dijkstra)'
}

# Algorithm colors for consistent visualization
ALGORITHM_COLORS = {
    'dijkstra': '#1f77b4',          # blue
    'a_star': '#ff7f0e',            # orange
    'simplest_default': '#2ca02c',   # green
    'simplest_custom': '#d62728'     # red
}

def load_test_data(run_id: str = None, C: float = 1.0, a: float = 1.0, b: float = 1.0, filter_simplest: bool = False) -> pd.DataFrame:
    """
    Load test results from database.
    
    Args:
        run_id: Specific test run ID to load. If None, loads all successful results.
        C: Base transition cost for cognitive score calculation
        a: Directional affinity weight for cognitive score calculation  
        b: Angular confusion weight for cognitive score calculation
        filter_simplest: If True, only load simplest_default and simplest_custom results
        
    Returns:
        DataFrame with test results
    """
    conn = psycopg2.connect(**DB_CONFIG)
    
    try:
        if run_id:
            query = """
                SELECT test_run_id, start_node, end_node, algorithm,
                       geometric_cost, intersections_count, 
                       directional_affinity, angular_confusion, runtime_ms,
                       cognitive_score,
                       relative_geometric_cost, relative_intersections_count,
                       relative_directional_affinity, relative_angular_confusion,
                       relative_runtime_ms, relative_cognitive_score
                FROM test_results
                WHERE test_run_id = %s AND success = true
            """
            df = pd.read_sql_query(query, conn, params=(run_id,))
        else:
            query = """
                SELECT test_run_id, start_node, end_node, algorithm,
                       geometric_cost, intersections_count, 
                       directional_affinity, angular_confusion, runtime_ms,
                       cognitive_score,
                       relative_geometric_cost, relative_intersections_count,
                       relative_directional_affinity, relative_angular_confusion,
                       relative_runtime_ms, relative_cognitive_score
                FROM test_results
                WHERE success = true
            """
            df = pd.read_sql_query(query, conn)
        
        # Filter to only simplest algorithms if requested
        if filter_simplest and not df.empty:
            df = df[df['algorithm'].isin(['simplest_default', 'simplest_custom'])].copy()
            if df.empty:
                print("❌ No simplest_default or simplest_custom algorithm results found")
                return pd.DataFrame()
        
        # Calculate derived metrics
        if not df.empty:
            # Per-intersection metrics
            df['directional_affinity_per_intersection'] = df['directional_affinity'] / df['intersections_count'].replace(0, 1)
            df['angular_confusion_per_intersection'] = df['angular_confusion'] / df['intersections_count'].replace(0, 1)
            
            # Calculate total cognitive score if not already in database
            # Cognitive score should be the sum of costs at each intersection
            # At each intersection: C - a*A_ij + b*B_jk
            # Total score = sum over all intersections
            if 'cognitive_score' not in df.columns or df['cognitive_score'].isna().any():
                # Simple cognitive score: assumes C=1 for each intersection, a=1, b=1
                # Total = intersections_count * C - total_dir_aff + total_ang_conf
                df['cognitive_score'] = df['intersections_count'] - df['directional_affinity'] + df['angular_confusion']
            
            # Total cognitive score with weights
            # Sum of (C - a*A_ij + b*B_jk) for each intersection
            # = intersections_count * C - a * total_dir_aff + b * total_ang_conf
            df['total_cognitive_score'] = df['intersections_count'] * C - a * df['directional_affinity'] + b * df['angular_confusion']
        
        print(f"== Loaded {len(df)} successful test results")
        print(f"== Found {df['test_run_id'].nunique()} unique test runs")
        print(f"== Algorithms: {', '.join(df['algorithm'].unique())}")
        
        return df
        
    except Exception as e:
        print(f"L Error loading test data: {e}")
        return pd.DataFrame()
    finally:
        conn.close()

def create_scatterplot(df: pd.DataFrame, x_var: str, y_var: str, 
                      save_path: str = None, show_plot: bool = True):
    """
    Create scatterplot comparing two variables across algorithms.
    
    Args:
        df: DataFrame with test results
        x_var: X-axis variable name
        y_var: Y-axis variable name
        save_path: Optional path to save the plot
        show_plot: Whether to display the plot
    """
    if df.empty:
        print("L No data to plot")
        return
    
    if x_var not in df.columns or y_var not in df.columns:
        print(f"L Variables {x_var} or {y_var} not found in data")
        print(f"Available columns: {', '.join(df.columns)}")
        return
    
    # Set up the plot style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Shuffle all data points to randomize drawing order
    df_shuffled = df.sample(frac=1).reset_index(drop=True)
    
    # Create color array based on shuffled algorithm order
    colors = [ALGORITHM_COLORS.get(algo, '#333333') for algo in df_shuffled['algorithm']]
    
    # Plot all points at once in shuffled order
    plt.scatter(
        df_shuffled[x_var], 
        df_shuffled[y_var],
        c=colors,
        alpha=0.7,
        s=20,
        edgecolors='white',
        linewidth=0.5
    )
    
    # Add legend by plotting invisible points for each algorithm
    for algorithm in df['algorithm'].unique():
        plt.scatter([], [], 
                   label=algorithm.replace('_', ' ').title(),
                   color=ALGORITHM_COLORS.get(algorithm, '#333333'),
                   alpha=0.7,
                   s=20,
                   edgecolors='white',
                   linewidth=0.5)
    
    # Customize the plot
    plt.xlabel(AVAILABLE_VARIABLES.get(x_var, x_var), fontsize=12)
    plt.ylabel(AVAILABLE_VARIABLES.get(y_var, y_var), fontsize=12)
    plt.title(f'{AVAILABLE_VARIABLES.get(y_var, y_var)} vs {AVAILABLE_VARIABLES.get(x_var, x_var)}\n'
              f'Routing Algorithm Performance Comparison', fontsize=14, pad=20)
    
    # Add legend
    plt.legend(title='Algorithm', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Add statistics annotation
    stats_text = f'Total routes: {len(df)}\n'
    for algo in df['algorithm'].unique():
        count = len(df[df['algorithm'] == algo])
        stats_text += f'{algo}: {count}\n'
    
    #plt.text(0.02, 0.98, stats_text.strip(), 
    #         transform=ax.transAxes, 
    #         verticalalignment='top',
    #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    #         fontsize=9)
    
    # Adjust layout to prevent legend cutoff
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"== Plot saved to: {save_path}")
    
    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()

def create_correlation_matrix(df: pd.DataFrame, save_path: str = None, show_plot: bool = True):
    """
    Create correlation matrix heatmap for all numeric variables.
    
    Args:
        df: DataFrame with test results
        save_path: Optional path to save the plot
        show_plot: Whether to display the plot
    """
    if df.empty:
        print("L No data to analyze")
        return
    
    # Select numeric columns
    numeric_cols = ['geometric_cost', 'intersections_count', 
                   'directional_affinity', 'angular_confusion', 'runtime_ms',
                   'directional_affinity_per_intersection', 'angular_confusion_per_intersection',
                   'cognitive_score', 'total_cognitive_score',
                   'relative_geometric_cost', 'relative_intersections_count',
                   'relative_directional_affinity', 'relative_angular_confusion',
                   'relative_runtime_ms', 'relative_cognitive_score']
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(numeric_cols) < 2:
        print("L Not enough numeric variables for correlation analysis")
        return
    
    # Calculate correlation matrix
    corr_matrix = df[numeric_cols].corr()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, 
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True,
                fmt='.2f',
                cbar_kws={"shrink": .5})
    
    plt.title('Correlation Matrix: Routing Algorithm Metrics', fontsize=14, pad=20)
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"== Correlation matrix saved to: {save_path}")
    
    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()

def analyze_intersection_metrics(start_node: int, end_node: int, algorithm: str = 'simplest_custom', 
                               run_id: str = None, kappa: float = 0.8, alpha: float = 1.6, beta: float = 1.6):
    """
    Analyze directional affinity and angular confusion per intersection for a specific path.
    
    Args:
        start_node: Starting node ID
        end_node: Ending node ID  
        algorithm: Algorithm to analyze ('dijkstra', 'a_star', 'simplest_default', 'simplest_custom')
        run_id: Specific test run ID (if None, uses most recent)
        kappa: Directional deviation exponent for manual calculation
        alpha: Directional affinity decay rate for manual calculation
        beta: Angular confusion decay rate for manual calculation
    """
    conn = psycopg2.connect(**DB_CONFIG)
    
    try:
        # Get the specific path from test results
        if run_id:
            query = """
                SELECT path_nodes, path_edges, geometric_cost, intersections_count,
                       directional_affinity, angular_confusion, runtime_ms
                FROM test_results
                WHERE test_run_id = %s AND start_node = %s AND end_node = %s 
                      AND algorithm = %s AND success = true
                LIMIT 1
            """
            params = (run_id, start_node, end_node, algorithm)
        else:
            query = """
                SELECT path_nodes, path_edges, geometric_cost, intersections_count,
                       directional_affinity, angular_confusion, runtime_ms
                FROM test_results
                WHERE start_node = %s AND end_node = %s AND algorithm = %s AND success = true
                ORDER BY created_at DESC
                LIMIT 1
            """
            params = (start_node, end_node, algorithm)
        
        cur = conn.cursor()
        cur.execute(query, params)
        result = cur.fetchone()
        
        if not result:
            print(f"❌ No path found for {start_node} → {end_node} using {algorithm}")
            return
        
        path_nodes_json, path_edges_json, total_distance, total_intersections, total_dir_aff, total_ang_conf, runtime = result
        
        # Parse JSON data
        import json
        if isinstance(path_nodes_json, str):
            path_nodes = json.loads(path_nodes_json)
        else:
            path_nodes = path_nodes_json
            
        if isinstance(path_edges_json, str):
            path_edges = json.loads(path_edges_json)
        else:
            path_edges = path_edges_json
        
        print(f"📍 Path Analysis: {start_node} → {end_node} ({algorithm})")
        print("=" * 70)
        print(f"Total Distance: {total_distance:.1f}m")
        print(f"Total Intersections: {total_intersections}")
        print(f"Total Directional Affinity: {total_dir_aff:.3f}")
        print(f"Total Angular Confusion: {total_ang_conf:.3f}")
        print(f"Runtime: {runtime:.1f}ms")
        print(f"Path Length: {len(path_nodes)} nodes, {len(path_edges)} edges")
        print()
        
        # Get detailed intersection analysis
        print("🔍 Per-Intersection Analysis:")
        print("-" * 70)
        print(f"{'Node':<8} {'Type':<12} {'Degree':<6} {'Dir.Aff':<8} {'Ang.Conf':<9} {'Cumulative'}")
        print("-" * 70)
        
        # Get node features and segment angles for detailed calculation
        cur.execute("""
            SELECT node_id, intersection_type, degree
            FROM node_features
            WHERE node_id = ANY(%s)
        """, (path_nodes,))
        
        node_features = {row[0]: {'type': row[1], 'degree': row[2]} for row in cur.fetchall()}
        
        # Get segment angles for the path
        edge_pairs = [(path_edges[i], path_edges[i+1]) for i in range(len(path_edges)-1)]
        via_nodes = path_nodes[1:-1]  # Intermediate nodes
        
        cumulative_dir_aff = 0.0
        cumulative_ang_conf = 0.0
        
        for i, (via_node, (prev_edge, curr_edge)) in enumerate(zip(via_nodes, edge_pairs)):
            node_info = node_features.get(via_node, {'type': 'unknown', 'degree': 0})
            
            # Get angle between consecutive edges
            cur.execute("""
                SELECT angle_normalized
                FROM segment_angles
                WHERE node_id = %s AND 
                      ((entering_id = %s AND exiting_id = %s) OR 
                       (entering_id = %s AND exiting_id = %s))
            """, (via_node, prev_edge, curr_edge, curr_edge, prev_edge))
            
            angle_result = cur.fetchone()
            
            if angle_result:
                angle_normalized = angle_result[0]
                
                # Calculate directional affinity for this transition
                import math
                # Ensure angle deviation is non-negative
                deviation = max(0.0, 1 - abs(angle_normalized))
                D_ij = math.pow(deviation, kappa)
                A_ij = math.exp(-alpha * D_ij)
                cumulative_dir_aff += A_ij
                
                # Calculate angular confusion for this node
                cur.execute("""
                    SELECT COUNT(*) 
                    FROM road_network r
                    WHERE (r.source = %s OR r.target = %s) AND r.id NOT IN (%s, %s)
                """, (via_node, via_node, prev_edge, curr_edge))
                
                alt_edges_count = cur.fetchone()[0]
                
                # Estimate angular confusion (simplified)
                if alt_edges_count > 0:
                    # This is a simplified calculation - actual confusion depends on specific angles
                    avg_confusion_per_alt = math.exp(-beta * 0.5)  # Rough estimate
                    node_ang_conf = alt_edges_count * avg_confusion_per_alt
                    cumulative_ang_conf += node_ang_conf
                else:
                    node_ang_conf = 0.0
                
                print(f"{via_node:<8} {node_info['type']:<12} {node_info['degree']:<6} "
                      f"{A_ij:<8.3f} {node_ang_conf:<9.3f} {cumulative_dir_aff:.3f} / {cumulative_ang_conf:.3f}")
            else:
                print(f"{via_node:<8} {node_info['type']:<12} {node_info['degree']:<6} "
                      f"{'N/A':<8} {'N/A':<9} {cumulative_dir_aff:.3f} / {cumulative_ang_conf:.3f}")
        
        print("-" * 70)
        print(f"Final Calculated: Dir.Aff={cumulative_dir_aff:.3f}, Ang.Conf={cumulative_ang_conf:.3f}")
        print(f"Stored Values:    Dir.Aff={total_dir_aff:.3f}, Ang.Conf={total_ang_conf:.3f}")
        
        # Show path preview
        print(f"\n🛤️  Path Preview:")
        if len(path_nodes) <= 10:
            print(f"   {' → '.join(map(str, path_nodes))}")
        else:
            print(f"   {' → '.join(map(str, path_nodes[:5]))} ... {' → '.join(map(str, path_nodes[-3:]))}")
        
    except Exception as e:
        print(f"❌ Error analyzing intersection metrics: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()

def analyze_intersection_summary(run_id: str = None, min_intersections: int = 3, filter_simplest: bool = False):
    """
    Analyze directional affinity and angular confusion per intersection across all algorithms.
    
    Args:
        run_id: Specific test run ID (if None, uses all runs)
        min_intersections: Minimum number of intersections to include in analysis
        filter_simplest: If True, only analyze simplest_default and simplest_custom
    """
    conn = psycopg2.connect(**DB_CONFIG)
    
    try:
        # Get all successful routes with their metrics
        if run_id:
            query = """
                SELECT start_node, end_node, algorithm, intersections_count,
                       directional_affinity, angular_confusion, path_nodes
                FROM test_results
                WHERE test_run_id = %s AND success = true AND intersections_count >= %s
                ORDER BY algorithm, intersections_count
            """
            params = (run_id, min_intersections)
        else:
            query = """
                SELECT start_node, end_node, algorithm, intersections_count,
                       directional_affinity, angular_confusion, path_nodes
                FROM test_results
                WHERE success = true AND intersections_count >= %s
                ORDER BY algorithm, intersections_count
            """
            params = (min_intersections,)
        
        df = pd.read_sql_query(query, conn, params=params)
        
        # Filter to only simplest algorithms if requested
        if filter_simplest and not df.empty:
            df = df[df['algorithm'].isin(['simplest_default', 'simplest_custom'])].copy()
        
        if df.empty:
            if filter_simplest:
                print(f"❌ No simplest algorithm routes found with at least {min_intersections} intersections")
            else:
                print(f"❌ No routes found with at least {min_intersections} intersections")
            return
        
        print(f"📊 Intersection Metrics Summary")
        if run_id:
            print(f"Run ID: {run_id}")
        print("=" * 80)
        print(f"Routes analyzed: {len(df)} (with ≥{min_intersections} intersections)")
        print(f"Algorithms: {', '.join(df['algorithm'].unique())}")
        print()
        
        # Calculate per-intersection averages
        df['dir_aff_per_intersection'] = df['directional_affinity'] / df['intersections_count']
        df['ang_conf_per_intersection'] = df['angular_confusion'] / df['intersections_count']
        
        # Summary statistics by algorithm
        print("🔍 Average Metrics Per Intersection by Algorithm:")
        print("-" * 80)
        print(f"{'Algorithm':<18} {'Routes':<7} {'Avg Dir.Aff':<12} {'Avg Ang.Conf':<13} {'Intersections':<12}")
        print("-" * 80)
        
        algorithm_stats = []
        for algorithm in sorted(df['algorithm'].unique()):
            algo_data = df[df['algorithm'] == algorithm]
            
            avg_dir_aff = algo_data['dir_aff_per_intersection'].mean()
            avg_ang_conf = algo_data['ang_conf_per_intersection'].mean()
            avg_intersections = algo_data['intersections_count'].mean()
            route_count = len(algo_data)
            
            algorithm_stats.append({
                'algorithm': algorithm,
                'routes': route_count,
                'avg_dir_aff': avg_dir_aff,
                'avg_ang_conf': avg_ang_conf,
                'avg_intersections': avg_intersections
            })
            
            print(f"{algorithm:<18} {route_count:<7} {avg_dir_aff:<12.3f} {avg_ang_conf:<13.3f} {avg_intersections:<12.1f}")
        
        print()
        
        # Distribution analysis
        print("📈 Distribution Analysis:")
        print("-" * 50)
        
        for algorithm in sorted(df['algorithm'].unique()):
            algo_data = df[df['algorithm'] == algorithm]
            
            print(f"\n{algorithm.replace('_', ' ').title()}:")
            print(f"  Directional Affinity per Intersection:")
            print(f"    Min: {algo_data['dir_aff_per_intersection'].min():.5f}")
            print(f"    Max: {algo_data['dir_aff_per_intersection'].max():.5f}")
            print(f"    Std: {algo_data['dir_aff_per_intersection'].std():.5f}")
            
            print(f"  Angular Confusion per Intersection:")
            print(f"    Min: {algo_data['ang_conf_per_intersection'].min():.5f}")
            print(f"    Max: {algo_data['ang_conf_per_intersection'].max():.5f}")
            print(f"    Std: {algo_data['ang_conf_per_intersection'].std():.5f}")
        
        # Comparative analysis
        print(f"\n⚖️  Comparative Rankings:")
        print("-" * 40)
        
        # Sort by directional affinity
        dir_aff_ranking = sorted(algorithm_stats, key=lambda x: x['avg_dir_aff'], reverse=True)
        print("Highest Directional Affinity (easier navigation):")
        for i, stats in enumerate(dir_aff_ranking, 1):
            print(f"  {i}. {stats['algorithm']}: {stats['avg_dir_aff']:.5f}")
        
        print()
        
        # Sort by angular confusion (lower is better)
        ang_conf_ranking = sorted(algorithm_stats, key=lambda x: x['avg_ang_conf'])
        print("Lowest Angular Confusion (less confusing):")
        for i, stats in enumerate(ang_conf_ranking, 1):
            print(f"  {i}. {stats['algorithm']}: {stats['avg_ang_conf']:.5f}")
        
        # Create visualization if matplotlib is available
        try:
            create_intersection_comparison_plot(df, save_path=None, show_plot=True)
        except Exception as e:
            print(f"\n⚠️  Could not create visualization: {e}")
        
    except Exception as e:
        print(f"❌ Error analyzing intersection summary: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()

def create_relative_metrics_plot(df: pd.DataFrame, save_path: str = None, show_plot: bool = True):
    """
    Create visualization comparing algorithms using relative metrics vs Dijkstra.
    
    Args:
        df: DataFrame with test results including relative metrics
        save_path: Optional path to save the plot
        show_plot: Whether to display the plot
    """
    if df.empty:
        print("❌ No data to plot")
        return
    
    # Filter out Dijkstra (its relative values are all 1.0)
    df_non_dijkstra = df[df['algorithm'] != 'dijkstra'].copy()
    
    if df_non_dijkstra.empty:
        print("❌ No non-Dijkstra algorithms to compare")
        return
    
    # Create figure with 4 subplots (2x2) - sized for 1920x1080 display
    # Using figsize in inches where 100 DPI gives us roughly the pixel dimensions
    fig, ((ax3, ax4), (ax5, ax6)) = plt.subplots(2, 2, figsize=(19.2, 10.8))
    algorithms = df_non_dijkstra['algorithm'].unique()
        
    # Plot 3: Box plot of all relative metrics
    relative_metrics = ['relative_geometric_cost', 'relative_intersections_count',
                       'relative_directional_affinity', 'relative_angular_confusion',
                       'relative_runtime_ms', 'relative_cognitive_score']
    
    available_metrics = [m for m in relative_metrics if m in df_non_dijkstra.columns]
    
    if available_metrics:
        # Prepare data for box plot
        box_data = []
        box_labels = []
        
        for metric in available_metrics:
            for algorithm in algorithms:
                algo_data = df_non_dijkstra[df_non_dijkstra['algorithm'] == algorithm]
                if metric in algo_data.columns:
                    values = algo_data[metric].dropna()
                    if len(values) > 0:
                        box_data.append(values.values)
                        metric_short = metric.replace('relative_', '').replace('_', ' ').title()[:10]
                        box_labels.append(f"{algorithm[:8]}\n{metric_short}")
        
        if box_data:
            bp = ax3.boxplot(box_data, labels=box_labels, patch_artist=True, vert=True)
            ax3.axhline(y=1.0, color='black', linestyle='--', alpha=0.5)
            ax3.set_ylabel('Relative Value (vs Dijkstra)')
            ax3.set_title('All Relative Metrics Comparison', fontsize=12)
            ax3.grid(True, alpha=0.3, axis='y')
            ax3.tick_params(axis='x', rotation=45)
    
    # Plot 4: Scatter plot - Relative Distance vs Relative Cognitive Score
    # Shuffle all data points to randomize drawing order
    df_non_dijkstra_shuffled = df_non_dijkstra.sample(frac=1).reset_index(drop=True)
    
    # Filter to only rows with both metrics
    df_plot = df_non_dijkstra_shuffled[
        df_non_dijkstra_shuffled['relative_geometric_cost'].notna() & 
        df_non_dijkstra_shuffled['relative_cognitive_score'].notna()
    ]
    
    if not df_plot.empty:
        # Create color array based on shuffled algorithm order
        colors = [ALGORITHM_COLORS.get(algo, '#333333') for algo in df_plot['algorithm']]
        
        # Plot all points at once in shuffled order
        ax4.scatter(df_plot['relative_geometric_cost'], 
                   df_plot['relative_cognitive_score'],
                   c=colors,
                   alpha=0.7, s=30)
        
        # Add legend by plotting invisible points for each algorithm
        for algorithm in algorithms:
            ax4.scatter([], [], 
                       label=algorithm.replace('_', ' ').title(),
                       color=ALGORITHM_COLORS.get(algorithm, '#333333'),
                       alpha=0.7, s=30)
    
    ax4.axvline(x=1.0, color='black', linestyle='--', alpha=0.3)
    ax4.axhline(y=1.0, color='black', linestyle='--', alpha=0.3)
    ax4.set_xlabel('Relative Distance (vs Dijkstra)')
    ax4.set_ylabel('Relative Cognitive Score (vs Dijkstra)')
    ax4.set_title('Trade-off: Distance vs Cognitive Load', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Filter for simplest algorithms only (exclude a_star)
    df_simplest = df_non_dijkstra[df_non_dijkstra['algorithm'].isin(['simplest_default', 'simplest_custom'])].copy()
    
    # Plot 5: Relative Geometric Cost - Simplest Algorithms Only
    if not df_simplest.empty:
        for algorithm in df_simplest['algorithm'].unique():
            algo_data = df_simplest[df_simplest['algorithm'] == algorithm]
            if 'relative_geometric_cost' in algo_data.columns:
                ax5.hist(algo_data['relative_geometric_cost'].dropna(), 
                        bins=50, alpha=0.6, 
                        label=algorithm.replace('_', ' ').title(),
                        color=ALGORITHM_COLORS.get(algorithm, '#333333'))
        
        ax5.axvline(x=1.0, color='black', linestyle='--', alpha=0.5, label='Dijkstra Baseline')
        ax5.set_xlabel('Relative Geometric Cost')
        ax5.set_ylabel('Frequency')
        ax5.set_ylim(0, 1500)  # Set frequency ceiling at 1500
        ax5.set_title('Distance Relative to Dijkstra', fontsize=12)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'No simplest algorithm data available', 
                transform=ax5.transAxes, ha='center', va='center')
        ax5.set_title('Simplest Algorithms Only - No Data', fontsize=12)
    
    # Plot 6: Relative Cognitive Score - Simplest Algorithms Only
    if not df_simplest.empty:        
        for algorithm in df_simplest['algorithm'].unique():
            algo_data = df_simplest[df_simplest['algorithm'] == algorithm]
            if 'relative_cognitive_score' in algo_data.columns:
                ax6.hist(algo_data['relative_cognitive_score'].dropna(), 
                        bins=50, alpha=0.6,
                        label=algorithm.replace('_', ' ').title(),
                        color=ALGORITHM_COLORS.get(algorithm, '#333333'))
        
        ax6.axvline(x=1.0, color='black', linestyle='--', alpha=0.5, label='Dijkstra Baseline')
        ax6.set_xlabel('Relative Cognitive Score')
        ax6.set_ylabel('Frequency')
        ax6.set_ylim(0, 1000)  # Set frequency ceiling at 1000
        ax6.set_title('Cognitive Load Relative to Dijkstra', fontsize=12)
        ax6.legend()
        ax6.grid(True, alpha=0.3)
    else:
        ax6.text(0.5, 0.5, 'No simplest algorithm data available', 
                transform=ax6.transAxes, ha='center', va='center')
        ax6.set_title('Simplest Algorithms Only - No Data', fontsize=12)
    
    # Add vertical spacing between rows
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3)  # Add 30% height spacing between rows
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 Relative metrics plot saved to: {save_path}")
    
    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()

def create_intersection_comparison_plot(df: pd.DataFrame, save_path: str = None, show_plot: bool = True):
    """
    Create comparison plots for directional affinity and angular confusion per intersection.
    
    Args:
        df: DataFrame with intersection metrics
        save_path: Optional path to save the plot
        show_plot: Whether to display the plot
    """
    if df.empty:
        print("❌ No data to plot")
        return
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Calculate per-intersection metrics
    df['dir_aff_per_intersection'] = df['directional_affinity'] / df['intersections_count']
    df['ang_conf_per_intersection'] = df['angular_confusion'] / df['intersections_count']
    
    # Plot 1: Directional Affinity per Intersection (Box Plot)
    df_pivot = df.pivot_table(values='dir_aff_per_intersection', columns='algorithm', aggfunc=list)
    box_data = [df_pivot[col].iloc[0] if not pd.isna(df_pivot[col].iloc[0]) else [] for col in df_pivot.columns]
    
    bp1 = ax1.boxplot(box_data, labels=[col.replace('_', '\n') for col in df_pivot.columns], patch_artist=True)
    ax1.set_title('Directional Affinity per Intersection\n(Higher = Easier Navigation)', fontsize=12)
    ax1.set_ylabel('Dir. Affinity / Intersection')
    ax1.grid(True, alpha=0.3)
    
    # Color the boxes
    colors = [ALGORITHM_COLORS.get(col, '#333333') for col in df_pivot.columns]
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Plot 2: Angular Confusion per Intersection (Box Plot)
    df_pivot2 = df.pivot_table(values='ang_conf_per_intersection', columns='algorithm', aggfunc=list)
    box_data2 = [df_pivot2[col].iloc[0] if not pd.isna(df_pivot2[col].iloc[0]) else [] for col in df_pivot2.columns]
    
    bp2 = ax2.boxplot(box_data2, labels=[col.replace('_', '\n') for col in df_pivot2.columns], patch_artist=True)
    ax2.set_title('Angular Confusion per Intersection\n(Lower = Less Confusing)', fontsize=12)
    ax2.set_ylabel('Ang. Confusion / Intersection')
    ax2.grid(True, alpha=0.3)
    
    # Color the boxes
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Plot 3: Scatter plot - Dir Aff vs Intersections Count
    # Shuffle all data points to randomize drawing order
    df_shuffled = df.sample(frac=1).reset_index(drop=True)
    
    # Create color array based on shuffled algorithm order
    colors = [ALGORITHM_COLORS.get(algo, '#333333') for algo in df_shuffled['algorithm']]
    
    # Plot all points at once in shuffled order
    ax3.scatter(
        df_shuffled['intersections_count'], 
        df_shuffled['dir_aff_per_intersection'],
        c=colors,
        alpha=0.7,
        s=20
    )
    
    # Add legend by plotting invisible points for each algorithm
    for algorithm in df['algorithm'].unique():
        ax3.scatter([], [],
                   label=algorithm.replace('_', ' ').title(),
                   color=ALGORITHM_COLORS.get(algorithm, '#333333'),
                   alpha=0.7,
                   s=20)
    
    ax3.set_xlabel('Number of Intersections')
    ax3.set_ylabel('Directional Affinity / Intersection')
    ax3.set_title('Dir. Affinity vs Path Complexity', fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Scatter plot - Ang Conf vs Intersections Count
    # Use the same shuffled dataframe from Plot 3
    # Plot all points at once in shuffled order (reuse colors from Plot 3)
    ax4.scatter(
        df_shuffled['intersections_count'], 
        df_shuffled['ang_conf_per_intersection'],
        c=colors,
        alpha=0.7,
        s=20
    )
    
    # Add legend by plotting invisible points for each algorithm
    for algorithm in df['algorithm'].unique():
        ax4.scatter([], [],
                   label=algorithm.replace('_', ' ').title(),
                   color=ALGORITHM_COLORS.get(algorithm, '#333333'),
                   alpha=0.7,
                   s=20)
    
    ax4.set_xlabel('Number of Intersections')
    ax4.set_ylabel('Angular Confusion / Intersection')
    ax4.set_title('Ang. Confusion vs Path Complexity', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 Intersection comparison plot saved to: {save_path}")
    
    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()

def main():
    """Main function with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description="Analyze routing algorithm performance with scatterplots"
    )
    
    parser.add_argument(
        '--x-axis', '-x',
        type=str,
        default='geometric_cost',
        choices=list(AVAILABLE_VARIABLES.keys()),
        help='Variable for X-axis'
    )
    
    parser.add_argument(
        '--y-axis', '-y',
        type=str,
        default='runtime_ms',
        choices=list(AVAILABLE_VARIABLES.keys()),
        help='Variable for Y-axis'
    )
    
    parser.add_argument(
        '--run-id',
        type=str,
        help='Specific test run ID to analyze (default: all runs)'
    )
    
    parser.add_argument(
        '--save',
        type=str,
        help='Save plot to specified file path'
    )
    
    parser.add_argument(
        '--no-show',
        action='store_true',
        help='Do not display the plot interactively'
    )
    
    parser.add_argument(
        '--correlation',
        action='store_true',
        help='Create correlation matrix instead of scatterplot'
    )
    
    parser.add_argument(
        '--list-runs',
        action='store_true',
        help='List available test runs'
    )
    
    parser.add_argument(
        '--analyze-path',
        action='store_true',
        help='Analyze directional affinity and angular confusion per intersection for a specific path'
    )
    
    parser.add_argument(
        '--start-node',
        type=int,
        help='Starting node ID for path analysis'
    )
    
    parser.add_argument(
        '--end-node', 
        type=int,
        help='Ending node ID for path analysis'
    )
    
    parser.add_argument(
        '--algorithm',
        type=str,
        default='simplest_custom',
        choices=['dijkstra', 'a_star', 'simplest_default', 'simplest_custom'],
        help='Algorithm to analyze for path analysis (default: simplest_custom)'
    )
    
    parser.add_argument(
        '--kappa',
        type=float,
        default=0.8,
        help='Directional deviation exponent for manual calculation (default: 0.8)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=1.6,
        help='Directional affinity decay rate (default: 1.6)'
    )
    
    parser.add_argument(
        '--beta',
        type=float,
        default=1.6,
        help='Angular confusion decay rate (default: 1.6)'
    )
    
    parser.add_argument(
        '--summary',
        action='store_true',
        help='Generate summary of directional affinity and angular confusion per intersection by algorithm'
    )
    
    parser.add_argument(
        '--min-intersections',
        type=int,
        default=3,
        help='Minimum number of intersections to include in summary analysis (default: 3)'
    )
    
    parser.add_argument(
        '--C',
        type=float,
        default=1.0,
        help='Base transition cost for cognitive score calculation (default: 1.0)'
    )
    
    parser.add_argument(
        '--a',
        type=float,
        default=1.0,
        help='Directional affinity weight for cognitive score (default: 1.0)'
    )
    
    parser.add_argument(
        '--b',
        type=float,
        default=1.0,
        help='Angular confusion weight for cognitive score (default: 1.0)'
    )
    
    parser.add_argument(
        '--filter-simplest',
        action='store_true',
        help='Filter results to only compare simplest_default and simplest_custom algorithms'
    )
    
    parser.add_argument(
        '--relative-metrics',
        action='store_true',
        help='Create visualization of relative metrics compared to Dijkstra baseline'
    )
    
    args = parser.parse_args()
    
    if args.list_runs:
        # List available test runs
        try:
            conn = psycopg2.connect(**DB_CONFIG)
            query = """
                SELECT test_run_id, 
                       MIN(created_at) as created_at,
                       COUNT(DISTINCT CONCAT(start_node, '-', end_node)) as node_pairs,
                       COUNT(*) as total_tests,
                       COUNT(DISTINCT algorithm) as algorithms
                FROM test_results 
                GROUP BY test_run_id
                ORDER BY MIN(created_at) DESC
                LIMIT 20
            """
            df_runs = pd.read_sql_query(query, conn)
            
            print("== Available Test Runs (last 20):")
            print("=" * 100)
            print(f"{'Run ID':<36} {'Created At':<19} {'Pairs':<5} {'Tests':<6} {'Algorithms':<10}")
            print("-" * 100)
            
            for _, row in df_runs.iterrows():
                created_str = row['created_at'].strftime("%Y-%m-%d %H:%M:%S")
                print(f"{row['test_run_id']:<36} {created_str:<19} {row['node_pairs']:<5} {row['total_tests']:<6} {row['algorithms']:<10}")
            
            conn.close()
            
        except Exception as e:
            print(f"L Error listing test runs: {e}")
        return
    
    if args.analyze_path:
        if not args.start_node or not args.end_node:
            print("❌ Both --start-node and --end-node are required for path analysis")
            print("Example: python analysis.py --analyze-path --start-node 12345 --end-node 67890")
            return
        
        analyze_intersection_metrics(
            args.start_node, 
            args.end_node,
            args.algorithm,
            args.run_id,
            args.kappa,
            args.alpha,
            args.beta
        )
        return
    
    if args.summary:
        analyze_intersection_summary(args.run_id, args.min_intersections, args.filter_simplest)
        return
    
    # Load data
    print("== Loading test data...")
    df = load_test_data(args.run_id, args.C, args.a, args.b, args.filter_simplest)
    
    if df.empty:
        print("L No data available for analysis")
        return
    
    # Create visualization
    if args.relative_metrics:
        print("== Creating relative metrics visualization...")
        create_relative_metrics_plot(df, args.save, not args.no_show)
    elif args.correlation:
        print("== Creating correlation matrix...")
        create_correlation_matrix(df, args.save, not args.no_show)
    else:
        print(f"== Creating scatterplot: {args.y_axis} vs {args.x_axis}")
        create_scatterplot(df, args.x_axis, args.y_axis, args.save, not args.no_show)

if __name__ == "__main__":
    main()
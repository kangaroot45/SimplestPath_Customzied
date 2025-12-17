# SimplestPath_Customized

A sophisticated routing system for pedestrian navigation in Seoul, implementing cognitive-aware pathfinding algorithms that optimize for human wayfinding preferences rather than just shortest distance.

## Core Components

### 1. Test1 - Algorithm Performance Comparison
**Directory:** `test1/`  
**Entry Point:** `run.py`

Test1 performs comprehensive benchmarking of four routing algorithms:
- **Dijkstra's Algorithm** - Classic shortest path
- **A* Algorithm** - Heuristic-based pathfinding  
- **Simplest Path (Default)** - Cognitive-aware routing with default parameters
- **Simplest Path (Custom)** - Optimized cognitive routing with tunable parameters

#### Metrics Evaluated:
- **Geometric Cost**: Total path distance in meters
- **Intersections Count**: Number of decision points encountered
- **Directional Affinity**: Preference for maintaining direction (lower deviation = easier navigation)
- **Angular Confusion**: Cognitive load from complex turning angles
- **Cognitive Score**: Combined wayfinding difficulty metric
- **Runtime**: Computational performance in milliseconds

#### Output:
- Performance comparison graphs (`distance-vs-*.png`)
- Relative metric visualizations (`relative_metrics.png`)
- Excel summary report (`test1_result.xlsx`)
- SQL aggregation queries (`test1_summary.sql`)

### 2. Test2 - Parameter Optimization Sweep
**Directory:** `test2/`  
**Entry Point:** `test2.sh` using `run2.py`

Test2 performs systematic parameter optimization for the Simplest Path algorithm by sweeping through different values of cognitive parameters:

#### Parameters Tested:
- **� (kappa)**: Directional deviation exponent - controls sensitivity to direction changes
- **� (alpha)**: Directional affinity decay rate - weights importance of maintaining direction
- **� (beta)**: Angular confusion weight - penalizes complex intersections
- **C**: Cognitive cost multiplier - overall cognitive load scaling
- **a**: Angular similarity exponent - discrimination between turn angles
- **b**: Angular confusion exponent - complexity penalty scaling

#### Output:
- Parameter heatmaps showing performance across different thresholds (`parameter_threshold_heatmap_*.png`)
- Optimal parameter combinations for different navigation priorities
- Performance logs for each parameter sweep

### 3. Visualizer - Interactive Route Visualization
**File:** `visualizer.py`

Interactive map visualization tool for analyzing and comparing routing results:

#### Features:
- Single route visualization with detailed metrics
- Multi-algorithm comparison on the same origin-destination pair
- Color-coded paths for different algorithms:
  - Red: Dijkstra
  - Magenta: A*
  - Green: Simplest Default
  - Blue: Simplest Custom
- Interactive Folium/Leaflet maps with path overlays
- Metric annotations and intersection markers

#### Usage:
```bash
# Visualize single result
python visualizer.py --result-id 12345

# Compare algorithms for same route
python visualizer.py --compare --start-node 1000 --end-node 2000

# Show recent results
python visualizer.py --recent 5
```

### 4. Build Network - Map Data Import
**File:** `build_network.py`  
**Data Source:** `walk_network.json` (204MB)

Imports Seoul pedestrian network data into PostGIS database:

#### Data Processing:
- Parses JSON format walking network from Seoul Open Data
- Calculates accurate geometric distances using Haversine formula
- Builds graph topology with nodes and edges
- Precomputes intersection angles and cognitive features
- Supports GPU acceleration for large-scale processing

#### Network Statistics:
- ~491,000 network elements (nodes + links)
- Includes pedestrian-specific infrastructure:
  - Crosswalks
  - Pedestrian overpasses
  - Park paths
  - Building connections
  - Subway entrances

## Database Schema

PostgreSQL with PostGIS extensions for spatial data:

- **road_network**: Edge geometry and routing costs
- **node_features**: Intersection characteristics and cognitive metrics
- **segment_angles**: Precomputed turning angles between road segments
- **cognitive_transitions**: Directional affinity and angular confusion values
- **test_results**: Algorithm performance benchmarks

## Installation & Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Setup database
docker-compose up -d
psql -f schema.sql

# Import network data
python build_network.py

# Run tests
python run.py --num-tests 100  # Test1
./test2.sh                      # Test2

# Visualize results
python visualizer.py --recent 10
```

## Key Algorithms

### Simplest Path Algorithm
Novel routing approach that models human wayfinding preferences:

1. **Directional Affinity**: Prefers routes that maintain consistent direction
2. **Angular Confusion**: Avoids complex intersections with ambiguous turn choices

As a result, **Cognitive Load** is calculated to assess mental navigation effort

## Performance Optimization

- **GPU Acceleration**: CUDA support via CuPy/PyTorch for matrix operations
- **Parallel Processing**: Multi-worker execution for batch testing
- **Lazy Loading**: On-demand data fetching for large networks
- **Caching**: Transition cost memoization

## Research Applications

This system supports research in:
- Pedestrian navigation behavior
- Cognitive mapping and wayfinding
- Urban accessibility analysis  
- Route choice modeling
- Human-centric navigation systems
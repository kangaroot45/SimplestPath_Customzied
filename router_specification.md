# router.py goals

## Methodology
When starting and ending points are given, use the following four algorithms to find the best route:
- Dijkstra's Algorithm
- A* Algorithm
- Simplest Path Algorithm (Default)
- Simplest Path Algorithm (Customized)

### Simplest Path Algorithm Baseline
The essential difference between shortest and simplest paths algorithms is
that the latter uses a weighting function that associates a weight with each pair of connected edges (rather than each edge) in the graph, $w : \Epsilon → R^+$ where $\Epsilon = { ((v_i, v_j), (v_j, v_k)) \in E × E}$.
The simplest path algorithm minimizes cumulative instruction complexity(cost).
In short, is is Dijkstra's algorithm applied on the graph whose nodes are a pair of edges of the original graph.

### Default Simplest Path Algorithm Cost Function
- going straight : 1
- turn (not at intersection) : 4
- turn (at T-junction) : 6
- turn (at other junction) : 5 + degree_of_that_node
  - if four-way intersection : 9
  - if five-way intersection : 10 ...

### Customized Simplest Path Algorithm Cost Function
Given situation
- node n : intersection, assumed the origin
- segment i : entering line segment
- segment j : exiting line segment
- segment k : alternative exiting line segment (any segment other than i or j)

Given parameters : $\kappa$, $\alpha$, $\beta$

Given coefficients : $C$, $a$, $b$

Directional deviation $D_{ij}$ and $D_{jk}$ is defined as the following:\
$D_{ij} = (1-x)^\kappa$\
$D_{jk} = x^\kappa$\
where $x$ is angle_normalized from segment_angles table of the two segments i & j and j & k, respectively.

Directional affinity $A_{ij}$ is defined as:\
$A_{ij} = e^{-\alpha*D_{ij}}$

Angular confusion $\sum_{k \neq i} B_{jk}$ is defined as:\
$\sum_{k \neq i} B_{jk} = e^{-\beta*D_{jk}}$

Cost of choosing the edge transition from segment i to segment j, $C_{ij}$ is then\
$C_{ij} = C + a*A_{ij} + b*\sum_{k \neq i} B_{jk}$

For example,\
if there is only two road segments connected to the node,
then Angular confusion = 0.\
If it is four-way intersection with four segments p(entering), q(exiting), r(alternative 1), and s(alternative 2),\
$C_{pq} = C + a*A_{pq} + b*(B_{qr} + B_{qs})$ 

## What to measure
When starting and ending points are given, each route-finding algorithm must also measure the following metrics for the chosen route:
- Geometric cost : total distance
- Cognitive load proxies : the number of intersections encountered, cumulative directional affinity, and cumulative angular confusion
- Computational performance : runtime cost
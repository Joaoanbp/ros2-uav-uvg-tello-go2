# Literature support for path planning and optical-flow ranging

Research date: 2026-11-13. Scope: the current controlled Gazebo search prototype.

This review connects six research papers to the implemented planning algorithms
and three additional papers to proposed optical-flow ranging. Papers
justify methodological choices; they do not prove this implementation correct
or establish physical-flight safety. The code-to-literature comparisons below
are our interpretation, not claims made by the authors about this repository.

## Reading map

| Project method | Main reference | Strength of connection |
| --- | --- | --- |
| A* obstacle routing | [1] Hart et al. | Direct theoretical foundation for graph search |
| Quadratic Bézier corner smoothing | [2] Duraklı and Nabiyev | Direct precedent for this type of smoothing |
| Greedy coverage cost/gain selection | [3] Chvátal | Closely related weighted set-cover principle |
| Diminishing returns in coverage | [4] Nemhauser et al. | Theory for a simplified fixed-set model |
| Greedy line-of-sight path simplification | [5] Daniel et al. | Explicit discussion of A* post-smoothing and its limits |
| Replanning as observations arrive | [6] Tan et al. | Related adaptive informative-planning framework |
| Proposed optical-flow obstacle ranging | [7] Lai et al. | Direct drone obstacle-avoidance application, using a different flow algorithm |
| Optical-flow distance estimation | [8] Ho et al. | Flight-tested ground-distance estimation during landing |
| Lucas–Kanade plus measured motion | [9] Campos et al. | Ground-distance estimation for terrain following |

For a minimum three-paper bibliography, use [1], [2] and [3]. Include [5] to
support the separate greedy shortcutting method, and [4] to explain coverage
gain rigorously.

## 1. A* for obstacle-aware graph routing

**[1] Hart, P. E.; Nilsson, N. J.; Raphael, B. (1968).**
*A Formal Basis for the Heuristic Determination of Minimum Cost Paths.*
IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
[DOI](https://doi.org/10.1109/TSSC.1968.300136) ·
[Full paper](https://www.cs.auckland.ac.nz/courses/compsci709s2c/resources/Mike.d/astarNilsson.pdf).

The paper establishes A* as heuristic graph search, combining accumulated cost
and an estimated remaining cost. Its shortest-path guarantees depend on the
heuristic and search assumptions. It supplies the theoretical basis for
routing through a grid whose blocked cells represent obstacles [1].

**Implementation:** [`GridPlanner`](../scripts/depth_navigation.py) uses a 20 cm,
eight-connected grid, a Euclidean heuristic, and nonnegative movement penalties
for departure from preferred segments and revisits. Occupancy is inflated for
clearance, and diagonal moves cannot cut between blocked neighbors.

**Qualification:** A* searches the represented graph, not the unknown physical
environment. In grid-index units, the Euclidean heuristic lower-bounds remaining
cost because each edge costs at least its Euclidean step length. This supports
the search heuristic, but does not establish global optimality of the returned
mission: direct connections, off-grid endpoints, shortcutting, smoothing and
adaptive task selection add separate decisions. A* does not establish detector
reliability or certify unknown cells as free.

## 2. Quadratic Bézier corner smoothing

**[2] Duraklı, Z.; Nabiyev, V. (2022).**
*A new approach based on Bezier curves to solve path planning problems for mobile robots.*
Journal of Computational Science, 58, 101540.
[DOI](https://doi.org/10.1016/j.jocs.2021.101540) ·
[Publisher page](https://www.sciencedirect.com/science/article/pii/S1877750321001988).

The publisher's highlights explicitly describe quadratic Bézier smoothing of
sharp turns and a pruning strategy for excess path knots, evaluated in
simulation. This is a direct methodological precedent for smoothing a planned
robot path [2]. **Access limitation:** this annotation relies on the publisher's
indexed preview/highlights; the full article was not accessible during review.
An identical implementation or reproduced performance is not claimed.

**Implementation:** [`smooth_path`](../scripts/adaptive_coverage.py) trims the
segments on either side of a corner and constructs

```text
B(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2,  0 <= t <= 1
```

Here P1 is the original corner and P0/P2 lie on the incoming/outgoing segments.
The code samples the curve, checks every resulting straight segment against
the inflated map and ROI, reduces the trim when needed, and retains the sharp
corner if no checked rounding fits.

**Qualification:** the executor follows the checked polygonal approximation.
Checking its chords does not certify the entire mathematical curve between
samples. Quadratic corner rounding alone also does not guarantee continuous
curvature, bounded acceleration/jerk, or a dynamically feasible aircraft
trajectory. Those require additional analysis and controller validation.

## 3. Greedy cost per newly covered cell

**[3] Chvátal, V. (1979).** *A Greedy Heuristic for the Set-Covering Problem.*
Mathematics of Operations Research, 4(3), 233–235.
[Publisher / DOI](https://pubsonline.informs.org/doi/abs/10.1287/moor.4.3.233) ·
[Full paper](https://pages.cs.wisc.edu/~cs787-1/Chvatal.pdf).

Weighted set cover seeks inexpensive sets whose union covers a required
universe. Chvátal analyzes greedy selection by cost relative to newly covered
elements and establishes a logarithmic approximation bound in that setting.
This supports using cost per new cell as a practical coverage heuristic [3].

**Implementation:** [`SweepSelector.choose`](../scripts/adaptive_coverage.py)
evaluates useful sweep intervals in both directions. Its base score is

```text
gain = number of pending cells in the candidate's predicted visibility mask
penalty = 1 + 0.04 * max(0, active_lane - candidate_lane)
base_score = (distance_to_entry + sweep_length + 0.40) * penalty / gain
final_score = base_score + additional_A_star_detour_length / gain
```

It chooses the feasible candidate with the smallest score, executes, and
reconsiders after observations. Predicted visibility helps selection; only
actual camera observations credit coverage.

**Qualification:** Chvátal's bound does not transfer directly. Our approach
cost changes with the current drone position, candidate masks can change with
perception, and the score includes a custom lane penalty. This is a heuristic
inspired by weighted set cover, not a proven approximation to the full routing
and coverage problem.

## 4. Why newly observed area has diminishing returns

**[4] Nemhauser, G. L.; Wolsey, L. A.; Fisher, M. L. (1978).**
*An analysis of approximations for maximizing submodular set functions—I.*
Mathematical Programming, 14, 265–294.
[DOI](https://doi.org/10.1007/BF01588971) ·
[Full paper](https://thibaut.horel.org/submodularity/papers/nemhauser1978.pdf).

The authors analyze greedy maximization of submodular functions. For normalized,
nondecreasing submodular objectives under a cardinality constraint, their
greedy bound approaches 1 − 1/e. Submodularity formalizes diminishing marginal
returns as more elements are selected [4].

**Connection, under fixed visibility assumptions:** let V(s) contain the cells
visible from candidate sweep s and define F(S) = |union of V(s) for s in S|.
This union-coverage objective is monotone and submodular: as covered area grows,
an additional sweep cannot add more new cells than it would have added earlier.
That explains why repeatedly traversing already observed ground offers less
benefit.

**Qualification:** our changing costs, obstacle discoveries and task masks do
not satisfy that simplified cardinality-constrained formulation. No 63% bound
is established for `SweepSelector`, and observed coverage can be revised after
new occlusions are discovered.

## 5. Greedy line-of-sight shortcutting

**[5] Daniel, K.; Nash, A.; Koenig, S.; Felner, A. (2010).**
*Theta*: Any-Angle Path Planning on Grids.*
Journal of Artificial Intelligence Research, 39, 533–579.
[Full paper](https://js.aaai.org/Papers/JAIR/Vol39/JAIR-3912.pdf) ·
[Author manuscript record](https://arxiv.org/abs/1401.3843).

The paper discusses grid-heading restrictions, A* post-smoothing and Theta*.
Line-of-sight connections can shorten grid paths, but post-smoothing retains
limitations imposed by the initially selected route. Theta* addresses
any-angle connections during search rather than only afterward [5].

**Implementation:** `GridPlanner.plan` reconstructs an A* path, then repeatedly
connects the current point to the farthest later waypoint passing `clear`.
This is greedy line-of-sight post-processing. The repository does **not**
implement Theta*.

**Qualification:** a valid shortcut preserves collision clearance in the
represented map and cannot increase Euclidean length for the replaced
subpath. It need not preserve the original penalized A* objective or produce
the globally shortest any-angle route.

## 6. Adaptive planning as information arrives

**[6] Tan, R.; Ghuge, R.; Nagarajan, V. (2024).**
*Informative Path Planning with Limited Adaptivity.*
Proceedings of AISTATS, Proceedings of Machine Learning Research, 238, 4006–4014.
[Official proceedings and BibTeX](https://proceedings.mlr.press/v238/tan24a.html) ·
[Full paper](https://proceedings.mlr.press/v238/tan24a/tan24a.pdf).

This paper studies travel cost for gathering information represented by a
submodular objective. It analyzes the tradeoff between replanning rounds and
solution quality and evaluates its approach on a road network [6].

**Connection:** it supplies related context for choosing a useful segment,
observing, and replanning. It is not the algorithm used here; its probabilistic
model, guarantees and experimental results cannot be assigned to this project.

## 7. Proposed optical-flow obstacle ranging

**Status:** optical flow is a proposed experiment, not an implemented or
validated ranging source in this repository. The current default still uses
YOLO and known-cylinder geometry. The following papers support investigating
motion-based distance estimation; none validates our specific implementation.

### Direct application: depth estimation for obstacle avoidance

**[7] Lai, J.-J.; Li, S.-Q.; Hsiao, F.-K.; Lin, J.-L.; Lai, J.-H.;
Yeh, C.-F.; Lo, C.-C.; Yang, Y.-T. (2025).**
*Optical-Flow-Based Algorithm of Depth Estimation with Model-Free Control Policy
on Autonomous Nano Quadcopters for Obstacle Avoidance.*
Engineering Proceedings, 108(1), 30.
[Full paper](https://www.mdpi.com/2673-4591/108/1/30) ·
[DOI](https://doi.org/10.3390/engproc2025108030).

This four-page proceedings paper demonstrates FlowDep on a Crazyflie with
a monocular camera. Depth estimation uses images, IMU and position data;
optical flow is computed using dense inverse search. A zone-based decision
tree controls avoidance in an indoor environment containing textured poles.
Reported tests used 0.25 m altitude and 0.18 m/s forward velocity [7].

**Connection:** this is the closest application match for using optical flow
to estimate obstacle depth on a small drone. **Limit:** it does not test
Lucas–Kanade, a Tello, our pillar, or our A* pipeline, and its restricted test
conditions do not establish general avoidance reliability.

### Distance and velocity estimation from optical flow

**[8] Ho, H. W.; de Croon, G. C. H. E.; Chu, Q. (2017).**
*Distance and velocity estimation using optical flow from a monocular camera.*
International Journal of Micro Air Vehicles.
[Full paper / DOI](https://journals.sagepub.com/doi/10.1177/1756829317695566).

The authors combine monocular flow divergence and knowledge of control inputs
with an extended Kalman filter to estimate height and vertical velocity.
They demonstrate the approach in simulation and Parrot AR.Drone 2.0 landing
experiments. Their vision pipeline tracks FAST corners with Lucas–Kanade [8].

**Connection:** supports the principle that optical flow plus additional
motion information can recover metric distance. **Limit:** the demonstrated
distance is to the ground during landing, not the horizontal distance to a
cylindrical obstacle. Its dynamics and observability assumptions must be
examined before adapting the estimator.

This is the journal treatment; the earlier IMAV 2016 conference paper by
Ho, de Croon and Chu has the same title, pp. 121–128.
[Conference manuscript](https://pure.tudelft.nl/ws/portalfiles/portal/10207397/Distance_and_velocity_estimation_using_optical_flow_from_a_monocular_camera_IMAV2016.pdf).
These are related publications, not independent experimental replications.

### Lucas–Kanade and measured translation for ground distance

**[9] Campos, I. S. G.; Nascimento, E. R.; Freitas, G. M.; Chaimowicz, L. (2016).**
*A Height Estimation Approach for Terrain Following Flights from Monocular Vision.*
Sensors, 16(12), 2071.
[Publisher full text](https://www.mdpi.com/1424-8220/16/12/2071) ·
[Open-access mirror](https://pmc.ncbi.nlm.nih.gov/articles/PMC5191052/) ·
[DOI](https://doi.org/10.3390/s16122071).

The method tracks Shi–Tomasi features with Lucas–Kanade optical flow and uses
UAV motion information to estimate height. Stated assumptions include a mostly
static scene, approximately known camera translation, and no independent
camera rotation. The work also assesses estimate reliability [9].

**Connection:** a direct precedent for the proposed combination of feature
tracking and measured camera motion. **Limit:** its ground-height application
does not directly validate frontal-pillar ranging or arbitrary yaw maneuvers.

### Proposed project experiment and acceptable claims

Our interpretation of these references is that an appropriate experiment is:

1. Track features within the pillar's YOLO region across timestamped images.
2. Use calibrated camera poses to account for rotation and recover geometry
   from measured translation with sufficient parallax.
3. Reject inconsistent tracks and estimates with insufficient motion or poor
   image quality.
4. Compare against known-cylinder ranging and Gazebo ground truth, reporting
   metric error, estimate availability, processing delay and failure cases.

Lucas–Kanade supplies pixel displacement, not meters. Metric scale needs
additional motion information or other constraints. Ground truth used for
scoring must be distinguished from drone pose used as estimator input: using
Gazebo camera motion does not demonstrate camera-only localization.

Suggested report wording:

“We propose evaluating optical-flow-based obstacle ranging using calibrated
monocular images and measured camera motion. Prior work demonstrates
optical-flow depth estimation for nano-drone obstacle avoidance [7] and
Lucas–Kanade-based distance estimation in landing and terrain-following
settings [8,9]. Their results motivate the experiment; frontal-obstacle ranging
in our search mission remains to be implemented and validated.”

## What still needs project-specific validation

Existing checks in [`test_depth_navigation.py`](../tests/test_depth_navigation.py)
exercise obstacle detours, inflation, blocked goals, walls and diagonal corner
crossings. [`test_adaptive_coverage.py`](../tests/test_adaptive_coverage.py)
checks visibility accounting, useful sweep selection and checked smoothing.
The RGB Gazebo checks provide controlled integration evidence; see
[`yolo-rgb-navigation.md`](yolo-rgb-navigation.md). These are distinct from the
literature's theoretical results.

For stronger experimental claims, compare:

| Method | Baseline | Measurements |
| --- | --- | --- |
| A* core search | Dijkstra on the same frozen graph and edge costs | Search cost agreement, expansions, planning time |
| Line-of-sight shortcuts | Raw A* output | Length, waypoint count, clearance, computation time |
| Bézier rounding | Unsmoothed shortcuts | Clearance, heading changes, curvature and tracking error |
| Greedy coverage | Fixed lanes and nearest-useful-sweep selection | Observed coverage, travel distance, revisits, completion rate |

Use identical homes and ROIs, multiple obstacle arrangements and seeds, and
report failures as well as successful runs. Real flight additionally needs
validated localization, perception, timing and a physical motion controller.

## Suggested wording for a report

“The system uses A* graph search for obstacle-aware routing [1], followed by
line-of-sight shortcutting related to A* post-smoothing [5] and local quadratic
Bézier corner rounding with collision checks [2]. Adaptive sweep selection
uses a custom cost-per-newly-covered-cell heuristic motivated by weighted set
cover [3] and diminishing returns in fixed-set coverage models [4]. These
references support the algorithmic design; implementation performance and
flight feasibility require separate experimental validation.”

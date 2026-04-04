# Project : Autonomous Constellation Manager
## Technical Report — National Space Hackathon 2026

### 1. Executive Summary
Project COGNITIVE_CLAN is a high-performance backend architecture designed for the autonomous management of 55+ satellites in a dense debris environment. The system achieves real-time collision avoidance, orbital recovery, and EOL disposal while maintaining a strict 500ms processing cadence for 10,000 tracked objects.

### 2. Numerical Integration & Physics
The physics engine utilizes a **Runge-Kutta 4th Order (RK4)** integrator with fixed sub-stepping to eliminate floating-point accumulation drift. 
- **Perturbations:** Full J2 geopotential model is implemented using EGM96 gravitational constants ($\mu = 398600.4418 \text{ km}^3/\text{s}^2$, $J_2 = 1.08263 \times 10^{-3}$).
- **Performance:** Physics propagation is fully vectorized using NumPy, processing the entire fleet + 10k debris in approximately **2.5 milliseconds**.

### 3. Conjunction Assessment (CA)
To avoid the $O(N^2)$ bottleneck, COGNITIVE_CLAN employs a **Two-Stage Spatial Pipeline**:
1. **Coarse Filter:** A KDTree-based radius search identifies candidates within a 19.0 km/s hypervelocity bounding sphere over a 24-hour window.
2. **Fine Refinement:** Potential conjunctions are refined using a 60-second step-size propagator to determine the exact Time of Closest Approach (TCA) and miss distance.

### 4. Autonomous Collision Avoidance (COLA)
Evasion maneuvers are calculated via a **Minimum-ΔV Binary Search Optimizer**:
- **Trajectory Validation:** Post-computation, the system propagates the new state to verify that the evasion maneuver does not inadvertently lead to a secondary collision (Evasion Trap avoidance).
- **Maneuver Priority:** A tiered queue system guarantees that high-priority **Evasion** burns override lower-priority **Recovery** or **Station-Keeping** burns.

### 5. Navigation & Mission Assurance
- **Station-Keeping:** A phasing orbit algorithm calculates the optimal catch-up burns to return satellites to their 10km nominal slot within two orbital periods.
- **Safety Clamps:** Every recovery maneuver is constrained to maintain a perigee altitude $\ge 400 \text{ km}$ to prevent atmospheric re-entry.
- **EOL Disposal:** Automated graveyard maneuvers are triggered at a 2.5kg (5%) fuel threshold, ensuring deterministic disposal attempts per regulatory constraints.$.

### 6. Operational Dashboard
The "Orbital Insight" visualizer provides a real-time FDO dashboard featuring:
- **True Mercator Ground Track** with sub-satellite points and day/night terminator.
- **Dashed Predicted Trajectories** (90-minute lookahead).
- **Polar Radar Plot** for relative proximity analysis.
- **Gantt-style Maneuver Timeline** with LOS blackout and cooldown indicators.

---
*Built for absolute precision and autonomous resilience.*

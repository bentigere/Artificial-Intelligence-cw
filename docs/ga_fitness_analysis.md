# Genetic Algorithm Fitness Analysis

## 1. Fitness Function Design

The Genetic Algorithm evaluates candidate spider walking gaits using a penalty-based fitness function.

The fitness function considers:

- Ground penetration, penalising feet moving below the ground plane.
- Support foot height, encouraging feet to remain close to the ground during support.
- Swing clearance, encouraging lifted feet during the swing phase.
- Horizontal foot movement, guiding the legs toward target positions.
- Movement smoothness, discouraging abrupt changes in joint angles.

These penalties guide the GA towards plausible walking movements without requiring a complete physics simulation.

### Fitness Weights and Design Trade-offs

The fitness function combines five movement penalties. Position errors are measured using mean squared differences and divided by squared tolerances so that different errors can be compared.

| Penalty                   | Weight |                Tolerance |
| ------------------------- | -----: | -----------------------: |
| Support foot height       |    1.0 |                     0.03 |
| Ground penetration        |    2.0 |                     0.01 |
| Swing foot clearance      |    1.0 |                     0.02 |
| Horizontal foot movement  |    1.0 |                     0.05 |
| Joint movement smoothness |    0.1 | Not tolerance-normalised |

Ground penetration receives a larger weight and a smaller tolerance because feet passing below the floor are undesirable. The remaining position penalties encourage appropriate foot support, lifting during swing and horizontal stepping movements.

Smoothness is included to discourage sudden changes between consecutive frames. However, excessive emphasis on smoothness could discourage the leg movements needed for walking.

These objectives involve trade-offs. For example, increasing swing height may improve foot clearance but increase errors in other movement targets.

The weights and tolerances are design choices rather than experimentally proven optimal settings. They allow the GA to balance different movement objectives through a single fitness score.

The final gait still contains some ground penetration. This shows that the GA improved the combined fitness score without eliminating every individual movement error.

## 2. Genetic Algorithm Performance

The GA was executed using a population of 20 chromosomes over 100 generations.

| Metric                | Generation 1 | Generation 100 |
| --------------------- | -----------: | -------------: |
| Best fitness          |    -150.0052 |       -35.0511 |
| Average valid fitness |    -176.2865 |       -36.2288 |

The best fitness improved significantly during evolution.

Because fitness is calculated using negative penalties, higher values represent better solutions.

Elitism preserves the best chromosome between generations, preventing the best recorded fitness from decreasing.

## 3. Comparison with a Standing Pose

The optimised gait was compared with a constant standing configuration using the same fitness function.

| Configuration          | Fitness |
| ---------------------- | ------: |
| Constant standing pose |  -52.18 |
| Final optimised gait   |  -35.05 |

The final gait achieved a higher fitness than the standing configuration.

This suggests that the GA developed movements better suited to its fitness objectives than simply maintaining a fixed pose.

## 4. Limitations

Although the GA improved fitness, the optimised gait was not completely free from movement errors.

The lowest recorded foot position was approximately 0.063 units below the defined ground plane.

This indicates that some ground penetration remained. The fitness function penalises these movements rather than strictly prohibiting them.

Additionally, the MATLAB animation uses a fixed spider body and does not simulate physical forward movement, balance or full contact forces.

Therefore, fitness improvement demonstrates optimisation according to the selected penalties, not proof of physically stable walking.

## 5. Conclusion

The GA successfully improved candidate gait fitness across 100 generations.

The resulting gait performed better than the constant standing baseline under the chosen fitness function.

The results demonstrate that selection, crossover, mutation and elitism can optimise a high-dimensional joint-angle representation while highlighting the limitations of penalty-based gait evaluation.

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

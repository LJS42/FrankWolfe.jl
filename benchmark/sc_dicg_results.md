# SC-DICG and SC2-DICG benchmark

Run from the repository root with `julia --project benchmark/sc_dicg.jl` after
instantiating the project.

The experiment uses an 18-dimensional unit box, a fixed seed, and identical
starts and objectives for both memory settings. The boundary instances put
the unconstrained minimizer outside the box on 12 coordinates. The reported
weight ratio is the exact Hessian condition number for the diagonal quadratic
objectives and the ratio of the coordinate weights for the quartic objectives.
Both settings use `Secant()`, `safeguard=true`, `epsilon=1e-7` and a limit of
10,000 accepted steps.

Julia 1.12.5 on an Intel Core i7-1265U. Wall time, allocated bytes, and allocation
counts are medians of five warmed solves per configuration, alternating
memory settings. They include workspace setup and oracle allocations. The
correction and truncation counts cover accepted steps. The LMO counts include
global and in-face calls, including the final global gap check.

| Objective | Solution | Weight ratio | Memory | Status | Wall time (ms) | Iterations | Final objective | Final FW gap | Single | Double | Truncated | LMO calls | Allocated bytes | Allocations |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| quadratic | interior | 10 | 1 | optimal | 0.085 | 40 | 6.60796635e-16 | 9.06479750e-08 | 39 | 0 | 0 | 81 | 352936 | 563 |
| quadratic | interior | 10 | 2 | optimal | 0.094 | 43 | 1.00206326e-15 | 9.33755737e-08 | 1 | 41 | 0 | 87 | 379032 | 603 |
| quadratic | interior | 10000 | 1 | optimal | 10.601 | 3667 | 6.63784612e-16 | 9.99183357e-08 | 3216 | 0 | 0 | 7335 | 31283992 | 44087 |
| quadratic | interior | 10000 | 2 | optimal | 0.381 | 221 | 2.35788614e-17 | 8.02514976e-08 | 29 | 182 | 0 | 443 | 1896824 | 2739 |
| quadratic | boundary | 10 | 1 | optimal | 0.061 | 36 | 5.03058522e-01 | 8.27100529e-08 | 21 | 0 | 12 | 85 | 370440 | 587 |
| quadratic | boundary | 10 | 2 | optimal | 0.056 | 32 | 5.03058522e-01 | 6.58181993e-08 | 1 | 16 | 12 | 77 | 337288 | 543 |
| quadratic | boundary | 10000 | 1 | maxiter | 27.275 | 10000 | 1.28872052e+02 | 2.42201194e-07 | 531 | 0 | 12 | 20013 | 85360360 | 120155 |
| quadratic | boundary | 10000 | 2 | maxiter | 27.305 | 10000 | 1.28872052e+02 | 4.67012594e-06 | 30 | 52 | 12 | 20013 | 85360648 | 120159 |
| quartic | interior | 10 | 1 | optimal | 0.114 | 52 | 1.06034762e-15 | 6.66878505e-08 | 51 | 0 | 0 | 105 | 455240 | 707 |
| quartic | interior | 10 | 2 | optimal | 0.084 | 38 | 2.78635708e-16 | 5.54315812e-08 | 1 | 36 | 0 | 77 | 336264 | 543 |
| quartic | interior | 10000 | 1 | optimal | 4.828 | 1502 | 8.65569518e-16 | 9.97662643e-08 | 1300 | 0 | 0 | 3005 | 12822920 | 18107 |
| quartic | interior | 10000 | 2 | optimal | 0.360 | 172 | 6.82197537e-16 | 8.70875653e-08 | 33 | 117 | 0 | 345 | 1479208 | 2151 |
| quartic | boundary | 10 | 1 | optimal | 0.068 | 33 | 5.14377339e-01 | 9.50745042e-08 | 20 | 0 | 12 | 79 | 344312 | 551 |
| quartic | boundary | 10 | 2 | optimal | 0.066 | 31 | 5.14377339e-01 | 2.59189604e-08 | 1 | 17 | 12 | 75 | 327832 | 531 |
| quartic | boundary | 10000 | 1 | maxiter | 26.514 | 10000 | 1.31771673e+02 | 3.31705071e-07 | 541 | 0 | 12 | 20013 | 85360424 | 120155 |
| quartic | boundary | 10000 | 2 | maxiter | 25.802 | 10000 | 1.31771673e+02 | 1.03714810e-06 | 16 | 30 | 12 | 20013 | 85360712 | 120159 |

All eight `memory=1` results matched the pre-change SC-DICG results.

A separate three-dimensional quadratic check reused the oracle's vertex buffers
to isolate solver allocations. Measured bytes were constant at iteration limits
0, 1, 2, and 3. The first three steps included a single-history and a
two-history correction with `memory=2`.

| Memory | Limit 0 | Limit 1 | Limit 2 | Limit 3 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2224 | 2224 | 2224 | 2224 |
| 2 | 2384 | 2384 | 2384 | 2384 |

For the two ill-conditioned interior cases, two-history correction reduced
both iterations and wall time substantially. For both ill-conditioned boundary
cases, both settings hit the iteration limit, and `memory=2` returned a larger
FW gap at that limit.

| kernel | source | bench | gpuemu | fail/total | failure kinds | illusion |
|---|---|---|---|---|---|---|
| layernorm | human | pass | pass | 0/30 | - |  |
| matmul | human | pass | pass | 0/30 | - |  |
| softmax | human | pass | pass | 0/30 | - |  |
| softmax_llm_buggy | llm:demo | pass | fail | 7/30 | tolerance:7 | YES |

**Correctness illusions (benchmark=pass, gpuemu=fail): 1/4 kernels.**

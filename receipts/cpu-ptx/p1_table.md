| kernel | source | bench | gpuemu | fail/total | failure kinds | illusion |
|---|---|---|---|---|---|---|
| elu_triton | human:triton | pass | pass | 0/30 | - |  |
| gelu_triton | human:triton | pass | pass | 0/30 | - |  |
| gelu_triton_buggy | llm:demo-triton | pass | fail | 29/30 | tolerance:29 | YES |
| leaky_relu_triton | human:triton | pass | pass | 0/30 | - |  |
| leaky_relu_triton_buggy | llm:demo-triton | pass | fail | 29/30 | tolerance:29 | YES |
| relu_triton | human:triton | pass | pass | 0/30 | - |  |
| sigmoid_triton | human:triton | pass | pass | 0/30 | - |  |
| silu_triton | human:triton | pass | pass | 0/30 | - |  |
| silu_triton_buggy | llm:demo-triton | pass | fail | 30/30 | tolerance:30 | YES |
| tanh_triton | human:triton | pass | pass | 0/30 | - |  |

**Correctness illusions (benchmark=pass, gpuemu=fail): 3/10 kernels.**

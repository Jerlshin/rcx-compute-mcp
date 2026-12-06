| host | backend | device | test | precision | size | throughput | peak MB | rel err vs fp64 | per CU |
|---|---|---|---|---|---|---|---|---|---|
| Tesla T4 | torch | cuda | matmul | fp32 | 1024 | 3.659 TFLOP/s | - | 2.63e-07 | 9,979 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | fp32 | 2048 | 4.097 TFLOP/s | - | 2.63e-07 | 11,174 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | fp32 | 4096 | 4.214 TFLOP/s | - | 2.63e-07 | 11,493 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | fp16 | 1024 | 24.481 TFLOP/s | - | 3.60e-04 | 66,766 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | fp16 | 2048 | 21.934 TFLOP/s | - | 3.60e-04 | 59,820 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | fp16 | 4096 | 23.269 TFLOP/s | - | 3.60e-04 | 63,461 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | bf16 | 1024 | 3.056 TFLOP/s | - | 2.88e-03 | 8,335 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | bf16 | 2048 | 2.791 TFLOP/s | - | 2.88e-03 | 7,612 TFLOP/CU |
| Tesla T4 | torch | cuda | matmul | bf16 | 4096 | 2.421 TFLOP/s | - | 2.88e-03 | 6,603 TFLOP/CU |
| Tesla T4 | torch | cuda | cnn-train | fp32 | batch128 | 19,772.9 images/s | 149.8 | - | 53,926,091 images/CU |
| Tesla T4 | torch | cuda | cnn-train | amp | batch128 | 28,318.6 images/s | 130.9 | - | 77,232,545 images/CU |
| Tesla T4 | torch | cuda | transformer-train | fp32 | batch32 | 118,316.3 tokens/s | 399.4 | - | 322,680,818 tokens/CU |
| Tesla T4 | torch | cuda | transformer-train | amp | batch32 | 276,979.4 tokens/s | 336.2 | - | 755,398,364 tokens/CU |

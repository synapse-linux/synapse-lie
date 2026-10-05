# Qwen original pending path: actual C1/128K controls

Physical prompt: 131072 tokens; output: 256 AR tokens; capacity: 262144; chunk: 2048; int8 KV; temperature: 0; seed: 1234; MTP: off.

One resident weight load, one warmup and three measured fresh-session trials per backend. Every complete output sequence matches the qualified model. Original cached prompt tokens: 0.

| Backend | Trial | Warmup | Prefill tok/s | Decode tok/s | TTFT s | Decode interval s |
|---|---:|:---:|---:|---:|---:|---:|
| native | 0 | true | 1877.040126 | 25.788140 | 69.829088 | 9.888266 |
| native | 1 | false | 1875.229966 | 27.487963 | 69.896494 | 9.276788 |
| native | 2 | false | 1870.064346 | 27.817697 | 70.089567 | 9.166826 |
| native | 3 | false | 1873.720794 | 27.474378 | 69.952791 | 9.281375 |
| original-v061 | 0 | true | 2351.563758 | 31.038750 | 55.738229 | 8.215537 |
| original-v061 | 1 | false | 2353.937000 | 32.424194 | 55.682034 | 7.864498 |
| original-v061 | 2 | false | 2351.545737 | 32.313073 | 55.738656 | 7.891543 |
| original-v061 | 3 | false | 2351.141090 | 32.116961 | 55.748249 | 7.939730 |

| Backend | Load s | Median PP tok/s | Median TG tok/s | Median TTFT s |
|---|---:|---:|---:|---:|
| native | 139.679341 | 1873.720794 | 27.487963 | 69.952791 |
| original-v061 | 23.657396 | 2351.545737 | 32.313073 | 55.738656 |

PP = 131072 / request start to first sample. TG = 255 / first-to-last output interval. TTFT uses the actual first callback timestamp. Load is recorded separately and excluded from TTFT.

Three repetitions at C1/128K; fixed arm order and uncontrolled filesystem/thermal history; complete native R1 retained, original fresh cold R2 with 30-second between-trial idle. These controls do not establish a reactive speedup or complete conversion.

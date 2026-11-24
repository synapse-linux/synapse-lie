<!-- SPDX-License-Identifier: MIT -->
# R301: observed read completion paths through 32K

One diagnostic original-model walk, PP2048/chunk2048/TG128/C1 AR. Every model point and every prefill read passed the immutable review and an independent chronological identity join. These instrumented phase times are not an unprofiled throughput comparison.

| Context | Instrumented PP ms | Exposed consumer wait ms | Reader service ms | Off-CPU union ms | Summed read CPU ms | Reads |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2163.945 | 944.137 | 961.346 | 959.966 | 229.997 | 32055 |
| 4096 | 2302.367 | 1003.840 | 1018.139 | 1017.791 | 292.591 | 31994 |
| 6144 | 2338.681 | 1019.299 | 1035.099 | 1034.964 | 209.263 | 31790 |
| 8192 | 2445.357 | 1111.117 | 1127.091 | 1126.845 | 220.412 | 31890 |
| 10240 | 2414.830 | 1074.356 | 1090.045 | 1089.845 | 212.236 | 31849 |
| 12288 | 2510.437 | 1157.275 | 1173.364 | 1173.053 | 216.927 | 31940 |
| 14336 | 2459.479 | 1099.365 | 1115.239 | 1115.039 | 220.198 | 31994 |
| 16384 | 2433.706 | 1069.736 | 1085.638 | 1085.410 | 210.330 | 31732 |
| 18432 | 2420.751 | 1054.358 | 1069.604 | 1069.286 | 209.838 | 31564 |
| 20480 | 2455.398 | 1083.339 | 1099.496 | 1099.317 | 211.521 | 32027 |
| 22528 | 2426.547 | 1047.440 | 1063.554 | 1063.337 | 203.351 | 31860 |
| 24576 | 2419.803 | 1037.450 | 1053.586 | 1053.403 | 203.030 | 32031 |
| 26624 | 2483.821 | 1100.083 | 1115.599 | 1115.455 | 201.389 | 31753 |
| 28672 | 2401.574 | 1014.793 | 1029.956 | 1029.746 | 193.294 | 31876 |
| 30720 | 2406.595 | 1012.364 | 1028.187 | 1027.958 | 195.653 | 32060 |
| 32768 | 2450.748 | 1051.884 | 1068.118 | 1067.892 | 189.421 | 31954 |

## Difference from the observed 8K point

These are differences within one execution, not isolated causal effects. Input addresses, process history and context differ. No point is excluded.

| Context | PP delta ms | Consumer-wait delta ms | Reader-service delta ms |
| ---: | ---: | ---: | ---: |
| 2048 | -281.413 | -166.980 | -165.745 |
| 4096 | -142.990 | -107.278 | -108.952 |
| 6144 | -106.676 | -91.818 | -91.992 |
| 8192 | +0.000 | +0.000 | +0.000 |
| 10240 | -30.528 | -36.761 | -37.046 |
| 12288 | +65.080 | +46.158 | +46.273 |
| 14336 | +14.122 | -11.752 | -11.852 |
| 16384 | -11.651 | -41.381 | -41.453 |
| 18432 | -24.606 | -56.760 | -57.486 |
| 20480 | +10.041 | -27.779 | -27.594 |
| 22528 | -18.810 | -63.678 | -63.536 |
| 24576 | -25.555 | -73.667 | -73.505 |
| 26624 | +38.463 | -11.034 | -11.491 |
| 28672 | -43.783 | -96.325 | -97.134 |
| 30720 | -38.763 | -98.754 | -98.903 |
| 32768 | +5.390 | -59.233 | -58.972 |

## Complete observed wake-path sets

An interval with several wakeups retains their complete stack set. The table does not choose one causal winner. Empty sets are retained. Summed thread waits overlap; their sum is not model wall time. Each group union can overlap other group unions.

| Context | Observed wake-stack IDs | Waits | Thread-wait sum ms | Group union ms | Sum before first observed wake ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2048 | (none) | 38 | 0.631 | 0.631 | 0.000 |
| 2048 | 453 | 485 | 1182.602 | 508.390 | 1182.202 |
| 2048 | 455 | 3 | 1.832 | 0.808 | 0.722 |
| 2048 | 473 | 11465 | 29112.012 | 959.966 | 29095.109 |
| 2048 | 478 | 1 | 2.683 | 2.683 | 2.682 |
| 2048 | 481 | 1 | 0.531 | 0.531 | 0.232 |
| 2048 | 482 | 1 | 0.411 | 0.411 | 0.212 |
| 2048 | 483 | 5 | 12.938 | 12.938 | 12.932 |
| 2048 | 485 | 1 | 0.003 | 0.003 | 0.001 |
| 2048 | 507 | 1 | 3.025 | 3.025 | 3.023 |
| 2048 | 581 | 8 | 20.802 | 20.802 | 20.464 |
| 2048 | 582 | 1 | 0.349 | 0.349 | 0.180 |
| 4096 | (none) | 76 | 1.194 | 1.103 | 0.000 |
| 4096 | 453 | 91 | 224.405 | 150.749 | 224.314 |
| 4096 | 454 | 65 | 162.446 | 103.582 | 162.388 |
| 4096 | 469 | 1 | 2.516 | 2.516 | 2.514 |
| 4096 | 470 | 1 | 2.342 | 2.342 | 2.341 |
| 4096 | 473 | 11094 | 27961.152 | 1017.791 | 27938.051 |
| 4096 | 474 | 1452 | 3669.100 | 766.608 | 3667.325 |
| 4096 | 479 | 1 | 2.697 | 2.697 | 2.695 |
| 4096 | 483 | 5 | 13.069 | 13.069 | 13.060 |
| 4096 | 484 | 1 | 2.517 | 2.517 | 2.516 |
| 4096 | 487 | 1 | 2.524 | 2.524 | 2.523 |
| 4096 | 491 | 2 | 4.931 | 4.931 | 4.921 |
| 4096 | 492 | 1 | 2.374 | 2.374 | 2.372 |
| 4096 | 495 | 2 | 4.709 | 4.709 | 4.702 |
| 4096 | 496 | 1 | 2.543 | 2.543 | 2.539 |
| 4096 | 498 | 1 | 2.766 | 2.766 | 2.764 |
| 4096 | 499 | 1 | 2.370 | 2.370 | 2.367 |
| 4096 | 523 | 1 | 2.624 | 2.624 | 2.621 |
| 4096 | 531 | 1 | 2.299 | 2.299 | 2.297 |
| 4096 | 539 | 1 | 2.392 | 2.392 | 2.390 |
| 4096 | 545 | 1 | 2.243 | 2.243 | 2.240 |
| 4096 | 546 | 1 | 2.391 | 2.391 | 2.388 |
| 4096 | 569 | 1 | 2.742 | 2.742 | 2.730 |
| 4096 | 576 | 1 | 2.816 | 2.816 | 2.812 |
| 4096 | 581 | 3 | 8.882 | 8.882 | 7.817 |
| 6144 | (none) | 46 | 0.643 | 0.627 | 0.000 |
| 6144 | 453 | 416 | 986.927 | 473.702 | 986.680 |
| 6144 | 454 | 177 | 434.827 | 271.079 | 434.659 |
| 6144 | 465 | 1 | 2.247 | 2.247 | 2.246 |
| 6144 | 473 | 10650 | 26489.514 | 1034.866 | 26478.132 |
| 6144 | 474 | 1920 | 4777.525 | 841.191 | 4775.518 |
| 6144 | 478 | 1 | 2.332 | 2.332 | 2.331 |
| 6144 | 480 | 1 | 2.258 | 2.258 | 2.257 |
| 6144 | 483 | 13 | 25.752 | 25.095 | 25.740 |
| 6144 | 484 | 2 | 4.390 | 4.390 | 4.389 |
| 6144 | 495 | 1 | 2.299 | 2.299 | 2.297 |
| 6144 | 496 | 1 | 2.645 | 2.645 | 2.643 |
| 6144 | 499 | 1 | 2.586 | 2.586 | 2.585 |
| 6144 | 517 | 1 | 2.508 | 2.508 | 2.505 |
| 6144 | 523 | 1 | 2.345 | 2.345 | 2.343 |
| 6144 | 574 | 2 | 5.397 | 5.397 | 5.384 |
| 6144 | 581 | 4 | 9.881 | 9.881 | 9.784 |
| 8192 | (none) | 62 | 0.632 | 0.616 | 0.000 |
| 8192 | 453 | 346 | 852.466 | 464.560 | 852.254 |
| 8192 | 454 | 189 | 465.631 | 291.546 | 465.465 |
| 8192 | 457 | 1 | 2.038 | 2.038 | 2.037 |
| 8192 | 469 | 1 | 2.578 | 2.578 | 2.577 |
| 8192 | 472 | 1 | 2.336 | 2.336 | 2.335 |
| 8192 | 473 | 11602 | 29540.417 | 1126.845 | 29527.535 |
| 8192 | 474 | 1879 | 4767.249 | 873.571 | 4765.249 |
| 8192 | 475 | 1 | 2.888 | 2.888 | 2.887 |
| 8192 | 483 | 12 | 30.182 | 27.695 | 30.171 |
| 8192 | 486 | 1 | 2.097 | 2.097 | 2.096 |
| 8192 | 495 | 3 | 7.438 | 7.438 | 7.433 |
| 8192 | 496 | 1 | 2.600 | 2.600 | 2.598 |
| 8192 | 535 | 1 | 2.401 | 2.401 | 2.399 |
| 8192 | 544 | 1 | 2.216 | 2.216 | 2.214 |
| 8192 | 556 | 1 | 2.493 | 2.493 | 2.491 |
| 8192 | 574 | 2 | 4.658 | 4.658 | 4.651 |
| 8192 | 581 | 2 | 5.651 | 5.651 | 5.617 |
| 10240 | (none) | 44 | 0.417 | 0.417 | 0.000 |
| 10240 | 453 | 423 | 1026.968 | 513.676 | 1026.728 |
| 10240 | 454 | 179 | 442.935 | 263.777 | 442.793 |
| 10240 | 460 | 2 | 5.067 | 5.067 | 5.066 |
| 10240 | 461 | 1 | 2.291 | 2.291 | 2.290 |
| 10240 | 473 | 10850 | 27179.703 | 1089.845 | 27168.037 |
| 10240 | 474 | 2289 | 5774.650 | 924.640 | 5772.306 |
| 10240 | 483 | 19 | 46.201 | 42.681 | 46.184 |
| 10240 | 484 | 3 | 8.320 | 8.320 | 8.318 |
| 10240 | 496 | 5 | 12.569 | 12.569 | 12.560 |
| 10240 | 499 | 2 | 4.207 | 4.207 | 4.196 |
| 10240 | 500 | 1 | 2.419 | 2.419 | 2.416 |
| 10240 | 507 | 1 | 2.526 | 2.526 | 2.523 |
| 10240 | 517 | 1 | 2.571 | 2.571 | 2.568 |
| 10240 | 524 | 1 | 2.388 | 2.388 | 2.380 |
| 10240 | 527 | 1 | 2.419 | 2.419 | 2.417 |
| 10240 | 538 | 1 | 2.714 | 2.714 | 2.712 |
| 10240 | 543 | 1 | 2.412 | 2.412 | 2.409 |
| 10240 | 565 | 1 | 2.377 | 2.377 | 2.375 |
| 10240 | 575 | 1 | 2.124 | 2.124 | 2.121 |
| 10240 | 577 | 1 | 2.562 | 2.562 | 2.558 |
| 10240 | 581 | 6 | 15.407 | 15.407 | 15.329 |
| 12288 | (none) | 49 | 0.435 | 0.431 | 0.000 |
| 12288 | 453 | 532 | 1566.875 | 615.058 | 1566.556 |
| 12288 | 454 | 217 | 534.493 | 305.857 | 534.319 |
| 12288 | 458 | 1 | 2.530 | 2.530 | 2.529 |
| 12288 | 468 | 1 | 2.393 | 2.393 | 2.392 |
| 12288 | 471 | 2 | 5.048 | 5.048 | 5.040 |
| 12288 | 472 | 1 | 2.446 | 2.446 | 2.443 |
| 12288 | 473 | 10590 | 28467.074 | 1173.053 | 28455.246 |
| 12288 | 474 | 2462 | 6488.401 | 1024.028 | 6485.875 |
| 12288 | 481 | 1 | 2.861 | 2.861 | 2.858 |
| 12288 | 483 | 10 | 24.228 | 24.228 | 24.220 |
| 12288 | 484 | 3 | 7.346 | 7.346 | 7.344 |
| 12288 | 492 | 1 | 2.310 | 2.310 | 2.309 |
| 12288 | 496 | 7 | 18.714 | 18.714 | 18.700 |
| 12288 | 500 | 2 | 4.569 | 4.569 | 4.564 |
| 12288 | 508 | 1 | 2.690 | 2.690 | 2.687 |
| 12288 | 541 | 1 | 2.886 | 2.886 | 2.884 |
| 12288 | 545 | 1 | 2.369 | 2.369 | 2.367 |
| 12288 | 547 | 1 | 2.686 | 2.686 | 2.683 |
| 12288 | 551 | 1 | 2.666 | 2.666 | 2.664 |
| 12288 | 557 | 1 | 3.781 | 3.781 | 3.779 |
| 12288 | 568 | 1 | 2.791 | 2.791 | 2.775 |
| 12288 | 581 | 5 | 12.661 | 12.661 | 12.593 |
| 14336 | (none) | 52 | 0.452 | 0.452 | 0.000 |
| 14336 | 453 | 355 | 859.126 | 462.049 | 858.895 |
| 14336 | 454 | 283 | 692.060 | 328.679 | 691.854 |
| 14336 | 469 | 3 | 7.479 | 5.845 | 7.476 |
| 14336 | 473 | 11021 | 27591.418 | 1115.039 | 27579.263 |
| 14336 | 474 | 2388 | 6077.141 | 970.854 | 6074.649 |
| 14336 | 483 | 9 | 23.316 | 23.316 | 23.308 |
| 14336 | 484 | 1 | 2.485 | 2.485 | 2.484 |
| 14336 | 485 | 1 | 2.562 | 2.562 | 2.561 |
| 14336 | 486 | 2 | 5.408 | 5.408 | 5.407 |
| 14336 | 487 | 1 | 2.530 | 2.530 | 2.529 |
| 14336 | 492 | 1 | 2.989 | 2.989 | 2.987 |
| 14336 | 494 | 1 | 2.692 | 2.692 | 2.689 |
| 14336 | 495 | 2 | 4.441 | 4.441 | 4.437 |
| 14336 | 496 | 5 | 12.553 | 12.553 | 12.544 |
| 14336 | 504 | 1 | 2.277 | 2.277 | 2.271 |
| 14336 | 536 | 1 | 2.830 | 2.830 | 2.827 |
| 14336 | 550 | 1 | 2.369 | 2.369 | 2.366 |
| 14336 | 552 | 1 | 2.540 | 2.540 | 2.538 |
| 14336 | 562 | 1 | 2.373 | 2.373 | 2.371 |
| 14336 | 566 | 1 | 2.902 | 2.902 | 2.900 |
| 14336 | 581 | 9 | 23.219 | 23.219 | 23.117 |
| 16384 | (none) | 49 | 0.791 | 0.786 | 0.000 |
| 16384 | 453 | 261 | 627.892 | 398.840 | 627.729 |
| 16384 | 454 | 267 | 646.721 | 343.539 | 646.529 |
| 16384 | 456 | 1 | 2.453 | 2.453 | 2.452 |
| 16384 | 473 | 10296 | 25947.116 | 1085.405 | 25935.411 |
| 16384 | 474 | 2807 | 7106.691 | 957.238 | 7103.790 |
| 16384 | 475 | 1 | 2.451 | 2.451 | 2.450 |
| 16384 | 476 | 1 | 2.674 | 2.674 | 2.672 |
| 16384 | 477 | 1 | 2.702 | 2.702 | 2.701 |
| 16384 | 483 | 9 | 22.115 | 22.115 | 22.105 |
| 16384 | 484 | 2 | 4.478 | 4.478 | 4.476 |
| 16384 | 492 | 1 | 1.930 | 1.930 | 1.928 |
| 16384 | 496 | 4 | 10.409 | 10.409 | 10.402 |
| 16384 | 517 | 1 | 2.613 | 2.613 | 2.610 |
| 16384 | 519 | 1 | 3.011 | 3.011 | 3.008 |
| 16384 | 526 | 2 | 5.082 | 5.082 | 5.077 |
| 16384 | 566 | 1 | 2.678 | 2.678 | 2.676 |
| 16384 | 572 | 1 | 2.246 | 2.246 | 2.239 |
| 16384 | 579 | 1 | 2.594 | 2.594 | 2.587 |
| 16384 | 581 | 3 | 5.585 | 5.585 | 5.546 |
| 18432 | (none) | 53 | 0.519 | 0.518 | 0.000 |
| 18432 | 453 | 468 | 1146.913 | 526.193 | 1146.624 |
| 18432 | 454 | 264 | 643.999 | 354.038 | 643.802 |
| 18432 | 456 | 1 | 2.325 | 2.325 | 2.324 |
| 18432 | 466 | 1 | 2.953 | 2.953 | 2.952 |
| 18432 | 469 | 2 | 5.417 | 5.417 | 5.415 |
| 18432 | 470 | 1 | 2.592 | 2.592 | 2.591 |
| 18432 | 473 | 10296 | 25866.035 | 1068.638 | 25854.254 |
| 18432 | 474 | 2399 | 6114.413 | 901.096 | 6111.987 |
| 18432 | 475 | 1 | 2.524 | 2.524 | 2.524 |
| 18432 | 483 | 4 | 7.721 | 7.721 | 7.706 |
| 18432 | 484 | 1 | 2.586 | 2.586 | 2.585 |
| 18432 | 490 | 1 | 2.542 | 2.542 | 2.541 |
| 18432 | 491 | 2 | 4.791 | 4.791 | 4.787 |
| 18432 | 492 | 1 | 3.059 | 3.059 | 3.057 |
| 18432 | 495 | 2 | 4.840 | 4.840 | 4.836 |
| 18432 | 496 | 2 | 5.391 | 5.391 | 5.387 |
| 18432 | 512 | 1 | 2.762 | 2.762 | 2.760 |
| 18432 | 515 | 2 | 5.728 | 5.728 | 5.723 |
| 18432 | 518 | 1 | 2.427 | 2.427 | 2.419 |
| 18432 | 553 | 1 | 2.437 | 2.437 | 2.434 |
| 18432 | 567 | 1 | 4.487 | 4.487 | 4.485 |
| 18432 | 581 | 5 | 12.266 | 12.266 | 12.220 |
| 20480 | (none) | 39 | 0.487 | 0.487 | 0.000 |
| 20480 | 453 | 322 | 776.327 | 425.427 | 776.105 |
| 20480 | 454 | 260 | 636.709 | 299.941 | 636.520 |
| 20480 | 473 | 11029 | 27611.771 | 1099.204 | 27599.917 |
| 20480 | 474 | 2256 | 5745.598 | 854.580 | 5743.180 |
| 20480 | 478 | 1 | 2.730 | 2.730 | 2.728 |
| 20480 | 483 | 6 | 14.097 | 14.097 | 14.084 |
| 20480 | 484 | 3 | 7.606 | 7.606 | 7.603 |
| 20480 | 492 | 1 | 2.348 | 2.348 | 2.347 |
| 20480 | 493 | 1 | 2.561 | 2.561 | 2.559 |
| 20480 | 495 | 4 | 10.827 | 10.827 | 10.821 |
| 20480 | 497 | 1 | 2.485 | 2.485 | 2.483 |
| 20480 | 499 | 1 | 2.204 | 2.204 | 2.202 |
| 20480 | 500 | 2 | 5.456 | 5.456 | 5.452 |
| 20480 | 502 | 1 | 2.304 | 2.304 | 2.301 |
| 20480 | 520 | 1 | 2.151 | 2.151 | 2.149 |
| 20480 | 548 | 1 | 2.640 | 2.640 | 2.638 |
| 20480 | 557 | 1 | 2.938 | 2.938 | 2.936 |
| 20480 | 581 | 2 | 4.981 | 4.981 | 4.964 |
| 22528 | (none) | 40 | 0.368 | 0.362 | 0.000 |
| 22528 | 453 | 212 | 523.259 | 312.935 | 523.126 |
| 22528 | 454 | 228 | 557.464 | 324.521 | 557.296 |
| 22528 | 456 | 1 | 2.319 | 2.319 | 2.318 |
| 22528 | 460 | 1 | 2.258 | 2.258 | 2.257 |
| 22528 | 467 | 1 | 2.271 | 2.271 | 2.270 |
| 22528 | 473 | 10096 | 25552.534 | 1063.337 | 25541.659 |
| 22528 | 474 | 2772 | 6981.489 | 957.149 | 6978.752 |
| 22528 | 478 | 1 | 2.049 | 2.049 | 2.047 |
| 22528 | 483 | 6 | 14.836 | 14.836 | 14.830 |
| 22528 | 484 | 3 | 6.823 | 6.823 | 6.820 |
| 22528 | 486 | 1 | 2.693 | 2.693 | 2.692 |
| 22528 | 495 | 3 | 7.190 | 7.190 | 7.185 |
| 22528 | 496 | 2 | 5.444 | 5.444 | 5.440 |
| 22528 | 499 | 1 | 2.432 | 2.432 | 2.430 |
| 22528 | 501 | 1 | 2.733 | 2.733 | 2.732 |
| 22528 | 517 | 2 | 4.540 | 4.540 | 4.534 |
| 22528 | 533 | 1 | 2.479 | 2.479 | 2.476 |
| 22528 | 534 | 1 | 2.355 | 2.355 | 2.353 |
| 22528 | 545 | 1 | 2.236 | 2.236 | 2.235 |
| 22528 | 573 | 1 | 2.695 | 2.695 | 2.692 |
| 22528 | 580 | 1 | 2.381 | 2.381 | 2.348 |
| 22528 | 581 | 7 | 17.799 | 17.799 | 17.718 |
| 24576 | (none) | 40 | 0.307 | 0.307 | 0.000 |
| 24576 | 453 | 364 | 875.907 | 422.798 | 875.694 |
| 24576 | 454 | 187 | 445.155 | 244.869 | 445.014 |
| 24576 | 471 | 2 | 5.203 | 5.203 | 5.198 |
| 24576 | 473 | 10626 | 26496.306 | 1053.403 | 26484.557 |
| 24576 | 474 | 2209 | 5474.713 | 883.921 | 5472.393 |
| 24576 | 483 | 8 | 19.641 | 19.641 | 19.632 |
| 24576 | 484 | 1 | 2.245 | 2.245 | 2.244 |
| 24576 | 495 | 1 | 2.693 | 2.693 | 2.691 |
| 24576 | 496 | 3 | 7.558 | 7.558 | 7.553 |
| 24576 | 498 | 1 | 2.071 | 2.071 | 2.064 |
| 24576 | 505 | 1 | 2.122 | 2.122 | 2.118 |
| 24576 | 506 | 1 | 2.603 | 2.603 | 2.601 |
| 24576 | 511 | 1 | 2.899 | 2.899 | 2.772 |
| 24576 | 513 | 1 | 2.210 | 2.210 | 2.207 |
| 24576 | 516 | 1 | 2.676 | 2.676 | 2.674 |
| 24576 | 521 | 1 | 2.204 | 2.204 | 2.201 |
| 24576 | 522 | 1 | 2.281 | 2.281 | 2.280 |
| 24576 | 563 | 1 | 2.875 | 2.875 | 2.873 |
| 24576 | 570 | 1 | 2.451 | 2.451 | 2.364 |
| 24576 | 571 | 1 | 2.559 | 2.559 | 2.493 |
| 24576 | 578 | 2 | 4.885 | 4.885 | 4.873 |
| 24576 | 581 | 4 | 9.652 | 9.652 | 9.600 |
| 26624 | (none) | 49 | 0.774 | 0.774 | 0.000 |
| 26624 | 453 | 411 | 1096.161 | 555.868 | 1095.898 |
| 26624 | 454 | 170 | 416.077 | 220.319 | 415.956 |
| 26624 | 463 | 1 | 2.137 | 2.137 | 2.137 |
| 26624 | 464 | 1 | 2.820 | 2.820 | 2.819 |
| 26624 | 466 | 1 | 2.179 | 2.179 | 2.178 |
| 26624 | 469 | 1 | 2.581 | 2.581 | 2.580 |
| 26624 | 473 | 10127 | 27322.305 | 1114.864 | 27310.751 |
| 26624 | 474 | 2251 | 6183.307 | 959.143 | 6180.936 |
| 26624 | 483 | 4 | 9.612 | 9.612 | 9.609 |
| 26624 | 484 | 2 | 4.245 | 4.245 | 4.244 |
| 26624 | 486 | 1 | 2.535 | 2.535 | 2.534 |
| 26624 | 488 | 1 | 2.310 | 2.310 | 2.309 |
| 26624 | 492 | 1 | 83.083 | 83.083 | 83.077 |
| 26624 | 495 | 1 | 2.742 | 2.742 | 2.740 |
| 26624 | 496 | 2 | 5.204 | 5.204 | 5.201 |
| 26624 | 502 | 1 | 2.734 | 2.734 | 2.732 |
| 26624 | 510 | 1 | 3.251 | 3.251 | 3.249 |
| 26624 | 532 | 1 | 1.908 | 1.908 | 1.884 |
| 26624 | 537 | 1 | 2.447 | 2.447 | 2.444 |
| 26624 | 541 | 1 | 2.926 | 2.926 | 2.923 |
| 26624 | 549 | 1 | 2.480 | 2.480 | 2.472 |
| 26624 | 554 | 1 | 2.581 | 2.581 | 2.579 |
| 26624 | 564 | 1 | 2.534 | 2.534 | 2.531 |
| 26624 | 575 | 1 | 2.528 | 2.528 | 2.525 |
| 26624 | 581 | 10 | 188.052 | 105.784 | 187.877 |
| 28672 | (none) | 32 | 0.330 | 0.319 | 0.000 |
| 28672 | 453 | 244 | 598.347 | 365.671 | 598.179 |
| 28672 | 454 | 193 | 476.527 | 261.597 | 476.386 |
| 28672 | 462 | 1 | 2.392 | 2.392 | 2.391 |
| 28672 | 473 | 9913 | 25222.716 | 1029.726 | 25212.200 |
| 28672 | 474 | 2477 | 6294.102 | 927.253 | 6291.463 |
| 28672 | 483 | 5 | 10.458 | 10.458 | 10.452 |
| 28672 | 495 | 1 | 2.699 | 2.699 | 2.695 |
| 28672 | 496 | 3 | 8.032 | 8.032 | 8.027 |
| 28672 | 500 | 1 | 2.153 | 2.153 | 2.150 |
| 28672 | 581 | 5 | 12.125 | 12.125 | 12.060 |
| 30720 | (none) | 30 | 0.286 | 0.286 | 0.000 |
| 30720 | 453 | 374 | 908.695 | 440.461 | 908.461 |
| 30720 | 454 | 289 | 689.322 | 295.703 | 689.119 |
| 30720 | 464 | 1 | 2.288 | 2.288 | 2.288 |
| 30720 | 465 | 1 | 2.913 | 2.913 | 2.913 |
| 30720 | 470 | 1 | 2.806 | 2.806 | 2.805 |
| 30720 | 473 | 9504 | 23945.286 | 1027.958 | 23934.401 |
| 30720 | 474 | 2761 | 6946.072 | 903.493 | 6943.370 |
| 30720 | 483 | 13 | 33.192 | 31.698 | 33.180 |
| 30720 | 484 | 3 | 7.020 | 7.020 | 7.017 |
| 30720 | 491 | 1 | 2.328 | 2.328 | 2.327 |
| 30720 | 495 | 1 | 2.571 | 2.571 | 2.569 |
| 30720 | 496 | 1 | 3.179 | 3.179 | 3.177 |
| 30720 | 514 | 1 | 2.564 | 2.564 | 2.562 |
| 30720 | 519 | 1 | 2.168 | 2.168 | 2.166 |
| 30720 | 528 | 1 | 2.396 | 2.396 | 2.393 |
| 30720 | 529 | 1 | 2.778 | 2.778 | 2.776 |
| 30720 | 530 | 1 | 3.091 | 3.091 | 3.089 |
| 30720 | 542 | 1 | 2.558 | 2.558 | 2.556 |
| 30720 | 559 | 1 | 2.379 | 2.379 | 2.377 |
| 30720 | 560 | 1 | 2.630 | 2.630 | 2.628 |
| 30720 | 565 | 1 | 2.239 | 2.239 | 2.237 |
| 30720 | 581 | 2 | 4.938 | 4.938 | 4.913 |
| 32768 | (none) | 34 | 0.346 | 0.318 | 0.000 |
| 32768 | 453 | 357 | 929.621 | 508.773 | 929.393 |
| 32768 | 454 | 182 | 441.461 | 280.918 | 441.321 |
| 32768 | 459 | 1 | 2.593 | 2.593 | 2.592 |
| 32768 | 460 | 1 | 2.962 | 2.962 | 2.961 |
| 32768 | 469 | 1 | 2.015 | 2.015 | 2.015 |
| 32768 | 470 | 1 | 2.467 | 2.467 | 2.466 |
| 32768 | 473 | 10017 | 27107.602 | 1067.883 | 27096.732 |
| 32768 | 474 | 1968 | 5157.152 | 836.119 | 5155.146 |
| 32768 | 483 | 9 | 91.774 | 91.774 | 91.761 |
| 32768 | 484 | 1 | 2.803 | 2.803 | 2.802 |
| 32768 | 489 | 1 | 2.296 | 2.296 | 2.295 |
| 32768 | 491 | 2 | 5.109 | 5.109 | 5.105 |
| 32768 | 495 | 1 | 2.741 | 2.741 | 2.740 |
| 32768 | 496 | 3 | 7.820 | 7.820 | 7.814 |
| 32768 | 499 | 1 | 2.230 | 2.230 | 2.228 |
| 32768 | 503 | 1 | 2.323 | 2.323 | 2.319 |
| 32768 | 505 | 1 | 2.129 | 2.129 | 2.127 |
| 32768 | 509 | 1 | 2.275 | 2.275 | 2.272 |
| 32768 | 525 | 1 | 2.944 | 2.944 | 2.942 |
| 32768 | 540 | 1 | 2.651 | 2.651 | 2.648 |
| 32768 | 555 | 1 | 2.791 | 2.791 | 2.790 |
| 32768 | 557 | 1 | 70.211 | 70.211 | 70.173 |
| 32768 | 558 | 1 | 2.334 | 2.334 | 2.331 |
| 32768 | 561 | 1 | 3.365 | 3.365 | 3.356 |
| 32768 | 581 | 2 | 5.257 | 5.257 | 5.239 |

## Exact installed-image wake stacks

Stacks are resolved against the same-boot installed ELF and BTF ranges. Unknown module/JIT addresses remain unnamed. Current-task identity can refer to interrupted work; it is not automatically the I/O owner.

### Stack 453: 5667 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 454: 3159 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 455: 3 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- HUF_readDTableX2_wksp.cold
- HUF_decompress4X_hufOnly_wksp
- ZSTD_decodeLiteralsBlock
- ZSTD_decompressBlock_internal
- ZSTD_decompressContinue
- ZSTD_decompressStream
- zstd_decompress_bio
- end_bbio_compressed_read
- btrfs_check_read_bio
- process_scheduled_works
- worker_thread
- kthread
- ret_from_fork
- ret_from_fork_asm

### Stack 456: 3 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __set_cpu_idle_state_poc
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 457: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- nohz_run_idle_balance
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 458: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- nohz_run_idle_balance
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 459: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- menu_reflect
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 460: 4 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 461: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 462: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 463: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 464: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 465: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 466: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 467: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 468: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 469: 9 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- tick_nohz_idle_enter
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 470: 4 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- tick_nohz_idle_enter
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 471: 4 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 472: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 473: 170110 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 474: 34462 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 475: 3 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 476: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 477: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 478: 4 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- poll_idle
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 479: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- poll_idle
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 480: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 481: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule
- worker_thread
- kthread
- ret_from_fork
- ret_from_fork_asm

### Stack 482: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule
- schedule_preempt_disabled
- rwsem_down_read_slowpath
- down_read_killable
- lock_mm_and_find_vma
- do_user_addr_fault
- exc_page_fault
- asm_exc_page_fault

### Stack 483: 137 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 484: 26 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 485: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 486: 5 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 487: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- __schedule
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 488: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 489: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 490: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- schedule_idle
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 491: 8 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 492: 7 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 493: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 494: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 495: 22 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 496: 40 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 497: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 498: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 499: 7 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 500: 6 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance.cold
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 501: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_softirq.cold
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 502: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_softirq.cold
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 503: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq.cold
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 504: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq.cold
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 505: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq.cold
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 506: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq.cold
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 507: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 508: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 509: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _find_next_bit
- sched_balance_rq.cold
- sched_balance_softirq
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 510: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _find_next_bit
- sched_balance_rq.cold
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 511: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- net_rx_action
- irq_exit_rcu
- common_interrupt
- asm_common_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 512: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _find_next_and_bit
- sched_balance_rq
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 513: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- sched_balance_softirq
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 514: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 515: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 516: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 517: 5 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 518: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 519: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 520: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 521: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 522: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 523: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 524: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 525: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 526: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 527: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 528: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 529: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 530: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 531: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 532: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 533: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 534: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 535: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 536: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 537: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 538: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 539: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 540: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 541: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 542: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 543: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 544: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 545: 3 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 546: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 547: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 548: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 549: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 550: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 551: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 552: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 553: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 554: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 555: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 556: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 557: 3 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 558: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 559: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 560: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 561: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 562: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 563: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 564: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 565: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 566: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _nohz_idle_balance
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 567: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- handle_softirqs
- do_softirq
- flush_smp_call_function_queue
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 568: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- kyber_timer_fn
- __run_timer_base
- tmigr_handle_remote
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 569: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- arp_process
- __netif_receive_skb_core
- __netif_receive_skb_list_core
- netif_receive_skb_list_internal
- napi_complete_done
- Unresolved exact PC: `18446744072656282366`
- __napi_poll
- net_rx_action
- irq_exit_rcu
- common_interrupt
- asm_common_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 570: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- sk_filter_trim_cap
- udpv6_queue_rcv_one_skb
- udpv6_rcv
- ip6_protocol_deliver_rcu
- ip6_input_finish
- ip6_input
- ip6_mc_input
- ip6_sublist_rcv
- ipv6_list_rcv
- __netif_receive_skb_list_core
- netif_receive_skb_list_internal
- napi_complete_done
- Unresolved exact PC: `18446744072656282366`
- __napi_poll
- net_rx_action
- irq_exit_rcu
- common_interrupt
- asm_common_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 571: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- inet_dev_addr_type
- Unresolved exact PC: `18446744072643371421`
- Unresolved exact PC: `18446744072643256824`
- Unresolved exact PC: `18446744072643003052`
- Unresolved exact PC: `18446744072643477820`
- Unresolved exact PC: `18446744072676586425`
- Unresolved exact PC: `18446744072676594799`
- nf_hook_slow_list
- ip_sublist_rcv
- ip_list_rcv
- __netif_receive_skb_list_core
- netif_receive_skb_list_internal
- napi_complete_done
- Unresolved exact PC: `18446744072656282366`
- __napi_poll
- net_rx_action
- irq_exit_rcu
- common_interrupt
- asm_common_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 572: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_lock_irqsave
- try_to_wake_up
- cpu_stop_queue_work
- sched_balance_rq
- sched_balance_softirq
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 573: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- try_to_wake_up
- cpu_stop_queue_work
- sched_balance_rq
- sched_balance_softirq
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 574: 4 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- try_to_wake_up
- cpu_stop_queue_work
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 575: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- try_to_wake_up
- cpu_stop_queue_work
- sched_balance_rq
- _nohz_idle_balance
- irq_exit_rcu
- sysvec_call_function_single
- asm_sysvec_call_function_single
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 576: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- rcu_core.llvm.8623583265422117888
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 577: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- fq_flush_timeout
- __run_timer_base
- run_timer_softirq
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 578: 2 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- amd_iommu_flush_iotlb_all
- fq_flush_timeout
- __run_timer_base
- tmigr_handle_remote
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072513404570`
- secondary_startup_64

### Stack 579: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- _raw_spin_unlock_irqrestore
- amd_iommu_flush_iotlb_all
- fq_flush_timeout
- __run_timer_base
- tmigr_handle_remote
- irq_exit_rcu
- sysvec_apic_timer_interrupt
- asm_sysvec_apic_timer_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 580: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- sched_ttwu_pending.cold
- __flush_smp_call_function_queue.llvm.4908684971692491214
- __sysvec_call_function_single
- sysvec_call_function_single
- asm_sysvec_call_function_single
- Unresolved exact PC: `18446744072643002819`
- Unresolved exact PC: `18446744072643133026`
- nf_hook_slow
- ip6_input
- ip6_mc_input
- ip6_sublist_rcv
- ipv6_list_rcv
- __netif_receive_skb_list_core
- netif_receive_skb_list_internal
- napi_complete_done
- Unresolved exact PC: `18446744072656282366`
- __napi_poll
- net_rx_action
- irq_exit_rcu
- common_interrupt
- asm_common_interrupt
- cpuidle_enter_state
- cpu_startup_entry
- Unresolved exact PC: `18446744072531047635`
- start_kernel
- Unresolved exact PC: `18446744072561597428`
- x86_64_start_kernel
- secondary_startup_64

### Stack 581: 78 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- try_to_wake_up.cold
- wake_page_function
- __wake_up_locked_key
- folio_unlock
- end_bbio_data_read
- end_bbio_compressed_read
- btrfs_check_read_bio
- process_scheduled_works
- worker_thread
- kthread
- ret_from_fork
- ret_from_fork_asm

### Stack 582: 1 observed events

- Unresolved exact PC: `18446744072639282802`
- bpf_trace_run1
- try_to_wake_up
- wake_page_function
- __wake_up_locked_key
- folio_unlock
- end_bbio_data_read
- end_bbio_compressed_read
- btrfs_check_read_bio
- process_scheduled_works
- worker_thread
- kthread
- ret_from_fork
- ret_from_fork_asm

## Scope and receipts

Wake stacks identify observed release paths. They do not divide upstream time between storage, decompression, workqueue delay and reclaim. No filesystem setting, numerical module, reader policy or normal default changed in this diagnostic.

Plan `422f77ff0504e7b43b55cea2b8ad64a3d9766d32ecf719a3b9a4d6455c263498`; audit `a5b5d56c90d848bc0a6327242b212b60d4fdbe1d08d515a7167b227383861d3f`.

Strong `7a396b4749da5136deeb15962a71f171f973b7d9e851c16ce2b5bb3f9b7bc5af`; release `04b29e18a205c50bd0e4bd48ae1df585226175a6d3ad320f5123f98dcb373b4e`.

The externally verified owner waiver is recorded explicitly; no waived FD acquisition/release is claimed. A remedy and its matched unprofiled comparison remain separate work.

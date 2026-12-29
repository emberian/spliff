# Private-witness comparison

Warm median proving time includes encoding and file close. Cold verification includes process startup, key expansion and file reads. Warm verification is the median of four CPU checks with reusable keys. Ratios above 1 favor C.

| Case | B ms | C ms | B/C | B bytes | C bytes | B cold ms | C cold ms | B warm ms | C warm ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sha256-16384-K256 | 804.29 | 676.95 | 1.188 | 101104 | 100720 | 132.92 | 106.59 | 98.95 | 36.81 |
| sha256-65536-K256 | 3417.33 | 2647.14 | 1.291 | 103696 | 103312 | 178.78 | 210.66 | 126.97 | 138.71 |
| simon128-65536-K256 | 2464.32 | 1806.55 | 1.364 | 103696 | 103312 | 269.33 | 139.83 | 133.38 | 111.64 |
| sha256-16384-K1024 | 1241.89 | 986.05 | 1.259 | 101104 | 100624 | 106.62 | 152.20 | 99.43 | 53.24 |
| sha256-65536-K1024 | 3268.33 | 2831.24 | 1.154 | 103648 | 103168 | 141.64 | 136.91 | 100.48 | 115.37 |
| simon128-65536-K1024 | 2312.98 | 1935.10 | 1.195 | 101200 | 103168 | 96.06 | 115.40 | 55.12 | 88.62 |

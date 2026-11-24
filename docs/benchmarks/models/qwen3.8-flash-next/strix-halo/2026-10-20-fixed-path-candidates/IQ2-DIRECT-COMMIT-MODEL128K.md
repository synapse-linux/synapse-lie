<!-- SPDX-License-Identifier: MIT -->
# IQ2 direct-group producer: original-model comparison through128K

**Decision:** retain component and positive model envelopes; defer normal
admission. The first2K point regresses32.204% in both candidate runs:
native1657.088/1658.097 versus candidate1077.044/1174.746t/s. Candidate process
warmup starts at935.867t/s. At4Kone candidate sample is1559.859and the other
848.355t/s; neither is discarded. Initial module/kernel use,readiness and
scheduling remain hypotheses requiring attribution. The retained kernel-only
traces do not identify the cause of these unprofiled delays. Do not remove
cold samples,prewarm future inputs,or choose an arbitrary context cutoff.
The small16K(+0.357%)and128K(+0.489%)gains have both adjacent PPpairs positive
and remain valid follow-up evidence. OrdinaryAR is an unchanged-path guard;
its mixed signs are not attributed to a decode optimization.

![All64depths,observed arm ranges and both adjacent pairs](IQ2-DIRECT-COMMIT-MODEL128K.svg)

R253 completes386original-Qwen-Q2 jobs:two separate2K/TG1launch traces,
128declared warmup jobs and256measured jobs. Frozen reviewer,unchanged full
CPU replay,95artifact hashes and external closure pass.
This report retains every64depths/both signs and both adjacent pairs. NormalR223
remains selected pending explicit phase/shape performance admission; no quality
or MTP optimization claim. Component R251and model comparison are distinct.

The first local replay fails because remote recorded paths do not exist in the
collected tree. A read-only filesystem view then maps those paths and the three
pinned binaries to local bytes; the frozen reviewer and all command strings,
hashes,comparisons and data remain unchanged. Its exact result matches the saved
remote review. The actual initial failure is retained; no model rerun is used.

## Matched measurement

Historical `synapse-lie-bench --suite corpus-walk-core`,C1AR,PP2048/chunk2048/
TG128,exact physical prefixes2K..128K,ctx262273/YARN2,RAM0/liveOFF/SSD0 and
unchanged carried-prefix snapshots. Selected R223 versus R252shared C17IQ2
ordinary-prefill candidate. Two full process warmups then four independent ABBA
processes,two measured samples per arm/cell; all slow samples retained. Diagnostic
traces occur before those warmups and are never throughput samples. Only the
candidate trace uses the post-main HSAloader wrapper with identical numerical
module; all unprofiled commands use unwrapped selected/candidate benchmarks.
Per-cell arm throughput is total measured tokens divided by total phase time:
PP`4096e9/(prefill_ns_a+prefill_ns_b)`,AR`256e9/(decode_ns_a+decode_ns_b)`.
It is not an arithmetic average of rates or a pooled average across contexts.

|Context|Selected PP t/s|Candidate PP t/s|PP delta|Selected AR t/s|Candidate AR t/s|AR delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1657.593|1123.776|-32.204%|27.7531|27.7894|+0.131%|
|4K|1557.621|1099.000|-29.444%|27.7843|27.7825|-0.006%|
|6K|1122.140|1480.516|+31.937%|27.8001|27.7795|-0.074%|
|8K|1406.881|1520.587|+8.082%|27.7806|27.7784|-0.008%|
|10K|1508.649|1514.252|+0.371%|27.7727|27.7877|+0.054%|
|12K|1493.952|1477.363|-1.110%|27.7546|27.7613|+0.024%|
|14K|1487.512|1496.787|+0.623%|27.7449|27.7401|-0.017%|
|16K|1482.232|1487.529|+0.357%|27.7192|27.7184|-0.003%|
|18K|1478.515|1484.326|+0.393%|27.7007|27.7273|+0.096%|
|20K|1439.341|1455.400|+1.116%|27.6837|27.6893|+0.021%|
|22K|1466.510|1473.307|+0.463%|27.6729|27.6725|-0.002%|
|24K|1464.177|1445.880|-1.250%|27.6444|27.6660|+0.078%|
|26K|1462.791|1446.157|-1.137%|27.6397|27.6225|-0.062%|
|28K|1430.256|1463.269|+2.308%|27.6132|27.6070|-0.022%|
|30K|1452.010|1457.918|+0.407%|27.6015|27.5967|-0.018%|
|32K|1446.692|1431.760|-1.032%|27.5536|27.5848|+0.114%|
|34K|1428.607|1458.091|+2.064%|27.5622|27.5708|+0.031%|
|36K|1446.717|1431.177|-1.074%|27.5313|27.5159|-0.056%|
|38K|1412.589|1447.727|+2.487%|27.5175|27.5074|-0.037%|
|40K|1412.401|1444.773|+2.292%|27.4788|27.5108|+0.116%|
|42K|1437.777|1422.336|-1.074%|27.4735|27.4898|+0.059%|
|44K|1404.493|1415.089|+0.754%|27.4522|27.4496|-0.010%|
|46K|1411.542|1441.298|+2.108%|27.4518|27.4643|+0.046%|
|48K|1426.917|1433.784|+0.481%|27.3986|27.4314|+0.120%|
|50K|1404.337|1415.753|+0.813%|27.4106|27.4398|+0.107%|
|52K|1424.254|1432.043|+0.547%|27.3816|27.3794|-0.008%|
|54K|1424.698|1408.340|-1.148%|27.3609|27.3662|+0.019%|
|56K|1421.068|1404.385|-1.174%|27.3313|27.3559|+0.090%|
|58K|1399.901|1426.142|+1.874%|27.3347|27.3507|+0.059%|
|60K|1419.708|1424.217|+0.318%|27.3158|27.3304|+0.054%|
|62K|1415.770|1402.437|-0.942%|27.2664|27.2968|+0.111%|
|64K|1389.753|1418.971|+2.102%|27.2553|27.2658|+0.039%|
|66K|1403.450|1387.606|-1.129%|27.2450|27.2453|+0.001%|
|68K|1394.384|1406.162|+0.845%|27.2368|27.2532|+0.060%|
|70K|1372.832|1397.650|+1.808%|27.1972|27.2279|+0.113%|
|72K|1395.068|1379.765|-1.097%|27.1986|27.2130|+0.053%|
|74K|1383.457|1379.358|-0.296%|27.1828|27.1995|+0.061%|
|76K|1373.809|1397.403|+1.717%|27.1577|27.1715|+0.051%|
|78K|1388.049|1393.146|+0.367%|27.1458|27.1614|+0.058%|
|80K|1363.703|1390.176|+1.941%|27.1211|27.1362|+0.056%|
|82K|1387.184|1391.807|+0.333%|27.1044|27.1202|+0.058%|
|84K|1381.123|1387.678|+0.475%|27.0709|27.0888|+0.066%|
|86K|1359.805|1386.317|+1.950%|27.0308|27.0485|+0.065%|
|88K|1377.526|1382.542|+0.364%|26.9974|27.0188|+0.079%|
|90K|1342.054|1381.064|+2.907%|26.9670|26.9897|+0.084%|
|92K|1373.976|1357.691|-1.185%|26.9559|26.9688|+0.048%|
|94K|1372.486|1379.225|+0.491%|26.9417|26.9545|+0.047%|
|96K|1372.313|1376.964|+0.339%|26.9023|26.9113|+0.034%|
|98K|1351.954|1376.424|+1.810%|26.9155|26.9298|+0.053%|
|100K|1368.284|1378.604|+0.754%|26.8508|26.8734|+0.084%|
|102K|1363.088|1368.465|+0.394%|26.8678|26.8838|+0.060%|
|104K|1344.044|1369.766|+1.914%|26.8533|26.8681|+0.055%|
|106K|1363.765|1368.878|+0.375%|26.8389|26.8533|+0.054%|
|108K|1339.865|1365.385|+1.905%|26.8157|26.8284|+0.047%|
|110K|1294.467|1364.238|+5.390%|26.8013|26.8163|+0.056%|
|112K|1213.179|1340.989|+10.535%|26.7720|26.7870|+0.056%|
|114K|1332.981|1361.230|+2.119%|26.6407|26.7532|+0.422%|
|116K|1339.658|1361.203|+1.608%|26.7353|26.7455|+0.038%|
|118K|1338.666|1357.797|+1.429%|26.7115|26.7353|+0.089%|
|120K|1331.237|1356.869|+1.925%|26.6583|26.7051|+0.175%|
|122K|1349.092|1354.578|+0.407%|26.6179|26.6745|+0.213%|
|124K|1347.441|1352.940|+0.408%|26.6545|26.6756|+0.079%|
|126K|1323.169|1348.594|+1.922%|26.1477|26.6545|+1.938%|
|128K|1342.783|1349.352|+0.489%|26.6196|26.6338|+0.053%|

PPpositive/negative depths:49/15.
ARpositive/negative depths:51/13.
Both adjacent PPpairs positive at44/64depths.
Observed ranges are not confidence intervals; depths are not repetitions.
[All cell samples/spreads/pairs](IQ2-DIRECT-COMMIT-MODEL128K.csv),
[all386points including warmups/traces](IQ2-DIRECT-COMMIT-MODEL128K-ALL-SAMPLES.csv),
[whole-process wall/CPU costs](IQ2-DIRECT-COMMIT-MODEL128K-PROCESSES.csv).

## Actual binding and diagnostic closure

48nativewide IQ2calls become48qualified direct-group calls;allother prefill,
BN64and ordinaryARcounts and target geometries remain native. Both actual
HSA-loaded native/candidate codeimages equal the frozen fullcode bytes. All
1237native device occurrences/body/ABI/resources remain exact,plus one new body
identical to R251component qualification. Original decoded values,halfscale/K16/
FP32accumulation and SwiGLU remain unchanged; no new precision conversion.
Every physical prefix,all128outputIDs and native cache/snapshot counts match.

Separate profile target137.369668to134.296071ms;
target delta-3.073597ms plus otherkernel delta+3.424634ms
closes total kernel delta+0.351037ms exactly. This one diagnostic pair is
not a model throughput estimate or hardware-counter causal decomposition.
[All per-kernel deltas](IQ2-DIRECT-COMMIT-MODEL128K-PROFILE-DELTAS.csv).

## Closure and remaining work

Plan`7a73f7685a1160781140ebba09230879e7a7ec4691cee2d684560ded1a1f6d43`. Strong`6c8fc7f7b7146f8ac810e8f42aff3aec42c94e7e8b6c0320db241d10fcb8ed25`;
release`276cde0f10d2ba4c519eb0e9f84535a2d822cc1b2d87e14445b4d35233ba568e` at`2026-10-23T01:37:26.927962+00:00`.
Two external ownedPID/start/group scans empty,KFD empty,boot/modelstat/exact
registry receipts match. Standing original-five-FD/GLM-off waivers apply without
held/released-lock claims. No owned GPUjob/waiter/reservation/futuregrant.
No remote build/install/tuning/modelhash/mutation/globalcache/foreigncleanup.
Normal admission remains a separate explicit decision; retain positive envelopes,
all regressions and native fallbacks. P02/all16families/2300PP/37ordinaryAR remain
open. MTP optimization paused. No taskquality/MTP/256K/concurrency qualification.
[Portable full result](../../../../../development/validation/qwen-iq2-direct-commit-model128k-2026-10-23.json).

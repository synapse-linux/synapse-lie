<!-- SPDX-License-Identifier: MIT -->
# Context-selected IQ2 producer: original-model comparison through256K

R261/R262together complete1024original-Qwen-Q2 points:256retained TG1diagnostic,
256declared process-warmup and512measured PP2048/TG128 points.
R262frozen review, unchanged saved-data CPU replay,69
artifact hashes and external closure pass. Original R261wrapper exit1for
global timestamp ordering is preserved; independent per-stream replay of those
saved traces passes. The R262actual local launch exit is
0; actual child statuses are retained. No model rerun,
removed slow sample, post-hoc output filter or task-quality claim.
NormalR223 remains selected; this report is not automatic performance admission.
Small component/phase/context benefits are retained regardless of magnitude.

## Matched measurement and all128cells

Historical `synapse-lie-bench --suite corpus-walk-core`,C1AR,PP2048/chunk2048/
TG128,exact physical prefixes2K..256K,ctx262273/YARN2,RAM0/liveOFF/SSD0,
unchanged exact carried-prefix snapshots. NormalR223 against privateR260shared
C17selector: native below64K, wide direct-group IQ2 only64K..256Kinclusive,
ordinaryAR unchanged. Two declared full256Kprocess warmups precede independent
ABBA processes. The two retained R261TG1profiles are separate diagnostic evidence,
never throughput samples. Only the candidate trace has a post-main HSAimage
reader; all six new unprofiled commands use unwrapped benchmarks.

|Context|Selected PP t/s|Candidate PP t/s|PP delta|Selected AR t/s|Candidate AR t/s|AR delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|754.146|757.376|+0.428%|25.0234|25.2843|+1.043%|
|4K|741.033|660.018|-10.933%|25.9650|26.2556|+1.119%|
|6K|732.421|735.870|+0.471%|27.3531|27.0144|-1.238%|
|8K|738.363|715.718|-3.067%|27.6691|24.9279|-9.907%|
|10K|753.192|724.654|-3.789%|27.7106|27.5214|-0.683%|
|12K|740.450|733.558|-0.931%|27.4213|27.5501|+0.470%|
|14K|760.779|754.434|-0.834%|27.6861|27.2526|-1.566%|
|16K|765.041|728.965|-4.716%|27.6724|27.5615|-0.401%|
|18K|779.781|776.601|-0.408%|27.6397|27.6921|+0.189%|
|20K|778.701|740.437|-4.914%|27.4966|27.6114|+0.418%|
|22K|770.143|755.765|-1.867%|27.6185|27.6543|+0.129%|
|24K|784.654|777.721|-0.884%|27.4346|27.4832|+0.177%|
|26K|789.924|786.167|-0.476%|27.5008|27.6401|+0.506%|
|28K|798.409|793.495|-0.616%|27.5921|27.5974|+0.019%|
|30K|794.259|773.585|-2.603%|27.5870|27.5991|+0.044%|
|32K|783.714|791.486|+0.992%|27.5318|27.5665|+0.126%|
|34K|812.159|777.036|-4.325%|27.5067|27.5480|+0.150%|
|36K|825.165|811.779|-1.622%|27.5153|27.5317|+0.060%|
|38K|818.735|799.043|-2.405%|27.5028|27.5141|+0.041%|
|40K|829.662|813.128|-1.993%|27.2728|27.4965|+0.820%|
|42K|834.840|817.446|-2.084%|27.4632|27.4776|+0.052%|
|44K|839.699|825.596|-1.680%|27.3134|27.4512|+0.504%|
|46K|853.766|844.448|-1.091%|27.4329|27.4508|+0.065%|
|48K|842.729|811.141|-3.748%|27.4003|27.4142|+0.051%|
|50K|863.095|862.273|-0.095%|27.1067|27.4113|+1.124%|
|52K|845.714|856.306|+1.252%|27.2042|27.3568|+0.561%|
|54K|855.019|852.326|-0.315%|27.3027|27.3578|+0.202%|
|56K|870.838|870.221|-0.071%|27.2944|27.3123|+0.066%|
|58K|871.657|854.951|-1.917%|27.3197|27.3346|+0.055%|
|60K|864.750|879.617|+1.719%|27.3010|27.3135|+0.046%|
|62K|879.985|846.368|-3.820%|27.2442|27.2780|+0.124%|
|64K|892.721|894.366|+0.184%|27.2441|27.2615|+0.064%|
|66K|901.158|897.455|-0.411%|27.2309|27.2523|+0.078%|
|68K|896.043|883.032|-1.452%|27.2195|27.2383|+0.069%|
|70K|865.849|885.201|+2.235%|27.1728|27.2120|+0.144%|
|72K|905.258|907.511|+0.249%|27.1802|27.1984|+0.067%|
|74K|882.343|894.194|+1.343%|27.1674|27.1841|+0.062%|
|76K|910.814|898.179|-1.387%|27.1418|27.1586|+0.062%|
|78K|910.819|888.533|-2.447%|27.1353|27.1486|+0.049%|
|80K|892.385|916.495|+2.702%|27.1043|26.9680|-0.503%|
|82K|920.754|910.853|-1.075%|27.0927|27.1089|+0.060%|
|84K|927.696|924.645|-0.329%|27.0599|27.0768|+0.062%|
|86K|942.156|938.898|-0.346%|27.0158|27.0330|+0.064%|
|88K|938.803|895.033|-4.662%|26.9769|26.9880|+0.041%|
|90K|938.756|953.510|+1.572%|26.9591|26.9741|+0.056%|
|92K|936.819|935.614|-0.129%|26.9368|26.9501|+0.049%|
|94K|970.874|996.286|+2.617%|26.9221|26.9438|+0.081%|
|96K|952.066|960.346|+0.870%|26.8832|26.9025|+0.072%|
|98K|981.122|968.890|-1.247%|26.8979|26.9163|+0.068%|
|100K|947.658|1009.265|+6.501%|26.8410|26.8624|+0.080%|
|102K|967.119|972.289|+0.535%|26.8532|26.8769|+0.088%|
|104K|1026.652|1036.586|+0.968%|26.8425|26.8532|+0.040%|
|106K|1054.654|1089.321|+3.287%|26.8257|26.8429|+0.064%|
|108K|1046.444|1076.059|+2.830%|26.7991|26.8210|+0.082%|
|110K|1021.692|1109.391|+8.584%|26.7881|26.8055|+0.065%|
|112K|1054.798|1100.031|+4.288%|26.7583|26.7763|+0.067%|
|114K|1043.749|1049.387|+0.540%|26.7210|26.7467|+0.096%|
|116K|1090.336|1117.801|+2.519%|26.7207|26.7313|+0.040%|
|118K|1067.994|1092.726|+2.316%|26.7121|26.7106|-0.005%|
|120K|1034.779|1082.491|+4.611%|26.6809|26.6961|+0.057%|
|122K|1097.403|1129.590|+2.933%|26.6689|26.6803|+0.043%|
|124K|1112.745|1110.296|-0.220%|26.6464|26.6600|+0.051%|
|126K|1043.955|1053.907|+0.953%|26.6315|26.6460|+0.055%|
|128K|1070.071|1105.163|+3.279%|26.6063|26.6190|+0.048%|
|130K|1029.457|1010.482|-1.843%|26.5739|26.6067|+0.124%|
|132K|1035.097|1031.119|-0.384%|26.5625|26.5813|+0.071%|
|134K|1044.296|1030.792|-1.293%|26.5505|26.5684|+0.068%|
|136K|1032.802|1043.079|+0.995%|26.5135|26.5331|+0.074%|
|138K|1004.900|1033.541|+2.850%|26.5132|26.5234|+0.039%|
|140K|1055.431|1051.181|-0.403%|26.3980|26.4960|+0.371%|
|142K|1047.021|1055.254|+0.786%|26.4671|26.4836|+0.062%|
|144K|1023.356|1063.445|+3.917%|26.4431|26.4199|-0.088%|
|146K|1005.284|991.684|-1.353%|25.9005|26.4377|+2.074%|
|148K|990.357|1001.577|+1.133%|26.3812|26.4043|+0.088%|
|150K|944.510|973.448|+3.064%|26.3757|26.3913|+0.059%|
|152K|965.347|966.282|+0.097%|26.3251|26.3286|+0.013%|
|154K|962.148|981.352|+1.996%|26.3121|26.3258|+0.052%|
|156K|928.343|958.464|+3.245%|26.2444|25.8146|-1.637%|
|158K|919.431|945.723|+2.860%|26.1970|26.2735|+0.292%|
|160K|907.648|958.569|+5.610%|26.2573|26.2488|-0.033%|
|162K|909.781|935.413|+2.817%|26.2337|26.1780|-0.212%|
|164K|901.281|955.199|+5.982%|26.2238|26.2381|+0.055%|
|166K|893.931|929.591|+3.989%|26.2125|26.2119|-0.002%|
|168K|880.492|913.782|+3.781%|26.1321|26.1717|+0.152%|
|170K|893.829|921.832|+3.133%|26.1786|26.1758|-0.011%|
|172K|895.190|909.069|+1.550%|26.1596|26.1667|+0.027%|
|174K|876.843|887.177|+1.178%|26.1452|26.1397|-0.021%|
|176K|871.651|898.080|+3.032%|26.0983|26.0912|-0.027%|
|178K|863.810|887.795|+2.777%|26.0940|26.1052|+0.043%|
|180K|835.438|875.764|+4.827%|26.0715|26.0974|+0.099%|
|182K|834.566|854.381|+2.374%|26.0497|26.0660|+0.063%|
|184K|837.910|858.600|+2.469%|26.0566|26.0643|+0.030%|
|186K|816.757|832.671|+1.948%|26.0376|26.0413|+0.014%|
|188K|828.397|844.186|+1.906%|25.9904|25.9719|-0.071%|
|190K|797.683|820.663|+2.881%|25.9841|25.9765|-0.029%|
|192K|806.832|805.839|-0.123%|25.9651|25.9859|+0.080%|
|194K|787.634|806.676|+2.418%|25.9705|25.9649|-0.021%|
|196K|794.612|789.651|-0.624%|25.9386|25.9646|+0.100%|
|198K|766.256|783.246|+2.217%|25.9365|25.9263|-0.039%|
|200K|769.579|782.627|+1.695%|25.8687|25.9044|+0.138%|
|202K|749.123|710.675|-5.132%|25.8607|25.8509|-0.038%|
|204K|755.191|762.162|+0.923%|25.8464|25.7831|-0.245%|
|206K|759.527|746.652|-1.695%|25.8256|25.8482|+0.087%|
|208K|739.851|717.887|-2.969%|25.7851|25.8316|+0.180%|
|210K|720.763|728.953|+1.136%|25.7643|25.8232|+0.229%|
|212K|718.751|682.737|-5.011%|25.7958|25.7799|-0.062%|
|214K|731.489|713.663|-2.437%|25.7875|25.7908|+0.013%|
|216K|712.327|678.290|-4.778%|25.7475|25.7765|+0.113%|
|218K|725.323|706.722|-2.564%|25.7307|25.7567|+0.101%|
|220K|715.544|693.744|-3.047%|25.7265|25.7245|-0.008%|
|222K|711.964|694.577|-2.442%|25.7034|25.7144|+0.043%|
|224K|703.329|674.661|-4.076%|25.6776|25.6802|+0.010%|
|226K|644.971|685.159|+6.231%|25.6423|25.6893|+0.183%|
|228K|651.099|662.691|+1.780%|25.6473|25.6871|+0.155%|
|230K|641.657|676.673|+5.457%|25.6359|25.6626|+0.104%|
|232K|620.926|665.454|+7.171%|25.5296|25.6164|+0.340%|
|234K|638.643|667.511|+4.520%|25.5460|25.6233|+0.303%|
|236K|651.628|663.445|+1.813%|25.5721|25.5763|+0.016%|
|238K|625.924|672.912|+7.507%|25.5586|25.5562|-0.010%|
|240K|666.185|649.410|-2.518%|25.5238|25.5488|+0.098%|
|242K|624.370|669.507|+7.229%|25.5210|25.5463|+0.099%|
|244K|669.807|665.470|-0.647%|25.4767|25.4880|+0.044%|
|246K|628.973|663.509|+5.491%|25.4859|25.4860|+0.000%|
|248K|674.813|663.126|-1.732%|25.4637|25.4556|-0.032%|
|250K|646.107|661.860|+2.438%|25.4228|25.4498|+0.107%|
|252K|674.167|657.942|-2.407%|25.4437|25.4201|-0.093%|
|254K|640.572|651.232|+1.664%|25.3706|25.4013|+0.121%|
|256K|673.640|585.682|-13.057%|25.3986|25.3958|-0.011%|

PPpositive/negative cells:69/59.
ARpositive/negative cells:101/27.
Both adjacent PPpairs positive at17/128cells.
[Complete PP/AR curves with observed sample ranges](IQ2-CONTEXT-COMMIT-MODEL256K.svg).
Only two measured samples per arm/cell; ranges are not confidence intervals.
Different depths are different chunks,not statistical repetitions. Evolving
file/page/readiness history can affect whole-model PP even on unchanged native
paths. Do not pool this256Kcampaign with R259128Kprehistory, fit an isolated
winning cutoff, or call aggregate means an isolated kernel effect.

[All128cell samples/spreads/adjacent pairs](IQ2-CONTEXT-COMMIT-MODEL256K.csv),
[all1024points including declared warmups and traces](IQ2-CONTEXT-COMMIT-MODEL256K-ALL-SAMPLES.csv),
[whole-process wall/user/system CPUcosts](IQ2-CONTEXT-COMMIT-MODEL256K-PROCESSES.csv),
[first64Kactivation in all8processes](IQ2-CONTEXT-COMMIT-MODEL256K-FIRST-SELECTED.csv).

## Actual selection, numerics and diagnostic closure

The retained128frontier trace pair contain48wideIQ2calls perpoint. The candidate substitutes
48qualified new calls at each of97eligible frontiers64K..256K:4656newcalls.
Every other prefill/decode launch count and geometry is identical after exact
name normalization; independent per-stream pair checks precede the new window admission.
The original observer failure is not overwritten or relabelled as success. Actual loaded
native/new HSAimages match frozen full bytes; all1237native device occurrences,
body/ABI/resources and the previously qualified new numerical body are unchanged.
No numerical object was rebuilt, precision changed or model file modified.
All128output IDs per unprofiled point match the retained current-window native
control-warmup,including both independent native measured runs. First64vectors
also match the earlier frozen native witness; both diagnostic first tokens
match at every frontier. This is numerical/output equivalence,not task quality.

Selected97frontier target sum
13285.797209 to
12934.235490ms;
97/97eligible contexts faster.
Full128frontier target17552.269483to17200.385304ms.
Target delta-351.884179ms plus otherkernel delta+483.141540ms
closes total kernel delta+131.257361ms. The perpoint identity is
`span_delta = target_delta + other_kernel_delta - overlap_delta + gap_delta`.
Every ledger closes. These are diagnostic trace clocks,not PP/TG performance
or a physical-bandwidth estimate. Gaps do not identify their host/I/O cause.
[Target latency curve](IQ2-CONTEXT-COMMIT-MODEL256K-PROFILE.svg),
[All kernel deltas](IQ2-CONTEXT-COMMIT-MODEL256K-PROFILE-DELTAS.csv),
[all128target/other/gap/overlap ledgers](IQ2-CONTEXT-COMMIT-MODEL256K-PROFILE-POINTS.csv).

CPU exact256Kplus/minus1,checked capacity and overflow rejection pass. GPUabove
256K is not tested at fixed262273capacity; no upper-outside fallback is claimed
from these traces. Historical130Kfallback belongs only to the older128Kscope.

## Interpretation and interval decision

R263's [same-data gap audit](IQ2-PREFILL-GAP-ATTRIBUTION-256K.md) clarifies the
diagnostic interval columns: Embed2048-to-Embed1 is a heuristic device window,
not the exact core PP boundary. It is wider in 254 of 256 cases; a signed
scope residual must not be called host waiting time. This leaves individual
kernel latencies, selection/output checks and the unprofiled PP/TG table
unchanged. Actual PLE wait/copy/upload attribution remains pending.

The predeclared64K..256K interval has64positive PPmeans in97cells,but only17
cells have both adjacent PPpairs positive and14have both negative. Its aggregate
PP is843.020to851.445t/s(+0.999%); this is an observed model result,not the
isolated target improvement. Above128K,42of64means are positive,only7with both
pairs favorable. Below64K,the new entry is absent yet aggregatePP moves-1.916%.
Retain all useful positive cells and the97/97target wins; do not fit a cutoff
from isolated means or enable the entire interval.

At256K PP673.640to585.682t/s(-13.057%). Native samples646.849/702.746,
candidate521.437/667.983t/s; adjacent pairs-19.388%/-4.947%. AR25.3986to25.3958
is an unchanged-dispatch guard. The256Kwhole-model regression is retained and
blocks global interval admission. It does not erase the measured component win
or prove that the IQ2device body causes the entire model penalty.

Both ordinary-model paths spend about543..553CPU-system seconds and951..961
CPU-user seconds per full process. These are aggregated child CPUcosts,not
critical-path durations and cannot be subtracted from PPclocks. Historical
short8Kresults,including normalR223's approximately1658PP at2K,have different
process/page histories; this256Kwindow uses the exact same retained R223binary.
The unresolved preparation/readiness issue is not a new slower reference build,
a proved snapshot-serialization cause or a measured hardware-bandwidth ceiling.

## Closure and remaining decision

Plan`f5169dcd5e827b1bbcbe146656184f964df10cc87fa1d32e99353cee69158014`. Strong`21dc09a06858a4cfc525d988f856cfd338ae469bfda5c438198806b6450e9560`;
release`67b1a16c385991bc2060cdeeaad60dec05be69bddc9e05d4eca19e59ed519a25` at`2026-10-23T06:42:27.549564+00:00`.
Two external ownedPID/start/group scans empty,KFD empty,boot/modelstat/exact
registry receipts match. Standing original-five-FD/GLM-off waivers apply with
`leases=[]`; no held/released/reacquired-lock claim. No owned GPUjob,waiter,
reservation or futuregrant. No remote build/install/tuning/modelhash/mutation,
global cacheeviction or foreigncleanup. Thermal peaks are in the portable record.
Keep useful positive envelopes and every regression; normal admission requires
stable attributable gain and guards. R259unchanged-path timing confounds are
not declared solved by extending the curve. P02/all16families/2300PP/37ARstay
open. MTPoptimization paused; no concurrency,NPUor task-quality qualification.
[Portable result and all region summaries](../../../../../development/validation/qwen-iq2-context-commit-model256k-2026-10-23.json).

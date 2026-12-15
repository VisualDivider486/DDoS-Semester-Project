# Which measurements can we actually remove?

A feature is a number given to a detector. A measurement is work needed to produce that number. The same SYN counter contributes to four features here. Removing one ratio can eliminate its denominator counter while leaving the SYN counter in use.

| Detector feature | Inputs and calculation | Candidate E |
|---|---|---|
| syn_count | Incoming SYN with ACK clear | Keep |
| syn_ack_ratio | SYN count divided by incoming ACK count with SYN clear | Drop |
| distinct_src | Number of keys in the inbound source frequency map, or source HLL | Drop |
| src_entropy | Shannon entropy in bits from that same map, or source frequency sketch and HLL | Drop |
| pkt_rate | All inbound IPv4 packets divided by window seconds | Keep |
| syn_synack_ratio | SYN count divided by outbound SYN-ACK count | Drop |
| completed_handshake_rate | Completed attempts divided by attempts whose deadlines fall in this window | Keep |
| unanswered_syn_count | SYNs including repeats on expiring attempts with no observed answer | Keep |
| syn_distinct_src | Number of keys in the SYN source map, or SYN source HLL | Drop |
| syn_src_entropy | Entropy from that same SYN map, or SYN frequency sketch and HLL | Drop |
| syn_distinct_dport | Unique destination ports from a set or port HLL | Drop |
| syn_size_median | Median IPv4 length among incoming SYN packets | Drop |
| syn_iat_median_ms | Median of adjacent SYN gaps within the window, in ms | Drop |
| syn_iat_sd_ms | Population standard deviation of the same gaps | Drop |
| incomplete_handshakes | Number of pending attempts just before window close | Keep |
| retransmitted_syn_rate | Repeated SYNs divided by incoming SYNs | Keep |

Count denominators have a floor of one. A missing size or gap sample yields zero. The tracker keeps pending attempts in a dictionary and a three-second deadline queue. A reset counts as an answer. Missing responses may also reflect missing capture directions. The proxy describes what the trace showed. It cannot establish the server's actual queue occupancy.

## Live measurement structures

| Structure per active window | Full and feature-reduced exact | Full and feature-reduced sketch | Operation-reduced in either mode |
|---|---:|---:|---:|
| Scalar counters | 8 | 8 | 6 |
| Source frequency maps | 2 | 0 | 0 |
| Destination port sets | 1 | 0 | 0 |
| Size and time lists | 2 | 2 | 0 |
| HyperLogLog sketches | 0 | 3 | 0 |
| Count-Min sketches | 0 | 2 | 0 |
| Space-Saving candidate trackers | 0 | 2 | 0 |
| Shared pending map and deadline queue | 1 each | 1 each | 1 each |
| Fixed sketch array bytes | 0 | 143,360 | 0 |

The six common counters are inbound packet count, SYNs, repeated SYNs, expired attempts, completions and unanswered SYNs. The other two count ACKs and SYN-ACKs. Responses still update the tracker when the two counters disappear. The feature-reduced detector consumes six columns from full extraction. The operation-reduced extractor builds only those six. None depends on a sketch, so one operation extractor serves both comparison modes.

Three HLL arrays of 4,096 one-byte registers plus two Count-Min arrays of 4 × 2,048 eight-byte cells use 140 KiB. This excludes Python object headers, the 128-key candidate trackers, their lazy heaps, and varying numbers of samples and connection records. The lazy heap can grow with updates. A zero sketch budget never means zero memory.

## How to read the benchmark

* **Measurement trials** cover each complete development source at each window size. The timer includes reading, decoding, filtering, measurement and window closure. Preliminary capture sorting, temporary device filtering, model fitting and test scoring are outside it. A scan to the interval can contribute time. The benchmark starts the tracker cold at the development boundary. Accuracy replay separately preserves the five-second lead-in for UTSA.
* **Packet denominator** counts relevant decoded IPv4 packets in both directions. The extractor checks the inbound count and SYN total against development tables. Each source gets three alternating-order timed passes by default. Sum per-source median times and divide by the pooled packet count. The independent peak is the maximum over sources in a separate Python tracemalloc pass, including reader allocations. Each trial row repeats that source's peak. It is an estimate of traced allocation, distinct from process RSS.
* **Logical updates** count inbound and SYN increments, ratio-denominator increments, map/set updates, appends, and one call per HLL, Count-Min or Space-Saving update. Each TCP packet contributes one shared tracker call. Internal tracker lookups, deadline processing, individual hash cells, comparisons and window-end arithmetic are outside this model. The number describes a reproducible work estimate. CPU time measures their combined cost.
* **Detector trials** time only decisions on prepared development matrices. After warm-up, 30 passes per configuration alternate version order. Per-capture temporal state resets. Compare median CPU and wall nanoseconds per epoch. Dividing by window duration gives the corresponding cost per second of traffic. Small timing differences can be noise.
* **Savings** use 100 × (1 − reduced / full) against the full version in the same dataset, duration and mode. Negative values mean higher cost. Full measurement numbers repeat for feature reduction. The common operation extractor also appears twice, once against each baseline. These rows are shared measurements. Do not sum them across versions, modes or detectors.


# Synthetic DNS amplification pcap toolkit

Offline generators only: they write .pcap/.csv files and never send traffic.
All IPs are RFC 5737 documentation addresses; DNSSEC keys/signatures are random bytes.

## Setup (Windows PowerShell)
    python -m pip install -r requirements.txt

## Run (from this folder; both scripts must stay together)
    # Single attack type: any | txt | dnskey | rrsig
    python gen_dns_amp_pcap.py --qtype rrsig --out dns_amp_rrsig.pcap

    # One pcap with 5 attack variants + benign background
    python gen_dns_amp_multi.py --out dns_amp_multi.pcap --seed 1

## Files
- gen_dns_amp_pcap.py  - single-variant generator (also imported by the multi script)
- gen_dns_amp_multi.py - multi-variant generator (edit PHASES at the top)
- dns_amp_multi.pcap / dns_amp_multi_labels.csv - pre-generated example (seed 1)

Labels CSV: frame_no, timestamp, label (benign|dns_amp), variant (multi only).
Tip: use a different --seed for calibration vs evaluation data.

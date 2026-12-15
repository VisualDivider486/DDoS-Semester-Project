"""Individual and grouped SYN ablations, always starting from the full model."""
FEATURES = ('syn_count syn_ack_ratio distinct_src src_entropy pkt_rate syn_synack_ratio '
            'completed_handshake_rate unanswered_syn_count syn_distinct_src syn_src_entropy '
            'syn_distinct_dport syn_size_median syn_iat_median_ms syn_iat_sd_ms '
            'incomplete_handshakes retransmitted_syn_rate').split()
GROUPS = {
    'ratios': ['syn_ack_ratio','syn_synack_ratio'],
    'entropy': ['src_entropy','syn_src_entropy'],
    'cardinality': ['distinct_src','syn_distinct_src'],
    'timing': ['syn_iat_median_ms','syn_iat_sd_ms'],
    'size_ports': ['syn_size_median','syn_distinct_dport'],
    'volume': ['syn_count','pkt_rate'],
    'state': ['completed_handshake_rate','unanswered_syn_count',
              'incomplete_handshakes','retransmitted_syn_rate']
}
SETS = {'full':FEATURES}
for name, drop in [*(('without_'+f,[f]) for f in FEATURES),
                   *(('group_'+k,v) for k,v in GROUPS.items())]:
    SETS[name] = [f for f in FEATURES if f not in drop]

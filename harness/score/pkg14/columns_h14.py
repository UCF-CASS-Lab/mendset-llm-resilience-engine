"""The column definitions of the package tables, written from the module code (table.py, service.py, cost.py) and the scorer
docstrings. Standard library only, no measured value.
"""

T = 'e39_h14_table.csv'
SCORE = ('the score row of record of each counted draw (index.py score path, scorer score_h13.py or '
         'score_h13pf.py), read through score_h12.py fill() as the earlier-campaign grid field, or the '
         'earlier-campaign table row results/e39_h12_table.csv for an arm labelled 12 reused')
H12 = 'the earlier-campaign rule of the field in the score_h12.py docstring, unchanged in the main campaign'
PER = ('one value when the counted draws agree, else each draw value in draw order joined by and (table_h12.per_draw)')
FIRST5 = ('the first 5 counted draws in time order, the median over those with verdict RECOVERED or '
          'MIXED_RESUMED, printed with min, max and n in the _min, _max and _n columns')
IDX = 'the draw index (pkg/index.py, out/index.json)'
FILES = {
    T: 'item 1, one row per table row (8 cells x 1M standard, 512K standard, 1M mixed): the earlier-campaign table columns in '
       'order, the B4F copy of every B4 column, per arm pin_srt, hold and source, context and stop, the mixed-case columns',
    'e39_h14_kept_lost.csv': 'item 5, per cell, context, case and arm: tokens restored and recomputed, requests lost, '
                             'context at the stop',
    'e39_h14_mixed_requests.csv': 'item 5, per mixed draw and request: phase, committed length, recomputed tokens, TTFT '
                                  'and TTFT minus the twin',
    'e39_h14_correctness.csv': 'item 7: the strict digest gate of every Mendset draw, the planted-fault controls, the B4F '
                               'tier peer checks',
    'e39_h14_pause_breakdown.csv': 'item 2, per cell, context, case and arm: the Mendset phases and the baseline phases',
    'e39_h14_service.csv': 'item 3, per cell, context, case and arm: TTFT, TPOT and output rate before, during and after '
                           'the recovery, steady ratio, time to 95 percent, time lost, arrivals during the recovery',
    'e39_h14_stall_spread.csv': 'item 4, per cell, context, case and arm: pause_all and the share of requests above each '
                                'worst-gap bound',
    'e39_h14_prefix.csv': 'item 6, per table row with the arms side by side: prefix hit before and after, re-prefill of '
                          'cached prefixes',
    'e39_h14_cost.csv': 'item 8, per family and no-fault pair, one row per quantity: the cost of protection',
    'e39_h14_standby.csv': 'item 9, per counted draw: the GPUs held idle for recovery and how long capacity is missing',
    'e39_h14_setup.csv': 'item 10, per family, arm, build and context: server arguments, pins, hardware, network',
    'e39_h14_setup_workload.csv': 'item 10, per counted draw: the workload the client sent',
    'e39_h14_grid.csv': 'section 7 item 1, one row per index record of the 32 table rows: DONE, REUSED or not run',
}

DEFS = {
    # identity columns
    'model': ('the checkpoint served', IDX + ' (the model code of the queue name)', 'as read'),
    'dataset': ('the workload dataset, AgentX or LongBench v2', IDX + ' (the queue cell name)', 'as read'),
    'load': ('the load level of the cell: low, medium, high, or one (Qwen3-30B has one level)', IDX, 'as read'),
    'band': ('the context band of the row as the earlier-campaign table names it (1M or 512K)', IDX, 'equal to context'),
    'context': ('the context band of the row or draw, 1M or 512K', IDX + ' (the queue cell name)', 'as read'),
    'case': ('the stop case: standard (the stop in decode), mixed (the stopped rank long request mid-prefill while the '
             'other streams decode), pure prefill, no-fault, control, twin', IDX + ' (queue arm token and the row stop_at)',
             'common.parse_cell'),
    'arm': ('the recovery arm: Mendset, B4F (reroute to a warm receiver with a host-RAM KV tier), B4 (reroute and '
            'recompute), B4K (reroute with a HiCache file tier on Lustre), RB (restart in place), C0 (unprotected '
            'control), with no-fault added for a no-fault arm in the setup table', IDX, 'common.TOKENS of the queue name'),
    'cell_key': ('the cell as model.dataset.load codes, for example FL.AX.H', IDX, 'common.parse_cell'),
    'cell': ('the cell as model.dataset.load codes, for example FL.AX.H', IDX, 'common.parse_cell'),
    'draw_id': ('the draw id', IDX + ' (the lane log start line)', 'as read'),
    'queue': ('the queue file name of the draw', IDX + ' (logs/E39/h8/queue)', 'as read'),
    'lane': ('the lane that ran the draw (G, R or Q)', IDX + ' (the lane log)', 'as read'),
    'status': ('the index status of the draw: counted, invalid, missed band, not finished, parked control, control failed, control invalid, other', IDX,
               'index.status_of'),
    'verdict': ('the verdict of the draw (lane log verdict line, else mixed_readings.json for a mixed baseline draw)',
                IDX + ' (verdict_source, verdict_file)', 'index.status_of'),
    'hold': ('13 for a main-campaign draw, 12 reused for an earlier-campaign draw that counts where the arm has no counted main-campaign draw',
             IDX + ' and docs/E39/h12/score_h12.json', 'the earlier-campaign reuse rule of the package'),
    'build': ('the build (pinned tree tag) of the counted draws, distinct values joined', IDX + ' (the score row build)',
              'as read'),
    'pin_srt': ('the srt hash of the pinned tree of the counted draws, distinct values joined', IDX + ' (score row pin_srt)',
                'as read'),
    'draw_ids': ('the counted draws, the first 5 in time order', IDX, 'the first 5 in time order'),
    'extra_ids': ('draws of the same case after the first 5, kept in the record and not counted, or none', IDX,
                  'the first 5 in time order'),
    'n_counted': ('the number of counted draws (at most 5)', IDX, 'the first 5 in time order'),
    'label': ('a label of record on the counted draws (slow Lustre, the standard-stop label), else none',
              'common.LABELS and the index gap record fallback', 'as printed'),
    'source': ('the files the values of the row were read from', 'the module', 'as printed by the module'),
    'basis': ('the rule the module applied to the row', 'the module', 'as printed by the module'),
    'note': ('the reason of a row without a counted draw, or the module annotation of the row (min, max and n, labels)',
             'the module', 'as printed by the module'),
    # e39_h14_table.csv
    T + ':stop': ('the case of the row, standard or mixed', 'common.TABLE_ROWS', 'as listed'),
    T + ':row_status': ('done when every arm has a counted draw that recovered, not run when no arm ran, else partial',
                        'table.py build_table', 'as stated'),
    T + ':row_reason': ('the per-arm notes of the row: recovered counts and ranges, extra draws, labels, earlier-campaign table '
                        'labels, gap reasons, mixed-case errors', 'table.py build_table', 'joined in arm order'),
    '<arm>_pause_s': ('the pause of record in seconds (pause_s), the median over the counted draws that '
                      'recovered with a number, else the NA reason of the first counted draw', SCORE,
                      'pause_s, the first 5 in time order, ' + H12),
    '<arm>_verdict': ('the verdict of the first shown counted draw (RECOVERED, MIXED_RESUMED, or the failure verdict)',
                      SCORE, 'table.py arm_columns'),
    '<arm>_draw_id': ('the draws shown for the arm: the counted draws that recovered with a pause, else the first counted '
                      'draw', SCORE, 'table.py arm_columns'),
    '<arm>_arm': ('the Mendset arm of the score row (M-C, M-G or M-V). In a keep-prefix column group it is the method '
                  'of the k1 draw (M-C), and the table arm is the group name (M-C keep prefix on), never Mendset', SCORE, 'the first RECOVERED arm in the order '
                  'M-C, M-G, M-V'),
    '<arm>_digest_gate': ('the strict digest gate text of the score row', SCORE, PER),
    '<arm>_pause_n_min_max': ('the per-request pause of the stopped cohort as n, min and max', SCORE,
                              'table_h12.smet, ' + PER),
    '<arm>_during_ttft': ('TTFT p50 and p99 in the during window, with the p99 label and n', SCORE,
                          'table_h12.smet over load_windows during, ' + PER),
    '<arm>_during_tpot': ('TPOT p50 and p99 in the during window, with the p99 label and n', SCORE,
                          'table_h12.smet over load_windows during, ' + PER),
    '<arm>_context_at_stop': ('prompt tokens plus the tokens delivered before the death-spanning gap of the stopped '
                              'request', SCORE, H12 + ', ' + PER),
    '<arm>_dm11_min_pause': ('the minimum-pause check that each stopped-cohort gap is at least max(1 s, 10 x its median gap before '
                             'the death)', SCORE, 'score_h12 dm11_min_pause, ' + PER),
    '<arm>_sessions_at_stop': ('the sessions of the stopped cohort in flight at the stop', SCORE, H12 + ', ' + PER),
    '<arm>_build': ('the build of the counted draws (score build without the sglang-up- head and -fs1 tail)', SCORE, PER),
    '<arm>_stop': ('the stop of the counted draws: the row stop_at (mixed:N or prefill:N) or the standard stop (decode) '
                   'for a main-campaign draw, the earlier-campaign grid stop (matched or late) for a 12 reused arm', SCORE + ' and the '
                   'queue row', PER),
    '<arm>_stop_token': ('the tokens of the stopped request at the stop (context_at_stop)', SCORE, H12 + ', ' + PER),
    '<arm>_copy_complete_at_stop': ('whether the KV tier copy was complete at the stop (tier arms B4K and B4F)', SCORE +
                                    ', tier_completeness.json for B4F', 'score_h13.py B4F tier rule, ' + PER),
    '<arm>_tier_medium': ('the KV tier medium (tier arms)', SCORE + ', tier_receipt.json medium for B4F', PER),
    '<arm>_pause_all_s': ('the median death-spanning gap over every interrupted request of the instance, both cohorts',
                          SCORE, H12 + ', ' + PER),
    '<arm>_time_lost_s': ('the time lost per interrupted request against the no-fault twin, else the labelled estimate',
                          SCORE, H12 + ', ' + PER),
    '<arm>_ttft_resumed_s': ('the first token after the death minus the stop, median over the stopped cohort', SCORE,
                             H12 + ', ' + PER),
    '<arm>_load_ttft_p50_before': ('TTFT p50 of the long cohort in the before window', SCORE, H12 + ', ' + PER),
    '<arm>_load_ttft_p50_after': ('TTFT p50 of the long cohort in the after window', SCORE, H12 + ', ' + PER),
    '<arm>_load_ttft_p99_before': ('TTFT p99 of the long cohort in the before window (the max under 100 samples)', SCORE,
                                   H12 + ', ' + PER),
    '<arm>_load_ttft_p99_after': ('TTFT p99 of the long cohort in the after window (the max under 100 samples)', SCORE,
                                  H12 + ', ' + PER),
    '<arm>_load_tpot_p50_before': ('TPOT p50 of the long cohort in the before window', SCORE, H12 + ', ' + PER),
    '<arm>_load_tpot_p50_after': ('TPOT p50 of the long cohort in the after window', SCORE, H12 + ', ' + PER),
    '<arm>_load_tpot_p99_before': ('TPOT p99 of the long cohort in the before window (the max under 100 samples)', SCORE,
                                   H12 + ', ' + PER),
    '<arm>_load_tpot_p99_after': ('TPOT p99 of the long cohort in the after window (the max under 100 samples)', SCORE,
                                  H12 + ', ' + PER),
    '<arm>_tokens_recomputed': ('tokens computed again after the stop (Mendset: the runtime census, else the Prefill '
                                'batch #new-token sum, labelled upper bound)', SCORE, H12 + ', ' + PER),
    '<arm>_tokens_restored': ('tokens served from the KV tier after the stop (tier arms, B4F from hicache_readings.json)',
                              SCORE, 'score_h13.py B4F tier rule, ' + PER),
    '<arm>_tier_bytes': ('bytes published to the KV tier (B4F: tier_receipt.json tier_bytes, the put.log totals)', SCORE,
                         'score_h13.py B4F tier rule, ' + PER),
    '<arm>_tier_read_s': ('seconds of the tier read after the stop (B4F: receiver get.log first to last get, B4K: the '
                          'file observation, a different measure)', SCORE, 'score_h13.py B4F tier rule, ' + PER),
    '<arm>_prefix_hit_before': ('sum #cached-token over sum (#new-token + #cached-token) of the Prefill batch lines before '
                                'the stop', SCORE, H12 + ', ' + PER),
    '<arm>_prefix_hit_after': ('the same prefix hit ratio from the resume to the last token', SCORE, H12 + ', ' + PER),
    '<arm>_steady_ratio': ('mean rate 60 s to 360 s after the resume over the mean rate in the 300 s before the stop',
                           SCORE, H12 + ', ' + PER),
    '<arm>_lost_requests': ('requests in flight at the death with no token after it and not completed', SCORE,
                            H12 + ', ' + PER),
    '<arm>_detect_s': ('the detection time of the score row (detection_s)', SCORE, H12 + ', ' + PER),
    '<arm>_phase_detect_s': ('Mendset recovery phase detect in seconds', SCORE, H12 + ' (phases), ' + PER),
    '<arm>_phase_quiesce_s': ('Mendset recovery phase quiesce in seconds', SCORE, H12 + ' (phases), ' + PER),
    '<arm>_phase_repair_s': ('Mendset recovery phase repair in seconds', SCORE, H12 + ' (phases), ' + PER),
    '<arm>_phase_rebuild_s': ('Mendset recovery phase rebuild (repair to the gate PASS, the check included)', SCORE,
                              H12 + ' (phases), ' + PER),
    '<arm>_phase_check_s': ('Mendset recovery phase check (the spare strict digest gate, gate_wait to gate_done)', SCORE,
                            H12 + ' (phases), ' + PER),
    '<arm>_phase_recapture_s': ('Mendset recovery phase recapture (CUDA graphs)', SCORE, H12 + ' (phases), ' + PER),
    '<arm>_phase_resume_s': ('Mendset recovery phase resume (graphs released to the first resumed token of the stopped '
                             'cohort)', SCORE, H12 + ' (phases), ' + PER),
    '<arm>_nofault_out_ratio': ('no-fault output rate, protected over control, of the earlier-campaign pair (the main-campaign fault rows '
                                'carry none, item 8 prints the cost)', 'docs/E39/h12/score_h12.json nofault_pairs',
                                'score_h12.fill_nf'),
    '<arm>_nofault_tpot50_ratio': ('no-fault TPOT p50, protected over control, of the earlier-campaign pair',
                                   'docs/E39/h12/score_h12.json nofault_pairs', 'score_h12.fill_nf'),
    '<arm>_nofault_ttft50_ratio': ('no-fault TTFT p50, protected over control, of the earlier-campaign pair',
                                   'docs/E39/h12/score_h12.json nofault_pairs', 'score_h12.fill_nf'),
    '<arm>_rate_csv': ('the 1 s rate file of the draw (delivered tokens per second)', SCORE, H12 + ', ' + PER),
    T + ':<arm>_pin_srt': ('the srt hash of the pinned tree of the shown draws', IDX, 'distinct values joined'),
    T + ':<arm>_hold': ('13, or 12 reused when the arm has no counted main-campaign draw', IDX, 'the earlier-campaign reuse rule'),
    T + ':<arm>_source': ('the score file of the shown draws, or the earlier-campaign table row and score_h12.json for 12 reused',
                          IDX, 'as printed'),
    '<arm>_stop_to_256th_max_over_decoding_s': (
        'mixed rows: per draw the largest, over the decoding requests, of the time from the stop to the 256th token after '
        'it, then the median over the counted draws', 'mixed_stall.py over the draw folder (streams.json)',
        'one value when one draw counts, else the first-5 text'),
    '<arm>_stop_to_256th_median_over_decoding_s': (
        'mixed rows: per draw the median, over the decoding requests, of the time from the stop to the 256th token after '
        'it, then the median over the counted draws', 'mixed_stall.py over the draw folder (streams.json)',
        'one value when one draw counts, else the first-5 text'),
    '<arm>_long_ttft_s': ('mixed rows: the client TTFT of the long request that was mid-prefill at the stop',
                          'mixed_stall.py long_client_ttft_s for Mendset, for a baseline the stream its '
                          'mixed_fire.json names in mixed_readings.json (else the first long prefill request in stream '
                          'order, as the source says)', 'median over the counted draws'),
    '<arm>_long_ttft_minus_twin_s': ('mixed rows: the long request TTFT minus the median TTFT of the request of the same '
                                     'prompt length in the no-fault twin draws', 'mixed_stall.py and the twin draw '
                                     'background.jsonl or streams.json', 'NA until the twin has run'),
    # e39_h14_kept_lost.csv
    'e39_h14_kept_lost.csv:tokens_restored': ('tokens served from the KV tier after the stop (0 is a value)',
                                              'the score row tokens_restored', 'first 5 counted, median'),
    'e39_h14_kept_lost.csv:tokens_recomputed': ('tokens computed again after the stop', 'the score row tokens_recomputed',
                                                'first 5 counted, median'),
    'tokens_recomputed_rule': ('the scorer rule of tokens_recomputed (upper bound from the Prefill batch lines), else NA',
                               'the score row tokens_recomputed_rule', 'as read'),
    'requests_lost': ('requests in flight at the death with no token after it and not completed',
                      'the score row lost_requests', H12 + ', first 5 counted, median'),
    'e39_h14_kept_lost.csv:context_at_stop': ('prompt tokens plus the tokens delivered before the death-spanning gap',
                                              'the score row context_at_stop', H12 + ', first 5 counted, median'),
    'per_draw': ('each counted draw with its restored, recomputed, lost and context values', 'the score rows', 'as read'),
    # e39_h14_mixed_requests.csv (per request)
    'draw_verdict': ('the verdict of the mixed draw', IDX, 'index.status_of'),
    'request': ('the request id (Mendset: the score_h13pf.py id, baselines: s<stream>)', 'the per-request print',
                'as read'),
    'kind': ('the request kind (named long, pinned, the baseline print kind), or in the correctness table the check '
             'kind (mendset digest gate, planted-fault control, B4F tier peer check)', 'the module', 'as printed'),
    'long': ('true for the long request of the mixed case', 'the per-request print', 'as read'),
    'phase_at_stop': ('prefill or decode at the stop', 'score_h13pf.py prefill_stop_h13 (Mendset), mixed_readings.json '
                      '(baselines)', 'as read'),
    'prompt_tokens': ('the prompt length of the request', 'the per-request print', 'as read'),
    'tokens_at_stop': ('the tokens of the request on the active instance at the stop', 'the per-request print', 'as read'),
    'committed_at_stop': ('the committed prefill length of the request at the stop', 'the per-request print, or for a '
                          'null Mendset landing h13_prefill_progress.py after_stop() on '
                          'sglang_active_X.log', 'recomputed from the log for a null landing, the source is in committed_source'),
    'e39_h14_mixed_requests.csv:tokens_restored': ('tokens of the request served from the KV tier', 'mixed_readings.json',
                                                   'as read'),
    'e39_h14_mixed_requests.csv:tokens_recomputed': ('tokens of the request computed again', 'the per-request print or '
                                                     'the log recompute of a null landing', 'as read'),
    'ttft_s': ('the client TTFT of the request', 'the per-request print', 'as read'),
    'e39_h14_mixed_requests.csv:pause_s': ('the death-spanning gap of a decoding request', 'the per-request print',
                                           'as read'),
    'stop_to_256th_token_s': ('the time from the stop to the 256th token after it of a decoding request',
                              'mixed_stall.py', 'the mixed-row stall rule'),
    'resumed': ('whether the request completed after the stop', 'the per-request print', 'as read'),
    'ttft_minus_twin_s': ('the long request TTFT minus the median TTFT of the same prompt length in the no-fault twin',
                          'the per-request print and the twin draws', 'NA until the twin has run'),
    'committed_source': ('the file and rule the committed length was read from', 'the per-request print', 'as read'),
    # e39_h14_correctness.csv
    'gate_text': ('the strict digest gate text of a Mendset draw', 'the score row digest_gate (prefill_stop_h13 on a '
                  'mixed or prefill row), else the lane verdict line', 'as read'),
    'gate_records_passed': ('records that passed the strict digest gate', 'gate_text', 'passed N of M on K of L, N'),
    'gate_records_total': ('records checked by the strict digest gate', 'gate_text', 'passed N of M on K of L, M'),
    'gate_ranks_passed': ('ranks (witnesses) that passed the strict digest gate', 'gate_text',
                          'passed N of M on K of L, K'),
    'gate_ranks_total': ('ranks (witnesses) checked by the strict digest gate', 'gate_text', 'passed N of M on K of L, L'),
    'control_verdict': ('the planted-fault control verdict with its why', 'the draw h7_verdict.json',
                        'PARKED_AS_DESIGNED is the pass'),
    'control_cause': ('the cause and evidence of the control verdict', 'the draw h7_cause.json', 'as read'),
    'control_detail': ('final_verdict.txt and the control.json control, applied line, parties parked by digest and '
                       'qualified flag', 'the draw final_verdict.txt and control.json', 'as read'),
    'peer_check_line': ('the last output line of the B4F post-draw tier peer check', 'tier_peers.py over the '
                        'tier put.log and get.log with both lane nodes and extra_allowed of nodes_hsn.json', 'every peer allowed'),
    'peer_check_rc': ('the exit code of the tier peer check (0 when every peer is allowed)', 'tier_peers.py', 'every peer allowed'),
    'tier_hit_rate': ('the tier hit rate of the B4F draw', 'the score row tier_hit.rate', 'as read'),
    'tier_read_bytes': ('bytes read from the tier after the stop', 'the score row tier_read_bytes', 'as read'),
    'e39_h14_correctness.csv:tier_read_s': ('seconds of the tier read after the stop', 'the score row tier_read_s',
                                            'as read'),
    'tier_read_GB_per_s': ('tier read rate in GB/s', 'tier_read_bytes and tier_read_s', 'bytes / s / 1e9'),
    # e39_h14_pause_breakdown.csv
    'detection_s': ('the detection time, printed apart from the phases', 'the score row detection_s', FIRST5),
    'phase_quiesce_s': ('Mendset phase quiesce in seconds', 'the score row phases.quiesce', FIRST5),
    'phase_repair_s': ('Mendset phase repair in seconds', 'the score row phases.repair', FIRST5),
    'phase_rebuild_s': ('Mendset phase rebuild in seconds (repair to the gate PASS)', 'the score row phases.rebuild',
                        FIRST5),
    'phase_check_s': ('Mendset phase check in seconds (the strict digest gate)', 'the score row phases.check', FIRST5),
    'phase_recapture_s': ('Mendset phase recapture in seconds (CUDA graphs)', 'the score row phases.recapture', FIRST5),
    'phase_resume_s': ('Mendset phase resume in seconds (to the first resumed token)', 'the score row phases.resume',
                       FIRST5),
    'later_max_gap_s': ('the largest later gap after the resume, median over requests', 'the score row later_max_gap.median',
                        FIRST5),
    'restart_reboot_wait_s': ('RB: the wait for the reboot of the stopped instance', 'the score row '
                              'baseline_phases.reboot_wait', FIRST5),
    'restart_to_ready_s': ('RB: the restart to ready time', 'the score row baseline_phases.restart_to_ready', FIRST5),
    'reroute_s': ('the reroute time, NA because the scorer of record has no separate reroute phase', 'the module',
                  'NA with the reason'),
    'tier_read_gb': ('GB read from the KV tier after the stop (1e9 bytes)', 'B4F: tier_completeness.json tier_read, '
                     'B4K: the score row tier_read_bytes', FIRST5),
    'e39_h14_pause_breakdown.csv:tier_read_s': ('seconds of the tier read after the stop', 'B4F: tier_completeness.json '
                                                'tier_read read_s, B4K: the score row tier_read_s', FIRST5),
    'tier_read_gb_per_s': ('tier read rate in GB/s per draw', 'tier_read bytes and read_s', FIRST5),
    'recompute_s': ('the recompute time, NA because the scorer does not split it from the first token', 'the module',
                    'NA with the reason'),
    'first_token_s': ('baselines: the re-prefill to the first token (summary.json b_ttft_s median)',
                      'the score row baseline_phases.re_prefill', FIRST5),
    'recapture_mode': ('the CUDA graph recapture mode the server log names (background or full) with the posture keys',
                       'the draw posture.json and sglang_spare_SX.log or sglang_active_X.log', 'one text per counted draw'),
    # e39_h14_service.csv
    'before_ttft_p50_s': ('TTFT p50 in the before window', 'the score row load_windows', FIRST5),
    'before_ttft_p99_s': ('TTFT p99 in the before window', 'the score row load_windows', FIRST5),
    'before_tpot_p50_s': ('TPOT p50 in the before window', 'the score row load_windows', FIRST5),
    'before_tpot_p99_s': ('TPOT p99 in the before window', 'the score row load_windows', FIRST5),
    'before_output_tok_s': ('output tokens per second in the before window', 'the score row load_windows or the rate file',
                            FIRST5),
    'during_ttft_p50_s': ('TTFT p50 in the during window', 'the score row load_windows', FIRST5),
    'during_ttft_p99_s': ('TTFT p99 in the during window', 'the score row load_windows', FIRST5),
    'during_tpot_p50_s': ('TPOT p50 in the during window', 'the score row load_windows', FIRST5),
    'during_tpot_p99_s': ('TPOT p99 in the during window', 'the score row load_windows', FIRST5),
    'during_output_tok_s': ('output tokens per second in the during window', 'the score row load_windows or the rate file',
                            FIRST5),
    'after_ttft_p50_s': ('TTFT p50 in the after window', 'the score row load_windows', FIRST5),
    'after_ttft_p99_s': ('TTFT p99 in the after window', 'the score row load_windows', FIRST5),
    'after_tpot_p50_s': ('TPOT p50 in the after window', 'the score row load_windows', FIRST5),
    'after_tpot_p99_s': ('TPOT p99 in the after window', 'the score row load_windows', FIRST5),
    'after_output_tok_s': ('output tokens per second in the after window', 'the score row load_windows or the rate file',
                           FIRST5),
    'steady_ratio': ('mean rate 60 s to 360 s after the resume over the mean rate in the 300 s before the stop',
                     'the score row steady_ratio', FIRST5),
    'time_to_95pct_s': ('seconds from the stop until throughput is back to 95 percent of before', 'the rate file of the '
                        'draw', FIRST5),
    'time_lost_s': ('the time lost per interrupted request, against the twin or the labelled estimate',
                    'the score row time_lost_s', FIRST5),
    'time_lost_basis': ('estimate or twin per counted draw, the rule of time_lost_s', 'the score row time_lost_rule',
                        'as read'),
    'arrivals_during_recovery': ('client requests that arrived between the stop and the resume of the last interrupted '
                                 'stream', 'the draw agentx.jsonl or background.jsonl and the score row', FIRST5),
    'ttft_p50_arrivals_during_recovery_s': ('TTFT p50 of the requests that arrived during the recovery', 'the draw '
                                            'client file', FIRST5),
    # e39_h14_stall_spread.csv
    'pause_all_s': ('the median death-spanning gap over every interrupted request, both cohorts', 'the score row '
                    'pause_all_s', FIRST5),
    'n_decoding_requests': ('streams in flight at the death with a token before it (class gap)', 'the score row streams',
                            FIRST5),
    'n_no_token_before_death': ('streams with no token before the death (a long request mid-prefill), counted apart',
                                'the score row streams', FIRST5),
    'share_worst_gap_gt_1s': ('share of the decoding requests whose worst gap is above 1 s', 'the score row streams',
                              FIRST5),
    'share_worst_gap_gt_10s': ('share of the decoding requests whose worst gap is above 10 s', 'the score row streams',
                               FIRST5),
    'share_worst_gap_gt_60s': ('share of the decoding requests whose worst gap is above 60 s', 'the score row streams',
                               FIRST5),
    # e39_h14_prefix.csv (arms side by side)
    '<arm>_cached_prefix_requests': ('client requests after the resume whose prefix was cached before the fault',
                                     'the draw client file', FIRST5),
    '<arm>_cached_prefix_joined': ('of those, the requests joined to their Prefill batch lines', 'the draw client file '
                                   'and server logs', FIRST5),
    '<arm>_reprefill_new_tokens': ('sum #new-token of the joined requests', 'the server Prefill batch lines', FIRST5),
    '<arm>_reprefill_prefix_tokens': ('the part of the cached prefix computed again after the resume', 'the server '
                                      'Prefill batch lines and the client file', FIRST5),
    'e39_h14_prefix.csv:<arm>_prefix_hit_before': ('prefix hit ratio before the stop', 'the score row prefix_hit_h13 '
                                                   '(main campaign) or prefix_hit (12 reused)', FIRST5),
    'e39_h14_prefix.csv:<arm>_prefix_hit_after': ('prefix hit ratio from the resume to the last token', 'the score row '
                                                  'prefix_hit_h13 or prefix_hit', FIRST5),
    '<arm>_n': ('counted draws with a prefix_hit_before value, as k of n', 'service.py summary', FIRST5),
    '<arm>_draw_ids': ('the counted draws of the arm', IDX, 'the first 5 in time order'),
    'e39_h14_prefix.csv:<arm>_hold': ('14, 13 reused or 12 reused', IDX, 'the main-campaign and earlier-campaign reuse rules'),
    'e39_h14_prefix.csv:<arm>_build': ('the build of the counted draws of the arm', IDX, 'distinct values joined'),
    '<arm>_label': ('a label of record on the counted draws of the arm, else none', 'common.LABELS', 'as printed'),
    '<arm>_note': ('the reason of an arm without a counted draw, or none', 'the index gap record', 'as printed'),
    # e39_h14_cost.csv (long form, one row per quantity)
    'family': ('the model family', 'cost.py FAMILY of the model code', 'as read'),
    'model_code': ('the model code (FL, Q30)', IDX, 'as read'),
    'pair': ('the no-fault pair: the protected arm (NFM) and its unprotected control (NFC0, P3C0A and others)', IDX,
             'cost.py nf_pairs'),
    'variant': ('full (protected against unprotected on the frozen build) or spread (one control against the same control '
                'on the other node), or pooled (the median, min, max and count over the counted follow-up tries of a build) '
                'and main-campaign pair beside (a main-campaign pair of the same cell and build, never pooled)',
                'cost.py nf_pairs, pooled_rows', 'as read'),
    'm_draw': ('the protected draw of the pair', IDX, 'as read'),
    'c0_draw': ('the unprotected control draw of the pair', IDX, 'as read'),
    'frozen_marker': ('the frozen-build marker file under logs/E39/h14/gates or logs/E39/h13/gates, else NA with the reason '
                      '(a spread pair, or the gate P pair of a build that is not frozen with its gate receipt marker)',
                      'logs/E39/h14/gates, logs/E39/h13/gates', 'cost.py frozen_builds, off_frozen_label'),
    'evidence_class': ('the evidence class of the pair: not counted for a full pair with no valid gate P receipt marker, '
                       'else counted for a counted pair whose cell files say DEV, '
                       'else as the cell files print it', 'the M and C0 cell files and the index status', 'cost.py cell_labels'),
    'evidence_class_note': ('why evidence_class reads as it does, with the cell file paths', 'cost.py cell_labels', 'as printed'),
    'm_config_of_record': ('the protected config of record of the pair build, corrected in the package when the cell file '
                           'names another build', 'the M cell file', 'cost.py cell_labels'),
    'm_config_of_record_note': ('the value the cell file prints and why it was kept or corrected', 'cost.py cell_labels',
                                'as printed'),
    'quantity': ('the name of the cost quantity of the row', 'cost.py cost_rows', 'the row basis gives its rule'),
    'value': ('the value of the quantity of the row, in its unit', 'the source file of the row',
              'the basis of the same row'),
    'unit': ('the unit of the value of the row', 'cost.py cost_rows', 'as printed'),
    'e39_h14_cost.csv:note': ('the receipt verdict, matched-step counts or other annotation of the quantity, else NA',
                              'the pair receipts', 'as printed'),
    # e39_h14_standby.csv
    'reserved_nodes': ('B4-kind draws: the nodes reserved for the draw', 'the draw placement.json reserved_nodes',
                       'as read'),
    'serving_nodes': ('B4-kind draws: the nodes that serve the draw', 'the draw placement.json serving_nodes', 'as read'),
    'standby_source': ('the file the standby GPUs were read from', 'the recovery config or placement.json', 'as read'),
    'standby_form': ('the standby resource: the Mendset weights-resident spare, the B4F or B4K receiver instance, or none '
                     'for RB', 'the recovery config or placement.json', 'as read'),
    'standby_gpus': ('the GPUs held idle for recovery', 'Mendset: the config spares span GPUs, B4F and B4K: the '
                     'topology.json instance X span GPUs, RB: 0', 'see standby_gpus_basis'),
    'standby_gpus_basis': ('the rule of standby_gpus for the row', 'cost.py standby_rows', 'as printed'),
    'capacity_missing_s': ('how long the failed instance capacity is missing, from the stop to the instance serving '
                           'again', 'capacity_source', 'see capacity_missing_rule and clock'),
    'capacity_missing_rule': ('the rule of capacity_missing_s for the row', 'cost.py standby_rows', 'as printed'),
    'capacity_source': ('the file capacity_missing_s was read from', 'cost.py standby_rows', 'as printed'),
    'clock': ('the clocks of capacity_missing_s (where the stop and the end are read)', 'cost.py standby_rows',
              'as printed'),
    'stop_to_first_rerouted_token_s': ('B4F, B4, B4K: the stop to the first token the receiver sent (summary.json '
                                       'metrics.server_stop_to_first_s), NA for RB and Mendset', 'the draw summary.json',
                                       'the client-host clock of the B4 summary'),
    'stop_to_first_resumed_token_scorer_s': ('Mendset drills: the stop to the first resumed token on the scorer clock, '
                                             'NA for the baselines', 'the score row phases',
                                             'see stop_to_first_resumed_token_scorer_basis'),
    'stop_to_first_resumed_token_scorer_basis': ('the clock rule of stop_to_first_resumed_token_scorer_s',
                                                 'cost.py SCORER_FIRST', 'as printed'),
    'stop_to_first_token_client_s': ('baseline draws: the stop to the earliest first token after the stop of an '
                                     'interrupted request (restarted for RB, rerouted for the others) on the client host '
                                     'clock, NA for Mendset', 'the draw summary.json metrics.server_stop_to_first_s',
                                     'see stop_to_first_token_client_basis'),
    'stop_to_first_token_client_basis': ('the clock rule of stop_to_first_token_client_s', 'cost.py CLIENT_FIRST',
                                         'as printed'),
    'e39_h14_prefix.csv:<arm>_pin_srt': ('the srt hash of the pinned tree of the counted draws of the arm', IDX,
                                         'distinct values joined'),
    'e39_h14_prefix.csv:<arm>_source': ('the score files of the counted draws of the arm, or the index gap record that '
                                        'says why there is none', 'service.py groups', 'as printed'),
    # e39_h14_setup.csv
    'tree': ('the pinned runtime tree of the group', 'the score row tree or the no-fault arm.txt pin', 'as read'),
    'draws': ('the draws of the group (model, arm, build, context)', IDX, 'as listed'),
    'first_draw': ('the first draw of the group with a server log, the one whose server_args line is printed',
                   'the draw folder logs', 'time order'),
    'logs': ('the server logs read for the group', 'the draw folder or lane logs', 'as listed'),
    'chunked_prefill_size': ('server argument chunked_prefill_size', 'the server_args line', 'as read'),
    'radix_cache': ('on unless disable_radix_cache', 'the server_args line', 'disable_radix_cache False is on'),
    'cuda_graphs': ('on unless disable_cuda_graph', 'the server_args line', 'disable_cuda_graph False is on'),
    'cuda_graph_max_bs': ('server argument cuda_graph_max_bs', 'the server_args line', 'as read'),
    'overlap_schedule': ('on unless disable_overlap_schedule', 'the server_args line',
                         'disable_overlap_schedule False is on'),
    'mixed_chunk': ('server argument enable_mixed_chunk', 'the server_args line', 'as read'),
    'parallelism': ('TP, DP and EP sizes and dp attention', 'the server_args line (tp_size, dp_size, ep_size, '
                    'enable_dp_attention)', 'as read'),
    'kv_cache_dtype': ('server argument kv_cache_dtype', 'the server_args line', 'as read'),
    'page_size': ('server argument page_size', 'the server_args line', 'as read'),
    'max_total_tokens_arg': ('server argument max_total_tokens', 'the server_args line', 'as read'),
    'pool_tokens': ('the KV pool tokens the server allocated', 'the max_total_num_tokens or KV Cache is allocated line',
                    'the first log that prints it'),
    'mem_fraction_static': ('server argument mem_fraction_static', 'the server_args line', 'as read'),
    'attention_backend': ('server argument attention_backend', 'the server_args line', 'as read'),
    'moe_runner_backend': ('server argument moe_runner_backend', 'the server_args line', 'as read'),
    'hierarchical_cache': ('server argument enable_hierarchical_cache', 'the server_args line', 'as read'),
    'hicache_storage_backend': ('server argument hicache_storage_backend (None means no storage backend)',
                                'the server_args line', 'as read'),
    'hicache_write_policy': ('server argument hicache_write_policy', 'the server_args line', 'as read'),
    'schedule_policy': ('server argument schedule_policy', 'the server_args line', 'as read'),
    'disable_custom_all_reduce': ('server argument disable_custom_all_reduce', 'the server_args line', 'as read'),
    'server_args_agree': ('how many draws of the group carry the same server_args fields, with the ones that differ',
                          'the server_args line of every draw of the group', 'field by field'),
    'sglang_base_commit': ('the upstream SGLang commit of references/sglang-up', 'references/sglang-up/.git/HEAD',
                           'as read'),
    'sglang_dist': ('the sglang dist-info of the serving env', 'the serving env site-packages', 'as read'),
    'pin': ('the pinned tree python path', 'the pinned tree', 'as read'),
    'srt_manifest': ('the srt hash the pin PIN_MANIFEST records', '<pin>/PIN_MANIFEST srt_hash', 'as read'),
    'srt_recomputed': ('the srt hash recomputed from the pin', '<pin>/python/sglang/srt', 'the srt tree hash'),
    'pin_chain': ('the chain of pins from the tree to its base, each with its srt hash', 'the PIN_MANIFEST base fields',
                  'followed to the first pin without a base'),
    'score_pin_srt': ('the pin_srt of the score rows of the group', 'the score rows', 'distinct values joined'),
    'value_pin_srt': ('the pin_srt the setup values of the group carry',
                      'the score rows pin_srt, and srt_recomputed of the pin tree for a draw whose score row has none',
                      'distinct values joined, srt_recomputed used only when the own arm.txt or launch_record.json srt of '
                      'each such draw equals it or is absent, else the score rows values (cost.py setup_pin_srt)'),
    'value_pin_srt_rule': ('which rule gave value_pin_srt, with its draw counts', 'cost.py setup_pin_srt',
                           'as printed by the rule'),
    'gpu': ('the GPU of the node as the hardware note states it', 'harness/score/pkg/data/hardware.txt GH200 line',
            'as read'),
    'gpu_total_bytes': ('CUDA total bytes per GPU from the armed memory lines (protected servers only)',
                        'the [E39_MEM] cuda_total_bytes lines', 'distinct values'),
    'nccl_version': ('the NCCL version the server loaded', 'the NCCL INFO NCCL version line', 'the first log'),
    'nccl_transport': ('the NCCL transport lines (via NET, P2P, SHM) with counts', 'the NCCL via lines of the logs',
                       'counted over the logs of the first draw'),
    'nccl_network': ('the NCCL network the server used with counts', 'the NCCL INFO Using network lines', 'counted'),
    # e39_h14_setup_workload.csv
    'busy_ranks': ('the load level as busy DP ranks', 'the agentx_run ledger start events', 'distinct dp_rank'),
    'duration_s': ('the client run duration', 'the agentx_run meta.json duration_s', 'as read'),
    'item_kind': ('LongBench v2 item or AgentX trace', 'the ledger start events', 'item present means LongBench'),
    'items': ('dataset items used', 'the ledger start events', 'distinct item or trace_id'),
    'ledger': ('the client ledger file of the draw', 'the draw folder', 'the jsonl next to the agentx_run meta'),
    'meta': ('the agentx_run meta file of the draw', 'the draw folder', 'schema e39.agentx_run.v1'),
    'output_tokens': ('the output tokens per request of the client policy', 'the meta.json policy.output_tokens',
                      'as read'),
    'prompt_len_max': ('the largest prompt length sent', 'the ledger start events', 'max prompt_len'),
    'prompt_len_p50': ('the median prompt length sent', 'the ledger start events', 'median prompt_len'),
    'requests': ('requests sent', 'the ledger start events', 'count'),
    'sessions': ('sessions sent', 'the ledger start events', 'distinct (dp_rank, session_index, trace_id)'),
    'subset_sha256': ('the sha256 of the registered dataset subset', 'the meta.json subset_sha256', 'as read'),
    'Mendset_flags': ('the follow-up flags in the drill launch posture, NAME=value (absent when not set)',
                      'mixed_h14.py flags() over the observed process environment (identity_<node>.json), else the topology launch_cmd with posture.env', 'per_draw of the shown draws'),
    'M-C keep prefix on_flags': ('the follow-up flags of the keep-prefix draws, NAME=value (absent when not set), read as '
                                 'Mendset_flags', 'mixed_h14.py flags()', 'per_draw of the shown draws'),
    '<arm>_stop_kind': ('the stop case of the counted draws (standard, mixed, pure prefill), not run, or the row case of a '
                        'reused arm', IDX, 'per_draw'),
    '<arm>_minus_twin_long_ttft_s': ('the long request client TTFT minus the twin, the twin read at the draw target and the '
                                     'draw read with the twin window',
                                     'twin_read_b4.py via mixed_h14.py', FIRST5),
    '<arm>_minus_twin_stopped_i256_s': ('the stopped-rank streams median stop to the 256th token minus the twin median of the '
                                        'same streams', 'twin_read_b4.py via mixed_h14.py', FIRST5),
    '<arm>_minus_twin_survivor_i256_s': ('the survivor streams median stop to the 256th token minus the twin median (TP: not '
                                         'applicable)', 'twin_read_b4.py via mixed_h14.py', FIRST5),
    '<arm>_twin_id': ('the no-fault twin draw the minus-twin columns read, or not run: no twin', IDX + ' (the cell twin)',
                      'the first counted follow-up twin of the cell and context'),
    '<arm>_survivors_n': ('the survivor requests mid prefill at the stop', 'mixed_h14.py survivors()',
                          FIRST5),
    '<arm>_survivor_tokens_kept': ('the tokens kept over every survivor of the draw', 'h14/mixed_h14.py survivors()',
                                   'sum per draw, then ' + FIRST5),
    '<arm>_survivor_tokens_recomputed': ('the tokens recomputed over every survivor of the draw',
                                         'h14/mixed_h14.py survivors()', 'sum per draw, then ' + FIRST5),
    '<arm>_idle_ttft_s': ('the idle-session TTFT (the first turn sent after the resume by a session idle at the stop), or '
                          'not applicable on a row with no idle session', 'h14/mixed_h14.py idle()', 'per_draw'),
    'B4F_receiver_state': ('idle or busy: the B4F receiver ran a load of its own',
                           'the draw cell.json receiver_load', 'per_draw'),
    'e39_h14_grid.csv:status': ('DONE a follow-up draw, REUSED a main-campaign table arm (its main-campaign draw id), not run a gap',
                                IDX, 'the record kind'),
    'e39_h14_grid.csv:record': ('the index record kind: draw, reuse or gap', IDX, 'as read'),
}


def _grid_defs():
    """Every grid column of e39_h14_grid.csv: the grid field of the score row (score_h12.fill)."""
    import csv
    with open(__import__('pathlib').Path(__file__).resolve().parents[1] / 'pkg/data/e39_h12_grid.csv', newline='') as fh:
        for c in next(csv.reader(fh)):
            DEFS.setdefault('e39_h14_grid.csv:' + c, ('the earlier-campaign grid field %s of the score row of record' % c,
                                                      SCORE, H12))


_grid_defs()

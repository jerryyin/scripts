# Live rebalance cost lines for test_batch_log.py

`tokenspeed-updater-lines.log`: the three lines TokenSpeed's expert updater wrote in its own CPU test
`test/runtime/moe/test_expert_location_updater.py::test_a_chunk_logs_its_cost_and_its_layers_balance_by_step_kind`
(dsv41-mi355-dep8-rebuild-on-main request r2-eplb-dev2's patch series on `5cae892063b8fb2fb35b8520dab9363235339c1b`,
`python/tokenspeed/runtime/moe/expert_location_updater.py` `note_snapshot` and `log_chunk`), captured with pytest's
`--log-file` under TokenSpeed's own log format (`[%(asctime)s ATTN TP RANK 0] %(message)s`, date format
`%Y-%m-%d %H:%M:%S`, the test host's local time UTC-05:00): one rank's snapshot line (360 routes, 200 decode and 160
prefill, the group's load), its chunk line (one chunk of layers 0 and 1: 1 slot received, 1 sent, 2 same-GPU, 36-byte
slots, 12.5 ms host, no device events) and rank 0's balance line (six series). Test data, never a reported number.

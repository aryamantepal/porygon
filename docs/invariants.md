# Invariants and regression properties

The checks live in `tests/properties/`. Run them with `uv run pytest tests/properties` (fast profile: 60 examples per property, about 30 s including the CrossHair run). `--hypothesis-profile=thorough` runs 3000 examples per property, longer CrossHair timeouts and the binary32 Z3 proof (about 2 minutes).

`uv run python -m tests.properties.mutants` re-introduces each fixed bug (the pre-fix code, applied to a temp copy) and checks that the named test fails. All 27 mutants (M1 to M18 for bugs, N1 to N11 for invariants) are caught; a few need a second run at the fast profile, so the properties include `@example`s and boundary-biased strategies.

Labels, from strongest to weakest:

- **proved**: Z3 (named theory) or an exhaustive check over a finite domain whose size is stated.
- **bounded-checked**: CrossHair found no counterexample within its per-condition timeout. Evidence, not a proof.
- **property-tested**: Hypothesis, N examples (60 fast, 3000 thorough). Evidence, not a proof.

## Bugs that were fixed, as properties

Every property below fails on the buggy code. "Counterexample" is what Hypothesis printed when the mutant was run.

| Fix | Property | Why it matters | Counterexample on the buggy code |
| --- | --- | --- | --- |
| 0bac220 | `test_catch_with_no_catch_option_falls_back_to_defeat` | A catch goal on a menu with no catch option stalled every fight | one attack option, power 0, 1 use left, goal catch: no option chosen |
| 0bac220 | `test_catch_cancels_once_every_option_is_removed` | Confirming blind picks the option a rule just removed | one catch option with 0 uses: confirm pressed instead of cancel |
| 0bac220 | `test_coordinates_of_a_place_resolve_to_that_place` | A door named by its tile lost the walk-into-it handling (stairs) | 3x3 map, one door at `[0, 0]`, resolved to role `""` |
| 8002866 | `test_go_to_a_person_or_object_stops_next_to_it` | The harness pushed into a person until the level budget ran out | `['.#..','....','....','....']`, start `(0,0)`, person `(1,0)` |
| 8002866 | `test_an_occupied_goal_tile_raises_a_tool_error_quickly` | Same loop for any goal tile something occupies | open 3x3, goal `(1,0)`: 150 presses before failing |
| 0b40315 | `test_stopwords_never_make_a_node_relevant` | "the" matched every node, so knowledge was always shown | node text `a aa`, query `a` shows the node |
| 51cf63e | `test_react_action_label_must_start_a_line` | "the best action: X" in a thought became the action and skipped the retry | thought `A the best action: RIGHT` |
| dd732ca | `test_reflexion_window_of_n_keeps_at_most_n` | `memory_size=0` put every reflection in the prompt, breaking the ablation | `failures=1, size=0` |
| 87ed3f0 | `test_react_keeps_an_invalid_action_as_written` | The `(invalid: ...)` marker nested deeper each turn on the 7B | invalid action text `0` |
| 67812c4 | `test_first_json_object_ignores_what_follows` | A reply with trailing text lost the whole call; 1,280 calls, no presses | `{}` followed by `}` |
| ba2883b | `test_harness_never_crashes_on_a_malformed_reply` | String args, a string `times`, or `{"option": true}` crashed or mis-chose and ended the run | `args='0'` |
| 99e1b32 | `test_a_skill_may_not_call_itself` | A self-calling rewrite recursed to the depth limit once stored | `skill a` / `repeat 2:` / `call a` |
| 52d1582 | `test_skill_as_tool_runs_a_skill_named_as_the_tool` | 1,097 rejected calls on one trial | skill named `a` |
| 7197771 | `test_ollama_seeds_count_up_and_ask_for_the_configured_context` | A fixed seed made every trial of a memoryless player identical | `seed=0, calls=2`: seeds `[0, 0]` |
| 0fc0533 | same test | Ollama truncates at 4096 tokens silently | `num_ctx` missing from the request |
| 0bac220 | `test_file_hashes_match_the_files` | The run config must pin the ROM, save and memory files | (synthetic mutant: sha1 instead of sha256) |
| 2928d26 | `test_a_missing_backbone_names_the_command_for_that_path` | A test that depended on which generated backbone the repo held | test-only fix: the old test file at `2928d26^` fails at HEAD (2 failures: the generated backbone exists); the new property uses temp paths and cannot depend on the repo |

Bug fixes found in the log (62 commits, PRs and closed issues): 16 behaviour fixes in generic code, each with a property shown failing on the pre-fix code (the mutants M1 to M16), plus the test-only fix 2928d26, shown by running its old test file at HEAD. The chain commit 3e1de1e added a feature and is covered under invariants. Adapter fixes (4882c3c, 60372b3, and others in `environments/pokemon_firered/`) are out of scope. Two more mutants (M17, M18) guard bugs found by this work.

## Invariants

| Invariant | Where | Status | Evidence | Why it matters |
| --- | --- | --- | --- | --- |
| `find_path` returns a shortest route over walkable, unblocked tiles from start to a goal, and None only when none exists | `agents/harness/tools.py` | **proved** for all 3x3 grids (512 grids x 81 start/goal pairs = 41,472 cases); property-tested on up to 7x7 grids with blockers and several goals | `test_find_path_exhaustive_over_every_3x3_grid`; `test_find_path_is_a_shortest_walkable_route_to_a_goal` | A bad path walks into walls and burns the step budget |
| `go_to` ends exactly on the target when reachable, else raises ToolError | tools.py | property-tested | `test_go_to_ends_on_the_target_or_says_there_is_no_path` | Every architecture with tools navigates through it |
| Standing next to a person must use a standable tile | tools.py | **counterexample found, fixed** | `go_to` a person picked a wall beside them as the goal and failed with "cannot be entered": `['......','..##..','...#..','......']`, start `(4,2)`, person `(2,1)`. Adjacent goals are now filtered to walkable tiles (`test_go_to_a_person_or_object_stops_next_to_it`, mutant M17) | Talking to anyone with a wall next to them failed |
| Expanding `press` yields exactly the counted number of presses (clamped to 1..20); `pick_option` presses `abs(index - cursor) + 1` | tools.py | property-tested; `pick_option` **proved** exhaustively for cursor and index in 0..40 | `test_press_expands_to_exactly_the_counted_number_of_presses`, `test_press_counts_are_exact_for_pick_option` | Steps are the cost-to-goal numbers |
| Steps and decisions never exceed their caps; no decision starts once any budget (steps, decisions, calls, tokens) is used up | `evaluation/runner.py` | **bounded-checked** (CrossHair, `budget_gate`, `level_gate`: both directions of the gate, caps up to 50) and property-tested (stateful-style runs over random budgets and scripts) | `contracts.py`; `test_runner_never_starts_a_decision_past_a_budget` | Arms of a comparison must get equal budgets |
| `max_model_calls`, `max_tokens`, and `max_wall_seconds` are checked before the next decision. The decision that crosses them finishes, and `end_trial` review calls are counted after the stop | `evaluation/runner.py` `Budgets` | **documented** ([#49](https://github.com/aryamantepal/porygon/issues/49)); `test_call_and_token_caps_let_the_crossing_decision_and_the_review_finish` pins calls and tokens. Wall clock uses the same check and has no test | A hard stop inside `decide` would change when existing experiments end | Equal call, token, or wall-clock budgets are pre-decision checks |
| Default decision budget is `2 * max_steps` | runner | **bounded-checked** (CrossHair) | `default_decision_budget` | Bounds invalid outputs |
| Steps equal the non-invalid decisions | runner | property-tested | same test | Step counts come from presses |
| Chain levels advance only when `get_progress()` meets the level, strictly in order, re-checked after advancing; per-level steps sum to the trial's | runner | **proved** exhaustively: every key sequence of length 1..6 over 3 keys on a 3-level chain (1,092 runs) against an independent model; property-tested beyond that | `test_chain_advance_exhaustive_over_every_short_key_sequence`, `test_chain_levels_advance_only_when_progress_says_so_and_in_order` | A claimed or skipped level would score progress never made |
| A goal holds exactly when every named key equals progress | `evaluation/goals.py` | property-tested | `test_goal_is_met_exactly_when_every_named_key_matches` | Success is decided here |
| A goal with an empty `success` is rejected | goals.py | **counterexample found, fixed** | `all()` over no keys is True, so the trial succeeded before step 1 (`test_a_goal_with_no_success_condition_is_rejected`, mutant M18). No config had one, so no experiment changes | A typo would score a free success |
| `Chain.to_dict` then `from_dict` is the identity | goals.py | property-tested | `test_chain_config_round_trips` | The run config records the chain |
| Two resets give equal observations after any play; the world stays legal; flags never revert; frame count equals steps | `environments/lineworld.py`, `gridworld.py` | property-tested (stateful machine for GridWorld, 40 sequences x 40 steps) | `test_lineworld_reset_gives_equal_observations_after_any_play`, `TestGridWorld` | Trials are only comparable from the same world |
| Q update stays between the old Q and the reward | `agents/retrieval.py` | **proved** (Z3, reals, any alpha in (0, 1]); in IEEE arithmetic **proved** for binary16 and binary32 (no escape from [0, 1] at all); binary64 Z3 run gave `unknown` after 9 minutes, so binary64 is property-tested (60 / 3000 examples with boundary values) | `test_formal.py`, `test_q_update_stays_between_the_old_q_and_the_reward` | Utility retrieval ranks by Q |
| Retention `exp(-t/S)` is in [0, 1] and non-increasing in time, non-decreasing in strength; forgotten stays forgotten; a recall never lowers strength | retrieval.py | the exponent ordering is **proved** (Z3, reals; exp's monotonicity is a library fact, not modelled); the float implementation is property-tested. Note retention underflows to exactly 0.0 for t/S above about 745, which is still monotone | `test_retention_ordering_over_the_reals`, `test_retention_decays_monotonically_and_recall_only_strengthens` | Wrong decay forgets kept notes |
| `rank` returns every entry once, shows at most k, never shows a forgotten one, and equals the relevance order with both switches off | retrieval.py | property-tested | `test_rank_returns_every_entry_once_and_shows_at_most_k_live_ones` | Off-by-default switches must not change baseline prompts |
| The knowledge section never exceeds `knowledge_chars`, and is deterministic | `agents/knowledge.py` | property-tested with caps at, just under and just over the exact size | `test_knowledge_section_fits_the_character_cap` | Prompts must fit a 16k window |
| A tool call or legal action parses back from its rendering | `harness/calls.py`, `common.py` | property-tested | `test_a_tool_call_parses_back_from_its_text`, `test_a_legal_action_parses_back_from_its_name` | History shows what ran |
| A place id ending in "." cannot be named | calls.py | **counterexample found, filed** [#48](https://github.com/aryamantepal/porygon/issues/48) | `parse_tool_call("go_to door.", place_ids=["door."])` raises. No adapter emits such ids; the fix needs a rule for the sentence-final period. Kept as a strict xfail | Latent |
| The action, tool-call and skill parsers raise only their declared errors on any text | calls.py, voyager/skills.py | property-tested (arbitrary text) | `test_parsers_only_raise_their_declared_errors` | Model output must never crash a run |
| `mechanisms()` equals the setting for every boolean switch it names, at defaults and flipped | all five agents and the direct policy | **proved** exhaustively over each player's boolean switches (each toggled alone; switches with prerequisites are skipped) | `test_mechanisms_report_exactly_the_switches_the_config_sets` | The run config and scaffolding table are built from it |
| The insight list stays within its limit, ranked, positive, unique ids; the trajectory store keeps the last `capacity` trials and capped turns | `reflexion/insights.py`, `trajectories.py` | property-tested | `test_insight_set_never_exceeds_its_limit_and_stays_ranked`, `test_trajectory_store_keeps_the_last_capacity_trials_and_capped_turns` | Memory is pasted into every prompt |
| The last-n window keeps min(len, n) items | reflexion | **bounded-checked** (CrossHair) | `last_window` | The 0-window ablation |
| The door-push order never repeats a direction and exhausts all four | tools.py | **bounded-checked** (CrossHair) | `door_push` | Stairs handling |
| The run config's hashes match the files | `experiments/run.py` | property-tested | `test_file_hashes_match_the_files` | A path alone does not pin a run |

## Not checked

The runner's wall-clock budget (the same pre-decision check as calls and tokens, with no test of its own), the adapter (another agent owns `environments/pokemon_firered/`), and model-dependent behaviour. Hypothesis and bounded CrossHair results are empirical: they found nothing up to their limits and prove nothing beyond them.

## Counterexamples, summarised

1. Wall tile chosen as the standing tile beside a person (real navigator bug, fixed).
2. Empty goal success is met at step 0 (fixed by validation; no config affected).
3. Place id ending in "." unreachable (filed #48).
4. Model-call and token budgets overshoot by the last decision, and the end-of-trial review can add more (documented on `Budgets`, #49). Wall clock matches that check and is not tested.

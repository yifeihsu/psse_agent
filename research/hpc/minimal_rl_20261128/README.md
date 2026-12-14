# Minimal RL Streamlined Stage C Cell (`minimal_rl_20261128`)

**Status since 2026-12-02, 02:17 UTC, every step on the user's word: ONE RUN GOES ON, TWO ARE CANCELLED AND THE
CONTROL IS QUEUED FOR THREE ITERATIONS. The first-arm run `mrc-c1_from_sft` goes on to its ninth iteration (since
2026-11-30, 02:53 UTC; jobs 25135796 to 25135805). The two runs from stage B's adapter, `mrc-c1_from_stageb` (jobs
25169978 to 25169987) and `mrc-c1_deterrence` (jobs 25170072 to 25170087), submitted 2026-11-30 at 08:38 UTC, were
CANCELLED on 2026-12-02 at 02:15 UTC in their fourth iteration, after one evaluation each. The control
`mrc-control_noforks` was SUBMITTED at 02:16 UTC for three iterations (jobs 25374159 to 25374162): 17 optimizer
steps and the evaluation of `iteration_002`; it is COMPLETE since 13:27 UTC, at 207 of the 247 solvable
development cases. The training pass of stage B's adapter (`mrc-train-pass`, jobs
25135862 to 25135866) is COMPLETE since 2026-11-30, 05:05 UTC, and the deterrence smoke
(`mrc-c1_deterrence_smoke`, job 25154254) since 08:31 UTC. The source on the cluster was at 64c23b8 (redeployed
2026-11-30 with stage B's seed in the first arm) until 2026-12-02, 23:18 UTC, at da9e404 until 2026-12-05, 21:44
UTC, and is at ee7c325 since** (section 10). Both smokes (jobs 25123218 and 25154254) ran to their end and show
every point section 5 lists for them.

**An accuracy arm is DRAFTED (2026-12-02, on the user's word "Yes, draft it") and DEPLOYED since 2026-12-02,
23:18 UTC: `c2_accuracy`, from the first arm's adapter after 17 optimizer steps, with its config, a smoke, three
submit commands and tests on this branch. Each step toward a run needs the user's word** (section 11).
**The deploy, the arm's training pass and its smoke have that word since 2026-12-02, in that order once the first
arm has finished; the run `c2-accuracy 3` waits for the smoke's readout. `control 9` has it too, for the time when
the training pass has finished and the smoke is queued** (section 11, the user's instructions for the night).
**Since about 22:50 UTC on 2026-12-02, on the user's word ("start the deploy, training pass and smoke now beside
the first arm"), those three steps go out while the first arm is still in its last update; the first arm is not
touched and goes on to its evaluation after 65 steps** (section 11).
**The deploy went out on 2026-12-02 from 23:14 to 23:24 UTC, beside the first arm's eight waiting jobs, and the
training pass of the first arm's adapter was SUBMITTED at 23:25 UTC (`mrc-train-pass-c1best`, jobs 25469466 to
25469469, and the closing job 25469470). It is COMPLETE since 2026-12-03, 08:17 UTC: the adapter repairs 1,731 of
the 2,093 training cases (the supervised model 1,591, stage B's adapter 1,747) and leaves 362, the arm's pool.
`accuracy-smoke` was SUBMITTED at 08:20 UTC (`mrc-c2_accuracy_smoke`, job 25507702) and is COMPLETE since 10:47 UTC:
no beam refused, 82,434 MiB at the peak with two workers, the runner-up another object at 12 of the 25 states where
the policy's own call is a correction, and no row taught by the beam in 10 forked cases. `control 9` was submitted
right after the smoke (`mrc-control_noforks`, jobs 25507721 to 25507723 and 25507725 to 25507727, from iteration 3
to 9) and is COMPLETE since 2026-12-04, 09:07 UTC, at 216 of the 247 solvable cases after 65 steps. The arm's run,
`c2-accuracy 3`, was SUBMITTED on 2026-12-03 at 15:37 UTC on the user's word ("Yes, submit it"): `mrc-c2_accuracy`,
jobs 25538557 to 25538561, three iterations with an evaluation after each. It is COMPLETE since 2026-12-05, 04:01
UTC: 212, 214 and 215 of the 247 solvable cases after 1, 9 and 17 steps, against the 215 of its start. `control 15`
was SUBMITTED on 2026-12-04 at 14:58 UTC on the user's word ("Yes, submit it"): the control goes on from iteration 9
to 15 (jobs 25665731, 25665732 and 25665734 to 25665737), with evaluations after 89 and 113 steps. It is COMPLETE
since 2026-12-05, 17:26 UTC: 211 and 218 of the 247 solvable cases after 89 and 113 steps, the 218 the highest count
of the 24 stored evaluations. Both runs are complete** (section 10).

**A fork run from the control's last adapter is DRAFTED (2026-12-05, on the user's word "Yes, let's draft that
3-iteration fork run starting from the control's 113-step adapter"), DEPLOYED since 2026-12-05, 21:44 UTC (ee7c325),
SUBMITTED on 2026-12-06 at 00:21 UTC, through its three iterations since 2026-12-07 at 02:41 UTC and CONTINUED to
six on the user's word at 03:08 UTC: `c2_from_control`, with its config, a smoke, three submit commands and tests on
this branch. On the user's word of about 21:35 UTC ("Approved. Please go ahead with the following sequence (skipping
`from-control-smoke`)") the branch was deployed while the queue was empty, and the training pass of the control's
adapter was SUBMITTED at 21:49 UTC (`mrc-train-pass-controlbest`, jobs 25763092 to 25763095, and the closing job
25763096). It is COMPLETE since 2026-12-06, 00:18 UTC, with no preemption: the adapter repairs 1,784 of the 2,093
training cases (the supervised model 1,591, stage B's adapter 1,747, the first arm's 1,731) and leaves 309, the
run's pool. Its two folders were read against the conditions written down before it closed, and all of them hold.
The run `c2-from-control 3` was then SUBMITTED at 00:21 UTC on the user's standing word: `mrc-c2_from_control`, jobs
25774145 to 25774147, 25774149 and 25774150, three iterations with an evaluation after each; it reached its target
on 2026-12-07 at 02:41 UTC (25.6 card-hours, nine preemptions), and its four spare links ended by themselves. Its
three evaluations, against the 218 of the 247 solvable cases of its start: 217 after one optimizer step (1 gained, 2
lost), 220 after 9 steps (7 gained, 5 lost) and 222 after 17 steps (12 gained, 8 lost), the two highest counts of
the 27 stored evaluations, none of which one pass separates from the 218. The smoke is left out on the user's word.
`c2-from-control 6` was SUBMITTED on 2026-12-07 at 03:08 UTC on the user's word ("Yes, submit it"): the run goes on
from iteration 3 to iteration 6 (`mrc-c2_from_control`, jobs 25871622, 25871623 and 25871626 to 25871628), with
evaluations after 25, 33 and 41 optimizer steps. The first of them, written on 2026-12-07 at 14:12 UTC, reads 224 of
247 after 25 steps (12 gained, 6 lost against the 218): the highest count of the 28 stored evaluations, and again
not separated from the 218 in one pass. The first link ended at its time limit at 15:09 UTC. The second evaluation
of the three, written on 2026-12-08 at 02:36 UTC, reads 216 of 247 after 33 steps (11 gained, 13 lost against the
218; 1 gained, 9 lost against the 224): the count turned down, in an evaluation written whole on an H200 where the
start's and the one before it were written on Blackwell cards. The third and last, written on 2026-12-08 at 17:21
UTC and read on 2026-12-12, reads 218 of 247 after 41 steps (11 gained, 11 lost against the 218): the count of the
start, with other cases. THE RUN IS COMPLETE at six iterations and 41 optimizer steps; its waiting links ended by
themselves, and no job of the cell is live** (sections 10, 13 and 14).

**The cell's first evaluation is in (read 2026-11-30, 18:14 UTC): after 17 optimizer steps the first-arm run
solves 215 of the 247 solvable development cases, 24 gained and 7 lost against the supervised model's 198.**
Stage B had 208 at 17 steps and 213 at its best (41 steps); one pass does not separate this run from either
(section 10). Its three updates passed their integrity checks, and its fourth rollout (closed 21:01 UTC) repairs
154 of 256 sampled episodes and 89 of 96 on the line to watch, where stage B's read 154 and 90. The two runs from
stage B have taken their first optimizer step, on 1,067 and 1,082 rows and through every integrity check (read
19:47 UTC), and are in their second iteration. The first two links to reach their 12 hours (20:32 and 20:40 UTC)
were followed by the next link 7 minutes and 38 seconds later, and both runs went on from their saved files. All
three links were then preempted between 21:10 and 21:20 UTC, and `c1_from_stageb` five more times between 23:09
and 02:33 UTC, each time on an H200 and inside its second update; every stint went on from the saved files, and
all three runs are running. The second rollout of the two runs from stage B, the first after their one optimizer
step, reads 79 and 80 of 96 on the line to watch after 87 (closed 22:50 UTC); the adapter's greedy episodes still
repair all twelve of those cases, and the missing episodes sit in two of them (section 10).

**Read 2026-12-01, 05:36 to 05:48 UTC.** The second updates of the two runs from stage B closed at 04:55 and
05:35 UTC: eight optimizer steps each, on 1,006 and 1,052 rows (26 of them deterrence rows in `c1_deterrence`),
through every integrity check, with a KL to the supervised model at stage B's level (0.15 to 0.32 by step; stage
B's next update: 0.27 to 0.34). Both runs have taken nine steps and are sampling their third rollout, the next
reading of their line to watch. The first arm has taken 25 steps: its fourth update passed its checks, and its
fifth rollout (closed 03:41 UTC) repairs 150 of 256 sampled episodes and 88 of 96 on the line to watch, where
stage B's read 162 and 91; its greedy episodes repair all twelve of those cases, and its fifth update is under
way. No log has a traceback, and the preemptions stand at 3, 7 and 1 (section 10).

**Read 2026-12-01, 10:14 to 10:33 UTC.** The third rollout of the two runs from stage B, the first sampled after
a full update of eight steps, changes the way stage B's own rollouts did after its 41st step: `c1_from_stageb`
takes 8.26 actions an episode after 6.42, calls `undo` 1.54 times an episode after 0.79 and hands off 38 repaired
episodes as unresolved after 17; `c1_deterrence`, on the same cases, reads 7.83, 1.43 and 31. Their line to watch
reads 76 and 79 of 96 (after 87, then 79 and 80), with 55 and 63 of those episodes declared resolved (after 73,
then 68 and 70). `c1_deterrence` repairs 129 of 256 sampled episodes against 117, and 8 of those 12 are one
breaker case. The greedy episode of `c1_from_stageb` changes less: it loses one of the twelve cases for the first
time and repairs 7 of the 20 others (after 3). The first arm's fifth update passed its checks (652 rows, 33 steps
taken). Its sixth rollout repairs 159 of 256 sampled episodes and 90 of 96 on the line to watch, where stage B's
read 164 and 91; its greedy episodes repair 17 of the 32 cases against stage B's 22, each loss one call short
and with a false claim. Two links reached their 12 hours (09:15 and 09:23 UTC) and were followed by the next link
43 seconds and 2 minutes later, and `c1_deterrence` was preempted once more (10:15 UTC, back after 4 minutes). No
log has a traceback; the preemptions stand at 3, 7 and 2. The evaluations that measure these readings may come at
about 15:20 UTC (first arm, 41 steps), 19:30 UTC (`c1_from_stageb`) and 22:00 UTC (`c1_deterrence`): the longer
episodes make the third update of `c1_from_stageb` half as large again (1,551 rows after 1,006), and that of
`c1_deterrence` should be of that size (section 10).

**Read 2026-12-01, 15:48 to 16:05 UTC: the first arm's second evaluation.** After 41 optimizer steps
`c1_from_sft` solves 208 of the 247 solvable development cases, 21 gained and 11 lost against the supervised
model's 198 (p 0.11). After 17 steps it solved 215, and stage B after 41 steps 213; one pass separates it from
neither (4 gained and 11 lost against its own adapter after 17 steps, p 0.12; 5 and 10 against stage B's, p
0.30). The eleven cases lost since 17 steps are not episodes cut short. Four repeat the earlier episode's calls
to the state where that one finished solved and go on, three of them by taking a right correction back with
`undo`; seven part from it earlier, and five of the eleven end with every error repaired and a healthy object
changed. Over the 300 cases the adapter calls `undo` 126 times (75 after 17 steps; stage B 91 after 41 steps and
307 after 65) and leaves a damaged healthy object in 34 episodes (23; stage B 23), while it still declares 205
of its 208 solved cases resolved (stage B after 65 steps: 181 of 208). `iteration_002` stays the run's best
evaluated adapter, and every iteration's adapter is kept. The run's sixth update passed every integrity check
(819 rows, steps 34 to 41). The third rollout of `c1_deterrence` closed at 12:42 UTC: its greedy episodes repair
17 of the 32 cases where `c1_from_stageb`'s repair 18, and its third update holds 1,476 rows, 32 of them
deterrence rows, 15 of those against the handoff of a repaired case, one in each of 15 cases. A link of
`c1_from_stageb` reached its 12 hours at 14:49 UTC and was followed 53 seconds later. `c1_deterrence` was
preempted at 12:12 UTC (back after 8 minutes), and `c1_from_sft` and `c1_from_stageb` at 15:50 and 15:51 UTC;
those two waited for a card at 16:10 UTC, where the scheduler named 16:24 and 17:12 UTC for them. No log has a
traceback; the preemptions stand at 4, 8 and 3. The first evaluations of the two runs from stage B may come at
about 21:40 UTC (`c1_deterrence`) and 21:45 UTC (`c1_from_stageb`, four and a half hours after its job starts
again), and the first arm's third, after 65 steps, at about 17:00 UTC on 2026-12-02 (section 10).

**Read 2026-12-02, 00:05 to 00:25 UTC: the first evaluations of the two runs from stage B's adapter.** After 17
optimizer steps `c1_from_stageb` solves 210 of the 247 solvable development cases and declares 183 of them
resolved; `c1_deterrence` solves 213 and declares 198. Their start, stage B's adapter after 41 steps, solves 213
and declares 211; stage B itself, 24 steps on from that adapter, solved 208 and declared 181. In solved cases one
pass separates neither run from its start (12 gained and 15 lost; 10 and 10). In cases solved and declared
resolved both are below it (36 lost and 8 gained, p below 0.0001; 20 and 7, p 0.019), `c1_deterrence` is above
its twin (23 against 8, p 0.011) and above stage B after 65 steps (25 against 8, p 0.005), and `c1_from_stageb`
is where stage B was (18 against 16). Both carry stage B's late marks alike: 294 and 291 `undo` calls over the
300 cases (start 91; stage B after 65 steps 307), 21 and 18 episodes out of budget (4; 20), 6.54 and 6.65 actions
an episode (5.22; 6.45). `c1_deterrence` hands off 15 solved cases where its twin hands off 27, and makes 42 false
claims where its twin makes 28 (start 51). The first arm's seventh rollout, the first sampled by its adapter
after 41 steps, closed at 21:08 UTC: 126 of 256 sampled episodes repaired and 72 of 96 on the line to watch,
below the floor of 80, where stage B's same iteration read 146 and 81; its greedy episodes repair 19 of the 32
cases against stage B's 20. No evaluated adapter of this cell is above the two best ones, the first arm's
`iteration_002` (215, all declared) and stage B's `iteration_005` (213, 211 declared). All updates passed their
integrity checks; the preemptions stand at 8, 10 and 3, and no log has a traceback. The session's watch was down
from 20:21 UTC on 2026-12-01 to 00:16 UTC (the WSL distribution stopped, and the SSH master with it), so these
readings were made after the fact (section 10).

**2026-12-02, 02:14 to 02:19 UTC: the two runs from stage B are cancelled and the control is submitted for three
iterations, both on the user's word.** All sixteen jobs of `mrc-c1_from_stageb` and `mrc-c1_deterrence` are
cancelled, the fourteen waiting links first and the two running jobs at 02:15:42 UTC. `c1_from_sft` was not
touched and goes on to its evaluation after 65 steps. Both cancelled runs had sampled their fourth rollout, by
their adapters after 17 steps, and were forking it. It carries the drift of the third further: 73 and 76 of 96
on the line to watch (after 87, then 79 and 80, then 76 and 79), with 40 and 51 of those episodes declared
resolved (after 73, then 68 and 70, then 55 and 63), 8.61 and 9.06 actions an episode (the third rollout: 8.26
and 7.83) and 1.88 `undo` calls an episode in both (1.54 and 1.43). The two runs took 39.6 and 41.3 card-hours;
their folders stay as they are, with the adapters of iterations 0 to 2. The control, stage B's config with the
forks off, was submitted at 02:16:53 UTC with `submit_cell.sh control 3`: a chain of four links that ends when
the manifest reaches iteration 3, which is after the evaluation of `iteration_002` (optimizer steps 1, 8 and 8).
Its result is to stand beside the first arm's 215 and stage B's 208 of 247 at the same 17 steps; one pass did not
separate those two (11 cases against 4, p 0.12). Its first link waits for a card (section 10).


**Read 2026-12-02, 07:44 to 07:50 UTC.** The first arm's eighth rollout, sampled by its adapter after 49 steps,
repairs 58 of 96 episodes on the line to watch, after 72 and 90; stage B's same rollout read 63, its lowest. Its
greedy episodes now lose two of those twelve cases (stage B's lose three), and it repairs 122 of 256 sampled
episodes against stage B's 134. The control's first rollout is stage B's number for number, and its first update
is stage B's without the 27 fork rows; after that one step it repairs 99 of 256 sampled episodes and 86 of 96 on
the line to watch, where stage B read 96 and 85 and the first arm 96 and 87. The control's evaluation after 17
steps may close at about 14:00 UTC, and the first arm's after 65 steps between midnight and 01:00 UTC on
2026-12-03; the first arm has been preempted twelve times (section 10).

**Read 2026-12-02, 13:29 to 13:45 UTC: the control's evaluation after 17 steps.** Stage B's config without the
forks solves 207 of the 247 solvable development cases, 15 gained and 6 lost against the supervised model's 198
(p 0.08), every one declared resolved. Stage B with the forks had 208 at the same 17 steps and the first arm 215;
one pass separates the control from neither (14 cases against 13, and 17 against 9, p 0.17). The forks show in
which cases are solved, not in how many. On the 63 cases the rule expert does not solve, the control gains 3 and
loses 2 against the supervised model, where stage B gained 7 and the first arm 10 and neither lost one; the first
arm stands 10 cases against 1 above the control there (p 0.012). On the 184 cases the rule expert solves, the
control has 169, stage B 164 and the first arm 168. The control takes 4.41 actions an episode and calls `undo`
26 times, the supervised model's level (4.45 and 27); the two runs with forks take 4.97 and call it 67 and 75
times. The control's run is complete after 10.7 card-hours (section 10).

**Read 2026-12-02, 17:53 to 17:58 UTC: the first arm is in its ninth rollout and waits for a card.** Its eighth
update (1,290 rows, 7.0 card-hours) closed at 15:02 UTC; three preemptions since (15:06, 17:00 and 17:49 UTC)
make eighteen for the run. Of the ninth rollout, sampled by the adapter after 57 steps, 30 of the 32 groups are
written and one case is forked: 62 of 80 episodes are repaired on the line to watch (two groups to come, so it
closes between 62 and 78 of 96, below the floor of 80) and 65 of 160 on the cases the start leaves unrepaired
(the eighth rollout: 58 of 96 and 64). About 11 to 12 card-hours are left before the evaluation after 65 steps:
the forks, an update of about the eighth's size and the evaluation. That puts it between about 07:00 and 09:30
UTC on 2026-12-03 if a card comes within the half hour, as it has after every preemption so far. Nothing of the
night's order has started: it waits for that evaluation (section 10).

**Read 2026-12-02, 22:28 to 22:37 UTC: the first arm's ninth rollout is closed and its last update has begun.**
The rollout closed at 20:54 UTC: 141 of 256 sampled episodes repaired (119 declared resolved), 76 of 96 on the
line to watch and 65 of 160 on the cases the start leaves unrepaired, with 23 false claims. Each of these is
better than in its eighth rollout (122, 110, 58, 64 and 45 false claims) and level with stage B's same rollout on
the same cases (145 with 103 declared, 75 and 70, 14 false claims); its greedy episodes repair 24 of the 32 cases,
as stage B's do, and all twelve on the line. The ninth update holds 1,318 rows, of which 64 are done. Since 17:00
UTC every stint has ended in a preemption, four of the five after 31 to 35 minutes, and such a stint secures 64
rows: 22 preemptions and 62.6 card-hours for the run. About 8.5 to 9 card-hours of work are left, so the
evaluation after 65 steps closes about nine hours after an uninterrupted card starts (08:00 UTC on 2026-12-03 at
the earliest) and about a day from now if the half-hour stints go on. The session's watch was down from 20:20 to
22:34 UTC (the session restarted) and is set again. Nothing of the night's order has started (section 10).

**2026-12-02, 23:14 to 23:26 UTC: the accuracy arm is deployed beside the first arm, and its training pass is
submitted, both on the user's word.** The source on the cluster moved from 64c23b8 to da9e404 at 23:18 UTC by a
bundle of 121,027 bytes, and every check of the deploy passed. The first arm's eight jobs stayed in the queue:
its job 25135798 has waited for a card since its preemption at 22:00 UTC, so no process of the run was running
while the source moved. Of the twelve files that differ between the two commits a job of the first arm reads
two, the cell's settings and one field of the driver's opening report, and both were read line by line before
the deploy. `submit_cell.sh train-pass-c1` then queued four parts (jobs 25469466 to 25469469) and a closing job
(25469470) at 23:25:39 UTC: the first arm's adapter after 17 steps on the 2,093 training cases a truth-built
sequence repairs, whose unrepaired cases become the pool the accuracy arm draws from. Stage B's pass of this size
took 8.1 card-hours, and two hours on the clock without a preemption (section 10).

**2026-12-03, 04:17 UTC: the first arm runs on under the new source, one of the training pass's four parts has a
card, and a watch on every job's status runs in the session (the user asked for it).** The first arm's job
25135798 got a card at 00:04 UTC, two hours after its preemption, and has started five times under da9e404; its
log names the commit at each start. The ninth update went on from the 64 rows saved under the old source: its
first three steps of eight closed before the preemptions of 00:37, 02:36 and 03:15 UTC, and the fourth holds 64
rows, 525 of the 1,318 in all. No traceback and no integrity stop; four more preemptions (26 for the run, about
65.5 card-hours). About 6.5 to 7 card-hours of work are left, so its evaluation after 65 steps closes about
11:00 UTC at the earliest and around 17:00 UTC at the night's pace, in which a little over half of the clock
turned into work. Of the training pass, part 25469466 started at 01:59:54 UTC, 2 h 34 min after its submission,
and had written 396 episodes by 03:51 UTC; the other three parts and the closing job have waited 4 h 50 min
(reason `Priority`). Section 10 has the read and the watch.

**2026-12-03, 08:17 to 08:24 UTC: the training pass of the first arm's adapter is closed, and the smoke and
`control 9` are queued, both on the user's word.** The adapter after 17 steps repairs 1,731 of the 2,093
training cases a truth-built sequence repairs: 208 gained and 68 lost against the supervised model's 1,591, and
16 fewer than stage B's adapter after 41 steps (1,747), in 4.77 actions an episode against 4.41 and 5.12. The
362 cases it leaves unrepaired are the pool the accuracy arm draws from. The closing job adopted the first
arm's own evaluation of the adapter as the arm's baseline: 215 of the 247 solvable development cases, all 215
declared resolved. The pass took 10.4 card-hours on RTX PRO 6000 Blackwell cards and closed 8 h 52 min after
its submission: the parts waited 2 h 34 min to 6 h 15 min for a card, two were preempted once, and no log has a
traceback. `accuracy-smoke` was submitted at 08:20:10 UTC (job 25507702) and `control 9` at 08:20:45 UTC (six
links from iteration 3, jobs 25507721 to 25507723 and 25507725 to 25507727); both wait for a card. The first
arm is in the seventh of the eight steps of its last update, at 32 preemptions; its evaluation after 65 steps
may close between about 12:30 and 14:00 UTC. `c2-accuracy 3` is not submitted (section 10).

**2026-12-03, 10:47 UTC: the accuracy arm's smoke is complete and read; nothing further is submitted.** One
stint of 2.08 card-hours on a 96 GB card with two workers, no preemption, no traceback, the integrity checks
passed in both updates. The three things the user asked it for: the card peaked at 82,434 MiB of 97,887 MiB in
the fork phase (66,330 to 66,490 MiB in the phases of the same job that decode no beam), no beam was refused at
any of the 52 states (`no_call` 0), and the beam's runner-up ran as a branch at 22 of them (10 of 26 and 12 of
26). Every runner-up is the policy's own tool with other arguments: another object at 12 of the 25 states where
the own call is a correction, a look with a `flip` list of unknown names at 7 of the 14 looks (all refused),
`undo` without a version at the 3 undos, nothing new at a `finish`. None of the 12 other objects repaired a case
the policy's own episode leaves unrepaired, and the six rows the forks taught all come from the forced calls the
first arm already has. In one two-breaker case the runner-up is the right breaker five actions before the
policy reaches it: 0.05 of return, under `min_gain`. The first arm is in its evaluation after 65 steps (161 of
the 300 cases at 10:56 UTC, 35 preemptions), and the control is in its fourth update. `c2-accuracy 3` waits
for the user (section 10).

**2026-12-03, 11:55 UTC: the first arm's evaluation after 65 steps is in, and its run is complete: 211 of the
247 solvable cases, 189 of them declared resolved.** Against the supervised model's 198 it gains 27 cases and
loses 14. The run's three evaluations stand at 215, 208 and 211 after 17, 41 and 65 steps, which one pass does
not tell apart; what does move is how the solved cases end: 215, 205 and 189 are solved and declared resolved,
22 solved cases are handed off after 65 steps (none after 17), the `undo` calls go from 75 to 126 to 200 and
the mean actions from 4.97 to 5.38 to 5.99. Stage B at the same point: 208 solved, 181 declared, 6.45 actions.
So the adapter after 17 steps stays the best evaluated one, and the accuracy arm's start stands. The run took
about 72 card-hours through 35 preemptions. Its next link left at once, and the six links still waiting were
cancelled at 11:59 UTC on the user's standing word (section 10).

**2026-12-03, 15:37 UTC: the accuracy arm's run is submitted, on the user's word.** I had asked "should I
submit `c2-accuracy 3` as drafted?"; the answer: "Yes, submit it". The chain is `mrc-c2_accuracy`, five links
of 12 hours (jobs 25538557 to 25538561), for three iterations from the first arm's adapter after 17 steps,
each with an evaluation of the 300 development cases; the first link waits for a card. Read before the call:
the source on the cluster at da9e404 with no tracked file changed, no folder of the run, the config's leaves as
drafted, the training pass (2,093 cases, 1,731 repaired) and the adopted baseline (215 of 247, 300 episodes)
in place. The control is in the rollout of its sixth iteration (27 of 32 groups at 15:38 UTC; its fifth
update passed its checks, and the rollout before it read 96 of 96 on the line to watch), with its evaluation
after 41 steps next (section 10).

**2026-12-03, 19:15 UTC (read on the user's request): the accuracy arm is in the forks of its first rollout, and
the control is 49 cases from its evaluation after 41 steps.** The arm's first link got a card at 17:03 UTC, 1 h
25 min after its submission. It was preempted twice in its first hour and a half (after 35 minutes on an H200
and 31 on an H100, where it ran one worker, as section 11 sets) and runs on a 96 GB card since 18:34 UTC. Its
32 cases are sampled: 126 of the 256 episodes are repaired, 107 of 128 on the 16 cases the starting adapter
repairs (the line to watch, before any update) and 19 of 128 on the 16 it leaves unrepaired, with a repaired
sample in 9 of those. Two of the 32 cases are forked. The control closed its sixth update (8 steps on 468
rows) and had evaluated 251 of the 300 cases when its job was preempted at 19:10 UTC, after 10 h 26 min on its
card; it waits for one (section 10).

**2026-12-03, 19:37 UTC: the control's evaluation after 41 steps is in: 207 of the 247 solvable cases, all
declared resolved, the same count as after 17 steps.** Five cases are gained and five lost since then; against
the supervised model's 198 it gains 18 and loses 9. Without forks the episodes stay short and end cleanly: 4.65
actions (the first arm 5.38 and stage B 5.22 at the same point), 42 `undo` calls (126 and 91), no solved case
handed off (3 and 2). And the cases only a truth-built sequence repairs stay where they were: 39 of 63 (the
supervised model 37; the first arm 42, after 47 at 17 steps; stage B 45). The control goes on to its evaluation
after 65 steps, and the accuracy arm is in the forks of its first rollout (section 10).

**2026-12-03, 22:08 UTC: the accuracy arm's first forks are closed, and the beam wrote 2 of their 26 rows.** All
32 cases were forked in 3 h 13 min on the 96 GB card: 163 states, 1,023 branches, no beam refused, 84,594 MiB at
the peak with two workers. A beam candidate ran at 63 of the 163 states: another object of the policy's own tool
at 38 of the 82 states where its own call is a correction, another tool at 5 states, a malformed look at 13 and
`undo` with or without a version at 7. Seven of them end repaired, in six of the 16 cases the starting adapter
leaves unrepaired. Two became rows: the neighbouring breaker in `r0_f5d7f3f5e205`, the one branch that repairs
that case, and the fit of line 11 in `r0_23e0833cd758`. In the other four cases a forced call at a later state
repairs the case as well, and the row rule gives the row to that state. With the beam the forks repair 12 of
the 16 unrepaired cases, without it 11. The update, one optimizer step, runs since 22:06 UTC (section 10).

**2026-12-04, 03:12 UTC: the accuracy arm's first evaluation, after one optimizer step, is in: 212 of the 247
solvable cases, against the start's 215.** Two cases are gained and five lost (sign test p 0.45), so the count does
not separate the adapter from its start; its calls are the start's in 221 of the 247 cases. It declares 211 of its
212 solved cases resolved, where the start declares all 215. On the solvable cases the episodes declared resolved
with an error left go from 13 to 16 and those with a damaged healthy object from 16 to 20; an episode takes 4.98
actions (4.97). One of the two gained cases, `r0_e916c7abf277`, is solved by no earlier evaluation: the 19 stored
evaluations now solve 237 of the 247 between them (236 before) and leave 10 to none. The step trained 717 rows, 26
fork rows and 6 deterrence rows among them, and passed its checks. The arm is in its second rollout, with the
evaluations after 9 and 17 steps to come; the control is in the update of its eighth iteration (section 10).

**2026-12-04, 03:35 UTC: a row option for the beam's candidate at an earlier state is drafted, on the user's word
("Yes, draft it"): code and tests on this branch, off by default, nothing on the cluster.** With
`forks.earlier_beam_rows`, a state the row rule leaves without a row also teaches the state beam's best candidate,
when that candidate returns more than going on can still reach and more than the own episode by `min_gain`. The
row's weight is its gain over the own return, and the other rows stay as they are. On the arm's stored first forks
it adds four rows, each a call that repairs the case at the state where the policy took another object (three) or
another tool (one): 26 rows become 30, the beam's rows 2 become 6, and the rows' weight 18.58 becomes 23.77. A fifth
candidate of that kind ends level with what going on reaches and is not taught. The running arm does not have the
option; using it takes a config, a deploy and a run, each on the user's word (section 12).

**2026-12-04, 09:07 UTC: the control's evaluation after 65 steps is in, and its run is complete: 216 of the 247
solvable cases, 215 of them declared resolved.** Against the supervised model's 198 it gains 23 cases and loses 5
(sign test p 0.0009); against its own evaluation after 41 steps it gains 11 and loses 2 (p 0.02). Without forks the
count stood at 207 after 17 and after 41 steps and rises in the last 24 steps to the highest of the 20 stored
evaluations, level with the first arm's 215 after 17 steps (11 cases gained, 10 lost) and stage B's 213 after 41 (13
and 10). The episodes stay short and end cleanly: 4.63 actions, 39 `undo` calls, one solved case handed off and none
out of actions, where the two forked runs read 189 and 181 declared resolved, 200 and 307 `undo` calls and 5.99 and
6.45 actions after the same 65 steps. Thirteen of the 23 gained cases are two-breaker cases, each solved with a
second look at the breakers before the second breaker. Of the cases only a truth-built sequence repairs it solves 43
of 63 (39 after 41 steps; the first arm 47 after 17), and of the cases the rule expert solves, 173 of 184 (the first
arm 168). The stored evaluations still solve 237 of the 247 between them. Job 25507721 completed at 09:07 UTC after
23.0 card-hours; four spare links left at once and the one still waiting was cancelled at 09:11 UTC on the user's
standing word. The accuracy arm is in its second update (section 10).

**2026-12-04, 14:58 UTC: the control goes on to fifteen iterations, on the user's word.** The report of its
evaluation after 65 steps closed with the question "Should I submit the control for six more iterations (about 23
card-hours)?", and the user answered "Yes, submit it". `control 15` went out with the deployed script at 14:58:04
UTC: six links of `mrc-control_noforks` from iteration 9 (jobs 25665731, 25665732 and 25665734 to 25665737; source
da9e404), the first waiting for a card. The run goes on from its own manifest and adapter, the one that solves 216
of the 247, with the same config and nothing redeployed: six more iterations and evaluations of `iteration_011` and
`iteration_014`, after 89 and 113 optimizer steps. It is read for whether the count holds or rises past 216 with the
episodes still clean, or turns down with more steps as the earlier run without forks did (stage A: 205, 198, 187).
The accuracy arm runs beside it and is closing its evaluation after 9 steps (296 of the 300 cases at 15:00 UTC)
(section 10).

**2026-12-04, 15:02 UTC: the accuracy arm's second evaluation, after 9 optimizer steps, is in: 214 of the 247
solvable cases, 207 of them declared resolved.** Against its start's 215 it gains 9 cases and loses 10 (sign test p
1.0), and against the control's 216 it gains 10 and loses 12: the count has not moved. The episodes have. Over the
300 cases the adapter calls `undo` 122 times where its start did 75 times, takes 5.34 actions against 4.97, ends 33
episodes with a damaged healthy object against 23, and hands off seven cases it has solved against none. Both forked
runs drifted that way with more steps, and the first arm's own continuation from the same adapter read 208 with 205
declared resolved, 126 `undo` calls and 5.38 actions after 41 steps. The loss sits in the single-error classes, 28
of 35 solved against the start's 32, and in five of the ten lost cases the adapter makes the start's calls, which
solve the case, and then goes on: in two meter cases it takes the right meter correction back, fits a line that
damages a healthy object and corrects the meter again. The gain is in `rx_cb_meter` (27 of 29 against 23) and
`cb2_mixed` (9 of 11 against 6). None of the 23 fork rows of the second update is the beam's (2 of 49 over both
updates), and 21 of the 49 teach `finish` with `unresolved`. The control's first new link got a card at 15:02 UTC,
four minutes after it was submitted, and samples its tenth rollout; the arm is in its third rollout, and its
evaluation after 17 steps is the last of its run (section 10).

**2026-12-05, 04:01 UTC: the accuracy arm is complete. Its third and last evaluation, after 17 optimizer steps,
reads 215 of the 247 solvable cases, the count of its start, 212 of them declared resolved.** It gains 11 cases and
loses 11 (sign test p 1.0), and against the control's 216 after 65 steps it gains 11 and loses 12. The run's three
evaluations read 212, 214 and 215: the arm has not raised the count. Its episodes stay less clean than its start's:
127 `undo` calls over the 300 cases against 75, 5.33 actions against 4.97, 29 episodes with a damaged healthy object
against 23, and three solved cases handed off against none (seven after 9 steps). Eight of the nine cases gained
after 9 steps are gained again, in `rx_cb_meter` (28 of 29 against 23) and `cb2_mixed` (9 of 11 against 6). The loss
moves from case to case: of the ten cases lost after 9 steps six are solved again and seven others are lost, in
`rx_cb_distant` (26 of 30 against 29), `control_meter` (8 of 12 against 10) and `meter_rx2` (15 of 20 against 17).
The third update's 955 rows hold 25 fork rows, none of them the beam's (2 of 74 over the three updates): the run is
not a reading of the beam. Five of the 25 teach `finish` with `resolved` at a repaired state, the first such rows.
The union of the 23 stored evaluations still solves 237 of the 247 cases. The run's job ended at 04:01 UTC, its two
spare links left at once, and it used 33.5 card-hours (section 10).

**2026-12-05, 04:38 UTC: the control's evaluation after 89 optimizer steps reads 211 of the 247 solvable cases,
every one declared resolved; after 65 steps it read 216.** Against its own adapter after 65 steps it gains 2 cases
and loses 7 (sign test p 0.18), with the same calls in 208 of the 247 cases; against the supervised model's 198 it
gains 20 and loses 7 (p 0.019); against the accuracy arm's last 215 it gains 11 and loses 15 (p 0.56). One pass
separates none of the adapters between 211 and 216. Its episodes stay as clean as they were: 41 `undo` calls over
the 300 cases (39 after 65 steps), 4.60 actions (4.63), 18 episodes with a damaged healthy object (20), no solved
case handed off and no episode out of actions. Its first new link was preempted five times and ended at its 12 hours
at 16:28 UTC on 2026-12-05, half an hour into the last evaluation (iteration 14, after 113 steps); the second link
goes on with it (section 10).

**2026-12-05, 17:26 UTC: the control is complete. Its last evaluation, after 113 optimizer steps, reads 218 of the
247 solvable cases, every one declared resolved: the highest count of the 24 stored evaluations.** Against the
supervised model's 198 it gains 21 cases and loses one (sign test p 0.00001). Against its own points it gains 7 and
loses 5 after 65 steps (216; p 0.77) and gains 9 and loses 2 after 89 steps (211; p 0.065); against the first arm's
best (215) it gains 10 and loses 7, against the accuracy arm's last (215) 12 and 9, against stage B's best (213) 13
and 8. One pass separates it from none of the adapters at 213 to 216. Its episodes are as clean as at every point of
the run: no solved case handed off, none out of actions, 49 `undo` calls over the 300 cases (41 after 89 steps),
4.61 actions, 18 episodes with a damaged healthy object. It solves 176 of the 184 cases the rule expert solves (173
and 171 at its two points before; the first arm's best 168) and 42 of the 63 only a truth-built sequence repairs
(the first arm's best 47). The union of the 24 stored evaluations still solves 237 of the 247. The job ended at
17:26 UTC and the four waiting spare links were cancelled at 17:29 UTC under the user's standing word; the run used
48.6 card-hours. Both runs of the cell are complete and nothing of the cell is in the queue (section 10).

**2026-12-05, 20:35 UTC: a fork run from the control's last adapter is drafted, on the user's word; nothing is
deployed or submitted.** `c2_from_control` is the accuracy arm's config with six settings changed. It starts from
`control_noforks/iteration_014` (218 of the 247 solvable cases) and is held to that adapter (KL weight 0.04, no
other reference). It draws 16 unrepaired and 16 repaired cases by that adapter's own greedy pass over the training
cases and takes the control's evaluation of the adapter as its baseline. Its fork rows have a floor on the return of
the branch they teach (`forks.min_target_return` 0.55) and take the state beam's candidate at an earlier state as a
row too (`forks.earlier_beam_rows`). The rate (1.5e-5), the state beam of two, the deterrence rows (weight 0.5) and
the three iterations with an evaluation after 1, 9 and 17 optimizer steps are the accuracy arm's. The user's three
comments on the earlier forked runs were checked on the stored fork records and hold: no run had a floor; `finish`
with `unresolved` is 36% to 41% of every forked run's fork rows and 19% to 24% of their weight, each such row a
branch that returns under 0; and the first arm was held to the supervised model. On the accuracy arm's three stored
fork sets the two settings turn 74 rows into 52: all 30 hand-off rows and 3 `undo` rows drop out, 41 rows stay and
11 of the beam's at an earlier state are added, and every one of the 52 teaches a branch that ends repaired and
declared resolved. Twelve of the 52 are `undo` rows that end repaired, which the floor does not touch. The run needs
a deploy of this branch, a training pass of the control's adapter (about 10 card-hours) and about 30 to 35
card-hours for its three iterations; the queue is empty (section 13).

**2026-12-05, 21:35 to 21:53 UTC: the user approved the run's steps without the smoke; the branch is deployed and
the training pass of the control's adapter is running.** The go-ahead covers the deploy of ee7c325, the submission
`train-pass-control` and, as a standing word, the submission `c2-from-control 3` once the pass has finished cleanly
and `out/train_pass_control_best` and `out/eval_dev300_control_best` are verified in place; the config stays as
drafted, with the `undo` rows untouched under the floor of 0.55 and the false claims left to the reward of the
sampled episodes (section 13 has the words as given). The queue was read empty at 21:40 UTC, with the source at
da9e404 and none of the run's four folders there. The deploy ran from 21:41 to 21:49 UTC and submitted nothing: the
source is at ee7c325, and the control's adapter, its evaluation and its 300 episodes are where the run reads them.
`train-pass-control` went out at 21:49 UTC: four part jobs (25763092 to 25763095) and the closing job 25763096,
which waits for the four. All four parts started at 21:50 UTC, 44 to 47 seconds after they were queued, on RTX PRO
6000 Blackwell cards (gr102, gr103 twice, gr106), each with two of the eight shards of the 2,093 training cases at a
time; their logs name the control's adapter and the source ee7c325. A watch is set on the pass and on the jobs; the
watch on the evaluations after 1, 9 and 17 optimizer steps follows the run's submission (section 10).

**2026-12-06, 00:12 to 00:30 UTC: the training pass of the control's adapter has closed cleanly, its two folders are
verified, and the run `c2-from-control 3` is submitted on the user's standing word.** The four parts ended between
00:12 and 00:16 UTC after 2 h 22 min to 2 h 26 min each, with no preemption, and the closing job wrote both
summaries by 00:18:44 UTC: 9.6 card-hours in all. The control's adapter after 113 steps repairs 1,784 of the 2,093
training cases, where the supervised model repairs 1,591, stage B's adapter 1,747 and the first arm's 1,731; it
leaves 309 unrepaired, the pool the run draws 16 cases an iteration from. Against the supervised model it gains 233
cases and loses 40. Its episodes: 232 `undo` calls (the supervised model 156, stage B's adapter 550, the first arm's
397), 4.51 actions a case (4.41, 5.12, 4.77), 117 episodes with a damaged healthy object (160, 171, 188), none at
the limit of 16 actions (18, 22, 10) and 160 false claims (267, 149, 171). The four conditions of section 13 hold:
every job of the pass completed with no traceback; the pass names the control's adapter and holds one episode and
one file for each of the 2,093 cases; the adopted evaluation is the control's own 300 episodes, 218 solved, the same
in every episode; and nothing under the control's folder is newer than its own last evaluation of 17:26 UTC. The run
went out at 00:20:59 UTC: `mrc-c2_from_control`, jobs 25774145, 25774146, 25774147, 25774149 and 25774150, each link
after the one before. The first link started at 00:25:34 UTC on gr104, an RTX PRO 6000 Blackwell card, 4 min 36 s
after it was queued: the driver's check before the run found no problem, the control's 218 of 300 were adopted as
the baseline, and the first rollout began at 00:28 UTC. The watch is set on the run's first evaluation, after one
optimizer step, and on the jobs (section 10).

**2026-12-06, 15:44 to 15:55 UTC: the fork run's first evaluation, after one optimizer step, solves 217 of the 247
solvable cases against the 218 of its start.** 1 case is gained and 2 are lost (sign test p 1.0): one step from the
control's adapter changes the calls in 20 of the 247 cases. The lines the user asked to follow, over the 300 cases,
from the start to now: declared resolved 273 and 273, of them solved 218 and 216 and false claims 55 and 57;
declared unresolved 27 and 27, one of them now on a solved case; `undo` calls 49 and 52; mean actions 4.61 and 4.72;
episodes with a damaged healthy object 18 and 21. The two declared totals stay where they were, and the other lines
each move a little the wrong way, none by more than one step and one pass can show. The update behind it is one step
over 560 rows, 16 of them fork rows: every one has a branch that ends repaired and none is a `finish` (5
`correct_parameters`, 4 `undo`, 3 `correct_topology`, 2 `correct_measurements`, 2 `inspect`; 4 from the beam, all
four at an earlier state), with 7 deterrence rows beside them, and every integrity check passes. The run is in its
second update, five of eight steps done by about 15:27 UTC. Its first link has been preempted six times and went on
from its saved files each time: 15.0 card-hours by 15:45 UTC. The session's SSH master was lost at about 09:15 UTC,
when the WSL distribution stopped on its own, and both watches ended with it; the user signed in again at 15:44 UTC,
so the evaluation, written at 09:47 UTC, was read six hours after it was written. The watch is set on the evaluation
after 9 steps and on the jobs (section 10).

**2026-12-06, 18:04 to 18:20 UTC: the fork run's second evaluation, after 9 optimizer steps, solves 220 of the 247
solvable cases against the 218 of its start.** 7 cases are gained and 5 lost (sign test p 0.77), so the count is not
separated from the start's; it is the highest of the 26 stored evaluations, and one gained case (`r0_270fcc1c6800`)
is solved for the first time by any of them, which takes their union to 238 of 247. Six of the seven gained cases
are among those only a truth-built sequence repairs (45 of 63 now, 42 at the start); the cases the rule expert
solves read 175 of 184 (176). The lines the user asked to follow, over the 300 cases, from the start to now:
declared resolved 273 and 272, of them solved 218 and 219 and false claims 55 and 53; declared unresolved 27 and 26,
one of them on a solved case; `undo` calls 49 and 62; mean actions 4.61 and 4.94; episodes with a damaged healthy
object 18 and 21; and 2 episodes now end at the limit of 16 actions, where none did. So the declarations hold and
the false claims are down a little, and the episodes are longer: 77 more line fits (346 to 423) and 13 more `undo`
calls over the 300 cases. All 300 episodes were written on one Blackwell card, the kind that wrote the start's. The
update behind it: eight steps over 467 rows, 11 of them fork rows (4 `correct_parameters`, 3 `correct_topology`, 2
`inspect`, 2 `undo`; none a `finish`; 2 from the beam, 1 of them at an earlier state) and 5 deterrence rows; every
integrity check passes; the KL term reads 0.0002 to 0.009 in seven steps and 0.156 in the last. The third rollout
began at 17:59 UTC, and the link has not been preempted since 11:51 UTC (17.3 card-hours by 18:03 UTC). The watch is
set on the evaluation after 17 steps and on the jobs (section 10).

**2026-12-07, 02:46 to 03:10 UTC: the fork run is complete, and its third evaluation, after 17 optimizer steps,
solves 222 of the 247 solvable cases against the 218 of its start.** 12 cases are gained and 8 lost (sign test p
0.50), so the count is again not separated from the start's; it is the highest of the 27 stored evaluations (the
run's 220 after 9 steps was), and their union stays at 238 of 247. Nine of the twelve gained cases are among those
only a truth-built sequence repairs (48 of 63 now, 42 at the start). The cases the rule expert solves read 174 of
184 (176), and five of the eight lost cases are of one kind: every error is repaired, and one correction more
damages a healthy object. The lines the user asked to follow, over the 300 cases, from the start to now: declared
resolved 273 and 274, of them solved 218 and 221 and false claims 55 and 53; declared unresolved 27 and 26, one of
them on a solved case; `undo` calls 49 and 75; mean actions 4.61 and 5.01; episodes with a damaged healthy object 18
and 22; no episode ends at the limit of 16 actions (2 did after 9 steps). All 300 episodes were written on Blackwell
cards. The update behind it: eight steps over 561 rows, 17 of them fork rows (7 `correct_parameters`, 5
`correct_topology`, 4 `undo`, 1 `inspect`; none a `finish`; 7 from the beam, 5 of them at an earlier state) and 9
deterrence rows; every integrity check passes; the KL term reads 0.012 to 0.048 in all eight steps, where the second
update's stayed under 0.01 in seven and read 0.156 in one. The run reached its target at 02:40:58 UTC after 10
stints and 9 preemptions (25.6 card-hours); its four spare links started one after the other, found the target
reached and ended by themselves within 33 s each, so nothing was cancelled, and no job of the cell is left in the
queue. Both watches had ended with the session at about 23:58 UTC on 12-06 and were set again at 00:12 UTC on the
user's word ("Restore the watcher."); the evaluation was read on the job watch's report (section 10).

**2026-12-07, 03:03 to 03:18 UTC: the fork run is continued to six iterations on the user's word.** The report of
the third evaluation closed with the question "Shall I submit `c2-from-control 6` to continue this run for three
more iterations (evaluations after 25, 33 and 41 steps)?", and the user answered "Yes, submit it". The command went
out at 03:08:34 UTC with the deployed script, source ee7c325, from which this branch's tip differs in this README
alone; nothing was deployed and no file of the run was changed. Five links are queued, jobs 25871622, 25871623,
25871626, 25871627 and 25871628, each after the one before it. The first started at 03:09:11 UTC on gr105, a
Blackwell card, read the manifest at iteration 3 and began the fourth rollout at 03:10:38 UTC. What runs is the
run's config as it was, from its own adapter after 17 steps with the optimizer carried and the KL term still against
the control's adapter: three more iterations of eight optimizer steps each, with evaluations of `iteration_003`,
`iteration_004` and `iteration_005` after 25, 33 and 41 steps, each read against the control's 218 and against the
run's own count of 222. The estimate is about 26 to 28 card-hours by the first chain's pace, and about a day by the
clock if this chain is preempted as often. The watch is set on the evaluation after 25 steps and on the jobs
(section 10).

**2026-12-07, 15:18 to 15:35 UTC: the fork run's fourth evaluation, after 25 optimizer steps, solves 224 of the 247
solvable cases against the 218 of its start.** 12 cases are gained and 6 lost (sign test p 0.24), so the count is
still not separated from the start's in one pass; it is the highest of the 28 stored evaluations (the run's 222
after 17 steps was), and their union stays at 238 of 247. Against the run's own 222: 5 gained, 3 lost. Eleven of the
twelve gained cases were gained after 17 steps as well, and four of the six lost cases were lost then. The cases
only a truth-built sequence repairs stay at 48 of 63 (42 at the start), and the cases the rule expert solves are
back at the start's 176 of 184 (174 after 17 steps). The lines the user asked to follow, over the 300 cases, at the
start, after 17 steps and now: declared resolved 273, 274 and 272, of them solved 218, 221 and 223 and false claims
55, 53 and 49; declared unresolved 27, 26 and 28, one of them on a solved case; `undo` calls 49, 75 and 91; mean
actions 4.61, 5.01 and 5.14; episodes with a damaged healthy object 18, 22 and 20; episodes with every error
repaired and a healthy object damaged 0, 6 and 3; no episode ends at the limit of 16 actions. 22 episodes now end
with an `undo` and then `finish` (3 at the start, 18 after 17 steps), and 19 of them are solved: a correction more
is tried after a repair and taken back. The update behind it: eight steps over 866 rows (561 in the third), 12 of
them fork rows (5 `undo`, 4 `correct_parameters`, 2 `correct_topology`, 1 `inspect`; none a `finish`; 2 from the
beam, 1 of them at an earlier state) and 14 deterrence rows; every integrity check passes; the KL term against the
control's adapter reads 0.08 to 0.50 over its eight steps, where the third update's read 0.012 to 0.048. The sampled
episodes of the rollout before it were longer and worse than the third's: 127 of 256 repaired (156), 72 with a
damaged healthy object (28), 6.16 actions each (5.16); the two rollouts draw different cases. The iteration took
about 11 card-hours in one stint on gr105 without a preemption (rollout 5.0, update 4.5, evaluation 1.6), where the
estimate before the submission counted on about nine. The first link ended at its time limit at 15:09:36 UTC in the
fifth rollout; the second started 5 s later on the same node and went on from the saved sample groups. The watch was
dark when the evaluation was written: the SSH master ended by itself at about 12:04 UTC and both watches stopped at
12:07 UTC. The user signed in again at about 15:18 UTC ("Done, signed in"); the evaluation, written at 14:12:03 UTC,
was read from 15:19 UTC, and both watches are set again since 15:20 UTC, on the jobs and on the evaluation after 33
steps (section 10).

**2026-12-08, 02:38 to 03:05 UTC: the fork run's fifth evaluation, after 33 optimizer steps, solves 216 of the 247
solvable cases: two under the 218 of its start and eight under the 224 after 25 steps.** Against the start 11 cases
are gained and 13 lost (sign test p 0.84), so the count is again not separated from the start's; against the
evaluation after 25 steps 1 case is gained and 9 are lost (p 0.02), and against the one after 17 steps 4 and 10 (p
0.18). The count turned down after the highest stored one, as stage B's and the first arm's did. One caveat stands
beside it: all 300 episodes were written on an H200 (gh109), where two preemptions had moved the link, and the
start's and the evaluation after 25 steps were written on RTX PRO 6000 Blackwell cards, so the pairing is not card
for card in kind and one pass does not part the adapter from the card. What speaks for the adapter: the update's
first step on the H200 reads the tokens the Blackwell card sampled at the distance the update before had on one card
(0.0043 on average and 0.029 on the decision tokens, against 0.0034 and 0.031), and the lines that drifted through
the run go on the same way. The lines the user asked to follow, over the 300 cases, at the start, after 25 steps and
now: declared resolved 273, 272 and 270, of them solved 218, 223 and 215 and false claims 55, 49 and 55; declared
unresolved 27, 28 and 30, one of them on a solved case; `undo` calls 49, 91 and 109; mean actions 4.61, 5.14 and
5.29; episodes with a damaged healthy object 18, 20 and 25; episodes with every error repaired and a healthy object
damaged 0, 3 and 6; no episode ends at the limit of 16 actions. The cases the rule expert solves fall to 170 of 184
(176 at the start and after 25 steps), and the cases only a truth-built sequence repairs read 46 of 63 (42; 48).
Nine of the 13 lost cases are cases the rule expert solves, and six of the 13 end with every error repaired, a
healthy object damaged and a resolved claim: four `control_meter` cases, one `control_cb` and one `rx2_distant`.
Five of the seven newly lost cases are solved by at least 25 of the other 28 stored evaluations. The update behind
it: eight steps over 1,133 rows (866 in the fourth), 13 of them fork rows (5 `undo`, 3 `correct_parameters`, 3
`correct_topology`, 1 `correct_measurements` and the run's first `finish`, a resolved claim whose branch ends
repaired; 2 from the beam, 1 of them at an earlier state), 24 deterrence rows and 3 preservation rows (24 in the
third update, 4 in the fourth); every integrity check passes; the KL term against the control's adapter reads 0.11
to 0.19 in every step, the level of the fourth update without its two steps near 0.5. The iteration took 12.2
card-hours (rollout 6.5 across the link change and two preemptions, update 4.5 and evaluation 1.2 on the H200). The
sixth and last rollout began at 02:36:48 UTC; the evaluation after 41 steps may be written at about 13:00 to 15:00
UTC. A correction rides with this record: an update's card memory was read with a window that slid back on a
finished job, so the 84,106 and 84,594 MiB written for the third and fourth updates were the fork phase's; every
update of the run peaks at 40.2 to 40.6 GB and fits an 80 GB card (section 10).

**2026-12-12, 17:48 to 18:28 UTC: the fork run is complete, and its sixth and last evaluation, after 41 optimizer
steps, solves 218 of the 247 solvable cases: the count of its start, with other cases.** The evaluation was written
on 2026-12-08 at 17:21 UTC, after the session's watches had ended, and was read on 2026-12-12, when the user asked
for a review of the experiments run since then. Against the start 11 cases are gained and 11 lost (sign test p 1.0);
against the 224 after 25 steps 6 are gained and 12 lost (p 0.24), and against the 216 after 33 steps 9 and 7 (p
0.80). The six counts are 217, 220, 222, 224, 216 and 218 against 218, none of them separated from the start in one
pass. The lines the user asked to follow, over the 300 cases, at the start, after 33 steps and now: declared
resolved 273, 270 and 269, of them solved 218, 215 and 216 and false claims 55, 55 and 53; declared unresolved 27,
30 and 30, two of them now on solved cases; `undo` calls 49, 109 and 129; mean actions 4.61, 5.29 and 5.47; episodes
with a damaged healthy object 18, 25 and 21; episodes with every error repaired and a healthy object damaged 0, 6
and 5; one episode ends at the limit of 16 actions. The cases the rule expert solves read 173 of 184 (176; 170), and
the cases only a truth-built sequence repairs 45 of 63 (42; 46). The strict reading, which also fails an episode
that keeps a correction on a healthy target, is 211 (218 at the start, 217 after 25 steps, 208 after 33). The update
behind it: eight steps over 1,264 rows, 13 of them fork rows (4 `correct_topology`, 3 `correct_measurements`, 2
`correct_parameters`, 2 `undo`, 1 `inspect` and 1 `finish`; 3 from the beam, 2 of them at an earlier state), 29
deterrence rows and 4 preservation rows; every integrity check passes; the KL term against the control's adapter
reads 0.13 to 0.28 in every step, the highest level of the run's six updates. The 300 episodes were written on RTX
PRO 6000 Blackwell cards (252) and on an A100 (48), across two of the seven preemptions of the last link. The two
waiting links ended by themselves within a minute each: nothing was cancelled, and no job of the cell is live. The
same reading set the run beside four return-only runs that other sessions continued from the same adapter (section
14): on the run's own six draws, GRPO alone reads 215, 216, 220, 220, 220 and 223.

**2026-12-13, 05:41 to 07:34 UTC: a local read of the stops where the estimator's test passes, on the user's word
("Yes, run step 1"); nothing is submitted and nothing is written on the cluster (section 15).** The stored episodes
of the 48 development evaluations and of the control's training pass were copied read-only and replayed on this
computer (300 and 2,093 episodes of the control's adapter and 610 distinct unrepaired episodes of the 48
evaluations, every one reproduced). Where the test passes, what the model has in front of it at the stop separates
few unrepaired stops from repaired ones (flagged at a level that flags 5% of the repaired finishes: 29 of 139 on
the training pass, 1 of 12 on the development pass), because the model does not gather the evidence: the breaker
table of the version it finishes on is in front of it at none of such stops (0 of 1,816 on the training pass, 0 of
216 on the development pass, 0 of the 625 unrepaired ones of the 48 evaluations). With one look, the breaker left
is alone at the largest score of that table at 72 of the 309 unrepaired training stops and at 8 of the control's 29
unrepaired solvable development cases. One more fit of the first or second line repairs 4 more of the 29 and shows
a change in each (32 of the 90 training stops that leave a line), where the same fit shows a change at 7 of 500
repaired finishes. Two of the 247 show nothing a model can read (`r0_8c4965543d5c`, `r0_220e9e133e72`). No adapter
was trained or evaluated.

**2026-12-13, 20:32 to 21:51 UTC: a local read of the stored one-step fork records, on the user's word ("Yes, read
them"); nothing is submitted and nothing is written on the cluster (section 16).** The fork records of 37 stores were
copied read-only and replayed on this computer (1,224 records of 688 cases; every own episode and all 3,997 replayed
branches as stored). They hold what one forced step led to at the stops of the adapters the runs forked. Where a
breaker is left and nothing else is damaged (131 stops), a forced look shows the wrong breaker first in 100 looks, the
model corrects it in 96 and the case ends repaired in 94; a look at a repaired finish changes nothing (383 of 385
still repaired). Where an earlier fit stands in the breaker's place (69 stops) no look ends repaired (0 of 52): the
look is due before the fit. One more forced fit repairs 44 of 153 stops that leave a line with the test passing and
damages 23 of 360 repaired finishes; in the fork run from the control the kept share of forced fits of healthy lines
rises from 0 of 13 to 5 of 14 over its six stores. By themselves the adapters look after their last change in 1 to 12
of 300 development episodes (the control in 4), and the fork run trained on 7 looks among its 82 fork rows. A forced
look at some state of the episode repairs 235 of the 569 unrepaired stops, a state-changing tool 424. No adapter was
trained or evaluated.

The configs and the code they need are the build of branch `claude/minimal-rl-wave1-20261128` (c450174), which the
user chose as the base of stage C1 on 2026-11-29 ("Other session's build"). Branch
`claude/minimal-rl-c1-cell-20261129` is that build plus what a cell needs to run: the job scripts, two smokes, the
tests, one path corrected in two configs and one line moved back in the generation code (section 2). Every
further submission needs the user's word.

The plan and its reasons are in `docs/minimal_rl_accuracy_efficiency_workplan_20261128.md`. Stage B is
`research/hpc/minimal_rl_20261122` (`mrp-forks`), now complete: 208 of the 247 solvable development cases after 17
optimizer steps, 213 after 41 and 208 after 65 (the supervised model: 198; section 10).

## 1. Arms Prepared

1. **`rl_control_noforks.json`** — Exact Stage B config (`lr=2e-5`, `clip_ratio=0.2`, `20/12` draw, `merge_shared_steps=true`) with `forks.enabled: false`, isolating how much of Stage B's gain (`198 -> 213` at step 41) comes from stabilized GRPO alone versus one-step lookahead forks.
2. **`rl_stage_c1_from_sft.json`** — Cold-starts from Supervised SFT (`198/247`), adding:
   - `update.dual_clip_ratio: 3.0`, `kl_on_supervised: true`, `supervised_max_seq_logprob: -0.287682` (`log(0.75)` on full call joint probability),
   - `reward.repeat_tool_error: 0.05` (cap `1.0`),
   - `forks.own_tool_samples: 0` (eliminating the ~90% duplicate branches), `forks.skip_unbeatable_cases: true` (skipping cases where `max_episode_reward - own_return <= min_gain`, saving ~60% of fork GPU-hours with zero truth-boolean access).
3. **`rl_stage_c1_from_stageb.json`** — Parallel warm-start arm from `mrp-forks` best evaluated adapter (`iteration_005` `213/247` or `iteration_008` once complete), paired with a greedy pass over `train_truth_sequences.json` (`out/train_pass_stageb`) to refresh the 502-case failed pool and `kl_reference_adapter` anchored to SFT (`pass_base`).
4. **`rl_stage_c1_deterrence.json`** — Optional probability-gated deterrence arm (`deterrence_weight: 0.5`, `deterrence_harm_margin: 0.25`, `deterrence_min_prob: 0.05`), penalizing harmful branches via sequence unlikelihood **only** where the current policy itself assigns joint call probability $\ge 5\%$.
5. **`rl_stage_c2_efficiency.json`** — Subsequent efficiency arm warm-started from `Stage C1` best adapter, turning on deterministic solver-count costs (`action_cost: 0.02`, `substation_solve_cost: 0.003`, `parameter_fit_cost: 0.005`, `wls_solve_cost: 0.002`) with `forks.min_gain: 0.02` and scalar return floor `forks.min_target_return: 0.55` (excluding failed/unresolved shortcuts purely by scalar reward, evaluated against the measured oracle references of `3.75` actions and `1,692` substation solves on `dev300`).

6. **`rl_stage_c2_accuracy.json`** (added 2026-12-02; section 11): the accuracy arm. It starts from the first
   arm's adapter after 17 optimizer steps and keeps C1's reward; it adds the deterrence rows, an even draw and a
   state beam of two in the forks, which tries the runner-up call at every state.

7. **`rl_stage_c2_from_control.json`** (drafted 2026-12-05; section 13): the fork run from the control's adapter
   after 113 optimizer steps. The accuracy arm's settings from that adapter, with a floor of 0.55 on the return of
   the branch a fork row teaches and the state beam's candidate at an earlier state as a row.

The fifth arm has a config and **no job**: it starts from a stage C1 result that does not exist yet, and its
`forks.min_gain` of 0.02 is below the 0.1 the user set on 2026-11-23. The sixth has a job; its run went out on
2026-12-03 and is complete since 2026-12-05 (section 10). The seventh has a job and is deployed since 2026-12-05:
the training pass of the control's adapter is complete, and its run went out on 2026-12-06 on the user's standing
word (sections 10 and 13).

## 2. What was added to make the cell runnable (2026-11-29)

| File | What it does |
| --- | --- |
| `cell.env` | Paths and the job environment. Everything another cell made is read in place. |
| `stage_rl.sbatch` | One run of the driver, phase by phase from its manifest, as stage B's stage does. `RL_RUN` names the run. |
| `stage_train_pass.sbatch` | What the two runs from stage B read: stage B's adapter, greedy, on the 2,093 training cases a truth-built sequence repairs; and stage B's own evaluation of that adapter as their baseline. |
| `submit_cell.sh`, `status_cell.sh`, `deploy_from_windows.sh` | Submission (chains of 12-hour links), a read-only status, and the deploy, which submits nothing. |
| `rl_stage_c1_from_sft_smoke.json`, `rl_stage_c1_deterrence_smoke.json` | Two small iterations of the first arm and of the deterrence arm. They differ from their runs in size alone. |
| `research/minimal_env/adopt_evaluation.py` | Writes an evaluation the driver made inside a run in the form a run's `baseline_from` reads. |
| `test_cell.py` | 28 tests of the files above (section 8). `test_cell_20261128.py` is the build's own and is unchanged. |

**One path was corrected in two configs.** `rl_stage_c1_from_stageb.json` and `rl_stage_c1_deterrence.json` named
`.../out/forks/iteration_005/evaluation` as `baseline_from`. The driver reads a baseline only from a folder in the
form of `research.minimal_env.evaluate` (`evaluation.json` beside `episodes/`, with that module's settings). An
iteration's folder is not in that form, and the folder named holds no `evaluation.json`, so each run would have
evaluated stage B's adapter a second time (about 1.5 card-hours each) and compared its results with that second
evaluation, not with the one that gave 213. Now the closing job of the training pass copies stage B's 300
episodes, checks that they give the totals stage B recorded, and writes `out/eval_dev300_stageb`; both configs
name that folder. Nothing is evaluated twice. No other setting of any config was changed then.

**The first arm has stage B's seed (the user's word, 2026-11-30).** `rl_stage_c1_from_sft.json` and its smoke had
the build's seed, 20261128; they now have 20261122. A config has one seed: the driver draws each iteration's cases
with it and seeds the sampled episodes, the preservation draw and the update from it. The arm reads the split
stage B read (the supervised model's pass over the training cases), and the code of the draw has not changed since
stage B's commit, so the arm draws stage B's cases in every iteration; `test_cell.py` draws nine iterations under
both configs. The arms from stage B keep 20261128: they draw from the pass of stage B's adapter, another split,
where no seed gives stage B's cases.

**One line of the build's code was moved back.** The build split `generate_text` in
`psse_env/dagger/research_policy_factory.py` into a shared helper, for its candidate decoding. Every rollout,
fork and evaluation generates through that function, whether or not candidates are decoded. Compared line by
line, the function before and its two halves now are the same lines, except that the sampling setting was read
before the prompt is rendered. A policy object is not affected; an existing test of the renderers
(`psse_env/dagger/test_scada_policy_tools.py`), which builds a bare object, failed in three subtests. The setting
is read where it was read before.

**What the configs still read from stage B's source.** Every config names the truth-built sequences and the
development reference under `/scratch/yx3882/minimal_rl_20261122/source`, as stage B's own config does. Both
files are in this cell's source too; every stage compares the two copies before it starts and stops if they
differ.

## 3. What each run changes

`test_cell.py` asserts these differences leaf by leaf.

| Run (`RL_RUN`) | Against | Differs in |
| --- | --- | --- |
| `control_noforks` | stage B | forks off. Same seed, so the same cases are drawn. |
| `c1_from_sft` | stage B | dual clip 3.0; the cap `log 0.75` on a taught call; the KL term on supervised rows; group multiplicity of the preservation rows; `repeat_tool_error` 0.05; `own_tool_samples` 2 to 0; no forks of a case no branch can beat. Same seed (since 2026-11-30), so the same cases are drawn. |
| `c1_from_stageb` | `c1_from_sft` | starts from stage B's adapter after 41 steps; draws by that adapter's own pass over the training cases, with the build's seed (20261128); baseline is stage B's evaluation of it (213); KL reference stays the supervised model; learning rate 2e-5 to 1.5e-5. |
| `c1_deterrence` | `c1_from_stageb` | deterrence rows (weight 0.5, branches at least 0.25 below a greedy return of at least 0.5, call probability at least 0.05, one a state); every case is forked. |
| `c2_accuracy` | `c1_deterrence` | starts from the first arm's adapter after 17 steps and is held to it (no other KL reference); draws by that adapter's own pass, 16 unrepaired and 16 repaired cases; baseline is the first arm's evaluation of it (215); seed 20261202; every iteration evaluated; the forks decode a state beam of two. |
| `c2_from_control` | `c2_accuracy` | starts from the control's adapter after 113 steps and is held to it (no other KL reference); draws by that adapter's own pass; baseline is the control's evaluation of it (218); a fork row teaches only a branch that returns 0.55 or more (`forks.min_target_return`); the state beam's best candidate at an earlier state is a row too (`forks.earlier_beam_rows`). The seed, the draw of 16 and 16, the rate, the beam and the deterrence rows are the accuracy arm's. |

Every run keeps eight samples a case, eight optimizer steps a batch (one in the first update, whose optimizer is
new), the carried optimizer, the clip of 0.2 against the sampler and `forks.min_gain` 0.1. The runs of stage C1
also keep stage B's draw of 20 unrepaired and 12 repaired cases and an evaluation every third iteration; the
accuracy arm changes those two, and the run from the control keeps the accuracy arm's.

## 4. The order of work

Each step on the user's word. The commands run from this branch's checkout.

1. Start the WSL SSH master (`scripts/start_torch_ssh_master.ps1`), then deploy:
   `bash research/hpc/minimal_rl_20261128/deploy_from_windows.sh <commit40>`. It submits nothing and prints
   whether each folder the cell reads in place is there.
2. The first smoke: `submit_cell.sh c1-smoke`. Read it with `status_cell.sh` (section 5).
3. The runs from the supervised model: `submit_cell.sh c1-sft 9` and, if wanted, `submit_cell.sh control 9`. Nine
   iterations are 65 optimizer steps with evaluations after the third, sixth and ninth, as in stages A and B.
   Three iterations (`control 3`, as the control was submitted on 2026-12-02) are 17 steps and the first
   evaluation.
4. For the runs from stage B, once the iteration to start from is settled (section 9; stage B's third
   evaluation is read, section 10): `submit_cell.sh train-pass`, then `submit_cell.sh deterrence-smoke`, then
   `submit_cell.sh c1-stageb 9` and, if wanted, `submit_cell.sh c1-deterrence 9`. The three are refused until the
   training pass has finished.
5. For the accuracy arm (section 11), once the first arm's chain has ended and the cell is deployed again:
   `submit_cell.sh train-pass-c1`, then `submit_cell.sh accuracy-smoke`, then `submit_cell.sh c2-accuracy 3`.
   The smoke and the run are refused until that training pass has finished. Three iterations are 17 optimizer
   steps, each iteration's adapter evaluated.
6. For the fork run from the control (section 13), with this branch deployed (2026-12-05, ee7c325; the run names
   `forks.earlier_beam_rows`, which the source at da9e404 did not hold): `submit_cell.sh train-pass-control`
   (submitted 2026-12-05 at 21:49 UTC, complete 2026-12-06 at 00:18 UTC), then, if wanted,
   `submit_cell.sh from-control-smoke` (left out on the user's word), then `submit_cell.sh c2-from-control 3`
   (submitted 2026-12-06 at 00:21 UTC on the user's standing word, with the pass finished and its two folders
   verified). The smoke and the run are refused until that training pass has finished. Three iterations are 17
   optimizer steps, each iteration's adapter evaluated.

Every run has its own folder, and the runs may run at the same time.

## 5. What each smoke is read for

A smoke is read for what only the model can show, not for a score.

**`c1-smoke`** (two iterations on 3 unrepaired and 1 repaired case by 2 samples, 8 development cases):

- The first update takes one step and the second four with the optimizer carried.
- The fork rows render (`not rendered 0`), the update trains them under the cap and with the KL term (a
  supervised loss above zero, a finite `kl`), and the integrity checks pass.
- `cases no branch can beat, not forked` counts the cases whose greedy episode already ends solved and declared.
- `tokens the dual clip took out of the gradient by step`: expected zero or few on a four-step batch.
- Peak card memory with two workers, and the hours an update takes: the KL term on supervised rows adds a
  reference pass a row.

**`deterrence-smoke`** (two iterations on 2 unrepaired and 4 repaired cases by 2 samples, from stage B's adapter):

- The run loads stage B's adapter as the start and the supervised adapter as the KL reference (`KL reference`).
- `deterrence rows in the update: R of C harmful branches; below the probability 0.05: B`. **How many branches
  pass the gate is not known**: no audit of the workplan counted it. If R is zero, the arm is the arm from stage B
  without the skip.
- `deterrence_selected.json` is beside the update report, and the integrity checks pass.

**`accuracy-smoke`** (two iterations on 2 unrepaired and 3 repaired cases by 2 samples, from the first arm's
adapter after 17 steps). The beam has never run on this model, so the smoke is read for it first:

- The forks decode a beam at every state without an error: `branches` lists `"beam"` above zero, and `"no_call"`
  counts the states where a beam was refused (a prompt that did not fit the card with the beam).
- **How often the runner-up is a new call.** Of the beam's second candidates, how many ran as a branch (the rest
  repeat the forced call of another tool), and how many are the policy's own tool with another object. If few
  are, a beam of three is the next thing to try, with one worker on cards under 120 GB.
- Peak card memory against 68 GB without a beam, on the card the job gets, and whether the stage chose one worker
  or two (`RL_TWO_WORKERS_FROM_MIB_BEAM`, 90,000 MiB).
- The time of the fork phase against the deterrence smoke's (186 and 198 branches for six cases, 17 to 18 s a
  branch), and the seconds a beam takes to decode.
- As in the deterrence smoke: the deterrence rows of both updates, the integrity checks, and the KL reference,
  which here is the adapter the run starts from.

## 6. Cost

Estimates from the card time stages A and B took (GPU samples of their jobs), except the rows marked measured.

| | Card-hours |
| --- | --- |
| Stage A, measured: nine iterations | 67.5 (rollout 1.2 to 2.0 an iteration, update 3.7 to 7.8, an evaluation 1.1 to 1.4) |
| Stage B, measured: iterations 0 to 7, the last update unfinished | 67.8 (rollout with forks 3.5 to 6.8 an iteration, update 1.8 to 5.2, an evaluation 1.5 to 1.7) |
| `control_noforks`, nine iterations | about 35 to 65: stage B's updates and evaluations with stage A's rollouts |
| `c1_from_sft`, `c1_from_stageb`, `c1_deterrence`: nine iterations each | about 55 to 75: stage B (about 8.5 an iteration) less the forks not made (stage B's forks took 2.0 to 3.5 an iteration) |
| The training pass of stage B's adapter (2,093 cases), measured (jobs 25135862 to 25135866) | 8.1 on four H200s with two workers each: 13.9 s of card time a case. The estimate was about 10 on such cards (the supervised model's pass took 17.2 hours of episode time, 29.6 s a case, and stage B's adapter takes about a sixth more actions an episode); the workplan's was 6 to 9 |
| The first smoke, measured (job 25123218) | 1.6: 30 minutes before a preemption and 67 after |
| The deterrence smoke, measured (job 25154254) | 2.5 in one stint on an RTX PRO 6000 Blackwell (the estimate was 1 to 2) |
| `c1_from_sft`, measured: iterations 0 to 2, the third with an evaluation | 3.7 on an H200 (rollout with forks 2.2, update 1.5), 4.8 in three stints (rollout with forks 2.8 on two H200s and a Blackwell card, two preemptions; update 2.0 on the Blackwell card) and 6.5 in one stint on the Blackwell card (rollout with forks 2.7, update 2.3, evaluation 1.6). An update row took 11.5 s on the H200 and 15.2 and 15.8 s on the Blackwell card |
| `c1_from_stageb` and `c1_deterrence`, measured: iteration 0, which has no evaluation | 10.2 and 10.6 on Blackwell cards: rollout with forks 4.8 and 5.3 (sampling about 2 in both; `c1_from_stageb` with one preemption), update 5.2 and 5.3 (one step on 1,067 and 1,082 rows, 17.0 s a row) |
| `c1_from_stageb` and `c1_deterrence`, measured: all they ran, to their cancellation in the forks of iteration 3 (2026-12-02, 02:15 UTC) | 39.6 in 13 stints and 41.3 in 7 stints (33.9 and 40.4 on Blackwell cards, 5.7 and 0.8 on H200s): three iterations with one evaluation, a fourth rollout sampled and 14 and 5 of its cases forked |
| `c1_from_sft`, measured: to the seventh step of its seventh update (2026-12-02, 02:19 UTC) | 46.0 in 11 stints (40.0 on Blackwell cards, 6.0 on H200s) |
| `control_noforks`, three iterations with one evaluation (submitted 2026-12-02) | about 10 to 15: a rollout without forks at stage A's 1.2 to 2.0 an iteration, an update at the first arm's 1.5 to 2.3 (its first three, which hold fork rows the control does not have), one evaluation at 1.6 |
| `control_noforks`, measured: three iterations with one evaluation (job 25374159, 2026-12-02) | 10.7 in three stints on Blackwell cards (two preemptions): a rollout 1.2 to 1.4, an update 1.6 to 1.7 on 369 to 402 rows, the evaluation 1.3 |
| The accuracy arm (section 11): the training pass of the first arm's adapter, its smoke, and three iterations with three evaluations | about 41 to 47: the pass 8 (stage B's adapter took 8.1), the smoke about 3, and about 10 to 12 an iteration (sampling 2, forks of every case with a beam about 4.4, an update of 600 to 800 rows about 3, an evaluation 1.6) |
| The training pass of the first arm's adapter (2,093 cases), measured (jobs 25469466 to 25469470, 2026-12-03) | 10.4 on four RTX PRO 6000 Blackwell cards with two workers each, two of the parts in two stints: 17.8 s of card time a case (stage B's adapter on H200s: 13.9 s) |
| The accuracy arm's smoke, measured (job 25507702, 2026-12-03) | 2.1 in one stint on an RTX PRO 6000 Blackwell (the estimate was about 3): the two rollouts with forks 0.59 and 0.64, the two updates 0.25 and 0.30, the three evaluations of 8 cases 0.09 each; 20.7 and 17.9 s a branch |
| `c1_from_sft`, measured: nine iterations with three evaluations (2026-11-30 to 2026-12-03) | about 72 through 35 preemptions, on three links of which two ended at their 12-hour limit (the estimate was 55 to 75); the last update, 8 steps on 1,318 rows, and the last evaluation, 1.9 in three stints, fell in a night of half-hour stints |
| The fork run from the control (section 13): the training pass of the control's adapter (complete 2026-12-06), then three iterations with three evaluations (submitted 2026-12-06); the smoke is left out on the user's word | about 40 to 45: the pass took 9.6 on Blackwell cards (the first arm's adapter took 10.4 on the same kind, stage B's 8.1 on H200s), the run about 30 to 35 (the accuracy arm, whose forks decode the same beam for every case, took 33.5 through four preemptions) |

The workplan counts the skip of cases no branch can beat as about 60% of the fork time. On stage B's stored fork
records the states that skip covers took 28% to 63% of the branch time, by iteration (measured 2026-11-28).

The first smoke ran at stage B's speed, so the estimates stand: 13.3 and 15.0 s a branch (stage B: 14.6 to 18.6
by iteration) and 14.5 and 16.1 s a row of an update (stage B's four updates that no preemption cut: 14.9 to
17.5). A forked state had 4.6 branches (stage B: 5.9 to 7.0), and one of the four drawn cases was not forked.

**The deterrence arm forks every case**, and its smoke shows the count: about six branches a state, 186 and 198
branches for six cases (17 to 18 s a branch on the Blackwell card). At a run's 32 cases that is about 1,000
branches an iteration, stage B's count (1,004 in its first iteration), against the 558 of the first arm's first
iteration, which skips the cases no branch can beat. That is about one card-hour an iteration more than such an
arm, 7 to 10 over nine iterations, which puts `c1_deterrence` at the top of its row above or somewhat over it.

`submit_cell.sh` counts 8 hours an iteration for the control and 10 for the other runs when it sets the links of a
chain (11 hours of each 12-hour link, plus one spare): 8 links for `control 9`, 4 for `control 3`, 10 for the
others. A link leaves at once when the target is reached.

**The two runs from stage B cost more than the estimate in the fourth row says** (read 2026-11-30, 18:14 and
19:47 UTC; section 10). Stage B's adapter takes 6.48 actions an episode in sampling, and every one of the 32
groups has reward spread, so an update holds about 1,070 rows where the first arm's hold 436 to 506. The size is
the adapter's: stage B's own update from this adapter (its iteration 6) held 1,051 rows and took 5.1 hours. At
10.2 and 10.6 card-hours for the first iteration and three evaluations, nine iterations come to about 95 to
100, not 55 to 75, if the later iterations cost what the first does. Stage B's own iterations 6 to 8, sampled
from this adapter on, took 11.7 to 14.8 hours each from the first sample to the update's report (waits after a
preemption included). The ten links hold 120 hours of running (a preempted link starts its 12 hours again), so
these two chains may end before their ninth iteration; a run goes on from its manifest with the same command,
on the user's word. The first arm is inside its row: 15.0 card-hours for three iterations.

**A link that reaches its 12 hours is followed by a new job, which waits in the queue like any other.** In stage
B's chain the one link that reached its limit (job 24672336, 2026-11-29, 15:03 UTC) was followed 4 hours 51
minutes later. This cell's first two were followed 7 minutes 10 seconds and 38 seconds later (2026-11-30:
`c1_from_sft`, job 25135796 at 20:32 UTC, and `c1_deterrence`, job 25170072 at 20:40 UTC). Beyond the wait, a
handover costs the work in hand at the limit and six to seven minutes of start-up: 24.8 minutes passed between
the last fork case the old link wrote and the first the new one wrote, and 16.4 minutes between two sampled
groups (section 10).

## 7. How a result is read

- Solved of the 247 development cases a truth-built sequence repairs, with the cases gained and lost against the
  run's baseline. The supervised model solves 198; stage B solved 213 after 41 steps (24 gained, 9 lost) and
  208 after 65 (24 gained, 14 lost).
- The runs from stage B are compared with stage B's 213 by the driver. Their comparison with the supervised
  model's 198 is not printed; it is made from the stored episodes.
- `c1_from_sft` against stage B changes seven settings at once and nothing else. It has stage B's seed, so it
  draws stage B's cases in every iteration, and its first rollout samples them from the same adapter with stage
  B's seeds; the two runs part at the first forks and the first update. The control has the same seed, so the
  control against stage B is the forks alone.
- **The control after three iterations** (17 optimizer steps; submitted 2026-12-02) is read against stage B's
  `iteration_002` (208 of 247; the forks alone) and against the first arm's `iteration_002` (215), case by case
  and on both counts: solved, and solved and declared resolved. One pass did not separate those two adapters from
  each other (11 cases against 4, p 0.12), so a control that lands between them is separated from neither.
- **The line to watch in every iteration**: `focus, cases repaired by the starting adapter: ... episodes repaired
  X of 96`. In stage B it read 91, 81, 63 and 75 of 96 in iterations 5 to 8 (sampled by the adapters after 33,
  41, 49 and 57 steps); the evaluation after 65 steps then came out five below the one after 41. This cell has
  no rule that stops a run on it. Its scale is each run's own: the first arm's twelve cases are ones the
  supervised model repairs, and its line starts at 90; those of the two runs from stage B are ones stage B's
  adapter repairs, and theirs starts at 87 (79 and 80 after their first step; section 10).
- Mean actions an episode and the solver calls of an evaluation (`status_cell.sh` prints both).

## 8. Local checks

- `research/hpc/minimal_rl_20261128/test_cell.py` (35 tests: 34 since the accuracy arm was added, 29 before, and
  one since 2026-12-02 for a deploy beside a queued run, which counts the cell's jobs by run and lists what a
  queued job reads of a change): the
  accuracy arm's config against the deterrence arm's, leaf by leaf, and its smoke against it; its three submit
  commands and what each waits for; its stage on stand-ins, with one worker on a card of 80 GB and two on one of
  96 GB; its training pass, which writes to folders of its own and nothing to the first arm's iteration; and a dry
  run of its settings through the real driver, where the stand-in policy answers a state beam. For the rest of
  the file: the scripts parse; other cells' folders are only
  read; the configs differ as section 3 says; the first arm draws stage B's cases in each of nine iterations (on
  a split of the size the supervised model's pass left) and drew others under its former seed; the smokes differ
  from their runs in size alone; the stages run on
  stand-ins for the driver, the evaluation and the adoption (the order of phases, what each run waits for, a
  failed update, the training pass and its closing job); the submit script runs on stand-ins for `sbatch` and
  `squeue` (what each command submits, the links of a chain, what is refused until the training pass is there);
  the status reader reads a run of the real driver with forks, deterrence rows and the dual clip, and shows the
  dual clip's count from the update's clip check (section 10 has why).
- In the same file, a dry run of every run's own settings: the reward, the rows, the forks and the update of each
  of the four run configs, as they are, through the real driver for three iterations. Replaced are the paths, the
  size of the draw (one unrepaired and one repaired case, two steps a batch) and the model: a tiny one with no
  reference adapter, so the KL weight is zero and the bound on the first step's distance from the sampler is off.
  Every update passes its integrity checks; the first takes one step and the later ones carry the optimizer; the
  skip leaves out the cases whose greedy episode ends solved and declared; the deterrence gate is asked of every
  harmful branch.
- In the same file, a preemption: the real driver's update with deterrence rows, the dual clip and the cap is cut
  on the second row of its second step and started again. It trains the rows picked before the cut and ends at
  the adapter of the update that was not cut.
- `research/minimal_env/test_adopt_evaluation.py` (5 tests): an iteration's evaluation becomes the baseline of a
  run that starts from its adapter, with no policy built; the iteration's own folder and the folder of its
  episodes do not; a skipped evaluation, a missing episode, other totals and unrecorded settings are refused.
- In those tests the environment and the scoring are the real ones, on freshly generated cases. The model is a
  stand-in that decides from the observation alone.
- Run on 2026-12-02 for the accuracy arm: this file (34 passed); `research/minimal_env/test_rl_train.py`,
  `tests/test_minimal_candidates_beam.py`, `psse_env/minimal/test_forks.py`,
  `research/minimal_env/test_adopt_evaluation.py` and `test_cell_20261128.py` (61 passed together); and the two
  cells whose tests borrow the driver's stand-ins, `minimal_rl_20261122` (18 passed) and `minimal_rl_20261116`
  (24 passed). The repository's whole suite was not run again: the arm changes no code outside the cell's scripts
  and one stand-in of the driver's tests.
- Run on 2026-12-02 for the deploy beside a queued run (da9e404): this file (35 passed), and six dry runs of the
  deploy script with a stand-in for the connection. The stand-in answers the first check, the queue as told and
  the source's commit, and ends the run at any other remote call.
  1. The first arm's eight jobs in the queue and neither setting: the script stops ("8 job(s) of this cell are
     queued or running on torch: the source is not moved under them").
  2. `DEPLOY_BESIDE=c1_from_sft` and no file named: it lists `cell.env` and `rl_train.py` as differing and not
     named, and stops.
  3. One of the two named: it stops on the other.
  4. A job of the control in the queue as well: it stops on that job.
  5. Both files named: it prints "8 job(s) of c1_from_sft stay queued or running: the source moves beside them",
     builds the bundle (121,027 bytes) and reaches the upload, where the stand-in ends it.
  6. A queue that gives no answer: it stops as before ("squeue gave no answer on torch").
- Run on 2026-12-04 for the row option (`forks.earlier_beam_rows`, section 12): `psse_env/minimal/test_forks.py`,
  `research/minimal_env/test_rl_train.py`, `tests/test_streamlined_v2_forks_and_driver.py`,
  `tests/test_minimal_candidates_beam.py`, `tests/test_zero_rule_invariants.py`, this file and
  `test_cell_20261128.py` (105 passed together); the two cells whose tests borrow the driver's stand-ins,
  `minimal_rl_20261122` (18 passed) and `minimal_rl_20261116` (24 passed); `research/minimal_env/test_fork_probe.py`
  (4 passed) and `research/minimal_env/test_adopt_evaluation.py` (5 passed). Six tests are new and two are extended.
  On records patterned on the first forks: the added row beside the unchanged rows, with its weight, and each case
  where none is added (a return level with or below what going on reaches, a gain within `min_gain`, a candidate the
  environment refused or a look that changes nothing, a forced call, the option off). On the real environment with a
  stand-in policy: the runner-up taught at the first state beside the forced repair after it, and a runner-up that
  repeats a forced call, which is marked on that branch and not taught. Through the driver: a stored case whose
  added row reaches the update with its gain as its weight, and the check of the settings. And the gate on what the
  selection reads: the added rows are the same with every `solved` flag flipped. The repository's whole suite was
  not run again.
- Run on 2026-12-05 for the fork run from the control (section 13): this file (40 passed, five tests new). The new
  ones: the run's config against the accuracy arm's, leaf by leaf, with what the floor means at the run's reward (a
  repair left undeclared returns under it, a declared repair above it at any length the run allows); its three
  submit commands on stand-ins for `sbatch` and `squeue`, and what each waits for; its stage on stand-ins, from the
  control's adapter and with the beam's card memory, and the training pass of the control's adapter, which writes to
  folders of its own and nothing to the control's iteration; and a dry run of its settings through the real driver.
  On the stand-ins of that dry run the accuracy arm's settings teach two fork rows in the first update, a forced
  repair and the hand-off in place of a false claim, and the run from the control teaches the repair alone.
  Extended: both lists of the submit script's commands name every command; the smoke against its run; every other
  run keeps its fork rows without a floor and without early rows; and the status reader prints the count of the
  beam's rows for a report that holds it and no line for one that does not. `psse_env/minimal/test_forks.py` (18
  passed, one new): the floor at the reward's scale, alone and with the early rows, on records patterned on the
  stored forks, among them a way back that ends repaired (kept), a case no branch repairs (no row), a repaired case
  handed off (the claim is kept) and a branch marked as repairing that returns under the floor (no row: the return
  is all the floor reads). And `research/minimal_env/test_rl_train.py`,
  `tests/test_streamlined_v2_forks_and_driver.py`, `tests/test_minimal_candidates_beam.py`,
  `tests/test_zero_rule_invariants.py`, `research/minimal_env/test_fork_probe.py`,
  `research/minimal_env/test_adopt_evaluation.py` and `test_cell_20261128.py` (63 passed together; one test of the
  driver extended with the floor, one new in the last file). No code outside the cell's scripts and the tests was
  changed, so the repository's whole suite and the two cells that borrow the driver's stand-ins were not run again.
- The repository's suite at 1f4b299 (2026-11-29, without the cells' `test_cell.py`, which run one file at a
  time): 3,100 passed, 20 skipped, 547 subtests passed, 1 failed. The one is
  `tests/test_hif_operating_point_regulation.py`, the OpenDSS divergence under load, which passes alone. Before
  section 2's line was moved back the same run had three more failures, the subtests of the renderer test. The
  twelve cells' `test_cell.py` pass (194 tests), and the build's own `test_cell_20261128.py` (3).

## 9. Not checked, and what is open

Not checked:

- **On the real model, the two smokes have run and the first arm's first three updates** (section 10). The
  second is the first batch of full size (eight steps of four groups each), and in it the dual clip took tokens
  out for the first time (8, in three of the eight steps; none in the eleven steps before, none in the third
  update's eight). The deterrence smoke showed the deterrence rows and the start from stage B with another
  adapter as the KL reference. The first updates of the two runs from stage B have run too: one step each, with
  15 deterrence rows among the 1,082 of `c1_deterrence`. Still run with stand-ins and tiny models alone: the cap
  binding on a taught call (the report keeps no count of it), and a batch of eight steps with deterrence rows
  (the second update of `c1_deterrence` is the first).
- **An update's later steps clip against log-probabilities another card may have written** (section 10, the
  first arm's second update). The first step of an update clips against its own forward pass; steps two to eight
  clip against what the sampler recorded. Where a preemption moved the run to another card between the sampling
  and the update, the two differ before the model has moved: by 0.094 on the tokens the model is unsure of in
  that update, with 26 of 2,314 tokens beyond the clip range. The update's check on it passes with room (0.0048
  on average against a limit of 0.2), and nothing was changed for it. The third update, sampled and trained on
  one card, reads 0.008 again.
- **The opening record of a run's log named the starting adapter as `kl_reference`, whatever
  `kl_reference_adapter` says** (the record of the input checks, `research/minimal_env/rl_train.py`). In the
  logs of the runs from stage B that line is wrong: the update reads the config's reference, and its report
  names it (section 10, the deterrence smoke). The record is corrected on this branch after 64c23b8, and on the
  cluster since the deploy of 2026-12-02 (da9e404). The logs written before it keep the old line. The first
  arm's line is the same under both, because its config names no other reference.
- The cluster could not be reached while the cell was prepared. Both points left open then were read at the
  deploy (section 10): stage B's `iteration_005` holds its adapter, `evaluation.json` and 300 episodes, and
  stage B's third evaluation is in.
- The candidate decoding in `psse_env/dagger/research_policy_factory.py` (`generate_candidates`) is off in every
  config (`state_beam_size` 0, `tool_beam_size` 1) and was not reviewed for this cell. The split of
  `generate_text` it brought was (section 2).
- Every cost in section 6.

Settled by the user on 2026-11-30:

1. **The first arm's seed is stage B's** (20261122; section 2).
2. **The runs from stage B start from `iteration_005`** (41 steps, 213, stage B's best evaluated adapter): the
   training pass of that adapter is complete (section 10). A later change of the iteration needs new folders for
   the pass and for the adopted evaluation: the pass skips a case whose episode file is there, whichever adapter
   wrote it (section 10, the reviewer's comment).
3. **The control is left unsubmitted for now** (about 35 to 65 card-hours). It was submitted for three iterations
   on 2026-12-02 (below).
4. **Both runs from stage B run, the deterrence arm too** ("Submit the jobs once the smoke finished."): its
   smoke showed deterrence rows in both updates (section 10).

Settled by the user on 2026-12-02, after the first evaluations of the two runs from stage B (section 10):

1. **Both runs from stage B are cancelled.** They solved 210 and 213 of 247 after 17 steps and declared 183 and
   198 of those resolved, where their start solves 213 and declares 211.
2. **The first arm goes on to its evaluation after 65 steps.**
3. **The control runs for three iterations**: 17 optimizer steps and the evaluation of `iteration_002`, the
   run without forks to set beside the first arm's 215 and stage B's 208 at 17 steps.

Settled by the user on 2026-12-02, about 14:35 UTC (section 11 has the instructions as given):

1. **The spare links of a run that has reached its target may be cancelled**, once its manifest stands at the
   target and the target's evaluation is written.
2. **The first arm finishes its ninth iteration**, for the whole curve at 17, 41 and 65 steps.
3. **The accuracy arm's deploy, training pass and smoke go out in that order** once the first arm has finished
   and its spare links are cleared; the smoke's readout is reported before `c2-accuracy 3` is launched.
4. **The control goes on to nine iterations** (`control 9`), submitted when the training pass has finished and
   the smoke is queued.

Settled by the user on 2026-12-02, about 22:50 UTC ("start the deploy, training pass and smoke now beside the
first arm"; section 11):

1. **The accuracy arm's deploy, training pass and smoke go out now, beside the first arm**, which goes on to
   its evaluation after 65 steps. The rest of the order of 14:35 UTC stands: the smoke's readout is reported
   before `c2-accuracy 3`, `control 9` follows once the training pass has finished and the smoke is queued, and
   the first arm's waiting links are cancelled when its evaluation has closed.

Settled by the user on 2026-12-03, about 15:35 UTC ("Yes, submit it", in answer to "should I submit
`c2-accuracy 3` as drafted?"; section 11):

1. **The accuracy arm's run goes out as drafted** (`c2-accuracy 3`): three iterations from the first arm's
   adapter after 17 steps, the draft's five choices as they are. Submitted at 15:37 UTC (section 10).

Settled by the user on 2026-12-04, about 14:55 UTC ("Yes, submit it", in answer to "Should I submit the control for
six more iterations (about 23 card-hours)?"; section 10):

1. **The control goes on to fifteen iterations** (`control 15`): six more from its manifest at iteration 9, with
   evaluations after 89 and 113 optimizer steps. Submitted at 14:58 UTC (section 10).

Settled by the user on 2026-12-05, about 19:50 UTC ("Yes, let's draft that 3-iteration fork run starting from the
control's 113-step adapter", in answer to "Should I draft that fork run from the control's last adapter (config, job
entries and tests, nothing submitted)?"; section 13):

1. **A fork run from the control's last adapter is drafted**: a config, job entries and tests on this branch,
   nothing on the cluster.
2. **Its settings are the accuracy arm's and not the first arm's**, from `control_noforks/iteration_014` and held to
   that adapter (`beta_kl` 0.04): a draw of 16 and 16 at a rate of 1.5e-5 by that adapter's own training pass, three
   iterations with an evaluation after each, a floor `forks.min_target_return` of 0.55, the state beam of two with
   `forks.earlier_beam_rows`, and `deterrence_weight` 0.5.
3. **The row option of section 12 is on in this run.** On 2026-12-04 the user had left an arm with it unprepared
   ("Not now").

Settled by the user on 2026-12-05, about 21:35 UTC ("Approved. Please go ahead with the following sequence (skipping
`from-control-smoke`)", in answer to "Should I deploy ee7c325 and submit `train-pass-control`?"; section 13 has the
words as given):

1. **The branch is deployed at once, while the queue is empty** (commit ee7c325). Done from 21:41 to 21:49 UTC
   (section 10).
2. **The training pass of the control's adapter goes out** (`train-pass-control`). Submitted at 21:49 UTC and
   complete on 2026-12-06 at 00:18 UTC (section 10).
3. **The run has a standing word**: `c2-from-control 3` is submitted without another question once the pass has
   finished cleanly and `out/train_pass_control_best` and `out/eval_dev300_control_best` are verified in place.
   Section 13 says how the two conditions are read. Both were read and hold, and the run was submitted on 2026-12-06
   at 00:21 UTC (section 10).
4. **The smoke is left out** (`from-control-smoke`).
5. **The config stays as drafted**: the `undo` rows that end repaired stay under the floor of 0.55, and the false
   claim is left to the reward of the sampled episodes.
6. **A watch on the training pass, then on the evaluations after 1, 9 and 17 optimizer steps**, with the solved and
   declared counts, the `undo` calls, the mean actions and the episodes with a damaged healthy object.

Settled by the user on 2026-12-07, about 03:03 UTC ("Yes, submit it", in answer to "Shall I submit
`c2-from-control 6` to continue this run for three more iterations (evaluations after 25, 33 and 41 steps)?";
section 10):

1. **The fork run from the control goes on to six iterations** (`c2-from-control 6`): three more from its manifest
   at iteration 3, with evaluations after 25, 33 and 41 optimizer steps. Submitted at 03:08 UTC (section 10).

Open, all the user's:

1. The fifth arm: its `forks.min_gain` of 0.02 and what its costs make a saved action worth.
2. Where a fork row goes when a repairing call comes early. In the accuracy arm's first forks a beam candidate ended
   in a repair in six unrepaired cases and wrote the row in two; in the other four the row went to a later state
   that repairs as well (section 10). An option that also teaches the beam's candidate at the earlier state is
   drafted on the user's word (`forks.earlier_beam_rows`, section 12): off by default and not deployed. Asked on
   2026-12-04 whether to prepare an arm with the option switched on, the user answered "Not now". On 2026-12-05 the
   user named it among the settings of the fork run from the control, which is drafted with it (section 13). What it
   does to an adapter is still not known: no run has had it.
3. Which other calls at an earlier state should be taught under that option. As drafted, none: not the forced calls
   that end repaired before a kept row (8 in the first forks, section 12), and not a runner-up call that repeats a
   call the forks had already run at the state (a forced tool in the policy's own decoding, an outcome of `finish`).
   Such a repeat is marked from this change on (`state_beam_rank`), so the next forks can be read both ways.
4. What else follows from the control's evaluations (section 10: 216 of 247 without forks after 65 steps and 218
   after 113, with the cleanest episodes). Of the two things that could be run, the control past nine iterations is
   settled, submitted and complete (`control 15`, above). The other, a fork run from the control's last adapter, is
   drafted, deployed, submitted on the user's word on 2026-12-06 and through its three iterations since 2026-12-07:
   its evaluations after 1, 9 and 17 optimizer steps read 217, 220 and 222 of 247 against the 218 of its start, none
   of them separated from it in one pass. On the user's word of 2026-12-07 it goes on to six iterations, with
   evaluations after 25, 33 and 41 steps (above). The first of them reads 224 of 247, 12 gained and 6 lost against
   the 218, and is again not separated from it in one pass. The second reads 216, 11 gained and 13 lost against the
   218 and 1 gained and 9 lost against the 224, in an evaluation written whole on an H200: the count turned down
   after the 224, and one pass does not part the adapter from the card. The third reads 218, 11 gained and 11 lost
   against the 218, on Blackwell cards and an A100: the run ends at the count of its start, with the 224 after 25
   steps its highest, and on the same six draws GRPO alone reads 223 after 41 steps (sections 10, 13 and 14).
5. The steps of that run are settled since 2026-12-05, about 21:35 UTC (above): the deploy, the training pass and
   the run's submission are taken, and the smoke is left out. Its continuation to six iterations is settled since
   2026-12-07 and submitted (above). What is still the user's: anything else on the cluster, and what follows the
   run.
6. What teaches the hand-off under the floor. With `forks.min_target_return` at 0.55 no fork row teaches `finish`
   with `unresolved` in place of a false claim; the reward of the sampled episodes still prices the claim (-0.5),
   and the deterrence rows do not concern it. The control's last adapter ends 55 of the 300 development cases with a
   false claim (section 13). For this run the user left it as drafted on 2026-12-05 (above); the run's three
   evaluations show what the false claims do without such rows: 57, 53 and 53 over the 300 cases against the start's
   55, so they stay where they were; after 25 steps they read 49, after 33 steps 55 again and after 41 steps 53
   (section 10).

## 10. Cluster record

**Deployed 2026-11-29, 22:43 to 22:55 UTC, on the user's word ("Yes, deploy")**, with
`deploy_from_windows.sh f1939205c1bd464c6d676367eef1d2bf9e2ee436`. The cell's source was cloned from stage B's (at
600049b) and moved to f193920 by a bundle of 187,714 bytes. Every check of the deploy passed: the supervised
adapter, its development evaluation and its training pass are there; the two files the configs name in stage B's
source are the files this cell's source holds; stage B's `iteration_005` holds its adapter, `evaluation.json` and
300 episodes; both suites have the planned checksums. **Nothing was submitted**, and no job of this user was
queued. (This record was committed after the deploy: the cluster's source holds the README as of f193920.)

Read after it, without writing anything there: the source is at f193920 with nothing changed; no script and no
config holds a carriage return, and every script passes `bash -n`; the nine sources this cell runs that changed
since stage B's commit parse under the job environment's Python (3.12.13; this machine runs 3.13);
`status_cell.sh` runs. An ssh call took about 30 s that evening, so the deploy took 11 minutes.

**Submitted 2026-11-29, 23:53 UTC, on the user's word ("Yes, submit it")**: `submit_cell.sh c1-smoke`, which is
`mrc-c1_from_sft_smoke`, job 25123218, from the source at f193920: two small iterations of the first arm in one
job with a four-hour limit. It started within two minutes, on ga020. Section 5 says what it is read for.

**The first smoke, read 2026-11-30, 01:38 UTC: complete, and every point of section 5 holds.** Job 25123218 took
1.6 card-hours in two stints with two workers each: 30 minutes on an A100 of 80 GB (ga020), cut by a preemption
during the forks of the first iteration, and 67 minutes on an RTX PRO 6000 Blackwell of 96 GB (gr104). After the
preemption the rollout phase sampled no group a second time and kept the fork case written before the cut. No log
holds a traceback or a memory failure, and the job left with its completion marker.

| | Iteration 0 | Iteration 1 |
| --- | --- | --- |
| Sampled episodes | 8 in 4 groups | 8 in 4 groups |
| Sampled episodes repaired: of the 3 cases the starting adapter leaves unrepaired; of the 1 it repairs | 0 of 6; 2 of 2 | 0 of 6; 2 of 2 |
| Groups whose samples differ in reward | 4 | 1 |
| Cases forked; not forked, as no branch can beat them | 3; 1 | 3; 1 |
| Forked states, branches | 22, 102 | 17, 78 |
| Unrepaired greedy episodes that one forced step repairs | 3 of 3 | 3 of 3 |
| Fork rows in the update, of the branches kept | 4 of 4, none unrendered | 4 of 4, none unrendered |
| Rows: sampled with an advantage, preservation, fork | 40, 0, 4 | 8, 13, 4 |
| Optimizer steps (rows a step) | 1 (44), new optimizer | 4 (9, 4, 7, 5), optimizer carried from step 1 to 5 |
| Policy loss by step | 0.049 | 0.0013, 0, 0, 0 |
| Supervised loss by step | 0.513 | 0.537, 0, 2.339, 0.148 |
| KL to the supervised model by step | 0 | 0.0007, 0.0000001, 0.0003, 0.0088 |
| Gradient norm by step | 2.52 | 1.67, 0.00001, 1.08, 0.98 |
| Tokens the dual clip took out of the gradient | 0 | 0 in each step |
| First step against the sampled log-probabilities: mean distance (limit 0.2), largest, tokens beyond the clip range | 0.0064, 0.44, 9 of 723 | 0.00009, 0.006, 0 of 151 |
| Integrity checks | ok, no failure, no warning | ok, no failure, no warning |
| Update | 11.8 minutes, 16.1 s a row | 6.0 minutes, 14.5 s a row |
| Forks, the workers' summed time | 0.42 h, 15.0 s a branch | 0.29 h, 13.3 s a branch |
| The 8 development cases, solved (before any update: 4) | 4, none gained or lost | 5, one gained, none lost |

Against section 5:

- **One step, then four with the optimizer carried.** Yes.
- **The fork rows render and train, the KL is finite, the integrity checks pass.** Yes. The KL of the first step
  is exactly zero because the model is its own reference there; it is above zero from the second update on.
- **The zeros of the second update come from the smoke's size.** A step holds whole groups, and four groups went
  into four steps. Three groups had no reward spread, so their rows are preservation rows: no advantage, the KL
  term alone. The case that was not forked has no fork row either, so its step (the second) had a gradient norm
  of 0.00001. A run puts 32 groups into eight steps.
- **`cases no branch can beat, not forked`**: one in each iteration, the one drawn case whose greedy episode ends
  solved and declared.
- **The dual clip took no token out** in any of the five steps. The largest distance from the sampler was 0.44 in
  the logarithm, and the dual clip acts from log 3 = 1.10. It has still not acted on the real model.
- **Memory**: 66,361 MiB at the peak with two workers (the evaluations and the rollout with forks), the same on
  both cards, which leaves about 15 GB of an 80 GB card. An update, one process, peaked at about 38 GB.
- **Time**: section 6. The reference pass the KL term adds on fork rows does not show in the time a row at this
  share of fork rows (4 of 44 and 4 of 25).

What the smoke does not show:

- **Whether the cap `log 0.75` ever binds.** The report keeps no count of taught calls at the cap. In the first
  step of a batch it cannot bind: a taught call is another tool than the model's own first choice at that
  state, so the model gives it at most 0.5. It can bind only in a later step of a batch, after earlier steps
  have moved the model.
- The dual clip acting, a batch of full size, the deterrence rows and the start from stage B (section 9).
- **A score.** Eight development cases and five optimizer steps say nothing about the arm.

One number to keep: the first update trained, on the Blackwell card, rows sampled on the A100 before the
preemption. Its recomputed log-probabilities lay 0.0064 from the sampled ones on average (0.06 on the tokens the
model is unsure of), against 0.00009 in the second update, sampled and trained on one card. Stage B's first
steps lay between 0.0005 and 0.0051, and the limit is 0.2.

**Correction to the status script (2026-11-30, the user's finding).** `status_cell.sh` took the dual clip's count
from the update's on-policy check. That record holds a counter of the same name which nothing fills: the
on-policy check is recorded without the advantage, and only the clip check counts the tokens the dual clip takes
out. The line read zero whatever happened. The smoke's reading above stands on another read: the two update
reports themselves, read on 2026-11-30 at 01:41 UTC, hold zero in the clip check of each of the five steps. The
script reads the clip check since the commit that changed the seed (64c23b8), and it says so when a run has no
dual clip. Read again with the corrected script on 2026-11-30 at 02:55 UTC, the smoke's two lines are `[0]` and
`[0, 0, 0, 0]`.

**Redeployed 2026-11-30, 02:45 to 02:51 UTC, on the user's word**, with
`deploy_from_windows.sh 64c23b88a2747c0659100e677a3ec4a13c1c1bc3`: the source moved from f193920 to 64c23b8 by a
bundle of 11,930 bytes. Every check of the deploy passed, and no job of the cell was queued. The commit holds the
first arm's seed and the corrected status script (section 2). Read after it, without writing anything there:

- The source is at 64c23b8 with nothing changed, and every script parses.
- The first arm, its smoke and stage B's config hold the same seed, training suite, starting adapter, samples a
  case and focus settings.
- **The draw is stage B's.** Recomputed from the deployed config on the split of the supervised model's pass (502
  unrepaired and 1,591 repaired cases of the 2,093 with a sequence), each of the nine iterations draws the 32
  cases stage B recorded (`out/forks/iteration_00N/roots.json`), in the same order. Under the former seed an
  iteration shared at most one case with stage B's.
- The baseline the run adopts is the supervised model's evaluation of the development cases (198 solved): its
  settings and its adapter are the run's.

**Submitted 2026-11-30, 02:53 UTC, on the user's word ("Redeploy, then submit c1-sft 9 and train-pass (leave
control unsubmitted for now)")**, from the source at 64c23b8:

| Command | Jobs |
| --- | --- |
| `submit_cell.sh c1-sft 9` | `mrc-c1_from_sft`, from iteration 0 to 9: ten links, jobs 25135796 to 25135805, each after the one before it |
| `submit_cell.sh train-pass` | `mrc-train-pass`: four parts, jobs 25135862 to 25135865, and the closing job 25135866 after them |

Read at 02:56 UTC: the first link of the run started within a minute, on an H200 (gh112), with two workers. It
took the supervised model's evaluation as its baseline (198 of the 247 a truth-built sequence repairs) and began
its first rollout at 02:56:21. All four parts of the pass were running three minutes after their submission
(gh112 and gh115).

**The training pass closed 2026-11-30, 05:05 UTC** (read at 05:06 UTC). No preemption and no traceback in any of
its five jobs.

- The four parts ran from 02:56 to between 04:55 and 05:01 UTC on H200s (gh112 and gh115), two shards at a time
  each: 8.1 card-hours for the 2,093 cases (13.9 s of card time a case), at 91% to 96% mean utilization and
  67.8 GB at the peak.
- The closing job (25135866) took 2.5 minutes on an RTX PRO 6000 Blackwell (gr103). Its first step adopted stage
  B's evaluation of the adapter: 300 episodes copied to `out/eval_dev300_stageb`, and the totals of the copy are
  the totals stage B's driver wrote (compared again after the job: equal). That is 213 of the 247 development
  cases a truth-built sequence repairs (168 of the 184 the rule expert solves, 45 of the 63 only the truth-built
  sequence repairs), 211 strict, 51 false claims and 5.22 actions an episode. It then wrote the pass's summary.

Stage B's adapter (`iteration_005`) against the supervised model on the 2,093 training cases with a truth-built
sequence, both greedy under the same settings:

| | Supervised model | Stage B's adapter |
| --- | ---: | ---: |
| Repaired | 1,591 | 1,747 |
| Left unrepaired (the pool a run from the adapter draws 20 cases an iteration from) | 502 | 346 |
| Gained / lost against the supervised model | | 248 / 92 |
| Strict | 1,564 | 1,691 |
| Repaired and declared resolved | 1,590 | 1,681 |
| Repaired, then declared unresolved | 1 | 66 |
| False resolved | 267 | 149 |
| Declared unresolved on an unrepaired case | 217 | 175 |
| Budget exhausted | 18 | 22 |
| Episodes with a damaged healthy object (objects damaged) | 160 (302) | 171 (265) |
| Tool errors (episodes with one) | 643 (279) | 667 (239) |
| True errors repaired, of 4,450 | 3,877 | 4,092 |
| Mean actions | 4.41 | 5.12 |

Repaired cases by class:

| Class | Cases | Supervised model | Stage B's adapter | Difference |
| --- | ---: | ---: | ---: | ---: |
| `cb2_dangling` | 120 | 53 | 106 | +53 |
| `cb2_mixed` | 90 | 40 | 74 | +34 |
| `meter_rx2` | 201 | 131 | 160 | +29 |
| `cb2_split` | 90 | 44 | 70 | +26 |
| `rx_cb_meter` | 254 | 194 | 212 | +18 |
| `rx2_distant` | 201 | 158 | 167 | +9 |
| `meter_on_rx` | 130 | 110 | 118 | +8 |
| `rx_cb_shared_bus` | 114 | 81 | 88 | +7 |
| `rx2_adjacent` | 177 | 142 | 143 | +1 |
| `rx_cb_distant` | 273 | 211 | 212 | +1 |
| `control_rx` | 93 | 90 | 88 | -2 |
| `rx_cb_same_line` | 150 | 150 | 147 | -3 |
| `control_cb` | 100 | 98 | 93 | -5 |
| `control_meter` | 100 | 89 | 69 | -20 |

- The three two-breaker classes hold 113 of the net gain of 156: 137 of their 300 cases were repaired before and
  250 are now. The three single-error classes lose 27 (277 of 293 before, 250 now), 20 of them in
  `control_meter`.
- This is not a held-out score. Stage B's six updates up to this adapter were made on 192 of these cases (120
  the supervised model leaves unrepaired and 72 it repairs). The held-out score is the development evaluation
  above: 213 against 198.
- What the runs from stage B read is there: a pool of 346 unrepaired and 1,747 repaired cases
  (`out/train_pass_stageb`) and the baseline of 213 (`out/eval_dev300_stageb`). `submit_cell.sh` no longer
  refuses `deterrence-smoke`, `c1-stageb` and `c1-deterrence`. None is submitted.

**A reviewer's comment on the pass, passed on by the user on 2026-11-30.** Both of its points about the code
are right:

- The adoption is the closing job's first step, after the parts. It loads no model and could have run before
  them. A refusal there would have lost nothing of the pass, since the closing job alone is rerun, and it did
  not refuse.
- `research.minimal_env.evaluate` skips a case whose episode file is there, and an episode file names no
  adapter. A pass resumed in the same folder for another adapter would mix the two under the new adapter's name.
  With the summary written the gap is closed for this folder: the driver refuses a pass of another adapter, and
  the adoption refuses a folder adopted from another iteration. A change of the iteration still needs new
  folder names (section 9). No guard was added.

**The run's first rollout, read 2026-11-30, 05:06 UTC.** The rollout phase took 2.2 hours on the H200 with two
workers (02:56 to 05:06 UTC, no preemption, 90% mean utilization, 67.2 GB at the peak), and the first update
began. The run's `iteration_000/roots.json` is byte for byte stage B's (read at 05:08 UTC): the cases, the
adapter and the sampling seeds are those of stage B's first iteration.

- Sampled: 256 episodes in 32 groups, 102 repaired, 85 false claims, 56 declared unresolved, 13 out of budget,
  5.41 actions an episode. The samples of 21 groups differ in reward.
- Of the 20 cases the supervised model leaves unrepaired, 6 have a repaired sample (12 of 160 episodes). Of the
  12 it repairs, **90 of 96 episodes are repaired** (the line to watch; stage B's iterations 5 to 8: 91, 81, 63
  and 75).
- Forks: 12 cases were not forked, as no branch can beat them. The others gave 171 states and 558 branches in
  2.03 hours of the workers' summed time (13.1 s a branch). Stage B's first iteration forked the same cases from
  170 states with 1,004 branches in 4.32 hours, so this run's forks took 47% of that time.
- 28 states have a branch to teach (stage B's first update had 27 fork rows), and 15 of them repair an
  unrepaired case. One forced step repairs 14 of the 20 unrepaired greedy episodes. By tool: `finish` 11, `undo`
  6, `inspect` 5, `correct_parameters` 3, `correct_topology` 3. Margins run from 0.11 to 1.51 with a median of
  0.98. Every forced prefix is canonical (387 of 387).

**Submitted 2026-11-30, 06:00 UTC, on the user's word ("Yes, submit it")**: `submit_cell.sh deterrence-smoke`,
which is `mrc-c1_deterrence_smoke`, job 25154254, from the source at 64c23b8: two small iterations of the
deterrence arm in one job with a four-hour limit. It is the first run of the cell to start from stage B's
adapter, with the supervised adapter as the KL reference, and the first to read the pool the training pass made.
Section 5 says what it is read for. It started within a minute, on gr101. The two runs from stage B
(`c1-stageb`, `c1-deterrence`) wait for its reading. **The user's word for them, 2026-11-30: "Submit the jobs
once the smoke finished."** Read as: once it has finished cleanly (its completion marker, no traceback, both
updates through their integrity checks, the start from stage B's adapter with the supervised adapter as the KL
reference). If it shows no deterrence row in either update, `c1-deterrence` is held for the user.

**The run's first update, read 2026-11-30, 06:37 UTC: one step on 436 rows, and every integrity check passed.**
Iteration 0 took 3.7 card-hours on the H200 (rollout with forks 2.2, update 1.5). Stage B's first iteration is
the same 32 cases from the same adapter under the same seeds, so the two stand side by side:

| | This run, iteration 0 | Stage B, iteration 0 |
| --- | ---: | ---: |
| Sampled episodes repaired, of 256 | 102 | 99 |
| Of the 160 on cases the supervised model leaves unrepaired (cases with a repaired sample, of 20) | 12 (6) | 9 (4) |
| Of the 96 on cases it repairs | 90 | 90 |
| False resolved; declared unresolved; out of budget | 85; 56; 13 | 90; 52; 15 |
| Mean actions | 5.41 | 5.45 |
| Unrepaired greedy episodes; those one forced step repairs | 20; 14 | 20; 14 |
| Cases not forked, as no branch can beat them | 12 | no such skip |
| Forked states; branches | 171; 558 | 170; 1,004 |
| Forks, the workers' summed time | 2.03 h | 4.32 h |
| Branches kept to teach (those that repair an unrepaired case) | 28 (15) | 27 (14) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology` | 11, 6, 5, 3, 3 | 12, 5, 4, 3, 3 |
| Rows: sampled with an advantage, preservation, fork | 354, 54, 28 | 348, 54, 27 |
| Policy loss; supervised loss; gradient norm before clipping | 0.087; 0.639; 5.33 | 0.034; 0.580; 4.56 |
| First step against the sampled log-probabilities: mean distance, on the tokens the model is unsure of, largest | 0.00054, 0.0079, 0.74 | 0.00078, 0.0094, 0.71 |
| Tokens beyond the clip range | 7 of 22,118 | 11 of 15,664 |
| Tokens the dual clip took out | 0 | no dual clip |
| Update | 1.40 h, 11.5 s a row | 1.77 h, 14.9 s a row |

- **The draw and the greedy episodes are stage B's; the sampled episodes are close, not equal.** By class the
  same cases end unrepaired and the same ones are repaired by one forced step. The sampled episodes differ in
  places (102 against 99 repaired): a sampled token is not reproducible across cards and builds, and one that
  differs sends its episode another way.
- **The forks cost 47% of stage B's** for one more kept branch: 446 fewer branches, from the 12 cases that are
  not forked and from `forks.own_tool_samples` 0 (no further samples of the model's own tool at a state).
- **The losses are not on one scale with stage B's.** This build's reward also charges repeated tool errors (the
  mean reward of the sampled episodes is 0.029 against 0.064), so the advantages differ.
- **The dual clip took no token out.** The largest distance from the sampler was 0.74 in the logarithm, and the
  dual clip acts from log 3 = 1.10. It has still not acted on the real model.
- **Memory**: the update, one process, peaked at 40.0 GB on the card; the rollout with two workers at 67.2 GB.
- Not shown yet: a batch of eight steps (iteration 1), where the optimizer is carried, the KL term is above
  zero and the cap on a taught call can bind.

The deterrence smoke at that read (06:37 UTC, 36 minutes in, on gr101 with two workers): it started from stage
B's adapter, solved 6 of its 8 development cases before any update, and is in its first rollout.

**The deterrence smoke, read 2026-11-30, 08:33 UTC: complete, and every point of section 5 holds.** Job 25154254
took 2.5 card-hours in one stint on an RTX PRO 6000 Blackwell of 96 GB (gr101, 06:00 to 08:31 UTC) with two
workers. No preemption, no traceback, and the job left with its completion marker.

| | Iteration 0 | Iteration 1 |
| --- | --- | --- |
| Sampled episodes | 12 in 6 groups | 12 in 6 groups |
| Sampled episodes repaired: of the 2 cases the starting adapter leaves unrepaired; of the 4 it repairs | 0 of 4; 7 of 8 | 2 of 4; 5 of 8 |
| Groups whose samples differ in reward | 5 | 6 |
| Cases forked (this arm skips none) | 6 of 6 | 6 of 6 |
| Forked states, branches | 31, 186 | 34, 198 |
| Unrepaired greedy episodes that one forced step repairs | 2 of 2 | 1 of 1 |
| Fork rows in the update, of the branches kept | 5 of 5 (`finish` 3, `inspect` 1, `undo` 1) | 4 of 4 (`finish` 3, `undo` 1) |
| Harmful branches (at least 0.25 below a greedy return of at least 0.5), all in 4 of the 6 cases | 48 | 33 |
| By tool | `finish` 38, `correct_topology` 3, `correct_parameters` 3, `inspect` 2, `correct_measurements` 1, `undo` 1 | `finish` 30, `correct_parameters` 1, `correct_measurements` 1, `undo` 1 |
| How far below the greedy return: least, median, most | 0.50, 1.46, 1.75 | 0.48, 0.99, 1.76 |
| Left out, below the probability 0.05 | 41 | 27 |
| **Deterrence rows in the update** | **7** (`finish` 5, `correct_parameters` 2) | **6** (`finish` 5, `undo` 1) |
| The model's probability of a deterred call | 0.055 to 0.386 | 0.069 to 0.144 |
| Rows: sampled with an advantage, preservation, fork, deterrence | 44, 6, 5, 7 | 73, 0, 4, 6 |
| Optimizer steps (rows a step) | 1 (62), new optimizer | 4 (29, 28, 17, 9), optimizer carried from step 1 to 5 |
| Policy loss by step | 0.0011 | 0.169, 0.125, 0.0008, 0.066 |
| Supervised loss by step (the fork and the deterrence rows) | 0.163 | 0.198, 0.084, 0.0088, 0.0025 |
| KL to the supervised model by step | 0.275 | 0.277, 0.439, 0.411, 0.275 |
| Gradient norm by step | 1.84 | 2.83, 1.79, 0.90, 1.19 |
| Tokens the dual clip took out of the gradient | 0 | 0 in each step |
| First step against the sampled log-probabilities: mean distance (limit 0.2), largest, tokens beyond the clip range | 0.0013, 0.12, 0 of 919 | 0.0020, 0.23, 1 of 437 |
| Integrity checks | ok, no failure, no warning | ok, no failure, no warning |
| Update | 14.6 minutes, 14.1 s a row | 21.8 minutes, 15.7 s a row |
| Forks, the workers' summed time | 0.93 h, 18.1 s a branch | 0.94 h, 17.1 s a branch |
| The 8 development cases, solved (before any update: 6) | 6, none gained or lost | 6, none gained or lost |

Against section 5:

- **The start is stage B's adapter and the KL reference is the supervised adapter.** The baseline, the first
  rollout and the first update name `minimal_rl_20261122/out/forks/iteration_005/adapter`, and both update
  reports name `minimal_sft_20261115/out/pass_base/training/lora` as the KL reference. The model shows it too:
  the KL of the very first step is 0.275, where a run whose reference is its own start has exactly zero (the
  first smoke, the first arm). **One line of the log says otherwise**: the opening record of the input checks
  prints the starting adapter as `kl_reference`. That record took `initial_adapter` whatever
  `kl_reference_adapter` says; the update takes the config's reference (section 9).
- **Deterrence rows: 7 of 48 harmful branches in the first update and 6 of 33 in the second** pass the gate (15%
  and 18%). No candidate lacked its stored observation, failed to render or was over the input limit. Every
  branch at or above the probability 0.05 became a row, so no state had two of them.
- **`deterrence_selected.json` is beside each update report**, written before the first optimizer step (5.0 and
  3.9 minutes into the update phase, after the pass that reads each candidate's probability), and holds the 7
  and the 6 branches with their probabilities. **The integrity checks pass** in both updates: every row once (62
  of 62, 83 of 83), finite losses and gradient norms, no provenance mismatch.
- One step, then four with the optimizer carried, as in the first smoke. The dual clip took no token out: the
  largest distance from the sampler was 0.50 in the logarithm, and it acts from log 3 = 1.10.

What the 13 deterrence rows are:

- **9 are `finish` with `unresolved`**, 8 of them at the last state of a greedy episode that ends repaired and
  declared resolved. There the call costs 0.5, and the model gives it a probability of 0.055 to 0.144. This is
  the weakness stage B's adapter showed on the training pass: 66 repaired cases declared unresolved, against 1
  under the supervised model.
- The other four end 1.3 to 1.5 below the greedy return: `finish` with `resolved` one step before the greedy
  episode's end (probability 0.39), two `correct_parameters` calls (0.056 and 0.197) and one `undo` to version 0
  (0.072).

What the smoke shows beyond section 5:

- **In the runs from stage B the KL term pulls from the first step.** The reference is the supervised model and
  the start is 41 optimizer steps away from it, so the term is 0.275 before the adapter has moved (stage B's
  next update from that adapter recorded 0.15 to 0.24 a step, on its own rows). In the first arm the term is
  zero at the start.
- **The size of the arm at a run's draw**, from the smoke's rates (two iterations of six cases, so a rough
  count). The harmful branches come from the cases whose greedy episode ends repaired and declared: 12 and 8 a
  case here, and 1.75 and 1.5 rows a case. A run draws 12 cases the adapter repairs, which gives about 100 to
  145 harmful branches and about 18 to 21 deterrence rows an iteration, beside about 28 fork rows and 350
  sampled rows.
- **Memory**: 66,990 MiB at the peak with two workers. The cost of forking every case is in section 6.

What the smoke does not show:

- **A score.** Six of eight before and after both updates says nothing about the arm.
- **Whether deterring `finish` with `unresolved` on repaired states also changes what the model declares on
  unrepaired ones.** The run's evaluations show it: the false claims (51 at the baseline of 213) beside the
  cases repaired and declared.

**Submitted 2026-11-30, 08:38 UTC, on the user's word ("Submit the jobs once the smoke finished.")**, from the
source at 64c23b8, after the reading above (clean, with deterrence rows in both updates) and with the first-arm
run going on:

| Command | Jobs |
| --- | --- |
| `submit_cell.sh c1-stageb 9` | `mrc-c1_from_stageb`, from iteration 0 to 9: ten links, jobs 25169978 to 25169987, each after the one before it |
| `submit_cell.sh c1-deterrence 9` | `mrc-c1_deterrence`, from iteration 0 to 9: ten links, jobs 25170072, 25170074, 25170076 to 25170080, 25170084, 25170086 and 25170087, each after the one before it |

Read at 08:46 UTC: both first links started within three minutes of their submission, each on an RTX PRO 6000
Blackwell with two workers (gr102 at 08:39:47, gr101 at 08:41:07). The input checks passed in both. Each drew 32
cases for its first iteration (256 episodes) from the pool the training pass made (346 unrepaired and 1,747
repaired cases). **Each took stage B's evaluation as its baseline in about 20 seconds, with nothing evaluated a
second time**: 213 of the 247 development cases a truth-built sequence repairs, from `out/eval_dev300_stageb`
(section 2). The first rollouts began at 08:45 UTC.

**The first-arm run at that read: two preemptions since its first update, no failure.** The job was cut at
06:42 UTC on gh112, 3.6 minutes into iteration 1's rollout, and at 08:26 UTC on gh102 (an H200), 1 hour 37
minutes into it. Slurm requeued it both times, and it went on at 06:47 and at 08:32 UTC, the second time on an
RTX PRO 6000 Blackwell (gr104). The rollout goes on from what is written: the 32 groups are sampled, and the
forks continue (10 forked cases written at 08:33 UTC). No traceback. Its second update, the first batch of eight
steps, is still to come.

**The run's second update, read 2026-11-30, 11:39 UTC: eight steps on 458 rows with the optimizer carried, and
every integrity check passed.** It is the first batch of full size on the real model. Iteration 1 took 4.8
card-hours in three stints (rollout with forks 2.8, update 2.0). The 32 groups were sampled on an H200 (gh102,
07:02 to 07:55 UTC), 10 cases were forked there, and after the second preemption an RTX PRO 6000 Blackwell
(gr104) forked the other 22 and ran the whole update (09:33 to 11:32 UTC). The run's `iteration_001/roots.json`
is byte for byte stage B's, so the two iterations stand side by side again, each sampled by its own adapter
after one step:

| | This run, iteration 1 | Stage B, iteration 1 |
| --- | ---: | ---: |
| Sampled episodes repaired, of 256 | 96 | 96 |
| Of the 160 on cases the supervised model leaves unrepaired (cases with a repaired sample, of 20) | 9 (5) | 11 (5) |
| Of the 96 on cases it repairs | 87 | 85 |
| False resolved; declared unresolved; out of budget | 109; 48; 3 | 113; 41; 6 |
| Mean actions | 4.84 | 4.98 |
| Greedy episodes repaired, of 32; unrepaired ones that one forced step repairs | 11; 18 of 21 | 12; 17 of 20 |
| Cases not forked, as no branch can beat them | 11 | no such skip |
| Forked states; branches | 155; 582 | 152; 950 (823 ran) |
| Forks, the workers' summed time | 2.41 h | 4.02 h |
| Branches kept to teach (those that repair an unrepaired case) | 33 (18) | 29 (17) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology`, `correct_measurements` | 14, 5, 4, 5, 4, 1 | 11, 4, 4, 5, 5, 0 |
| Rows: sampled with an advantage, preservation, fork | 403, 22, 33 | 412, 26, 29 |
| Optimizer steps (rows a step), the optimizer carried from step 1 to 9 | 8 (52, 52, 81, 105, 28, 52, 31, 57) | 8 (47, 76, 39, 64, 48, 115, 42, 36) |
| Policy loss by step | -0.088, 0.011, 0.024, 0.320, 0.002, 0.036, -0.033, 0.038 | -0.016, 0.031, 0.021, -0.024, 0.013, 0.098, -0.027, 0.044 |
| Supervised loss by step | 0.689, 1.098, 0.281, 0.426, 0.026, 0.105, 0.194, 0.826 | 0.805, 0.612, 0.474, 0.266, 0, 0.200, 0.542, 0.186 |
| KL to the supervised model by step | 0.006, 0.011, 0.010, 0.004, 0.002, 0.584, 0.117, 0.066 | 0.006, 0.008, 0.002, 0.018, 0.132, 0.024, 0.862, 0.058 |
| Gradient norm before clipping by step | 3.40, 3.12, 1.87, 2.73, 0.96, 2.15, 2.26, 2.46 | 3.50, 2.22, 2.39, 2.88, 3.44, 2.29, 2.32, 1.68 |
| Rows cut to the row bound; the largest row norm before it | 41 of 458; 733 | 43 of 467; 199 |
| Tokens beyond the clip range by step | 26, 26, 64, 31, 13, 53, 21, 58 (292 of 19,075, 1.5%) | 0, 47, 17, 47, 38, 47, 37, 24 (257 of 17,172, 1.5%) |
| Tokens the dual clip took out by step | 0, 0, 0, 1, 0, 3, 0, 4 | no dual clip |
| Update, on an RTX PRO 6000 Blackwell in both | 1.93 h, 15.2 s a row | 2.02 h, 15.6 s a row |

- **The points the first update could not show.** The optimizer is carried from `iteration_000/optimizer.pt`
  (steps 1 to 9, no new one). The KL to the supervised model is above zero in every step, 0.002 to 0.58; its
  mean over the eight steps is 0.10 against stage B's 0.14, and its largest step (0.58, the sixth) is below
  stage B's (0.86, the seventh). Whether the cap on a taught call bound is not recorded (section 9).
- **The dual clip acted for the first time on the real model.** It took 8 sampled tokens out of the gradient: 1,
  3 and 4 in the fourth, sixth and eighth step. Each is a token of a sample that scored below its group's mean
  and that the model, moved by the earlier steps, gives more than three times the sampled probability.
- **After one step each, the two adapters sample the same draw alike**: 96 of 256 episodes repaired in both, and
  by class no count differs by more than one. The line to watch reads 87 of 96 (90 in iteration 0; stage B's
  iteration 1: 85).
- **The forks cost 60% of stage B's** (47% in iteration 0) for four more kept branches: 11 cases are not forked
  and no further sample of the model's own tool is run.
- **The update ran at stage B's speed on the same card type**, so the reference pass the KL term adds on fork
  rows does not show at 33 fork rows of 458. A row took 11.5 s on the H200 in iteration 0.
- **One row had a gradient norm of 733 before the row bound**, in the first step (stage B's largest in this
  iteration: 199). The bound holds a row to 1.0, a fork row to 1.0 times its weight (at most 1.73 here), and it
  cut 41 of the 458 rows, as many as in stage B (43 of 467).
- **Memory**: the update peaked at 40.5 GB on the card, at 95% mean utilization.

**One number to keep from it: the update trained on another card type than the one that sampled.** All 32 groups
were sampled on the H200 and all eight steps ran on the Blackwell card. At the first step, before the model has
moved, the recomputed log-probabilities lay 0.0048 from the sampled ones on average and 0.094 on the decision
tokens (those sampled with a probability below 0.99: 118 of the step's 2,314), with a largest distance of 0.41
and 26 tokens beyond the clip range of log 1.2 = 0.18. The update's check on it passes with room: the limit is
0.2 on the average.

| Update | Sampled on; first step on | Mean distance | On the decision tokens | Tokens beyond the clip range |
| --- | --- | ---: | ---: | ---: |
| `c1_from_sft`, iteration 0 | H200; the same card | 0.0005 | 0.008 | 7 of 22,118 |
| `c1_from_sft`, iteration 1 | H200; Blackwell | 0.0048 | 0.094 | 26 of 2,314 |
| `c1_from_sft`, iteration 2 (read 18:14 UTC) | Blackwell; the same card | 0.0008 | 0.008 | 1 of 2,574 |
| `c1_from_stageb`, iteration 0 (read 19:47 UTC) | Blackwell (gr102); another Blackwell card (gr103) | 0.0020 | 0.011 | 28 of 24,829 |
| `c1_deterrence`, iteration 0 (read 19:47 UTC) | Blackwell; the same card | 0.0020 | 0.011 | 28 of 24,829 |
| `c1_from_sft`, iteration 3 (read 2026-12-01, 05:39 UTC) | Blackwell (gr104); another Blackwell card (gr103) | 0.0019 | 0.022 | 5 of 3,029 |
| `c1_from_stageb`, iteration 1 (read 2026-12-01, 05:37 UTC) | Blackwell (gr103); H200 (gh132, then gh112) | 0.0036 | 0.022 | 13 of 2,671 |
| `c1_deterrence`, iteration 1 (read 2026-12-01, 05:37 UTC) | Blackwell (gr101, then gr103); Blackwell (gr103) | 0.0013 | 0.008 | 0 of 2,746 |
| `c1_from_sft`, iteration 4 (read 2026-12-01, 10:22 UTC) | Blackwell (gr103); the same card | 0.0024 | 0.015 | 3 of 2,347 |
| `c1_from_sft`, iteration 5 (read 2026-12-01, 15:52 UTC) | Blackwell (gr103); the same card | 0.0017 | 0.011 | 3 of 3,005 |
| First smoke, iteration 0 | A100; Blackwell | 0.0064 | 0.060 | 9 of 723 |
| First smoke, iteration 1 | Blackwell; the same card | 0.0001 | 0.002 | 0 of 151 |
| Deterrence smoke, iterations 0 and 1 | Blackwell; the same card | 0.0013, 0.0020 | 0.007, 0.010 | 0 of 919, 1 of 437 |
| Stage B, iterations 0 to 8 | several card types across its stints | 0.0005 to 0.0051 | 0.008 to 0.032 | 0 to 28 |

- **What the update does with the distance.** Its first step clips against its own forward pass
  (`first_step_baseline` is `own`), so the ratio there is exactly one and the distance does not enter. Steps two
  to eight clip against the sampled log-probabilities (`clip_reference` is `sampler`), so on their rows the
  ratio holds this numerical distance beside the model's movement: a token off by more than 0.18 is clipped or
  weighted as if the model had moved.
- **Over the batch it does not show.** 1.5% of the tokens lie beyond the clip range, which is stage B's share in
  an iteration sampled and trained on one card type (gr106, then gr103). The dual clip is out of its reach: it
  acts from log 3 = 1.10, and the largest numerical distance was 0.41.
- **The card type is not the whole of it.** In this cell the two updates trained on another card type than the
  one that sampled have the largest distances on the decision tokens (0.060 and 0.094), and the five on one card
  lie at 0.002 to 0.010. Stage B does not order that simply: its iteration 2 (sampled on a Blackwell card, first
  step on an H200) reads 0.030, and its iteration 3 (two Blackwell cards, gr106 and gr105) 0.032. The check
  compares the training forward pass with the cached decoding pass, which differ on one card too.
- **The three updates read on 2026-12-01 lie between.** The second update of `c1_from_stageb`, sampled on a
  Blackwell card and begun on H200 cards, reads 0.022 on the decision tokens; so does the first arm's fourth, on
  two Blackwell cards; the second of `c1_deterrence`, sampled and trained on Blackwell cards, reads 0.008. Their
  averages (0.0013 to 0.0036) are far inside the check's limit of 0.2. The first arm's fifth update (read 10:22
  UTC), sampled and trained on one card, reads 0.015 on the decision tokens and 0.0024 on average: above the
  0.002 to 0.010 of the earlier updates on one card, and as far inside the limit.
- Nothing was changed for it, and a queued chain's settings do not change. Every update report holds the number
  (`update.clip_check[0]`), so a later reading can be set beside it.

**The three runs at that read (11:43 UTC).** `c1_from_sft` is in iteration 2's rollout on gr104 since 11:34 UTC;
the update of iteration 2 takes it to 17 optimizer steps, and its first evaluation follows (stage B at 17 steps:
208 of 247). `c1_from_stageb` (gr102) and `c1_deterrence` (gr101) are in their first rollout with no preemption:
each has its 32 groups sampled (by 10:56 UTC, two hours after the start) and is forking, 10 and 9 cases written
with 396 and 360 branches. Their first updates, one step each, follow the forks.

**The cell's first evaluation, read 2026-11-30, 18:14 UTC: after 17 optimizer steps `c1_from_sft` solves 215 of
the 247 development cases a truth-built sequence repairs, 24 gained and 7 lost against the supervised model's
198.** It is one greedy pass of the 300 development cases with the adapter of iteration 2 (16:35 to 18:05 UTC,
1.5 hours with two workers on gr104). The baseline is the supervised model's stored evaluation, the one stage B
compared with (the same actions in all 300 cases), so stage B's evaluations stand beside it case by case. The
four columns on the right count all 300 cases, as in stage B's table below.

| Adapter | Optimizer steps | Solved of 247 | Strict | Gained / lost against the supervised model (exact McNemar p) | False resolved | Episodes with a damaged healthy object | Tool errors | Mean actions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Supervised model | 0 | 198 | 198 | | 72 | 27 | 88 | 4.45 |
| **`c1_from_sft`, `iteration_002`** | 17 | **215** | 211 | 24 / 7 (0.003) | 53 | 23 | 96 | 4.97 |
| Stage B, `iteration_002` | 17 | 208 | 205 | 18 / 8 (0.08) | 61 | 32 | 109 | 4.97 |
| Stage B, `iteration_005` | 41 | 213 | 211 | 24 / 9 (0.01) | 51 | 23 | 121 | 5.22 |
| Stage B, `iteration_008` | 65 | 208 | 206 | 24 / 14 (0.14) | 30 | 16 | 126 | 6.45 |

- **It is the highest evaluation so far, and one pass does not separate it from stage B.** On the 247 cases
  this adapter solves 11 that stage B's adapter after 17 steps does not, and misses 4 that one solves (p 0.12).
  Against stage B's best adapter (41 steps) the counts are 9 and 7 (p 0.80). 17 of its 24 gained cases are among
  the 18 stage B gained in 17 steps, and 4 of its 7 lost among stage B's 8.
- **By group**: 168 of the 184 cases the rule expert solves (supervised model 161; stage B 164 and 168 after 17
  and 41 steps) and 47 of the 63 only a truth-built sequence repairs (37; 44 and 45). Of the gained cases 14 are
  ones the rule expert solves and 10 are not; all seven lost are ones it solves. No adapter solves one of the 53
  cases neither repairs.
- **The gain is in the cases with two breaker errors**: 27 of 35 against 15 (stage B: 23, then 27), 13 of the 24
  gained. In all 13 the episode looks at the substation a second time and corrects the topology again
  (`inspect`, `correct_topology`, `inspect`, `correct_topology`, `finish` in ten, with a parameter correction
  before the second look in three). The supervised model went on to a parameter correction after its first
  topology correction in twelve of them and repeated `correct_topology` to the action limit in one. Three more
  gained cases are `rx_cb_distant` ones that now add the parameter correction after the topology correction,
  where the supervised model stopped and claimed resolved.

| Class (its solvable cases) | Supervised model | `c1_from_sft`, 17 steps | Stage B, 17 steps | Stage B, 41 steps | Stage B, 65 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cb2_dangling` (14) | 6 | 12 | 11 | 12 | 12 |
| `cb2_mixed` (11) | 4 | 6 | 4 | 7 | 8 |
| `cb2_split` (10) | 5 | 9 | 8 | 8 | 7 |
| `control_cb` (12) | 12 | 12 | 11 | 12 | 12 |
| `control_meter` (12) | 11 | 10 | 9 | 8 | 10 |
| `control_rx` (11) | 11 | 10 | 10 | 11 | 10 |
| `meter_on_rx` (16) | 13 | 15 | 14 | 15 | 16 |
| `meter_rx2` (20) | 15 | 17 | 17 | 18 | 16 |
| `rx2_adjacent` (26) | 20 | 22 | 22 | 21 | 17 |
| `rx2_distant` (24) | 21 | 21 | 20 | 21 | 19 |
| `rx_cb_distant` (30) | 26 | 29 | 29 | 28 | 27 |
| `rx_cb_meter` (29) | 25 | 23 | 24 | 24 | 25 |
| `rx_cb_same_line` (18) | 18 | 18 | 18 | 17 | 18 |
| `rx_cb_shared_bus` (14) | 11 | 11 | 11 | 11 | 11 |
| All (247) | 198 | 215 | 208 | 213 | 208 |

- **The seven lost**, each solved by the supervised model in five to seven actions:
  - Two run to the action limit on `correct_topology`: `r0_c19207e4273d` (`rx_cb_meter`, 13 in a row after its
    second look) and `r0_c83a69b4802b` (`cb2_mixed`, 15 in a row). The supervised model has one such episode,
    among the gained (`r0_37d75bce0a1b`); both evaluations count 3 episodes out of budget.
  - Two claim resolved with two of three errors repaired and one healthy object damaged: `r0_9f52b7579104` and
    `r0_a7014fc5a4e1`, both `rx_cb_meter`.
  - Three hand off unresolved with two to four healthy objects damaged. `r0_007c37519b53` (`control_meter`)
    undoes its first meter correction and goes on to two parameter corrections. `r0_02d0e946f124`
    (`rx2_distant`) and `r0_5ece9cbee024` (`control_rx`) open with a topology correction, in cases whose errors
    are line parameters.
  - Stage B's adapter after 17 steps loses four of the seven too: `r0_007c37519b53`, `r0_9f52b7579104`,
    `r0_a7014fc5a4e1` and `r0_c83a69b4802b`.
- **Claims**: every solved case is declared resolved (215 of 215; stage B after 65 steps 181 of 208). False
  resolved 53 of 300 (supervised model 72; stage B 61 and 51), of which 13 on the 247 (27; 21 and 15). Declared
  unresolved 29 (27), out of budget 3 (3).
- **Partial credit, a read-out**: 538 of the 643 injected errors are repaired, 83.7% (supervised model 520,
  80.9%; stage B after 17 steps 537): breakers 171 of 188 (159), lines 262 of 346 (256), meters 105 of 109
  (105). Of the unsolved episodes 70 repair some errors (86) and 14 none (15). 42 healthy objects are damaged in
  23 episodes (51 in 27; stage B after 17 steps 49 in 32).
- **What an episode costs**: 4.97 actions on average (4.45; stage B 4.97) and, over the 300 cases, 3,213
  substation solves, 965 WLS solves, 493 parameter fits and 139 measurement repairs (2,907, 899, 431 and 133).
  `undo` is called 75 times in 72 episodes (27 in 27; stage B 67 in 67 after 17 steps and 307 in 153 after 65).
- **The 32 solvable cases still unsolved**: 16 hand off unresolved, 13 claim resolved, 3 run out of budget; 16
  are cases the rule expert solves. By class: `rx_cb_meter` 6, `cb2_mixed` 5, `rx2_adjacent` 4, `meter_rx2`,
  `rx2_distant` and `rx_cb_shared_bus` 3 each, `cb2_dangling` and `control_meter` 2 each, and one each in
  `cb2_split`, `control_rx`, `meter_on_rx` and `rx_cb_distant`. One of stage B's three evaluated adapters
  solves 13 of them, the supervised model 7.

**The run's third update (iteration 2), 14:14 to 16:31 UTC: eight steps on 506 rows, optimizer steps 9 to 17,
every integrity check passed.** The iteration ran in one stint on gr104, 6.5 card-hours (rollout with forks 2.7,
update 2.3, evaluation 1.6). `iteration_002/roots.json` is byte for byte stage B's again, each run sampling with
its own adapter after nine steps:

| | This run, iteration 2 | Stage B, iteration 2 |
| --- | ---: | ---: |
| Sampled episodes repaired, of 256 | 140 | 140 |
| Of the 160 on cases the supervised model leaves unrepaired (cases with a repaired sample, of 20) | 55 (14) | 49 (15) |
| Of the 96 on cases it repairs | 85 | 91 |
| False resolved; declared unresolved; out of budget | 61; 52; 4 | 56; 61; 3 |
| Mean actions | 5.25 | 5.18 |
| Greedy episodes repaired, of 32; unrepaired ones that one forced step repairs | 19; 10 of 13 | 17; 12 of 15 |
| Cases not forked, as no branch can beat them | 19 | no such skip |
| Forked states; branches | 159; 396 | 153; 1,054 (905 ran) |
| Forks, the workers' summed time | 2.34 h | 4.83 h |
| Branches kept to teach (those that repair an unrepaired case) | 17 (11) | 23 (12) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology`, `correct_measurements` | 6, 3, 2, 1, 3, 2 | 11, 3, 4, 2, 2, 1 |
| Rows: sampled with an advantage, preservation, fork | 468, 21, 17 | 489, 18, 23 |
| Optimizer steps (rows a step), the optimizer carried from step 9 to 17 | 8 (53, 66, 86, 55, 61, 56, 75, 54) | 8 (70, 46, 65, 71, 74, 94, 55, 55) |
| Policy loss by step | -0.036, 0.383, 0.019, 0.017, 0.092, 0.062, 0.027, -0.001 | -0.002, -0.060, -0.024, 0.012, 0.327, 0.074, 0.469, 0.025 |
| Supervised loss by step | 0.232, 0, 0.244, 0.134, 0.567, 0.255, 0.061, 0.083 | 0.352, 0.149, 0.108, 0.124, 0.085, 0.442, 0, 0.101 |
| KL to the supervised model by step | 0.093, 0.031, 0.083, 0.035, 0.048, 0.057, 0.087, 0.111 | 0.102, 0.040, 0.101, 0.101, 1.234, 0.098, 0.193, 0.068 |
| Gradient norm before clipping by step | 2.62, 1.20, 1.85, 1.86, 2.88, 2.11, 2.92, 0.95 | 2.66, 2.06, 2.62, 2.59, 1.55, 2.04, 1.90, 2.00 |
| Rows cut to the row bound; the largest row norm before it | 30 of 506; 41.5 | 32 of 530; 1,386 |
| Tokens beyond the clip range by step | 1, 22, 18, 25, 30, 27, 45, 38 (206 of 19,916, 1.0%) | 7, 11, 11, 36, 27, 56, 36, 34 (218 of 17,394, 1.3%) |
| Tokens the dual clip took out by step | 0 in all eight | no dual clip |
| Update | 2.22 h, 15.8 s a row, on the card that sampled | cut by a preemption after its fifth step, so no time to set beside it |

- **The line to watch reads 85 of 96 (90 and 87 in iterations 0 and 1; stage B's same iteration 91), and one
  case makes the difference.** `r0_5106950fad0a` is repaired in none of its eight samples; stage B's adapter
  after the same nine steps repairs it in six (one meter correction and `finish` is enough there). Here six of
  the eight samples make a meter correction, take it back with `undo` and go on to further corrections, two
  open with a parameter correction, and all eight claim resolved. The run's greedy episode of the case is unrepaired too
  (it hands off unresolved). The other three missing episodes are single samples of three cases, two of them
  the very samples stage B's adapter misses.
- **The KL to the supervised model stays low**: 0.03 to 0.11 a step, 0.07 on average (stage B's same update
  0.04 to 1.23, 0.24 on average).
- **The dual clip took nothing out.** A step's largest distance from the sampler reached 2.55, but no token of a
  sample below its group's mean was given more than three times its sampled probability.
- **The first step's distance from the sampler is back at the one-card level**: 0.0008 on average and 0.008 on
  the decision tokens (250 of the step's 2,574), with one token beyond the clip range. The iteration was sampled
  and trained on one card; iteration 1, sampled on an H200 and trained on this card, read 0.094 (the table
  above).
- **The forks cost 48% of stage B's** (396 branches in 2.34 hours of the workers' time against 905 run in 4.83)
  for 17 kept branches against 23: 19 of the 32 cases are not forked. Stage B kept 11 `finish` branches, this
  run 6.
- **Memory**: the update peaked at 40.4 GB on the card, at 96% mean utilization.

**The two runs from stage B at that read: both in their first update, one optimizer step on 1,067 and 1,082
rows.** Nothing is wrong in either: no traceback, 96% and 97% mean utilization, 40 GB on the card.

- **One draw, one rollout.** `iteration_000/roots.json` is equal in the two runs (32 cases) and the rollouts
  have the same totals: of 256 episodes 125 repaired (105 of them declared resolved), 38 false resolved, 108
  declared unresolved, 5 out of budget, 85 with a damaged healthy object, 6.48 actions on average. All 32
  groups have reward spread.
- **The line to watch starts at 87 of 96**, with a repaired sample in each of the 12 cases. On the 20 cases
  stage B's adapter leaves unrepaired, 38 of 160 episodes are repaired, in 13 cases.
- **Forks**: 12 of the 32 greedy episodes are repaired, and one forced step repairs 15 of the other 20.
  `c1_from_stageb` does not fork 11 cases and runs 863 branches in 5.44 hours of the workers' time;
  `c1_deterrence` forks all 32 and runs 1,139 in 6.74. Both keep the same 32 branches to teach, 17 of which
  repair an unrepaired case: `finish` 17, `undo` 9, and two each of `inspect`, `correct_parameters` and
  `correct_topology`, with margins of 0.11 to 1.74 (median 0.56). Here the skip saves 24% of the branches and
  loses no kept branch.
- **Deterrence**: the fork records of `c1_deterrence` hold 93 harmful branches, and 15 are selected for
  deterrence rows (`deterrence_selected.json`, written nine minutes into the update phase): the 15 rows its
  update holds above the other run's. The update's report will say what held the other 78 back.
- **Why the update is long.** A run's first update is one step, as its optimizer is new. Stage B's adapter takes
  6.48 actions an episode in sampling (the first arm's second and third rollouts: 4.84 and 5.25), every group
  is informative, and the 256 episodes hold 1,659 stored steps. That makes 1,067 and 1,082 rows against the 436
  of the first arm's first update, about five hours at 17 s a row on the Blackwell cards. The updates began at
  13:42 and 14:01 UTC; 960 and 896 rows were done at 18:20 UTC, which puts their ends near 18:50 and 19:15 UTC.
- **Time limits.** `c1_from_stageb` was preempted once (12:45 UTC on gr102, 17 forked cases written) and went
  on at 12:50 UTC on gr103. The first link of `c1_deterrence` reaches its 12 hours at 20:40 UTC, the first
  arm's present stint at 20:32 UTC and `c1_from_stageb`'s at 00:50 UTC; the next link of each chain follows
  (`afterany`) and goes on from the manifest, a rollout from its case files and an update from its checkpoint.
  Section 6 has what this size means for the cost of the two runs.

**The three runs at that read (18:20 UTC).** `c1_from_sft` is in iteration 3's rollout on gr104 since 18:06 UTC;
its next evaluation follows iteration 5 (41 optimizer steps; stage B there: 213 of 247). `c1_from_stageb`
(gr103) and `c1_deterrence` (gr101) are in the update of iteration 0. Nine links wait behind each running job.
The control is not submitted.

**The first updates of the two runs from stage B, read 2026-11-30, 19:47 UTC: one optimizer step each, on 1,067
and 1,082 rows, and every integrity check passed.** The reports were written at 18:50 and 19:17 UTC, and neither
update was cut. The third column is stage B's own iteration 6, the one it sampled with the same adapter
(`iteration_005`), on another draw and with eight steps:

| | `c1_from_stageb`, iteration 0 | `c1_deterrence`, iteration 0 | Stage B, iteration 6 |
| --- | ---: | ---: | ---: |
| Sampled episodes repaired, of 256 | 125 | 125 | 146 |
| False resolved; declared unresolved; out of budget | 38; 108; 5 | 38; 108; 5 | 30; 102; 2 |
| Mean actions | 6.48 | 6.48 | 6.56 |
| Of the 96 on cases the pool counts as repaired | 87 | 87 | 81 |
| Of the 160 on cases it counts as unrepaired (cases with a repaired sample, of 20) | 38 (13) | 38 (13) | 65 (18) |
| Greedy episodes repaired, of 32; unrepaired ones that one forced step repairs | 12; 15 of 20 | 12; 15 of 20 | 20; 9 of 12 |
| Cases not forked, as no branch can beat them | 11 | none: the arm forks every case | no such skip |
| Forked states; branches run | 206; 863 | 206; 1,139 | 204; 1,192 |
| Forks, the workers' summed time | 5.44 h | 6.74 h | 7.07 h |
| Branches kept to teach (those that repair an unrepaired case) | 32 (17) | 32 (17) | 19 (9) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology`, `correct_measurements` | 17, 9, 2, 2, 2, 0 | 17, 9, 2, 2, 2, 0 | 7, 8, 1, 0, 3, 0 |
| Harmful branches; below the probability 0.05; deterrence rows | not used | 93; 78; 15 | none |
| Rows: sampled with an advantage, preservation, fork, deterrence | 1,035, 0, 32, 0 | 1,035, 0, 32, 15 | 1,032, 0, 19, 0 |
| Optimizer steps | 1, the optimizer new | 1, the optimizer new | 8 (steps 41 to 49) |
| Policy loss | 0.089 | 0.089 | 0.019 to 0.161 by step |
| Supervised loss | 0.209 | 0.211 | 0 to 0.305 by step |
| KL to the supervised model | 0.222 | 0.225 | 0.149 to 0.239 by step |
| Gradient norm before clipping | 3.82 | 3.80 | 1.43 to 2.88 by step |
| Rows cut to the row bound; the largest row norm before it | 8 of 1,067; 300 | 8 of 1,082; 288 | 28 of 1,051; 25.5 |
| First step's distance from the sampler: mean; on the decision tokens; tokens beyond the clip range | 0.0020; 0.011; 28 of 24,829 | 0.0020; 0.011; 28 of 24,829 | 0.0020; 0.010; 1 of 3,463 |
| Tokens the dual clip took out | 0 | 0 | no dual clip |
| Update | 5.05 h, 17.0 s a row | 5.11 h, 17.0 s a row | 5.11 h, 17.5 s a row |
| Card during the update: peak memory; mean utilization | 40.2 GB; 97% | 40.3 GB; 98% | |

The two rows on the pool are not one scale across the columns: the two runs split the training cases by stage
B's adapter's own pass (1,747 repaired, 346 unrepaired), stage B by the supervised model's (1,591 and 502).

- **The two runs trained on the same sampled episodes, token for token.** They have one seed and one starting
  adapter, and both sampled on RTX PRO 6000 Blackwell cards (gr102 and gr101). The 256 stored episodes of the
  two runs hold the same 24,829 sampled tokens in the same 1,659 steps, with the same rewards (compared
  directly), and the policy loss agrees to the last digit. After this step the two adapters differ by what the
  15 deterrence rows add to it: the fork rows are the same 32 in both, so the skip cost `c1_from_stageb` no
  kept branch.
- **The size is the adapter's.** Stage B's own update from this adapter held 1,051 rows and took 5.11 hours.
  The first arm's updates hold 436 to 506 rows: its episodes are shorter (4.84 and 5.25 actions in its second
  and third rollouts, against 6.48) and five to eleven of its 32 groups have no reward spread.
- **The KL to the supervised model is 0.22 at the first step**, where a run that starts at its reference reads
  exactly zero. Both reports name the supervised adapter as the reference. Stage B's eight steps from this
  adapter read 0.15 to 0.24.
- **Deterrence rows at a run's size: 15 of 93 harmful branches, in 11 cases.** The 93 lie in 11 of the 12 cases
  whose greedy episode ends repaired, at 46 states: 81 are `finish` calls, 4 `correct_parameters`, 3
  `correct_topology`, 2 `inspect`, 2 `undo` and 1 `correct_measurements`, with a harm of 0.50 to 2.81 (median
  1.33). The adapter gives 78 of them a probability below 0.05, and those make no row. Of the 15 rows:
  - 11 are `finish` with `unresolved` at the last state of a repaired episode (probability 0.055 to 0.120, harm
    0.5): the weakness the training pass showed in this adapter (66 cases repaired and then handed off).
  - One is `finish` with `resolved` one step early (probability 0.39, harm 1.49).
  - Two are `correct_parameters` calls right after the first look (probability 0.056 and 0.197, harm 1.49 and
    1.33), and one is an `undo` back to the start (probability 0.069, harm 1.53).
  - The smoke's six cases had put a run at about 100 to 145 candidates and 18 to 21 rows.
- **The dual clip took nothing out**: the largest distance from the sampler is 0.67, and it acts from 1.10.
- **The first step's distance from the sampler is the same on two cards of one type as on one card**: 0.0114 on
  the decision tokens (4,288 of 24,829) in both runs. `c1_from_stageb` was sampled on gr102 and trained on gr103
  after its preemption; `c1_deterrence` ran on gr101 throughout. The rows are in the table of distances above.
- **Cost**: iteration 0 took 10.2 and 10.6 card-hours (section 6).

**The first arm at that read, from its group files** (the rollout of iteration 3 closes after its forks, so its
summary is not written yet). The adapter after 17 steps, the one the evaluation above is of, sampled the 32
groups from 18:06 UTC on (all written by 19:44 UTC): 154 of 256 episodes repaired (stage B's same iteration,
the same cases: 154). **The line to watch reads 89 of 96** (stage B: 90), after 85 in iteration 2, and 65 of the 160
episodes on the cases the supervised model leaves unrepaired are repaired (stage B: 64). The seven missing
episodes are in four cases, and stage B's adapter misses six in three of the same four.

**Where the three runs stand (19:50 UTC), and the ends of their links.**

| Run | At | Its link ends at its 12 hours |
| --- | --- | --- |
| `c1_from_sft` (job 25135796, gr104) | iteration 3: forks, after 17 optimizer steps | 20:32 UTC, most likely in those forks |
| `c1_from_stageb` (job 25169978, gr103) | iteration 1: sampling since 18:53 UTC, 14 of 32 groups | 00:50 UTC on 2026-12-01 (the 12 hours count from its requeue) |
| `c1_deterrence` (job 25170072, gr101) | iteration 1: sampling since 19:19 UTC, 5 of 32 groups | 20:40 UTC, in that rollout |

The next link of each chain follows the end of the one before it (`afterany`) and goes on from the manifest: a
rollout from its case files, an update from its checkpoint. It is a new job and waits for a card (section 6).
A link that starts while the one before it is still closing would leave at once (the stage's check counts the
running and the completing jobs of its name); no log of this cell or of stage B shows that. Nine links wait
behind each running job, no traceback, and the preemptions stand at 2, 1 and 0. The control is not submitted.

**The first two link ends, read 2026-11-30, 21:06 UTC: the next link of each chain started within minutes and
went on from the saved files.** Neither new link left at once, and no log has a traceback.

| | `c1_from_sft` | `c1_deterrence` |
| --- | --- | --- |
| The link that reached its 12 hours | job 25135796 on gr104, at 20:32:05 UTC (its third stint, after two preemptions) | job 25170072 on gr101, at 20:40:37 UTC |
| Where the run was | iteration 3, forks: 22 of 32 cases written | iteration 1, sampling: 22 of 32 groups written |
| The next link | job 25135797 on gr106, a card of the same type, from 20:39:15 UTC | job 25170074 on gr101, from 20:41:15 UTC |
| Wait in the queue | 7 minutes 10 seconds | 38 seconds |
| From the job's start to the card at work | about 7 minutes | about 6 minutes |
| The old link's last file and the new link's first | 20:29:20 and 20:54:09 UTC: 24.8 minutes | 20:37:08 and 20:53:31 UTC: 16.4 minutes (3.6 between groups at the median) |
| What the new link did | found the 32 sampled groups (the rollout call took 14 s and sampled none), finished the forks at 21:00:32 UTC and began the update at 21:01:52 UTC | went on sampling: 28 groups at 21:13 UTC |

- **The risk named above did not occur**: neither new link found a job of its name still running or closing.
- **What a handover costs beyond the wait**: the work in hand when the limit came (the fork cases or the groups
  the two workers were in) and the start-up, about ten minutes together in both runs.
- Eight, nine and eight links now wait behind the running jobs of `c1_from_sft`, `c1_from_stageb` and
  `c1_deterrence`, each on its dependency.

**The first arm's fourth rollout is closed (21:01 UTC), and it reads as stage B's did on the same cases.** The
adapter after 17 optimizer steps sampled it, and the run's own summary gives the numbers read from the group files
above. The run's four rollouts, with stage B's same iterations in brackets (one draw of 32 cases in both):

| | Iteration 0 | Iteration 1 | Iteration 2 | Iteration 3 |
| --- | ---: | ---: | ---: | ---: |
| Sampled episodes repaired, of 256 | 102 (99) | 96 (96) | 140 (140) | 154 (154) |
| Repaired and declared resolved | 102 (99) | 96 (96) | 139 (136) | 151 (144) |
| False resolved | 85 (90) | 109 (113) | 61 (56) | 37 (37) |
| Declared unresolved | 56 (52) | 48 (41) | 52 (61) | 68 (75) |
| Out of budget | 13 (15) | 3 (6) | 4 (3) | 0 (0) |
| Episodes with a damaged healthy object | 48 (50) | 58 (63) | 44 (46) | 50 (43) |
| Tool errors | 296 (314) | 159 (189) | 141 (142) | 127 (153) |
| Mean actions | 5.41 (5.45) | 4.84 (4.98) | 5.25 (5.18) | 5.59 (5.68) |
| Groups with reward spread, of 32 | 21 (21) | 26 (25) | 27 (28) | 31 (31) |
| The line to watch: repaired of 96 on the cases the supervised model repairs | 90 (90) | 87 (85) | 85 (91) | 89 (90) |
| Repaired of 160 on the cases it leaves unrepaired | 12 (9) | 9 (11) | 55 (49) | 65 (64) |
| Greedy episodes repaired, of 32 | 12 (12) | 11 (12) | 19 (17) | 23 (22) |
| Unrepaired greedy episodes that one forced step repairs | 14 of 20 (14 of 20) | 18 of 21 (17 of 20) | 10 of 13 (12 of 15) | 5 of 9 (7 of 10) |
| Cases not forked, as no branch can beat them (stage B forks every case) | 12 | 11 | 19 | 23 |
| Branches run | 558 (852) | 582 (823) | 396 (905) | 282 (1,046) |
| Forks, the workers' summed time in hours | 2.03 (4.32) | 2.41 (4.02) | 2.34 (4.83) | 1.72 (5.75) |
| Branches kept to teach | 28 (27) | 33 (29) | 17 (23) | 9 (14) |
| Kept branches that repair an unrepaired case | 15 (14) | 18 (17) | 11 (12) | 5 (7) |
| Rows of the update | 436 (429) | 458 (467) | 506 (530) | not begun (775) |

- **The line to watch is back at 89 of 96** after 85, with a repaired sample in each of the 12 cases. Stage B's
  four rollouts read 90, 85, 91 and 90, so neither run shows a fall here yet; stage B's came in iterations 6 to 8
  (81, 63, 75).
- **False claims fall as stage B's did** (85, 109, 61, 37 of 256), and the handoffs rise (56 to 68; stage B 52
  to 75). This run hands off 3 of its 154 repaired episodes as unresolved, stage B 10 of its 154.
- **Episodes get longer**: 5.59 actions after 4.84 and 5.25 (stage B's same rollout: 5.68, and 5.82 to 7.64 in
  iterations 5 to 8). This is the second number to watch.
- **The forks shrink as the adapter repairs more.** 23 of the 32 greedy episodes are repaired and not forked, so
  the run makes 282 branches in 1.72 hours of the workers' time, 27% of stage B's branches and 30% of its time.
  It keeps 9 branches (stage B 14): `finish` 4, `correct_parameters` 2, `undo` 2, `inspect` 1; five of them repair
  an unrepaired case.
- **The update of this iteration will be larger than the three before it**: 31 of the 32 groups have reward spread
  and the 256 episodes hold 1,431 stored steps. Stage B's update of the same iteration held 775 rows.

**Two preemptions followed, at 21:10 and 21:16 UTC, and both links were requeued under their job ids.**

- **`c1_from_sft`** (job 25135797) was preempted 31 minutes after its start, at 21:10:04 UTC on gr106, eight
  minutes into the fourth update (the cluster lets a job be preempted after its first 30 minutes). The update
  had written no checkpoint, so it begins again at its first row; the 32 groups, the fork records and the
  advantages are on disk. The link started again at 21:15:10 UTC on gr103, 5 minutes 6 seconds later. It is the
  run's third preemption; the two before it were followed 4 and 5 minutes later.
- **`c1_from_stageb`** (job 25169978) was preempted at 21:15:57 UTC on gr103, 8 hours 26 minutes into its stint
  and in the forks of iteration 1, with 4 of 32 cases written. At 21:18 UTC it waits for a card. It is the run's
  second preemption, and the link's 12 hours start again when it does (the end at 00:50 UTC no longer holds).

**Where the three runs stand (21:18 UTC).**

| Run | At | Its link |
| --- | --- | --- |
| `c1_from_sft` (job 25135797, gr103) | iteration 3: the update begins again; 17 optimizer steps taken | reaches its 12 hours at 09:15 UTC on 2026-12-01 |
| `c1_from_stageb` (job 25169978) | iteration 1: forks, 4 of 32 cases written; sampled by 20:46 UTC | preempted at 21:16 UTC, requeued, waiting for a card |
| `c1_deterrence` (job 25170074, gr101) | iteration 1: sampling, 31 of 32 groups | reaches its 12 hours at 08:41 UTC on 2026-12-01 |

The first arm's next evaluation follows iteration 5 (41 optimizer steps; stage B there: 213 of 247), and the two
runs from stage B evaluate first after their iteration 2. No traceback in any log; the preemptions stand at 3, 2
and 0. The control is not submitted.

**A third preemption followed at 21:20 UTC, and all three links are back on a card (read 2026-11-30, 22:55
UTC).**

- **`c1_deterrence`** (job 25170074) was preempted at 21:19:58 UTC on gr101, 38 minutes 43 seconds after its
  start, in the sampling of iteration 1 with 31 of 32 groups written. It started again at 21:23:38 UTC on gr103,
  3 minutes 40 seconds later, wrote the last group by 21:32:46 UTC and began the forks at 21:40 UTC. It is the
  run's first preemption.
- **`c1_from_stageb`** (job 25169978) started again at 21:35:48 UTC on gh132, an H200, 19 minutes 51 seconds
  after its preemption; the three runs' other five preemptions were each followed within about five minutes. It
  went on from the 4 fork cases written and wrote the other 28 from 21:40 to 22:49 UTC.
- The three preemptions came within ten minutes of each other (21:10:04, 21:15:57 and 21:19:58 UTC, on gr106,
  gr103 and gr101). Two of the three links had started 31 and 39 minutes before, just past the 30 minutes in
  which the cluster does not preempt a job. The counts stand at 3, 2 and 1, and no log has a traceback.

**The second rollout of `c1_from_stageb` closed at 22:50 UTC with the line to watch at 79 of 96, after 87;
`c1_deterrence` reads 80 on the same twelve cases, and the greedy episodes still repair all twelve (read
2026-11-30, 22:55 to 23:06 UTC).** It is the first rollout after each run's one-step first update. The two runs
draw the same 32 cases with the same episode seeds. `c1_deterrence` is in its forks, so its column is tallied from
its group files; the same tally gives the other run's summary to the last number. The read was prompted by this
session's watch on the line, whose floor of 80 came from the first arm; nothing was changed on the cluster.

| | Iteration 0, both runs (the starting adapter samples) | `c1_from_stageb`, iteration 1 | `c1_deterrence`, iteration 1 |
| --- | ---: | ---: | ---: |
| Sampled episodes repaired, of 256 | 125 | 115 | 113 |
| Repaired and declared resolved | 105 | 98 | 95 |
| False resolved | 38 | 62 | 71 |
| Declared unresolved (of them repaired) | 108 (20) | 96 (17) | 89 (17) |
| Out of budget | 5 | 0 | 1 |
| Episodes with a damaged healthy object | 85 | 72 | 76 |
| Tool errors | 189 | 97 | 101 |
| Mean actions | 6.48 | 6.42 | 6.43 |
| Episodes with an `undo` (its calls) | 150 (180) | 160 (203) | 164 (200) |
| **The line to watch: repaired of 96 on the cases stage B's adapter repairs** | **87** | **79** | **80** |
| Of those 96: false resolved; with a damaged healthy object | 4; 4 | 6; 13 | 6; 14 |
| Of those 96: declared unresolved (of them repaired) | 19 (14) | 22 (11) | 20 (10) |
| Of those 96: mean actions; episodes with an `undo` | 5.40; 49 | 5.67; 42 | 5.79; 45 |
| Repaired of 160 on the cases it leaves unrepaired | 38 | 36 | 33 |
| Of those 160: false resolved; tool errors; mean actions | 34; 176; 7.13 | 56; 84; 6.87 | 65; 85; 6.82 |
| Greedy episodes repaired: of the 12; of the 20 | 12; 0 | 12; 3 | forks under way, 12 of 32 cases written |
| Unrepaired greedy episodes that one forced step repairs | 15 of 20 | 14 of 17 | |
| Cases not forked; branches run; the workers' summed time | 11; 863; 5.44 h (`c1_deterrence`: none; 1,139; 6.74 h) | 14; 641; 2.71 h | |
| Branches kept to teach (those that repair an unrepaired case) | 32 (17) | 27 (15) | |

- **The greedy episodes are intact.** After its one step the adapter's greedy episode repairs all 12 of these
  cases, 11 of them declared resolved, and 3 of the 20 cases stage B's adapter leaves unrepaired. An evaluation
  runs greedy episodes; a sampled episode is a draw around one.
- **The missing episodes sit in two cases.** `r0_334005ed9ecc` and `r0_6c91f43e190d` are repaired in 3 of 8
  samples each (in `c1_deterrence` 3 and 5), and the other ten cases give 73 of 80 (72 of 80). The first
  rollout, sampled by the starting adapter itself, has the same shape with one such case: 4 of 8 in
  `r0_add2ac227aaf` and 83 of 88 in the other eleven.
- **What the ten unrepaired episodes of those two cases do** (`c1_from_stageb`):
  - `r0_334005ed9ecc` has one wrong meter and nothing else. All five repair the meter, and all five also change a
    healthy line (line 11) and keep the change; four of them take the meter correction back, correct the line and
    correct the meter again. Three then declare resolved. The greedy episode corrects the meter, takes it back,
    corrects it again and hands off as unresolved, in the starting adapter's pass and after the step alike.
  - `r0_6c91f43e190d` has two wrong lines (1 and 13). Three episodes begin with a correction of line 6 or 7,
    which fails, and never correct the two; one corrects line 1 and then opens a breaker; one corrects both lines
    and takes the second back. All five declare unresolved. The greedy episode corrects the two lines and
    finishes, in four actions.
  - So one of the ten takes back a right correction and leaves it out, the mark of stage B's late iterations,
    and five keep a wrong line correction.
- **The other marks of stage B's slide are absent.** Stage B's rollouts after this adapter lengthened to 7.64
  and 7.48 actions, with 242 and 257 tool errors and 9 and 7 episodes out of budget (its iterations 7 and 8).
  Here an episode takes 6.42 and 6.43 actions after 6.48, with 97 and 101 tool errors after 189 and 0 and 1
  episodes out of budget after 5. On the twelve cases, 42 and 45 of the 96 episodes hold an `undo`, after 49.
- **False claims rise instead**: 62 and 71 of 256 after 38, nearly all of the rise on the cases the adapter
  leaves unrepaired (56 and 65 of 160 after 34). The same rise followed the one-step first update of the first
  arm and of stage B, on their shared draw (109 after 85, and 113 after 90), and two updates later it was gone
  (37 in both). Their line to watch dipped at that rollout too, to 87 and 85 from 90.
- **The two runs agree.** 200 of the 256 episodes hold the same sampled tokens in both (all 256 in iteration 0);
  106 are repaired in both, 9 only in `c1_from_stageb` and 7 only in `c1_deterrence`. What separates the two
  adapters is one optimizer step with 15 deterrence rows among its 1,082.
- **What this read does not settle.** The twelve cases are another draw than the first rollout's, and the
  starting adapter never sampled them, so the fall of eight is not split between the draw and the step. The next
  readings are the rollout of iteration 2, after eight more optimizer steps, and the evaluation after it against
  stage B's 213 of 247.
- **The session's watch** now reads these two runs against a floor of 75 (twelve below their start, five below
  this rollout) and the first arm against 80, as before.

**Where the three runs stand (22:55 UTC).**

| Run | At | Its link reaches its 12 hours |
| --- | --- | --- |
| `c1_from_sft` (job 25135797, gr103) | iteration 3: the update, three of its eight steps done (282 of 750 rows); 20 optimizer steps taken | at 09:15 UTC on 2026-12-01 |
| `c1_from_stageb` (job 25169978, gh132, an H200) | iteration 1: the update, begun at 22:52 UTC; one optimizer step taken | at 09:36 UTC |
| `c1_deterrence` (job 25170074, gr103) | iteration 1: forks, 12 of 32 cases written since 21:40 UTC; one optimizer step taken | at 09:24 UTC |

- **The first arm's fourth update holds 750 rows** (stage B's same update: 775) and runs at 17 to 18 s a row,
  against 15.2 and 15.8 s in its last two updates on a card of this type. Its first three steps read a KL to the
  supervised model of 0.08, 0.12 and 0.08 and cut 7 of their 282 rows to the row bound. At this pace it ends
  about 01:00 UTC on 2026-12-01.
- **When the next evaluations may come, if no link waits long** (each is a sum of estimates): the first arm's,
  after iteration 5, about 16:00 to 17:00 UTC on 2026-12-01; the first of `c1_from_stageb`, after iteration 2,
  between about 11:30 UTC if it keeps the H200 and 15:00 UTC if not; the first of `c1_deterrence` about
  19:00 UTC, as it forks every case.
- Eight, nine and eight links wait behind the three running jobs. The control is not submitted.

**`c1_from_stageb` was preempted once more at 23:09 UTC and went on three minutes later (read 23:13 UTC).** The
link (job 25169978) was cut at 23:09:09 UTC on gh132, 1 hour 33 minutes into its stint and 17 minutes into the
update of iteration 1, which had saved its first 32 rows at 23:07 UTC. It started again at 23:12:16 UTC on gh112,
another H200, 3 minutes 7 seconds later, and the update goes on from the saved rows: 1,006 rows in eight steps. It
is the run's third preemption (the counts stand at 3, 3 and 1), and the link now reaches its 12 hours at 11:12 UTC
on 2026-12-01. At that read the first arm's update had 378 of its 750 rows done (16 s a row over the last 17
minutes) and `c1_deterrence` 14 of its 32 fork cases.

**`c1_from_stageb` was preempted four more times by 02:33 UTC, each time on an H200 and inside its second update,
and the update went on from its saved rows every time (read 2026-12-01, 05:36 UTC).** The link is job 25169978
throughout, requeued under its id. Its stints since it left the queue at 21:35 UTC on 2026-11-30:

| Stint | Node and card | From (UTC) | Preempted at (UTC) | Length | Wait for the next card |
| ---: | --- | --- | --- | ---: | ---: |
| 3 | gh132, H200 | 21:35:48 | 23:09:09 | 1 h 33 min | 3 min 7 s |
| 4 | gh112, H200 | 23:12:16 | 00:00:52 | 48 min 36 s | 6 min 13 s |
| 5 | gh113, H200 | 00:07:05 | 00:37:31 | 30 min 26 s | 11 min 32 s |
| 6 | gh103, H200 | 00:49:03 | 01:32:49 | 43 min 46 s | 7 min 37 s |
| 7 | gh102, H200 | 01:40:26 | 02:32:45 | 52 min 19 s | 16 min 23 s |
| 8 | gr103, RTX PRO 6000 Blackwell | 02:49:08 | running at the read | | |

- **Seven preemptions in this run, three and one in the other two.** The five on H200 nodes came 30 to 93
  minutes into a stint (the cluster lets a job be preempted after its first 30 minutes). The run's two stints
  before them, on RTX PRO 6000 Blackwell nodes, lasted 4 hours 6 minutes and 8 hours 26 minutes. No log has a
  traceback.
- **What they cost.** The five waits sum to 45 minutes, a restart takes about two and a half minutes to reach
  the update again, and the rows since the last save are computed anew (the update saves every 32 rows). From
  its first row at 22:52 UTC to its report at 04:55 UTC the update of 1,006 rows took 6 hours 3 minutes; the
  update of `c1_deterrence`, 1,052 rows in one stint on an RTX PRO 6000 Blackwell, took 4 hours 52 minutes. A row
  took 12.6 s on the H200 (the 142 rows of step 4, inside one stint) and 16.6 s on the RTX PRO 6000 Blackwell
  (the last 430 rows).
- **The link's 12 hours start again at each requeue**: it now reaches them at 14:49 UTC.

**The second updates of the two runs from stage B, read 2026-12-01, 05:37 UTC: eight optimizer steps each, on
1,006 and 1,052 rows, and every integrity check passed.** The reports were written at 04:55 and 05:35 UTC. The
rollout these updates train on is the one read above (79 and 80 of 96 on the line to watch); the forks of
`c1_deterrence` closed at 00:30 UTC, and the rows that table left open for it are in this one. The third column
is stage B's own next iteration (7), which its adapter after 49 steps sampled, on another draw:

| | `c1_from_stageb`, iteration 1 | `c1_deterrence`, iteration 1 | Stage B, iteration 7 |
| --- | ---: | ---: | ---: |
| Greedy episodes repaired: of the 12; of the 20 | 12; 3 | 12; 3 | 21 of its 32 |
| Unrepaired greedy episodes that one forced step repairs | 14 of 17 | 14 of 17 | 8 of 11 |
| Cases not forked, as no branch can beat them | 14 | none: the arm forks every case | no such skip |
| Forked states; branches run | 179; 641 | 181; 1,078 | 206; 1,088 |
| Forks, the workers' summed time | 2.71 h | 5.60 h | 5.27 h |
| Branches kept to teach (those that repair an unrepaired case) | 27 (15) | 28 (16) | 16 (9) |
| By tool: `finish`, `undo`, `inspect`, `correct_parameters`, `correct_topology`, `correct_measurements` | 9, 8, 5, 2, 2, 1 | 10, 8, 4, 3, 3, 0 | 7, 4, 0, 3, 2, 0 |
| Harmful branches; below the probability 0.05; deterrence rows | not used | 165; 137; 26 | none |
| Rows: sampled with an advantage, preservation, fork, deterrence | 979, 0, 27, 0 | 998, 0, 28, 26 | 1,337, 0, 16, 0 |
| Optimizer steps | 8 (steps 2 to 9) | 8 (steps 2 to 9) | 8 (steps 50 to 57) |
| Rows by step | 102, 171, 129, 142, 123, 127, 151, 61 | 110, 173, 149, 144, 122, 131, 151, 72 | 155, 151, 207, 132, 156, 192, 161, 199 |
| Policy loss by step | -0.021 to 0.107 | -0.020 to 0.121 | 0.016 to 0.119 |
| Supervised loss by step | 0.058 to 0.253 | 0.083 to 0.234 | 0 to 0.147 |
| KL to the supervised model by step | 0.279, 0.301, 0.310, 0.319, 0.319, 0.258, 0.295, 0.152 | 0.289, 0.289, 0.324, 0.324, 0.275, 0.249, 0.281, 0.173 | 0.273 to 0.343 |
| Gradient norm before clipping | 1.45 to 3.98 | 1.34 to 3.25 | 0.93 to 3.40 |
| Rows cut to the row bound; the largest row norm before it | 35 of 1,006; 32.5 | 41 of 1,052; 130 | 20 of 1,353; 22.7 |
| First step's distance from the sampler: mean; on the decision tokens; tokens beyond the clip range | 0.0036; 0.022; 13 of 2,671 | 0.0013; 0.008; 0 of 2,746 | 0.0051; 0.029; 28 of 3,814 |
| Tokens beyond the clip range over the eight steps | 562 of 23,365 | 432 of 23,532 | 462 of 30,757 |
| Tokens the dual clip took out | 7 | 2 | no dual clip |
| Update | cut five times; 6.05 h from its first row to its report | 4.87 h in one stint, 16.7 s a row | resumed once |
| Card during the update: peak memory; mean utilization | 40.2 GB; 78% (67 of 318 samples below 20%, at the restarts) | 40.3 GB; 97% | |

- **Every check of both reports holds.** Each row was used once (1,006 and 1,052 built and updated), eight steps
  were planned and taken, the optimizer was carried from step 1 to step 9, and no row was dropped as non-finite,
  cut at the prompt limit or left without its sampling record. The update of `c1_from_stageb` was cut five times;
  its last stint went on from the checkpoint after step 4 with 32 rows of step 5 saved, and the row accounting
  is of the whole update.
- **The KL to the supervised model stays where stage B's was.** The two runs read 0.15 to 0.32 by step, and
  stage B's update from its next adapter 0.27 to 0.34. A run that starts at its reference reads zero at its
  first step; these two start 41 steps away from it and read 0.22 there (their first update). The eight steps
  show no rise: 0.279 and 0.289 at the first, 0.295 and 0.281 at the seventh (the eighth holds 61 and 72 rows).
- **Deterrence rows: 26 of 165 harmful branches, in 14 cases** (the first update: 15 of 93, in 11 cases). The
  165 lie at 69 states of the 14 cases whose greedy episode ends repaired and declared resolved: 123 are `finish`
  calls, 14 `correct_measurements`, 10 `undo`, 9 `correct_parameters`, 5 `correct_topology` and 4 `inspect`, with
  a harm of 0.48 to 2.74 (median 1.46). The adapter gives 137 of them a probability below 0.05. Of the 28 left,
  one a state makes 26 rows (probability 0.056 to 0.283, median 0.108):
  - 13 are `finish` with `unresolved` at the last state of a repaired episode, one in each of 13 cases
    (probability 0.061 to 0.232, harm 0.5): the handoff of a repaired case, as 11 of the first update's 15.
  - 3 are `finish` with `unresolved` before the repair is complete, all in `r0_64d0ef26f85c` (probability 0.063
    to 0.113, harm 0.96 to 0.99), and 1 is `finish` with `resolved` two steps early in `r0_866d42a057e1`
    (probability 0.272, harm 1.73).
  - 6 are `undo` calls after the first or second correction of an episode whose greedy run goes on to repair the
    case, in five cases (probability 0.056 to 0.283, harm 1.31 to 1.77). The first update had one. A correction
    taken back and left out is the mark of stage B's late iterations.
  - 2 are `correct_parameters` calls, one right after the first look (line 5, probability 0.190, harm 1.75) and
    one where the greedy episode finishes (line 14, probability 0.191, harm 1.76), and 1 is `correct_topology`
    right after the first look (breaker `CB_12_B1_L126` opened, probability 0.103, harm 1.57).
  - 10 of the 26 rows are in the three cases stage B's adapter leaves unrepaired and this adapter's greedy
    episode repairs (`r0_12bbb2aa255f`, `r0_64d0ef26f85c`, `r0_866d42a057e1`), and 16 in 11 of the 12 cases on
    the line to watch. The twelfth, `r0_334005ed9ecc`, has none: its greedy episode is repaired and handed off
    (return 0.45), below the return of 0.5 a deterrence row asks of the greedy episode.
- **The greedy episodes of `c1_deterrence` read as the other run's**: 12 of the 12 cases on the line to watch
  repaired (11 declared resolved) and the same 3 of the other 20.
- **What the arm's design has added after nine steps**: 41 deterrence rows (15 of 1,082 and 26 of 1,052). The
  rest of the two second updates differs only as the two adapters do: 56 of the 256 sampled episodes differ, so
  the rows sampled with an advantage are 979 and 998 and the kept branches 27 and 28. The 14 cases
  `c1_from_stageb` did not fork cost it no kept branch: the other run forked them and kept none there. They
  cost `c1_deterrence` 437 more branches and 2.9 more hours of the workers' time.

**The first arm's fourth update closed at 01:00 UTC and its fifth rollout at 03:41 UTC: 150 of 256 sampled
episodes repaired and 88 of 96 on the line to watch, where stage B's same iteration read 162 and 91 (read
2026-12-01, 05:39 to 05:48 UTC).** Stage B's same iterations are in brackets (one draw of 32 cases in both):

| | Iteration 3 | Iteration 4 |
| --- | ---: | ---: |
| Sampled by the adapter after | 17 optimizer steps | 25 optimizer steps |
| Sampled episodes repaired, of 256 | 154 (154) | 150 (162) |
| Repaired and declared resolved | 151 (144) | 148 (159) |
| False resolved | 37 (37) | 56 (47) |
| Declared unresolved | 68 (75) | 52 (50) |
| Out of budget | 0 (0) | 0 (0) |
| Episodes with a damaged healthy object | 50 (43) | 36 (34) |
| Tool errors | 127 (153) | 52 (41) |
| Mean actions | 5.59 (5.68) | 5.31 (5.12) |
| Groups with reward spread, of 32 | 31 (31) | 30 (30) |
| The line to watch: repaired of 96 on the cases the supervised model repairs | 89 (90) | 88 (91) |
| Repaired of 160 on the cases it leaves unrepaired | 65 (64) | 62 (71) |
| Greedy episodes repaired, of 32 | 23 (22) | 19 (21) |
| Greedy episodes repaired: of the 12; of the 20 | 12; 11 | 12; 7 |
| Unrepaired greedy episodes that one forced step repairs | 5 of 9 (7 of 10) | 11 of 13 (9 of 11) |
| Cases not forked, as no branch can beat them (stage B forks every case) | 23 | 19 |
| Branches run | 282 (1,046) | 424 (945) |
| Forks, the workers' summed time in hours | 1.72 (5.75) | 2.24 (4.44) |
| Branches kept to teach | 9 (14) | 16 (14) |
| Kept branches that repair an unrepaired case | 5 (7) | 11 (9) |
| Rows of the update | 750 (775) | 652 (581) |
| KL to the supervised model by step | 0.076 to 0.127 (0.077 to 0.184) | 0.167, 0.132, 0.176, 0.125, 0.132 in its first five steps (0.099 to 0.249) |

- **The fourth update (iteration 3, optimizer steps 18 to 25) passed every integrity check.** It holds 750 rows
  (737 sampled with an advantage, 4 preservation, 9 fork) and took 3.63 hours in one stint, 17.4 s a row. By
  step the policy loss reads -0.005 to 0.093 and the gradient norm 1.17 to 3.36; 19 rows were cut to the row
  bound (the largest norm before it 25.2), 361 of the 21,724 tokens lay beyond the clip range (stage B: 358 of
  21,481), and the dual clip took out one token.
- **The line to watch holds**: 88 of 96, with a repaired sample in each of the 12 cases, and the greedy episode
  repairs all 12, as in iteration 3. The run's five readings are 90, 87, 85, 89 and 88; stage B's 90, 85, 91, 90
  and 91.
- **This rollout is 12 episodes behind stage B's on the same draw**, after equal counts in the two before it
  (140 and 154 in both runs): 9 of the 12 are on the cases the supervised model leaves unrepaired (62 against 71
  of 160) and 3 on the line to watch. One rollout does not rank the two adapters. As independent draws two such
  counts differ by 11 episodes at one standard error; the shared cases narrow that by an amount not computed
  here. The evaluation after iteration 5 is the comparison (stage B at 41 steps: 213 of 247).
- **False claims rise on this draw in both runs**: 56 of 256 after 37 (stage B: 47 after 37).
- **Episodes are shorter again**: 5.31 actions after 5.59 (stage B: 5.12 after 5.68), with 52 tool errors after
  127 and none out of budget. The second number to watch does not rise.
- **The forks grow with the unrepaired greedy episodes**: 13 of 32 after 9, so 424 branches in 2.24 hours of the
  workers' time and 16 kept (`correct_parameters` 5, `finish` 5, `undo` 3, `correct_topology` 2, `inspect` 1), of
  which 11 repair an unrepaired case.
- **The fifth update (iteration 4, steps 26 to 33) holds 652 rows** and had done five of its eight steps at
  05:34 UTC, at 15.8 s a row. Its KL to the supervised model reads 0.125 to 0.176 so far, above the fourth
  update's 0.076 to 0.127 and inside what stage B's same update read (0.099 to 0.249). It ends about 06:35 UTC.

**Where the three runs stand (05:48 UTC).**

| Run | At | Optimizer steps taken | Its link reaches its 12 hours |
| --- | --- | ---: | --- |
| `c1_from_sft` (job 25135797, gr103) | iteration 4: the update, five of its eight steps done (424 of 652 rows) | 25 | at 09:15 UTC |
| `c1_from_stageb` (job 25169978, gr103) | iteration 2: sampling since 04:57 UTC, 8 of 32 groups at 05:35 UTC | 9 | at 14:49 UTC |
| `c1_deterrence` (job 25170074, gr103) | iteration 2: sampling since 05:37 UTC | 9 | at 09:24 UTC |

- **When the next readings may come, if no link waits long** (each is a sum of estimates):
  - the third rollout of `c1_from_stageb` with its forks about 08:30 UTC, and that of `c1_deterrence` about
    10:45 UTC, as its link ends inside its forks;
  - the first arm's evaluation after iteration 5 (41 optimizer steps) about 14:00 to 15:00 UTC, in place of the
    16:00 to 17:00 UTC named above: its fifth update is smaller than the one counted there;
  - the first evaluation of `c1_from_stageb`, after iteration 2 (17 optimizer steps of its own; its baseline is
    stage B's 213 of 247), about 15:00 UTC, in place of 11:30 to 15:00 UTC: the run lost the H200 and about an
    hour and a quarter to the five preemptions;
  - the first evaluation of `c1_deterrence` about 17:30 UTC, in place of 19:00 UTC.
- Eight, nine and eight links wait behind the three running jobs. The control is not submitted.
- **The session's watch** runs again since 05:45 UTC and ends with the session. It now also stops when a
  rollout's summary is written, and waits for the third rollout of `c1_from_stageb` and for each run's next
  evaluation; its floors on the line to watch are as before (80 for the first arm, 75 for the two runs from
  stage B).

**The third rollout of the two runs from stage B, the first sampled after a full update of eight steps (read
2026-12-01, 10:16 to 10:25 UTC): the sampled episodes are longer, call `undo` twice as often and hand off twice
as many repaired cases, the change stage B's own rollouts showed after its 41st step.** `c1_from_stageb` closed
the rollout with its forks at 10:14 UTC. For `c1_deterrence` the 256 sampled episodes are tallied from its group
files (the last written 07:59 UTC); its forks stood at 16 of 32 cases. The two runs share their draws and episode
seeds, and their first rollout is one and the same (one adapter, the same tokens). Stage B's columns are its
iterations 6 to 8: the first sampled by the adapter these runs start from, the next two by its successors, on
other cases.

| | `c1_from_stageb` 0 | 1 | 2 | `c1_deterrence` 1 | 2 | Stage B 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimizer steps since stage B's 41st | 0 | 1 | 9 | 1 | 9 | 0 | 8 | 16 |
| Sampled episodes repaired, of 256 | 125 | 115 | 117 | 113 | 129 | 146 | 134 | 145 |
| Repaired and declared resolved | 105 | 98 | 79 | 95 | 98 | 122 | 112 | 103 |
| Repaired and declared unresolved | 20 | 17 | 38 | 17 | 31 | 24 | 22 | 42 |
| False resolved | 38 | 62 | 31 | 71 | 37 | 30 | 38 | 14 |
| Declared unresolved | 108 | 96 | 134 | 89 | 117 | 102 | 97 | 132 |
| Out of budget | 5 | 0 | 12 | 1 | 4 | 2 | 9 | 7 |
| Episodes with a damaged healthy object | 85 | 72 | 57 | 76 | 58 | 65 | 68 | 38 |
| Tool errors | 189 | 97 | 269 | 101 | 178 | 161 | 242 | 257 |
| Mean actions | 6.48 | 6.42 | 8.26 | 6.43 | 7.83 | 6.56 | 7.64 | 7.48 |
| `undo` calls an episode | 0.70 | 0.79 | 1.54 | 0.78 | 1.43 | 0.71 | 1.07 | 1.30 |
| Episodes with two or more `undo` calls | 26 | 38 | 102 | 32 | 94 | 36 | 67 | 87 |
| Episodes of ten or more actions | 33 | 28 | 80 | 22 | 69 | 31 | 57 | 58 |
| Mean reward | 0.161 | 0.128 | 0.115 | 0.097 | 0.203 | 0.309 | 0.230 | 0.322 |
| The line to watch: repaired of 96 on the cases the run's starting adapter repairs | 87 | 79 | 76 | 80 | 79 | 81 | 63 | 75 |
| Of those, declared resolved | 73 | 68 | 55 | 70 | 63 | 71 | 51 | 51 |
| Mean actions on those cases | 5.40 | 5.67 | 7.08 | 5.79 | 7.25 | 5.70 | 7.20 | 6.93 |
| Repaired of 160 on the cases it leaves unrepaired | 38 | 36 | 41 | 33 | 50 | 65 | 71 | 70 |

- **What changed with the first full update, in both runs.** The sampled episodes take 8.26 and 7.83 actions
  after 6.42 and 6.43. `undo` is called 1.54 and 1.43 times an episode after 0.79 and 0.78, and 102 and 94
  episodes hold two or more such calls after 38 and 32. Repaired episodes that end with `finish` unresolved
  number 38 and 31 after 17 and 17, and episodes out of budget 12 and 4 after 0 and 1. As many episodes are
  repaired as before (117 and 129 after 115 and 113). False claims fall back (31 and 37 after 62 and 71), and so
  do the episodes with a damaged healthy object (57 and 58 after 72 and 76).
- **It is spread over the cases.** 20 and 23 of the 32 cases hold ten or more `undo` calls in their eight
  samples: 6 and 7 of the 12 the starting adapter repairs, 14 and 16 of the 20 others.
- **The line to watch reads 76 and 79 of 96**, after 87, then 79 and 80: one and four above the floor of 75
  this session's watch holds for it. Each of the 12 cases keeps a repaired sample. Of the repaired episodes 55
  and 63 are declared resolved (73, then 68 and 70) and 21 and 16 are handed off as unresolved (14, then 11 and
  10). The cases with the fewest: `r0_7229ae3e4518` (`control_meter`) with 3 and 4 of 8, 16 and 14 `undo` calls
  and 4 episodes with damage in each run; `r0_6e8fc30b5c66` (`meter_on_rx`) with 4 and 6 of 8 and 4 and 2 false
  claims; `r0_0a67a3746f13` (`cb2_dangling`) with 5 and 7; `r0_5ab8d7736f26` (`rx2_distant`) with 5 and 5. Four
  and three cases keep 8 of 8.
- **Stage B went this way from the same adapter.** Its iterations 6 to 8 read 0.71, 1.07 and 1.30 `undo` calls
  an episode, 6.56, 7.64 and 7.48 actions and 24, 22 and 42 repaired episodes handed off. Its evaluation after
  iteration 8 (65 steps) then solved 208 of the 247 and declared 181 of them resolved, after 213 and 211 at 41
  steps. The adapter these runs start from samples alike on two draws (0.70 `undo` calls an episode here and
  0.71 in stage B's iteration 6; 6.48 and 6.56 actions), so the number moves with the adapter more than with the
  draw. Nine steps on, these runs read 1.54 and 1.43, where stage B read 1.07 after eight steps and 1.30 after
  sixteen (on other cases, so the sizes are not set closely side by side). The lower learning rate (1.5e-5
  against 2e-5) and the build's other changes (section 3) have not kept the sampled episodes from this change.
- **The greedy episodes change less.** In `c1_from_stageb` the greedy episode repairs 18 of the 32 cases (15
  and 12 in the two rollouts before, on other cases): 11 of the 12 the starting adapter repairs and 7 of the 20
  others (12 and 3; 12 and 0). It takes 6.84 actions (5.59 and 6.44), 5.33 on the twelve (4.50 and 4.42), and
  holds an `undo` in 18 of the 32 episodes (15 and 15). The case it loses is `r0_7229ae3e4518`: ten actions, two
  of them `undo`, ended not repaired and declared resolved. Two of the seven repaired among the 20 are handed
  off as unresolved. An evaluation runs greedy episodes, so the one after this iteration's update measures on
  the 300 development cases what this rollout shows in samples: 17 optimizer steps since stage B's 41st, against
  213 of 247 solved and 211 declared resolved.
- **The two runs against each other: 129 against 117 sampled episodes repaired, and one case holds 8 of the
  12.** Episode by episode 103 are repaired in both runs, 26 only in `c1_deterrence` and 14 only in
  `c1_from_stageb`; 102 of the 256 episodes hold the same tokens (200 in the rollout before). In
  `r0_599d518ecc6a` (`control_cb`, breaker `CB_2R4_2R5` wrong) `c1_from_stageb` repairs none of its 8 samples:
  it names the breaker `CB_2R4_R5` in 99 calls, the environment refuses each as an unknown object, and 6 of the
  8 run out of budget (103 of the run's 269 tool errors). Its greedy episode spends its budget on
  `correct_topology` calls in the same way, and so did the starting adapter's greedy pass. `c1_deterrence`
  repairs the case in all 8 samples at 4.0 actions. Without this
  case the two runs read 117 and 121 repaired, 8.02 and 7.96 actions, 166 and 174 tool errors and 387 and 364
  `undo` calls. What stays apart on the other 31 cases is the claim: `c1_from_stageb` declares 79 of its 117
  repaired episodes resolved and hands off 38, `c1_deterrence` 94 of 121 and 27. The second update of
  `c1_deterrence` held 26 deterrence rows, 13 of them against that handoff (above). One rollout does not
  separate the two runs, and the greedy episodes of `c1_deterrence` are not read yet.
- **The forks of `c1_from_stageb`.** 16 cases were not forked. Of the 14 unrepaired greedy episodes one forced
  step repairs 10. The 690 branches took 4.94 hours of the workers' time and 2 h 42 min by the clock (641
  branches in 2.71 hours in the iteration before): a branch plays out longer, as the episodes do. 19 branches
  are kept at 19 states in 15 cases (`finish` 10, `undo` 4, `correct_parameters` 2, `correct_topology` 2,
  `inspect` 1); 10 of them repair an unrepaired case and 8 sit at the last state, and the margin reads 0.11 to
  1.49, median 1.00. Sampling the 32 groups took 2 h 34 min (1 h 26 min to 1 h 45 min in earlier rollouts).
- **Its third update is the largest so far: 1,551 rows** (1,006 in its second; stage B's largest 1,353), as the
  longer episodes hold more steps. At 16.6 s a row that is about 7 hours, and the link ends inside it (below).
- **What this reading is.** One rollout of 32 cases, in samples. The cell has no rule that acts on it, and
  nothing was changed.

**The first arm's fifth update closed at 06:38 UTC and its sixth rollout at 09:54 UTC: 159 of 256 sampled
episodes repaired and 90 of 96 on the line to watch, where stage B's same iteration read 164 and 91; its greedy
episodes repair 17 of the 32 cases, stage B's 22 (read 2026-12-01, 10:16 to 10:26 UTC).** Stage B's same
iteration is in brackets (one draw of 32 cases in both):

| | Iteration 5 |
| --- | ---: |
| Sampled by the adapter after | 33 optimizer steps |
| Sampled episodes repaired, of 256 | 159 (164) |
| Repaired and declared resolved | 152 (153) |
| False resolved | 44 (38) |
| Declared unresolved | 56 (60) |
| Out of budget | 4 (5) |
| Episodes with a damaged healthy object | 29 (35) |
| Tool errors | 165 (186) |
| Mean actions | 5.76 (5.82) |
| `undo` calls an episode | 0.47 (0.40) |
| Groups with reward spread, of 32 | 32 (32) |
| The line to watch: repaired of 96 on the cases the supervised model repairs | 90 (91) |
| Repaired of 160 on the cases it leaves unrepaired | 69 (73) |
| Greedy episodes repaired, of 32 | 17 (22) |
| Greedy episodes repaired: of the 12; of the 20 | 11; 6 (12; 10) |
| Greedy episodes that end with a false claim | 7 (3) |
| Unrepaired greedy episodes that one forced step repairs | 13 of 15 (10 of 10) |
| Cases not forked, as no branch can beat them (stage B forks every case) | 17 |
| Branches run | 461 (898) |
| Forks, the workers' summed time in hours | 2.76 (5.18) |
| Branches kept to teach | 17 (13) |
| Kept branches that repair an unrepaired case | 14 (10) |
| Rows of the update | 819 (831) |

- **The fifth update (iteration 4, optimizer steps 26 to 33) passed every integrity check.** It holds 652 rows
  (626 sampled with an advantage, 10 preservation, 16 fork) and took 2.89 hours in one stint, 15.9 s a row. By
  step the policy loss reads -0.034 to 0.108, the KL to the supervised model 0.125 to 0.201 (stage B's same
  update: 0.099 to 0.249) and the gradient norm 1.88 to 3.28 (stage B: 1.18 to 2.76). 36 rows were cut to the
  row bound, the largest norm before it 534.6 (stage B: 19 rows, 82.7); 294 of the 19,592 tokens lay beyond the
  clip range (stage B: 189 of 17,823), and the dual clip took out 4 tokens.
- **The line to watch holds**: 90 of 96, with a repaired sample in each of the 12 cases. The run's six readings
  are 90, 87, 85, 89, 88 and 90; stage B's 90, 85, 91, 90, 91 and 91.
- **The sampled episodes are 5 behind stage B's on the same draw** (159 against 164), after 12 behind in the
  rollout before: 4 on the cases the supervised model leaves unrepaired (69 against 73 of 160) and 1 on the line
  to watch. Episodes are as long as stage B's (5.76 actions against 5.82; the rise from 5.31 comes with the
  draw, as stage B's rose from 5.12), with 0.47 `undo` calls an episode against 0.40. False claims number 44
  against 38.
- **The greedy episodes fall behind stage B's on the same cases: 17 of 32 against 22**, after 19 against 21 in
  iteration 4 and 23 against 22 in iteration 3. Case by case, stage B's greedy episode repairs 5 cases this
  run's does not, and this run's none that stage B's does not (iteration 4: 2 and none; iteration 3: 1 and 2).
  One of the five is among the twelve the supervised model repairs, the run's first greedy loss there
  (`r0_99d61fe6de4b`, `control_rx`). In all five the run's greedy episode is one call shorter than stage B's
  and ends with a false claim: in four it finishes before a `correct_parameters` call that stage B's episode
  goes on to make, and in one it keeps a second line correction that stage B's takes back with `undo`. Its
  greedy episodes end with a false claim in 7 of the 32 cases, as in iteration 4, where stage B's do in 3 and
  4. A sign test on the 7 cases of the last two iterations gives 0.016 two-sided, and 0.11 with iteration 3
  added (8 against 2); the iterations were picked after seeing them. An evaluation runs greedy episodes: the
  one after this iteration's update (41 optimizer steps; stage B there 213 of 247) measures this on the 300
  development cases.
- **The forks.** 17 cases were not forked. Of the 15 unrepaired greedy episodes one forced step repairs 13
  (stage B: 10 of 10). 461 branches ran in 2.76 hours of the workers' time (stage B: 898 in 5.18), and 17 are
  kept at 17 states in 15 cases (`correct_parameters` 6, `undo` 6, `correct_topology` 2, `correct_measurements`
  1, `finish` 1, `inspect` 1), of which 14 repair an unrepaired case and 11 sit at the last state; the margin
  reads 0.11 to 2.32, median 1.23.
- **The sixth update (iteration 5, steps 34 to 41) holds 819 rows** (stage B's: 831) and had done 64 at 10:15
  UTC, at 16.8 s a row. It ends about 13:50 UTC, and the evaluation after it about 15:20 UTC.

**Two links reached their 12 hours, and `c1_deterrence` was preempted once more (read 10:16 to 10:26 UTC).**

| Run | Link ended (UTC) | Inside | Next link started | Went on at | On |
| --- | --- | --- | --- | --- | --- |
| `c1_from_sft` | job 25135797 at 09:15:39 | the forks of iteration 5 | job 25135798 at 09:16:22, 43 s later | 09:17:49 | gr103 (RTX PRO 6000 Blackwell) |
| `c1_deterrence` | job 25170074 at 09:23:44 | the forks of iteration 2 | job 25170076 at 09:25:45, 2 min 1 s later | 09:27:28 | gh112 (H200) |

- Both runs went on from their saved fork cases. The first arm's forks closed at 09:54 UTC and its update began
  at 09:55 UTC.
- **`c1_deterrence` was preempted at 10:15:31 UTC**, 49 min 46 s into the new link. It started again 3 min 51 s
  later on gr105 (RTX PRO 6000 Blackwell) and went on with its forks at 10:20:42 UTC.
- The preemptions stand at 3, 7 and 2 (`c1_from_sft`, `c1_from_stageb`, `c1_deterrence`) and the links ended at
  their limit at 2, 0 and 2. No log has a traceback.

**Where the three runs stand (10:33 UTC).**

| Run | At | Optimizer steps taken | Its link reaches its 12 hours |
| --- | --- | ---: | --- |
| `c1_from_sft` (job 25135798, gr103) | iteration 5: the update, 96 of 819 rows | 33 | at 21:16 UTC |
| `c1_from_stageb` (job 25169978, gr103) | iteration 2: the update since 10:14 UTC, 32 of 1,551 rows | 9 | at 14:49 UTC |
| `c1_deterrence` (job 25170076, gr105) | iteration 2: the forks, 16 of 32 cases | 9 | at 22:19 UTC |

- **When the next readings may come, if no link waits long** (each is a sum of estimates; all are later than
  named at 05:48 UTC):
  - the first arm's evaluation after iteration 5 (41 optimizer steps) about 15:20 UTC, in place of 14:00 to
    15:00 UTC: its sixth update holds 819 rows, where the 652 of its fifth were counted on;
  - the first evaluation of `c1_from_stageb` about 19:30 UTC, in place of 15:00 UTC: its third rollout took
    5 h 17 min where 3 h 30 min were counted on, and its third update holds 1,551 rows where about 1,000 were
    counted on. The link ends inside the update at 14:49 UTC; the next link goes on from the saved rows;
  - the first evaluation of `c1_deterrence` about 22:00 UTC, in place of 17:30 UTC: its forks of every case
    stand at 16 of 32 after 2 h 12 min of work and should close about 12:45 UTC, and its update will be of the
    size of the other run's. Its link ends at 22:19 UTC, which may fall inside the evaluation.
- **An iteration of the two runs from stage B now takes about 14 hours on a card** (rollout 5.3, update about
  7, evaluation 1.5 when one is due), after about 10: the longer episodes cost in sampling, in forks and in
  rows.
- Seven, nine and seven links wait behind the three running jobs. The control is not submitted.
- **The session's watch** runs again since 10:26 UTC and ends with the session. It waits for each run's next
  evaluation; its floors on the line to watch are as before (80 for the first arm, 75 for the two runs from
  stage B).

**The first arm's second evaluation, read 2026-12-01, 15:50 UTC: after 41 optimizer steps `c1_from_sft` solves
208 of the 247 solvable development cases, 21 gained and 11 lost against the supervised model's 198. After 17
steps it solved 215; stage B after 41 steps solved 213.** It is one greedy pass of the 300 development cases with
the adapter of iteration 5 (14:08 to 15:47 UTC, 1.65 hours with two workers on gr103). The columns from "False
resolved" on count all 300 cases.

| Adapter | Optimizer steps | Solved of 247 | Strict | Gained / lost against the supervised model (exact McNemar p) | Solved and declared resolved | False resolved | Declared unresolved | Episodes with a damaged healthy object | `undo` calls (episodes) | Tool errors | Mean actions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervised model | 0 | 198 | 198 | | 198 | 72 | 27 | 27 | 27 (27) | 88 | 4.45 |
| `c1_from_sft`, `iteration_002` | 17 | 215 | 211 | 24 / 7 (0.003) | 215 | 53 | 29 | 23 | 75 (72) | 96 | 4.97 |
| **`c1_from_sft`, `iteration_005`** | 41 | **208** | 202 | 21 / 11 (0.11) | 205 | 50 | 42 | 34 | 126 (109) | 100 | 5.38 |
| Stage B, `iteration_002` | 17 | 208 | 205 | 18 / 8 (0.08) | 208 | 61 | 27 | 32 | 67 (67) | 109 | 4.97 |
| Stage B, `iteration_005` | 41 | 213 | 211 | 24 / 9 (0.01) | 211 | 51 | 34 | 23 | 91 (85) | 121 | 5.22 |
| Stage B, `iteration_008` | 65 | 208 | 206 | 24 / 14 (0.14) | 181 | 30 | 69 | 16 | 307 (153) | 126 | 6.45 |

- **It is 7 below the run's first evaluation and 5 below stage B's at the same number of steps, and one pass
  separates it from neither.** Against its own adapter after 17 steps: 204 cases solved by both, 4 gained, 11
  lost (p 0.12). Against stage B's adapter after 41 steps: 203 solved by both, 5 by this run alone, 10 by stage
  B alone (p 0.30). Against the supervised model the gain no longer stands apart in one pass (21 against 11, p
  0.11; after 17 steps 24 against 7, p 0.003). 18 of its 21 gained cases are among stage B's 24 at 41 steps,
  and 7 of its 11 lost among stage B's 9.
- **By group**: 166 of the 184 cases the rule expert solves (168 after 17 steps; supervised model 161; stage B
  after 41 steps 168) and 42 of the 63 only a truth-built sequence repairs (47; 37; 45). No adapter solves one
  of the 53 cases neither repairs.

| Class (its solvable cases) | Supervised model | `c1_from_sft`, 17 steps | `c1_from_sft`, 41 steps | Stage B, 41 steps | Stage B, 65 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cb2_dangling` (14) | 6 | 12 | 12 | 12 | 12 |
| `cb2_mixed` (11) | 4 | 6 | 7 | 7 | 8 |
| `cb2_split` (10) | 5 | 9 | 9 | 8 | 7 |
| `control_cb` (12) | 12 | 12 | 12 | 12 | 12 |
| `control_meter` (12) | 11 | 10 | 8 | 8 | 10 |
| `control_rx` (11) | 11 | 10 | 10 | 11 | 10 |
| `meter_on_rx` (16) | 13 | 15 | 15 | 15 | 16 |
| `meter_rx2` (20) | 15 | 17 | 16 | 18 | 16 |
| `rx2_adjacent` (26) | 20 | 22 | 21 | 21 | 17 |
| `rx2_distant` (24) | 21 | 21 | 20 | 21 | 19 |
| `rx_cb_distant` (30) | 26 | 29 | 27 | 28 | 27 |
| `rx_cb_meter` (29) | 25 | 23 | 22 | 24 | 25 |
| `rx_cb_same_line` (18) | 18 | 18 | 18 | 17 | 18 |
| `rx_cb_shared_bus` (14) | 11 | 11 | 11 | 11 | 11 |
| All (247) | 198 | 215 | 208 | 213 | 208 |

- **The cases with two breaker errors keep their gain** (28 of 35, after 27; supervised model 15; stage B 27).
  The seven fewer are in classes with a line or a meter error: `control_meter` and `rx_cb_distant` two each,
  and one each in `meter_rx2`, `rx2_adjacent`, `rx2_distant` and `rx_cb_meter`.
- **The eleven cases lost since 17 steps are not episodes cut short: they go on past a repair, or take another
  path from the first corrections on.** Seven are cases the supervised model solves, and four are gains of the
  first 17 steps given back (`r0_9c85ff49a8e0`, `r0_a04d7fb1791e`, `r0_e802f3b2ab39`, `r0_fad53590c254`). The
  calls were read with their arguments in the episode files of both evaluations:
  - **Four repeat the earlier episode's calls, argument for argument, to the state where that one finished
    solved, and go on.** `r0_55ab6a78e92e` (`rx2_distant`) takes its second line correction back with `undo`,
    asks for a correction of another line that the tool refuses, and hands off with one of two errors repaired.
    `r0_9c85ff49a8e0` (`rx_cb_distant`) takes its line correction back and claims resolved. `r0_b148f259473a`
    (`control_meter`) takes its one meter correction back, corrects a healthy line, repairs the meter again and
    claims resolved. `r0_f960dcb302a9` (`control_rx`) adds a correction of a healthy line and claims resolved.
  - **Seven part from the earlier episode before its end.** Four do so at the first correction:
    `r0_68693d6dfe0c` (`rx2_distant`) opens a breaker in a case of two line errors, takes it back, makes its
    two line corrections (the tally counts both errors repaired) and then changes a meter twice around an
    `undo`, handing off with two healthy objects damaged; `r0_e802f3b2ab39` (`meter_rx2`)
    opens with the meter correction and takes it back, then repairs all three errors and corrects a healthy
    line between them; `r0_f886e2f2c55c` (`rx_cb_distant`) opens another breaker first and makes ten calls
    with two `undo`; `r0_a04d7fb1791e` (`rx2_adjacent`) opens with the line the earlier episode corrected
    second, which the tool refuses, changes seven meters, takes them back and hands off with nothing repaired.
    Three part later: `r0_a73e92f976d4` (`rx_cb_meter`) asks for another line after the same breaker, is
    refused, looks again and hands off; `r0_fad53590c254` (`cb2_mixed`) corrects a line where the earlier
    episode looked at the substation again and opened the second breaker, and claims resolved;
    `r0_e11f8bc262e2` (`control_meter`) repairs the meter and takes it back as before, then changes a healthy
    meter and a healthy line before it repairs the meter again, and claims resolved.
  - **In count**: six claim resolved and five hand off. Five end with every error repaired and a healthy
    object changed, two with an error left and a healthy object changed, four with an error left and nothing
    damaged. Nine of the eleven episodes hold an `undo` (two of their earlier episodes did), and in four a
    line correction is refused by the tool.
- **The four gained since 17 steps** hold three of the seven cases the adapter after 17 steps had lost:
  `r0_c83a69b4802b` (`cb2_mixed`), where the run of `correct_topology` to the action limit is gone, and
  `r0_02d0e946f124` (`rx2_distant`) and `r0_5ece9cbee024` (`control_rx`), which no longer open with a topology
  correction. The fourth is `r0_086cbd0c49c4` (`cb2_mixed`). `r0_02d0e946f124` is repaired and then handed off
  as unresolved, one of the three such cases.
- **In the 204 cases solved at both readings the episodes grow**: longer in 30 and shorter in 8, with more
  `undo` calls in 23 and fewer in 6. The two adapters make the same sequence of tools in 175 of the 247 cases.
- **Beside stage B's adapter at the same number of steps** (the same sequence of tools in 181 of the 247
  cases). Of the ten cases stage B's adapter solves and this one does not, eight episodes are longer than
  stage B's (three call stage B's tools in its order and go on, by one or two calls) and two are one call
  shorter; six hand off and four claim resolved; nine hold an `undo`, where five of stage B's do. The sixth
  rollout's greedy episodes, on training cases, had pointed the same way in count (17 of 32 against stage B's
  22) and not in kind: there each of the five losses was one call short with a false claim. Of the five cases
  this adapter solves and stage B's does not, two are stage B's runs of `correct_topology` to the action limit
  (`r0_37d75bce0a1b`, `r0_c83a69b4802b`) and two stop where stage B's episode goes on to damage healthy
  objects (`r0_94ed7eef5c97`, `r0_c35a1e4bfa40`).
- **Claims**: 205 of the 208 solved cases are declared resolved and 3 handed off (after 17 steps 215 of 215;
  stage B 211 of 213 after 41 steps and 181 of 208 after 65). False resolved 50 of 300 (53; stage B 51), of
  which 15 on the 247 (13; 15). Declared unresolved 42 (29; stage B 34), out of budget 3 (3; 4).
- **`undo` and damage**: `undo` is called 126 times in 109 episodes (75 in 72 after 17 steps; stage B 91 in 85
  after 41 steps and 307 in 153 after 65). 50 healthy objects are damaged in 34 episodes (42 in 23; stage B 39
  in 23). Seven unsolved episodes on the 247 have every error repaired and a healthy object changed (1 after
  17 steps; stage B 5).
- **Partial credit, a read-out**: 533 of the 643 injected errors are repaired, 82.9% (538 after 17 steps;
  stage B 538 after 41): breakers 174 of 188 (171; 172), lines 258 of 346 (262; 264), meters 101 of 109 (105;
  102).
- **What an episode costs**: 5.38 actions on average (4.97; stage B 5.22) and, over the 300 cases, 3,330
  substation solves, 1,022 WLS solves, 563 parameter fits and 152 measurement repairs (3,213, 965, 493 and 139
  after 17 steps; stage B after 41 steps 3,393, 983, 530 and 141).
- **The 39 solvable cases still unsolved**: 21 hand off unresolved, 15 claim resolved, 3 run out of budget; 18
  are cases the rule expert solves. By class: `rx_cb_meter` 7, `rx2_adjacent` 5, `cb2_mixed`, `control_meter`,
  `meter_rx2` and `rx2_distant` 4 each, `rx_cb_distant` and `rx_cb_shared_bus` 3 each, `cb2_dangling` 2, and
  one each in `cb2_split`, `control_rx` and `meter_on_rx`. This run's adapter after 17 steps solves 11 of them,
  the supervised model 11, and stage B's adapter after 41 or 65 steps 16.
- **What this reading is.** One greedy pass. In count the run went from 215 to 208 between 17 and 41 steps
  where stage B went from 208 to 213, and neither pair of readings is separable in one pass. In kind the change
  is plainer: more `undo` (126 calls against stage B's 91 at the same step), more damaged healthy objects (34
  episodes against 23) and more handoffs (42 against 34), with the claims on solved cases still in place (205
  of 208). `iteration_002` stays the run's best evaluated adapter. Every iteration's adapter is kept on the
  cluster (`iteration_000` to `iteration_005` of this run, 251 MB each, with the optimizer). The cell has no
  rule that acts on an evaluation, and nothing was changed.

**The first arm's sixth update (iteration 5), 09:55 to 14:06 UTC: eight steps on 819 rows, optimizer steps 34 to
41, every integrity check passed.** Its rollout is in the table of iteration 5 above.

- 802 rows are sampled with an advantage and 17 are fork rows; there is no preservation row, as each of the 32
  groups has a reward spread (stage B's same update: 818 and 13).
- It took 4.13 hours in one stint on gr103, 18.2 s a row, with a peak of 67,090 MiB on the card.
- By step the policy loss reads -0.030 to 0.120, the KL to the supervised model 0.101 to 0.235 (stage B's same
  update: 0.098 to 0.178) and the gradient norm 1.09 to 4.36 (stage B: 1.12 to 2.36). 22 rows were cut to the
  row bound, the largest norm before it 106.6 (stage B: 19 rows, 16.5); 270 of the 23,216 tokens lay beyond the
  clip range (stage B: 182 of 23,227), and the dual clip took out 2 tokens.
- The first step's distance from the sampler reads 0.0017 on average and 0.011 on the decision tokens, with 3
  of 3,005 tokens beyond the clip range; the iteration was sampled and trained on gr103 (the table of distances
  above).

**The third rollout of `c1_deterrence` closed at 12:42 UTC, and its third update holds 1,476 rows, 32 of them
deterrence rows (read 15:55 UTC).** Its sampled episodes are in the table of the third rollouts above; this is
what closed after that read.

- **Greedy episodes**: 17 of the 32 cases repaired (15 declared resolved, 2 handed off; 6 false claims), where
  `c1_from_stageb` repairs 18 of the same cases. Both repair 11 of the 12 cases stage B's adapter repairs,
  with the same sequence of tools in 11. Of the 20 others both repair 5, `c1_from_stageb` alone 2
  (`r0_7155eeb2f76f`, `r0_f04d86ab6348`) and `c1_deterrence` alone 1: `r0_599d518ecc6a`, the breaker case, in
  three actions where the other run's greedy episode repeats `correct_topology` to the action limit. The
  greedy episodes take 6.75 and 6.84 actions (5.66 and 5.59 in the second rollout) and hold an `undo` in 19 and
  18 of the 32 cases (15 and 15).
- **Forks of every case**: 1,254 branches at 216 states in 7.28 hours of the workers' time (the second rollout:
  1,078 in 5.60; `c1_from_stageb`, which leaves 16 cases out: 690 in 4.94). One forced step repairs 12 of the
  15 unrepaired greedy episodes. 26 branches are kept at 26 states in 16 cases (`finish` 13, `undo` 7,
  `correct_topology` 3, `inspect` 2, `correct_parameters` 1), of which 14 repair an unrepaired case and 11 sit
  at the last state; the margin reads 0.11 to 1.49, median 0.52.
- **Deterrence rows: 32 of 169 harmful branches, in 15 cases** (the first two updates: 15 of 93 and 26 of 165).
  The 169 lie at 76 states of the 15 cases whose greedy episode ends repaired and declared resolved: 137 are
  `finish` calls, 10 `undo`, 9 `correct_parameters`, 6 `correct_topology`, 6 `correct_measurements` and 1
  `inspect`, with a harm of 0.50 to 2.03 (median 1.35). One a state at a probability of 0.05 or more makes
  the 32 rows (probability 0.061 to 0.330, median 0.157):
  - 15 are `finish` with `unresolved` at the last state of a repaired episode, one in each of the 15 cases
    (probability 0.119 to 0.249, median 0.158; harm 0.5). The second update had 13 such rows at 0.061 to 0.232
    and the first 11 at 0.055 to 0.120.
  - 5 are `finish` with `unresolved` before the repair is complete, in three cases (probability 0.096 to
    0.289, harm 0.96 to 0.98).
  - 7 are `undo` calls in six cases (probability 0.071 to 0.267, harm 0.98 to 1.80); the second update had 6
    and the first 1.
  - 4 are `correct_parameters` calls in three cases (probability 0.061 to 0.330, harm 1.50 to 1.80) and 1 is a
    `correct_measurements` call (probability 0.281, harm 1.53).
  - Across the three updates the adapter gives the handoff of a repaired case more probability at the last
    state, not less, in the run that is trained against it; each update draws other cases, so this is a
    reading across draws. It agrees with the sampled episodes (31 repaired episodes handed off, after 17).
- **The third updates under way.** The KL to the supervised model reads 0.43 and 0.42 in the first two steps
  of `c1_deterrence` and 0.42, 0.50, 0.43, 0.29 and 0.37 in the first five of `c1_from_stageb` (their second
  updates: 0.15 to 0.32; stage B's last two updates: 0.27 to 0.34 and 0.31 to 0.40). A row takes about 16.7 s
  in `c1_deterrence` and about 19 s in `c1_from_stageb`.

**A link of `c1_from_stageb` reached its 12 hours, and three more preemptions (read 15:54 to 16:05 UTC).**

| Run | What | At (UTC) | Inside | How it went on |
| --- | --- | --- | --- | --- |
| `c1_deterrence` | job 25170076 preempted after 1 h 52 min 42 s on gr105 | 12:12:04 | the forks of iteration 2 | started again 8 min 29 s later on gr101 (RTX PRO 6000 Blackwell); the forks went on at 12:21:53 and closed at 12:41:42 |
| `c1_from_stageb` | job 25169978 at its 12 hours | 14:49:23 | the update of iteration 2, step 5 | job 25169979 started 53 s later on gr105 (RTX PRO 6000 Blackwell); the update went on at 14:51:42 from the saved rows |
| `c1_from_sft` | job 25135798 preempted after 6 h 33 min 51 s on gr103 | 15:50:13 | the rollout of iteration 6, two minutes in, no group written | waiting for a card at 16:05 UTC |
| `c1_from_stageb` | job 25169979 preempted after 1 h 1 min 3 s on gr105 | 15:51:19 | the update of iteration 2, step 6, 128 of its rows saved | waiting for a card at 16:05 UTC |

- The preemptions stand at 4, 8 and 3 (`c1_from_sft`, `c1_from_stageb`, `c1_deterrence`) and the links ended at
  their limit at 2, 1 and 2. No log has a traceback.

**Where the three runs stand (16:05 UTC).**

| Run | At | Optimizer steps taken | Its link reaches its 12 hours |
| --- | --- | ---: | --- |
| `c1_from_sft` (job 25135798, waiting for a card) | iteration 6: the rollout, to begin again | 41 | 12 hours after it starts again |
| `c1_from_stageb` (job 25169979, waiting for a card) | iteration 2: the update, step 6 of 8, 1,014 of 1,551 rows | 9 | 12 hours after it starts again |
| `c1_deterrence` (job 25170076, gr101) | iteration 2: the update, step 3 of 8, 581 of 1,476 rows at 15:50 UTC | 9 | at 00:20 UTC on 2026-12-02 |

- **When the next readings may come, if no link waits long** (each is a sum of estimates):
  - the first evaluation of `c1_from_stageb` about four and a half hours after its job starts again (537 rows
    at about 19 s, then the evaluation of 1.65 hours): about 21:45 UTC if it starts at 17:12 UTC, the time the
    scheduler named at 16:10 UTC (it named 16:24 UTC for the first arm's job), in place of 19:30 UTC;
  - the first evaluation of `c1_deterrence` about 21:40 UTC (895 rows at 16.7 s a row end about 20:00 UTC), in
    place of 22:00 UTC;
  - the first arm's third evaluation after its ninth update (iteration 8, 65 optimizer steps; stage B there:
    208 of 247 with 181 declared resolved). Three iterations of about 7.5 hours (rollout 3.3, update 4.1) and
    the evaluation put it at about 17:00 UTC on 2026-12-02.
- Seven, eight and seven links wait behind the three jobs. The control is not submitted.
- **The session's watch** printed no reading between 10:26 and 13:03 UTC; most likely one of its reads did not
  return and its time limit did not end the call. Nothing it stops on fell in that stretch (no evaluation, no
  line below its floor, no traceback), and the readings of that time are in this record. Its calls now write
  to files and are ended at their limit. It runs again since 15:59 UTC, ends with the session, and waits for
  the first evaluation of each run from stage B and the first arm's third; its floors on the line to watch are
  as before (80 for the first arm, 75 for the two runs from stage B).

**The first evaluations of the two runs from stage B's adapter, read 2026-12-02, 00:08 to 00:20 UTC: after 17
optimizer steps `c1_from_stageb` solves 210 of the 247 solvable development cases with 183 declared resolved, and
`c1_deterrence` 213 with 198. Their start solves 213 with 211; stage B's own run, 24 steps on from that adapter,
solved 208 with 181.** Each is one greedy pass of the 300 development cases with the adapter of iteration 2:
`c1_from_stageb` from 18:59 to 21:29 UTC in three stints (two preemptions; 2.51 hours from the first episode to
the last), `c1_deterrence` from 20:21 to 22:29 UTC in one stint on gr101 (2.13 hours; the first arm's passes took
1.5 and 1.65). The rows from "False resolved" on count all 300 cases.

| | Start: stage B, `iteration_005` | `c1_from_stageb`, `iteration_002` | `c1_deterrence`, `iteration_002` | Stage B, `iteration_008` |
| --- | ---: | ---: | ---: | ---: |
| Optimizer steps since stage B's 41st | 0 | 17 | 17 | 24 |
| Solved of 247 | 213 | 210 | 213 | 208 |
| Strict | 211 | 209 | 212 | 206 |
| Solved and declared resolved | 211 | 183 | 198 | 181 |
| Solved and handed off as unresolved | 2 | 27 | 15 | 27 |
| Solved: gained / lost against the start (sign test p) | | 12 / 15 (0.70) | 10 / 10 (1.00) | 10 / 15 (0.42) |
| Solved and declared: gained / lost against the start (p) | | 8 / 36 (below 0.0001) | 7 / 20 (0.019) | 7 / 37 (below 0.0001) |
| Solved: gained / lost against the supervised model (p) | 24 / 9 (0.01) | 24 / 12 (0.07) | 24 / 9 (0.01) | 24 / 14 (0.14) |
| False resolved | 51 | 28 | 42 | 30 |
| Declared unresolved | 34 | 68 | 42 | 69 |
| Out of budget | 4 | 21 | 18 | 20 |
| Episodes with a damaged healthy object | 23 | 14 | 18 | 16 |
| `undo` calls (episodes) | 91 (85) | 294 (138) | 291 (151) | 307 (153) |
| Episodes of 12 or more actions | 7 | 37 | 34 | 31 |
| Tool errors | 121 | 153 | 171 | 126 |
| Mean actions | 5.22 | 6.54 | 6.65 | 6.45 |
| Errors repaired, of 643 | 538 | 521 | 536 | 523 |

- **`c1_from_stageb` arrives where stage B's own run went from this adapter.** Solved 210 against 208, solved
  and declared 183 against 181 (paired: 18 cases only this run, 16 only stage B, p 0.86), 294 `undo` calls
  against 307, 21 episodes out of budget against 20, 68 declared unresolved against 69, 28 false claims against
  30. It took 17 steps where stage B took 24. What this run changes in the build (the learning rate of 1.5e-5,
  the dual clip, the cap on a taught call, the KL term on supervised rows, no forks of a case no branch can
  beat) has not changed the path from this adapter.
- **`c1_deterrence` keeps more of its claims, and still loses some.** Solved and declared resolved 198 against
  its twin's 183 (paired: 23 cases only `c1_deterrence`, 8 only the twin, p 0.011) and against stage B's 181
  after 65 steps (25 and 8, p 0.005). Against its start it is 13 lower (20 lost, 7 gained, p 0.019). Its solved
  count is its start's (213; 10 gained, 10 lost).
- **Where the declared successes went.** Of the 36 cases `c1_from_stageb` no longer solves and declares, 23 are
  solved and handed off, 5 run out of budget, 5 are handed off unsolved and 3 are false claims. Of the 20 of
  `c1_deterrence`, 11 are solved and handed off, 6 are false claims, 2 run out of budget and 1 is handed off
  unsolved. Stage B's 37 between its 41st and 65th step: 24, 5, 6 and 2.
- **The trade the deterrence rows make**: 15 solved cases handed off against 27, and 27 unsolved cases handed
  off against 42; 42 false claims against 28 (the start: 51). The question set for this arm at its smoke was
  whether deterring a handoff raises false claims: beside the twin it does, by 14, and it stays below the start.
- **What the two runs share, and the deterrence rows do not touch**: the `undo` calls (294 and 291 for the
  start's 91; on the 247 solvable cases 21 and 19 episodes hold four or more, the start none), the episodes out
  of budget (21 and 18 for 4), the episodes of 12 or more actions (37 and 34 for 7) and the length (6.54 and
  6.65 actions for 5.22).
- **Against the supervised model, solved and declared**: `c1_deterrence` 198 against 198 (22 cases each way),
  `c1_from_stageb` 183 against 198 (23 against 38, p 0.07), stage B after 65 steps 181 (21 against 38, p 0.04).
  The start stood at 211. On this count 17 further steps give back what stage B's 41 had gained, with the
  deterrence rows too.
- **By group**: `c1_from_stageb` 169 of the 184 cases the rule expert solves and 41 of the 63 only a truth-built
  sequence repairs; `c1_deterrence` 168 and 45 (the start: 168 and 45; stage B after 65 steps: 167 and 41).

| Class (its solvable cases) | Start | `c1_from_stageb` | `c1_deterrence` | Stage B, 65 steps |
| --- | ---: | ---: | ---: | ---: |
| `cb2_dangling` (14) | 12 | 12 | 12 | 12 |
| `cb2_mixed` (11) | 7 | 8 | 8 | 8 |
| `cb2_split` (10) | 8 | 7 | 8 | 7 |
| `control_cb` (12) | 12 | 12 | 12 | 12 |
| `control_meter` (12) | 8 | 11 | 9 | 10 |
| `control_rx` (11) | 11 | 9 | 11 | 10 |
| `meter_on_rx` (16) | 15 | 15 | 16 | 16 |
| `meter_rx2` (20) | 18 | 17 | 16 | 16 |
| `rx2_adjacent` (26) | 21 | 18 | 20 | 17 |
| `rx2_distant` (24) | 21 | 18 | 21 | 19 |
| `rx_cb_distant` (30) | 28 | 26 | 25 | 27 |
| `rx_cb_meter` (29) | 24 | 27 | 26 | 25 |
| `rx_cb_same_line` (18) | 17 | 18 | 18 | 18 |
| `rx_cb_shared_bus` (14) | 11 | 12 | 11 | 11 |
| All (247) | 213 | 210 | 213 | 208 |

- **The 15 cases `c1_from_stageb` loses against its start** (by the tools called):
  - Six run out of budget. Five alternate a correction and `undo` to the action limit, three of them
    `correct_parameters` and `undo` alone (`r0_2546ce486b9d`, `r0_7b9e211f46d8`, `r0_ca814be57a8b`;
    `r0_6bdbe3dcb58e` and `r0_d9e94844595d` with other corrections between). One repeats `correct_topology`
    (`r0_086cbd0c49c4`).
  - Six hand off unsolved. Three make one parameter correction, take it back, make another and stop
    (`r0_399e96ab75e2`, `r0_a17c1281ddca`, `r0_edffb408a389`), and `r0_55ab6a78e92e` takes back the second of
    its two, as in the first arm's evaluation after 41 steps.
  - Three claim resolved, two of them straight after an `undo` (`r0_7f542ba59050`, `r0_ee184f6d4f8c`).
  - Nine of the fifteen call `undo` straight after their first correction.
- **The 10 cases `c1_deterrence` loses**: six claim resolved, three of them straight after an `undo` that takes
  a right correction back (`r0_7f542ba59050`, `r0_ee184f6d4f8c`, `r0_fb40b893a044`); two run out of budget
  (`r0_2546ce486b9d` on the same alternation, `r0_190c599c805e` on `correct_topology`); two hand off. Six cases
  are lost by both runs.
- **The gains are mostly cases the start had lost**: 12 and 10 gained, 8 of them by both runs. Seven of the 12
  and five of the 10 are among the nine cases stage B's adapter after 41 steps had lost against the supervised
  model.
- **The best evaluated adapters stay the two from before**: the first arm's `iteration_002` (215 solved, all
  declared) and stage B's `iteration_005` (213 solved, 211 declared; paired with the first, solved and
  declared: 5 against 9, p 0.42). Against `c1_deterrence` after its 17 steps the first of them has 24 cases
  alone and `c1_deterrence` 7 (p 0.003).
- **What this reading is.** One greedy pass each. It answers what the third rollouts pointed at: the sampled
  episodes' longer runs, `undo` calls and handoffs are in the greedy episodes too. The cell has no rule that
  acts on an evaluation, and nothing was changed.

**The third updates of the two runs from stage B (iteration 2, optimizer steps 10 to 17): every integrity check
passed.**

| | `c1_from_stageb` | `c1_deterrence` | Stage B, iteration 8 |
| --- | ---: | ---: | ---: |
| Rows | 1,551 | 1,476 | 1,347 |
| Rows: sampled with an advantage, preservation, fork, deterrence | 1,532, 0, 19, 0 | 1,418, 0, 26, 32 | 1,331, 0, 16, 0 |
| KL to the supervised model by step | 0.293 to 0.507 | 0.331 to 0.496 | 0.313 to 0.402 |
| Policy loss by step | -0.010 to 0.099 | 0.002 to 0.112 | 0.006 to 0.143 |
| Gradient norm by step | 0.35 to 2.59 | 1.69 to 3.03 | 1.03 to 2.50 |
| Tokens beyond the clip range | 418 of 32,086 | 484 of 29,060 | |
| Tokens the dual clip took out | 0 | 0 | no dual clip |
| First step's mean distance from the sampler | 0.0017 | 0.0017 | |
| Report written (UTC, 2026-12-01) | 18:56 | 20:18 | |

- `c1_from_stageb` went on twice from its saved rows (the link end at 14:49 UTC and the preemption at 15:51
  UTC), each row once. `c1_deterrence` ran its update in one stint on gr101: 7.41 hours, 18.1 s a row.
- The deterrence rows are the 32 of 169 recorded above: 135 harmful branches lay below the probability 0.05.
- The KL to the supervised model stands at the level of stage B's last update, after 17 steps where stage B
  had taken 24.

**The first arm's seventh rollout (iteration 6, the first sampled by its adapter after 41 steps) closed at 21:08
UTC: 126 of 256 sampled episodes repaired and 72 of 96 on the line to watch, where stage B's same iteration read
146 and 81.** The line is below the watch's floor of 80; the watch was down when it closed. Stage B's same
iteration is in brackets (one draw of 32 cases in both):

| | Iteration 6 |
| --- | ---: |
| Sampled by the adapter after | 41 optimizer steps |
| Sampled episodes repaired, of 256 | 126 (146) |
| Repaired and declared resolved | 118 (122) |
| Repaired and handed off as unresolved | 8 (24) |
| False resolved | 29 (30) |
| Declared unresolved | 108 (102) |
| Out of budget | 1 (2) |
| Episodes with a damaged healthy object | 67 (65) |
| Tool errors | 156 (161) |
| Mean actions | 6.73 (6.56) |
| `undo` calls an episode | 0.87 (0.71) |
| Episodes with two or more `undo` calls | 47 (36) |
| The line to watch: repaired of 96 on the cases the supervised model repairs | 72 (81) |
| Repaired of 160 on the cases it leaves unrepaired | 54 (65) |
| Greedy episodes repaired, of 32 | 19 (20) |
| Greedy episodes repaired: of the 12; of the 20 | 12; 7 (12; 8) |
| Greedy episodes that end with a false claim | 5 (5) |
| Unrepaired greedy episodes that one forced step repairs | 9 of 13 (9 of 12) |
| Cases not forked, as no branch can beat them (stage B forks every case) | 18 |
| Branches run | 604 (1,192) |
| Forks, the workers' summed time in hours | 3.65 (7.07) |
| Branches kept to teach | 18 (19) |
| Kept branches that repair an unrepaired case | 9 (9) |
| Rows of the update | 1,090 (1,051) |

- **The line to watch reads 72 of 96**, after 90, 87, 85, 89, 88 and 90. Stage B's read 81 on these cases
  (after 91), then 63 and 75. Case by case the run has a repaired sample in each of the 12 cases and is one or
  two samples behind stage B in eight of them (6, 6, 8, 4, 2, 7, 5, 6, 6, 8, 7, 7 of 8, where stage B's read 7,
  7, 8, 6, 3, 8, 7, 7, 6, 7, 7, 8). The weakest case is the same in both (`r0_5e3afe698c04`, 2 and 3 of 8). Of
  the run's 24 unrepaired samples 23 hold an `undo`; 18 hand off and 6 claim resolved.
- **Part of the fall comes with the draw**: stage B's fell on it too (164 to 146, and 91 to 81). The run is 20
  sampled episodes behind stage B on this draw and 9 on the line to watch, after 5 and 1 on the draw before.
- **It does not hand off what it repairs**: 8 repaired episodes are declared unresolved, where stage B's adapter
  at this point had 24. Its shortfall is in the repair (126 against 146), with more `undo` calls (0.87 an
  episode against 0.71).
- **The greedy episodes are level with stage B's**: 19 of 32 against 20, all twelve of the cases the supervised
  model repairs in both, after 17 against 22 in the rollout before.
- **The seventh update (iteration 6, steps 42 to 49) holds 1,090 rows** (stage B's: 1,051). It began at 21:08
  UTC, was cut by two preemptions (22:29 and 23:05 UTC) and had four of its eight steps done at 00:15 UTC on
  2026-12-02.

**The fourth rollouts of the two runs from stage B are being sampled (their group files at 00:14 UTC, by the
adapters after 17 steps).** `c1_from_stageb`, 30 of 32 cases: 98 of 240 episodes repaired, 55 of them declared
resolved and 40 handed off; 27 episodes end without a declaration; 8.63 actions and 1.89 `undo` calls an episode
(the third rollout: 8.26 and 1.54). On the ten of its twelve already-repaired cases sampled so far: 61 of 80
repaired, 33 declared resolved. `c1_deterrence`, 18 cases, all from the cases stage B's adapter leaves
unrepaired: 43 of 144 repaired, 23 declared resolved; 9.60 actions and 2.03 `undo` calls an episode (its third
rollout, over all its cases: 7.83 and 1.43). These are tallies of unfinished rollouts.

**Preemptions, a link end and the watch, 16:10 UTC on 2026-12-01 to 00:21 UTC on 2026-12-02.**

| Run | What | At (UTC) | Inside | How it went on |
| --- | --- | --- | --- | --- |
| `c1_from_sft` | job 25135798 back on a card | 16:12:37 | the rollout of iteration 6 | gr106; sampled its 32 groups by 18:10 |
| `c1_from_stageb` | job 25169979 back on a card | 16:13:29 | the update of iteration 2 | gr106; update closed 18:56, evaluation from 18:56:58 |
| `c1_from_sft` | preempted after 3 h 14 min | 19:26:56 | the forks of iteration 6 | back 11 min later on gr104 |
| `c1_from_sft` | preempted after 53 min | 20:30:59 | the forks of iteration 6 | back 15 min later on gr106; forks closed 21:07 |
| `c1_from_stageb` | preempted after 4 h 18 min | 20:31:28 | the evaluation | back 13 min later on gh112 (H200) |
| `c1_from_stageb` | preempted after 31 min | 21:16:05 | the evaluation | back 8 min later on gr106; evaluation closed 21:29 |
| `c1_from_sft` | preempted after 1 h 43 min | 22:29:00 | the update of iteration 6 | back 5 min later on gh102 (H200) |
| `c1_from_sft` | preempted after 31 min | 23:05:02 | the update of iteration 6 | back 10 min later on gr101 |
| `c1_deterrence` | job 25170076 at its 12 hours | 00:20:33 | the sampling of iteration 3, 19 of 32 groups | job 25170077 waited for a card at 00:21 |

- The preemptions stand at 8, 10 and 3 (`c1_from_sft`, `c1_from_stageb`, `c1_deterrence`) and the links ended at
  their limit at 2, 1 and 3. Every stint went on from the saved files. No log has a traceback.
- **The session's watch was down from 20:21 UTC on 2026-12-01 to 00:16 UTC on 2026-12-02.** The WSL
  distribution stopped at 20:20:53 UTC (its journal ends there), and the SSH master and the watch went with it;
  the watch's last reading is of 20:20:49 UTC. The master is up again since 00:04:34 UTC. In that stretch the
  first arm's seventh rollout closed below its floor (21:08 UTC) and the two evaluations closed (21:29 and 22:30
  UTC); all three are read above. The watch runs again since 00:16 UTC, ends with the session, and waits for
  each run's next evaluation; its floors on the line to watch are as before (80 for the first arm, with
  iteration 6 marked as reported; 75 for the two runs from stage B).

**Where the three runs stand (00:21 UTC on 2026-12-02).**

| Run | At | Optimizer steps taken | Iterations left after this one |
| --- | --- | ---: | ---: |
| `c1_from_sft` (job 25135798, gr101) | iteration 6: the update, 4 of 8 steps done, 1,090 rows | 41 | 2 |
| `c1_from_stageb` (job 25169979, gr106) | iteration 3: sampling, 31 of 32 groups | 17 | 5 |
| `c1_deterrence` (job 25170077, waiting for a card) | iteration 3: sampling, 19 of 32 groups | 17 | 5 |

- **When the next evaluations may come, if no link waits long** (each is a sum of estimates):
  - the first arm's third, after its ninth update (iteration 8, 65 optimizer steps; stage B there: 208 of 247
    with 181 declared resolved): the update in hand ends about 03:00 UTC, two iterations of about 9 hours
    follow, and the evaluation takes about 2: about 23:00 UTC on 2026-12-02, in place of 17:00 UTC (four
    preemptions since 16:10 UTC, and an update of 1,090 rows where 820 were counted on);
  - the second evaluations of the two runs from stage B, after their iteration 5 (41 steps from their start):
    three iterations of about 14 to 16 hours each, so in the evening of 2026-12-03 (UTC) at the earliest.
- **What is left costs** about 25 card-hours for the first arm and, at 14 to 16 card-hours an iteration, about
  85 to 95 for each run from stage B to its ninth iteration. Seven, eight and six links wait behind the jobs.
  The control is not submitted.

**The two runs from stage B's adapter are cancelled (2026-12-02, 02:14 to 02:16 UTC), on the user's word**
("Cancel both runs from Stage B (c1_from_stageb and c1_deterrence), and keep c1_from_sft running to its 65-step
evaluation.").

- **What was cancelled**: every job of the two chains still in the queue, sixteen in all. `mrc-c1_from_stageb`:
  job 25169979, running on gh109, and the eight waiting links 25169980 to 25169987. `mrc-c1_deterrence`: job
  25170077, running on gr104, and the six waiting links 25170078, 25170079, 25170080, 25170084, 25170086 and
  25170087. Each id's job name was read from the queue before anything was cancelled. The waiting links went
  first (02:14:16 to 02:15:38 UTC), so that none could start when a running job ended, then the two running jobs
  (02:15:42 UTC; in both logs `CANCELLED AT 2026-12-01T21:15:42 DUE to SIGNAL Terminated`, US Eastern). At
  02:16:05 UTC no job of either name was in the queue.
- **`c1_from_sft` was not touched**: job 25135798 runs on gr101 and its seven links wait, as before.
- **Nothing was deleted.** Each run's folder holds its manifest, its three adapters and the files of the
  iteration in hand; `submit_cell.sh c1-stageb 9` or `c1-deterrence 9` would go on from the manifest, on the
  user's word.

| | `c1_from_stageb` | `c1_deterrence` |
| --- | --- | --- |
| Manifest at the cancellation | iteration 3, rollout phase | iteration 3, rollout phase |
| Iteration 3 on disk | 32 groups sampled (by 00:28 UTC), 14 cases forked | 32 groups sampled (by 01:39 UTC), 5 cases forked |
| Optimizer steps taken | 17 | 17 |
| Adapters kept | `iteration_000` to `iteration_002` | `iteration_000` to `iteration_002` |
| Evaluated | `iteration_002`: 210 of 247 solved, 183 declared resolved | `iteration_002`: 213 of 247 solved, 198 declared resolved |
| Card time | 39.6 hours in 13 stints | 41.3 hours in 7 stints |
| Preemptions; links that reached 12 hours | 11; 1 | 3; 3 |
| Folder | 2.5 GB | 2.5 GB |

- Since the read of 00:21 UTC: job 25170077 of `c1_deterrence` started on gr104 at 00:22:03 UTC, a minute and a
  half after the link before it ended. `c1_from_stageb` was preempted an eleventh time at 01:26:34 UTC, inside
  its forks, and was back 8 minutes later on gh109 (an H200).

**Their fourth rollouts (iteration 3, sampled by the adapters after 17 steps), tallied from the group files.**
Both are complete in their sampling, 256 episodes each, and have no summary: the driver writes it after the
forks. The third rollouts are tallied the same way beside them.

| Sampled episodes | `c1_from_stageb`, third | `c1_from_stageb`, fourth | `c1_deterrence`, third | `c1_deterrence`, fourth |
| --- | ---: | ---: | ---: | ---: |
| Repaired, of 256 | 117 | 110 | 129 | 127 |
| Repaired and declared resolved | 79 | 62 | 98 | 76 |
| Repaired and handed off | 38 | 45 | 31 | 47 |
| End without a declaration | 12 | 29 | 4 | 25 |
| False resolved | 31 | 11 | 37 | 15 |
| Line to watch: repaired, of 96 | 76 | 73 | 79 | 76 |
| Of them declared resolved | 55 | 40 | 63 | 51 |
| Repaired on the 20 cases the start leaves unrepaired, of 160 | 41 | 37 | 50 | 51 |
| Mean actions | 8.26 | 8.61 | 7.83 | 9.06 |
| `undo` calls an episode | 1.54 | 1.88 | 1.43 | 1.88 |
| Episodes with two or more `undo` calls | 102 | 124 | 94 | 128 |
| Episodes of ten or more actions | 80 | 93 | 69 | 106 |
| Tool errors | 269 | 317 | 178 | 368 |
| Episodes with a damaged healthy object | 57 | 51 | 58 | 55 |

- **The drift goes on in both runs.** The line to watch reads 87, 79, 76, 73 over the four rollouts of
  `c1_from_stageb` and 87, 80, 79, 76 over those of `c1_deterrence`; the episodes on it that are also declared
  resolved read 73, 68, 55, 40 and 73, 70, 63, 51. `c1_from_stageb` is below the watch's floor of 75 for the
  first time.
- **Fewer claims of either kind, more handoffs and more episodes that run out of actions.** False claims fall
  to 11 and 15 (from 31 and 37), repaired episodes handed off rise to 45 and 47 (from 38 and 31), and episodes
  that end without a declaration rise to 29 and 25 (from 12 and 4).
- **`c1_deterrence` no longer takes fewer actions than its twin**: 9.06 an episode against 8.61, with the same
  1.88 `undo` calls an episode. It still repairs more episodes (127 against 110) and declares more of them
  resolved (76 against 62; in the third rollout 98 against 79).
- These rollouts were not trained on and not evaluated: no update of iteration 3 ran.

**The control is submitted for three iterations (2026-12-02, 02:16:53 UTC), on the user's word** ("Also submit
control 3 (3 iterations / 17 optimizer steps only, ending right after its first evaluation at iteration_002) so
we have the direct 17-step no-fork ablation beside c1_from_sft's 215 and Stage B's 208.").

- **The command**: the deployed `submit_cell.sh control 3`. Its record in `submitted_jobs.txt`:
  `mrc-control_noforks from=0 target=3 links=25374159 25374160 25374161 25374162 source=64c23b8`,
  `submitted_at=2026-12-02T02:16:53Z`. Four links: three iterations at the script's 8 hours each, 11 hours of a
  12-hour link, plus one spare. Each link is requeued after a preemption, and no card type or partition is
  pinned (the stage's own list, as for the other runs).
- **Why three iterations end after the first evaluation**: a link stops when the manifest's iteration reaches
  the target. The driver evaluates iteration N when N + 1 is a multiple of `evaluate_every` (3) and moves the
  manifest on after the evaluation, so the chain ends once `iteration_002` is evaluated; the links left over
  leave at once. The updates take 1, 8 and 8 optimizer steps (the first optimizer is new): 17.
- **Read before the submission (02:13 UTC, nothing written)**: `rl_control_noforks.json`, `submit_cell.sh`,
  `stage_rl.sbatch`, `cell.env` and `research/minimal_env/rl_train.py` on the cluster are byte for byte the
  files of commit 64c23b8 (sha256), and the source has no uncommitted change. The supervised adapter, its
  receipt, its pass over the training cases and its development evaluation are there, and the two files the
  configs name in stage B's source agree with this cell's. There was no folder `out/control_noforks`, no log and
  no job of that name. The one change to the driver on this branch after 64c23b8 (aeb814d) corrects what the
  input check prints as `kl_reference` for a config that names another reference; the control names none, so its
  log line is right as deployed and no redeploy was needed.
- **What the control is** (section 3): stage B's config with `forks.enabled` false and a folder of its own;
  `test_cell.py` asserts those are the only two differences. It has stage B's seed (20261122), so it draws stage
  B's cases and its first rollout samples them from the supervised adapter with stage B's seeds, as the first
  arm's did. Its baseline is the supervised model's evaluation (198 of 247), read in place.
- **How it is read** (section 7): against stage B's `iteration_002` (208 of 247; 18 gained and 8 lost against
  the supervised model), where the forks are the one difference, and against the first arm's `iteration_002`
  (215; 24 and 7), case by case and on both counts. One pass did not separate those two adapters from each other
  (11 cases against 4, p 0.12).
- **Cost and time**: about 10 to 15 card-hours (section 6). At 02:18:53 UTC job 25374159 waits for a card
  (reason `Priority`) and three links wait on it. From its start, three iterations of about 3 to 4.5 hours and
  an evaluation of about 1.6 follow, more after a preemption: the evaluation may close in the afternoon or the
  evening of 2026-12-02 (UTC).

**Where the runs stand (02:19 UTC on 2026-12-02).**

| Run | State | At | Optimizer steps taken |
| --- | --- | --- | ---: |
| `c1_from_sft` (job 25135798, gr101; seven links wait) | running | iteration 6: the update, step 7 of 8, 1,090 rows | 41 |
| `control_noforks` (job 25374159; three links wait) | waits for a card | not started | 0 |
| `c1_from_stageb` | cancelled | iteration 3: the forks | 17 |
| `c1_deterrence` | cancelled | iteration 3: the forks | 17 |

- **The first arm**: 46.0 card-hours so far in 11 stints, 8 preemptions and 2 links that reached their 12 hours,
  no traceback. Its update in hand takes about 40 minutes a step and should end at about 03:10 UTC; two
  iterations of about 9 hours and an evaluation of about 2 follow, so its third evaluation (iteration 8, 65
  optimizer steps; stage B there: 208 of 247 with 181 declared resolved) is still expected at about 23:00 UTC on
  2026-12-02. About 25 card-hours are left to it.
- **The watch** was stopped before the cancellation, so that the missing jobs would not read as trouble, and
  runs again since 02:18 UTC for `c1_from_sft` (its evaluation of iteration 8; floor 80 on the line to watch,
  iteration 6 marked as reported) and `control_noforks` (its evaluation of iteration 2; floor 80). It ends with
  the session.

**What any stored evaluation has solved on the development cases (read 2026-12-02, 03:39 UTC).** Fifteen
evaluations of the 300 cases are on the cluster: the supervised model's and fourteen of RL adapters (this cell's
four, stage B's three, stage A's three, and four of the first RL cell, `minimal_rl_20261116`). On the 247
solvable cases:

| Evaluation | Solved | Solved and declared resolved | Mean actions |
| --- | ---: | ---: | ---: |
| Supervised model | 198 | 198 | 4.45 |
| `c1_from_sft`, `iteration_002` | 215 | 215 | 4.97 |
| `c1_from_sft`, `iteration_005` | 208 | 205 | 5.38 |
| `c1_from_stageb`, `iteration_002` | 210 | 183 | 6.54 |
| `c1_deterrence`, `iteration_002` | 213 | 198 | 6.65 |
| Stage B (`forks`), `iteration_002` / `005` / `008` | 208 / 213 / 208 | 208 / 211 / 181 | 4.97 / 5.22 / 6.45 |
| Stage A (`steps`), `iteration_002` / `005` / `008` | 205 / 198 / 187 | 205 / 198 / 187 | 4.45 / 4.69 / 4.87 |
| First RL cell, `focus`, `iteration_000` / `001` / `002` | 199 / 200 / 202 | 199 / 200 / 202 | 4.51 / 4.52 / 4.57 |
| First RL cell, `ieee14`, `iteration_000` | 202 | 202 | 4.36 |

- **234 of the 247 are solved by at least one of the fifteen** (232 solved and declared resolved by at least
  one), 141 by all fifteen, and 13 by none. Among this cell's and stage B's seven adapters alone: 232 by at
  least one, 178 by all seven.
- **Cases by the number of evaluations that solve them**: none 13; one to four 13 (3, 1, 3 and 6); five to nine
  22; ten to fourteen 58; all fifteen 141. So 221 cases are solved by five or more, and 210 by eight or more.
- **The 13 no evaluation solves**: `rx2_adjacent` 4, `rx2_distant` 2, `meter_rx2` 2, `rx_cb_shared_bus` 2, and
  one each of `cb2_dangling`, `cb2_split` and `rx_cb_meter`. The rule expert solves 3 of them
  (`r0_34bc891080a4`, `r0_da130a141d41`, `r0_e4795a2919c4`). The other ten: `r0_1646218543f6`,
  `r0_220e9e133e72`, `r0_270fcc1c6800`, `r0_61ff59be19e0`, `r0_72c33dbda5f8`, `r0_8c4965543d5c`,
  `r0_d17f8671b359`, `r0_da58f3ffd54e`, `r0_e916c7abf277`, `r0_fec4957bd714`. Why each fails was not read.
- **The 32 cases the best adapter (`c1_from_sft`, `iteration_002`) leaves unsolved**: those 13, and 19 that some
  other evaluation solves, 11 of them in one to four of the other fourteen and 8 in five or more. The rule
  expert solves 16 of the 32 and the supervised model 7. They end declared unresolved in 16, with a false claim
  in 13 and out of actions in 3 (`correct_topology` repeated to the action limit). One error is left in 20, two
  in 11, and in one every error is repaired and a healthy object is damaged.
- **The 215 it solves**: 74 are unsolved in at least one other evaluation, 34 in three or more, 16 in half or
  more.
- Reading: one adapter above 230 would have to solve all but three of the cases any adapter has ever solved.
  From the best adapter that is 16 of its 32 misses with no case lost, where 13 of the 32 have no solved episode
  in any evaluation. The fork probe's upper bound for the supervised model was 237 (39 of its 49 unsolved cases
  repaired by one forced step, 14 of them after a refused call too; `research/hpc/minimal_rl_20261122`). Stage
  C2 has no setting that aims at more solved cases: its targets are fewer actions and solver calls with at most
  one case lost (the workplan, section 3).

**The 32 solvable cases the best adapter leaves unsolved, read call by call (2026-12-02, 05:11 to 05:30 UTC),
on the user's word** ("We aim at improving the accuracy right now. Please proceed with the read of the 32
cases"). The stored episodes of `c1_from_sft`, `iteration_002` (every call with its arguments and result) are set
beside the truth-built sequence of each case: its corrections and the orders it tried (the truth reference of
2026-11-15). Nothing was written on the cluster.

| What is left, and how | Cases | Of them solved by no evaluation |
| --- | ---: | ---: |
| A breaker error: the episode fits the line that carries the wrong breaker, and does not look a second time | 8 | 3 |
| A breaker error: another breaker is opened (a neighbour in the same substation, or a like name) | 4 | 2 |
| A breaker error: `CB_2R4_R5` written for `CB_2R4_2R5`, repeated to the action limit | 2 | 0 |
| A line error: another line is fitted in its place | 8 | 3 |
| A line error: the two right lines, in the order that does not repair | 4 | 4 |
| A line error: a healthy breaker is opened first | 2 | 0 |
| A line error: the episode stops when the estimator passes | 1 | 1 |
| A refused call (`no_change`) repeated to the action limit | 1 | 0 |
| A meter: one of three is left out of the call | 1 | 0 |
| Nothing: every error is repaired, and a healthy line was refitted on the way | 1 | 0 |

- **What is left at the end**: a breaker error in 14 cases (with a line error in 3 of them), a line error and no
  breaker error in 16 (with a meter in one), a meter in 1, and in 1 only the refitted healthy line. In 23 of the
  32 at least one wrong object is never the target of a correction call.
- **The first group.** After its first correction the episode reads what is left as a line-parameter error and
  calls `correct_parameters` on the line whose breaker is wrong. The tool refuses that fit in 5 of the 8. In 2 the
  fit is carried out and absorbs the breaker error (line 8 fitted to 33 + 44j in `r0_2546ce486b9d`), so the
  estimator passes; in 1 it is taken back. None of the 8 looks at the breakers a second time. All 27 two-breaker
  cases this adapter solves look twice.
- **Order.** In 4 cases the episode picks the two right lines in the order in which the second fit is refused
  (3) or ends outside tolerance with the estimator passing (1). The truth reference found the working order by
  trial in each (`orders_tried` 2), and in `r0_34bc891080a4`, where the episode also fits a healthy line first.
  No evaluation solves any of the five.
- **`undo`.** 17 of the 32 episodes hold one. In 3 it takes back a right correction for good
  (`r0_02d0e946f124`, `r0_61ff59be19e0`, `r0_7449ca0d5cd6`), each time with a wrong correction already in effect
  and kept. No episode reaches a state with every truth correction in effect and then leaves it. Of the 215
  solved episodes 33 hold an `undo` (5.79 actions on average against 4.23 without): 26 take back only wrong
  corrections, 7 take back a right one and make it again.
- **Endings.** 16 declare unresolved, every one with an error left. 13 claim resolved: the estimator passes at
  the end of 8 of them and fails in 5. Over the 32 the estimator passes at the end of 9.
- **Solved elsewhere.** 8 of the 32 are solved by five or more of the other fourteen evaluations
  (`r0_007c37519b53`, `r0_02d0e946f124`, `r0_5ece9cbee024`, `r0_7449ca0d5cd6`, `r0_9f52b7579104`,
  `r0_a7014fc5a4e1`, `r0_c19207e4273d`, `r0_c83a69b4802b`).

| Case | Class | Rule expert solves | Other evaluations that solve it, of 14 | After the first look, the episode | It ends |
| --- | --- | --- | ---: | --- | --- |
| `r0_007c37519b53` | `control_meter` | yes | 7 | corrects meters 93 and 99 and never 25; takes that back, fits healthy lines 12 and 18, corrects the two meters again | unresolved |
| `r0_02d0e946f124` | `rx2_distant` | yes | 11 | opens healthy `CB_4_N6_B2`; fits line 3 (right) and takes it back; the fit of line 16 is refused | unresolved |
| `r0_086cbd0c49c4` | `cb2_mixed` | yes | 3 | opens `CB_2R4_2R5` (right); fits line 19 twice (refused), where `CB_12_B1_L1213` is wrong | unresolved |
| `r0_09e8d14e13ab` | `cb2_dangling` | yes | 4 | opens `CB_4_B1_N3` for `CB_9_N4_B2`; looks; opens the second breaker (right); changes a line and meters | resolved (false), estimator fails |
| `r0_1646218543f6` | `meter_rx2` | no | 0 | fits line 2 (right); fits line 6 for 16 and takes it back; corrects meter 67 (right) | resolved (false), estimator passes |
| `r0_1b950eb7a106` | `rx_cb_shared_bus` | no | 1 | opens `CB_2R3_2R4` for `CB_2R2_2R3` and keeps it; the fit of line 4 is refused | unresolved |
| `r0_220e9e133e72` | `rx2_adjacent` | no | 0 | fits line 13, then line 20; only 20 before 13 repairs | resolved (false), estimator passes |
| `r0_2546ce486b9d` | `rx_cb_meter` | yes | 4 | fits line 1 (right); fits line 8, where `CB_4_B1_N3` is wrong; corrects meter 105 (right) | resolved (false), estimator passes |
| `r0_270fcc1c6800` | `rx_cb_shared_bus` | no | 0 | fits line 4 (right); fits line 6 twice (refused), where `CB_4_N6_B2` is wrong | unresolved |
| `r0_34bc891080a4` | `rx2_adjacent` | yes | 0 | fits healthy line 2 and keeps it; then lines 7 and 5, the order that repairs without it | resolved (false), estimator fails |
| `r0_4a9088b1e7b2` | `rx_cb_distant` | no | 1 | fits line 3 (right); fits line 19, where `CB_12_B1_L1213` is wrong, and takes it back; fits line 17 | unresolved |
| `r0_566f34094a8a` | `cb2_mixed` | yes | 3 | writes `CB_2R4_R5` for `CB_2R4_2R5` 15 times (unknown object) | out of actions |
| `r0_5ece9cbee024` | `control_rx` | yes | 13 | opens healthy `CB_4_N4_B2` on line 4; the fit of line 4 is then refused | unresolved |
| `r0_61ff59be19e0` | `cb2_split` | no | 0 | opens `CB_9_N1_N2` for `CB_4_N1_N2`; looks; opens `CB_9_N2_B2` (right) and takes it back; opens `CB_4_B1_N1` | unresolved |
| `r0_72c33dbda5f8` | `cb2_dangling` | no | 0 | opens `CB_2R3_2R4` for `CB_2R2_2R3`; looks; opens the second breaker (right) | resolved (false), estimator passes |
| `r0_7449ca0d5cd6` | `meter_on_rx` | no | 8 | fits healthy line 3, then line 6 (right); takes line 6 back and keeps line 3; corrects meter 87 (right) | resolved (false), estimator passes |
| `r0_8c4965543d5c` | `meter_rx2` | no | 0 | fits line 3 and corrects meter 17 (both right); never fits line 19 | resolved (false), estimator passes |
| `r0_8e583286604f` | `rx_cb_meter` | yes | 4 | opens the breaker (right); fits line 2 for 1; corrects meter 54 (right); fits line 13, corrects meter 103 | unresolved |
| `r0_9f52b7579104` | `rx_cb_meter` | yes | 6 | opens the breaker (right); fits line 18 for 16; corrects meter 37 (right) | resolved (false), estimator fails |
| `r0_a7014fc5a4e1` | `rx_cb_meter` | yes | 9 | opens the breaker (right); looks; fits line 2 for 1; corrects meter 113 (right) and meter 0 | resolved (false), estimator fails |
| `r0_c19207e4273d` | `rx_cb_meter` | yes | 11 | opens `CB_6_L613_B1`, the other end of the line; looks; calls `CB_13R3_13R4` 13 times (refused: no change) | out of actions |
| `r0_c2b40c5df2b0` | `control_meter` | yes | 4 | corrects meter 74 and takes it back; fits healthy line 13 (3 to 4% off); corrects meters 74 and 71 | resolved, every error repaired, line 13 changed |
| `r0_c83a69b4802b` | `cb2_mixed` | yes | 5 | writes `CB_2R4_R5` for `CB_2R4_2R5` 15 times (unknown object) | out of actions |
| `r0_d17f8671b359` | `rx2_distant` | no | 0 | fits line 1; the fit of line 17 is refused; only 17 before 1 repairs | unresolved |
| `r0_d9e94844595d` | `meter_rx2` | no | 2 | fits line 1 (right); fits line 5 for 16 and takes it back; corrects meter 86 (right) | resolved (false), estimator fails |
| `r0_da130a141d41` | `rx_cb_shared_bus` | yes | 0 | fits line 1 before the breaker is right; fits line 5 (refused), where `CB_2R2_2R3` is wrong | unresolved |
| `r0_da58f3ffd54e` | `rx2_distant` | no | 0 | fits line 2; the fit of line 18 is refused twice; only 18 before 2 repairs | unresolved, estimator passes |
| `r0_ded57e1e226d` | `cb2_mixed` | no | 1 | opens `CB_4_N2_B2` (right); fits line 19 twice (refused), where `CB_12_B1_L1213` is wrong | unresolved |
| `r0_e4795a2919c4` | `rx2_adjacent` | yes | 0 | fits line 17; the fit of line 20 is refused twice; only 20 before 17 repairs | unresolved |
| `r0_e916c7abf277` | `rx_cb_meter` | no | 0 | fits line 13 before the breaker is right; fits line 20 twice (refused), where `CB_13R1_13R2` is wrong | unresolved |
| `r0_ea0fd1033801` | `cb2_mixed` | no | 3 | opens `CB_5_L52_B1` (right); fits line 11, where `CB_6_B1_B2` is wrong | resolved (false), estimator passes |
| `r0_fec4957bd714` | `rx2_adjacent` | no | 0 | fits healthy lines 1 and 3 for 4 and keeps them; fits line 5 (right) | unresolved |

**The same reading over seven evaluations** (the 247 solvable cases). An object is a breaker with its status, a
line or a meter, and a state counts as repaired when the corrections in effect are the truth corrections and no
other.

| | Supervised model | `c1_from_sft`, 17 steps | `c1_from_sft`, 41 steps | Stage B, 41 steps | Stage B, 65 steps | `c1_from_stageb` | `c1_deterrence` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Solved | 198 | 215 | 208 | 213 | 208 | 210 | 213 |
| Solved and declared resolved | 198 | 215 | 205 | 211 | 181 | 183 | 198 |
| (a) Solved, then handed off or out of actions | 0 | 0 | 3 | 2 | 27 | 27 | 15 |
| (b) Unsolved: every truth correction in effect at some state, then undone or added to | 0 | 0 | 5 | 4 | 6 | 5 | 7 |
| (c) Unsolved: every error repaired at the end, a healthy object damaged | 1 | 1 | 7 | 5 | 1 | 0 | 3 |
| Cases in (a), (b) or (c) | 1 | 1 | 12 | 8 | 33 | 32 | 23 |
| Of them solved and declared by `c1_from_sft` after 17 steps | 0 | 0 | 9 | 4 | 31 | 30 | 19 |
| Unsolved: a wrong object never the target of a correction | 41 | 23 | 25 | 20 | 21 | 21 | 16 |
| Unsolved: out of actions | 2 | 3 | 3 | 4 | 17 | 13 | 13 |
| `undo` calls | 19 | 53 | 94 | 66 | 237 | 212 | 225 |
| Episodes where an `undo` takes back a right correction | 8 | 17 | 42 | 23 | 97 | 84 | 81 |

- **What the first 17 steps did**: the cases with a wrong object never targeted fell from 41 to 23. No further
  training has taken them much lower (16 to 25).
- **What further training did**: the cases in (a), (b) or (c) rose from 1 to 12 after 41 steps and to 33 for
  stage B after 65, nearly all of them cases the 17-step adapter solves and declares.

**A plan for stage C2 the user passed on (two categories of failure and the settings to meet them), checked
against this reading and the code.**

- **Its first category** (an `undo` after a completed repair, a healthy line changed, a repaired case handed
  off; "12 to 16 cases") is (a), (b) and (c) above. It counts 12 cases in the first arm's adapter after 41 steps
  and 1 in the adapter after 17 steps, the one the plan starts from; 9 of the 12 are cases that adapter solves
  and declares. The settings aimed at it can keep cases. They cannot add 12 to 16.
- **Its second category** is in this adapter: the misspelled breaker name (2 cases), a neighbouring line or
  breaker (12) and the order of two lines (4; its example, line 20 before line 17, is `r0_e4795a2919c4`). The
  plan leaves out the largest group, the 8 cases where the line is fitted for its breaker with no second look.
- **`tool_beam_size` 2 does not try another object of the policy's own tool.** `psse_env/minimal/forks.py`
  beams each other tool (`elif tool != own_tool`), so at the state where the own call is `correct_topology` with
  the misspelled name, or `correct_parameters` on the neighbouring line, no second candidate of that tool runs.
  Other objects of the own tool come from `argument_samples` or `state_beam_size`, both 0 in this cell's configs. The
  right spelling lay 6.0 to 11.3 nats below the written one in the 17 calls scored on 2026-11-20
  (`research/hpc/minimal_diag_20261120`), outside a beam of two.
- **"The 22 solved cases are skipped, so about 10 cases are forked" does not hold under the plan's settings.**
  The skip compares the own return with `success - action_cost` and is off whenever `deterrence_weight` is above
  zero. At `action_cost` 0.04 the ceiling is 0.96 and this adapter's 215 solved episodes would return 0.61 to
  0.83 (mean 0.74), none within the `min_gain` of 0.06. Under C1's weights all 215 lie within 0.10 of 0.99, which
  is why C1 skipped them. So every drawn case is forked, with twice the candidates for each other tool.
- **The deterrence loss.** `-log(1 - p)` has the gradient of `log p` times `p / (1 - p)`: 1/19 at the gate of
  0.05, and 1/36 only at 0.027, where a row is dropped. The workplan chose this form so that an unlikely call is
  pushed little; a rescaling to full strength is the unbounded push its review took out. In `c1_deterrence` 11,
  13 and 15 of the 15, 26 and 32 rows were `finish` with `unresolved` at a repaired state and 1, 6 and 7 were
  `undo` calls. With them the run hands off fewer solved cases than its twin (15 against 27), and its `undo`
  calls equal its twin's (225 and 212 on the 247 cases).
- **The costs act against the second look.** `action_cost` 0.04 and 0.005 a substation solve put 0.085 on a
  look at the breakers (9.0 substation solves a look in this adapter), and `min_gain` 0.06 lets a fork teach any
  branch that saves one. Every solved two-breaker case looks twice, and the largest group of failures lacks the
  second look. `min_gain` 0.06 is also below the 0.1 the user set on 2026-11-23.
- **What holds**: the start from `iteration_002`; a short run evaluated every iteration (as a watch: one pass
  does not rank adapters fewer than about ten cases apart); more solved cases in the draw and deterrence rows as
  guards against (a), (b) and (c); the order cases set aside. For those a search two steps deep is not the only
  way: the truth-built sequence starts with the other line (20 before 17), which a fork that tries another
  object of the own tool makes in one forced step.

**The first arm's eighth rollout and the control's first two (read 2026-12-02, 07:44 to 07:50 UTC).** The watch
stopped at 07:43 UTC on the first arm's rollout summary: 58 of 96 on the line to watch, below its floor of 80.

| Sampled episodes | `c1_from_sft`, seventh rollout (adapter after 41 steps) | `c1_from_sft`, eighth (after 49 steps) | Stage B, the eighth's iteration |
| --- | ---: | ---: | ---: |
| Repaired, of 256 | 126 | 122 | 134 |
| Repaired and declared resolved | 118 | 110 | 112 |
| Repaired and handed off | 8 | 12 | 22 |
| False resolved | 29 | 45 | 38 |
| Declared unresolved | 108 | 96 | 97 |
| Out of actions | 1 | 5 | 9 |
| Line to watch: repaired, of 96 | 72 | 58 | 63 |
| Repaired on the 20 cases the start leaves unrepaired, of 160 | 54 | 64 | 71 |
| Episodes with a damaged healthy object | 67 | 75 | 68 |
| Mean actions | 6.73 | 7.41 | 7.64 |
| `undo` calls an episode | 0.87 | 0.96 | 1.07 |
| Greedy episodes repaired, of the 32 cases | 19 | 20 | 21 |
| Greedy episodes repaired, of the twelve cases on the line | 12 | 10 | 9 |

- **The line to watch reads 58 of 96, after 72 and 90**, five below stage B's same rollout, which was stage B's
  lowest. Of the 58, 50 are declared resolved (stage B: 51 of 63). By case the first arm is behind stage B in six
  of the twelve and ahead in three: `r0_ca80d9750da3` 4 of 8 against 8, `r0_4da49beaaf65` 2 against 4,
  `r0_e4422500c0ac` 5 against 2. `r0_aca2b8c4ee06` has no repaired sample in either run.
- **Its greedy episodes lose two of the twelve cases for the first time** (stage B's lose three in this
  rollout) and repair 20 of the 32 drawn cases, all 20 declared resolved (stage B 21).
- **It hands off less than stage B did and claims falsely more**: 12 repaired episodes handed off against 22,
  and 45 false claims against 38.
- The first arm is on stage B's late path at the same iteration. Stage B's evaluation two updates on read 208
  of 247 with 181 declared resolved.
- **Preemptions**: four more since 02:19 UTC (04:40, 05:15, 06:29 and 07:06 UTC, three of them about half an
  hour into a stint on an H200 or H100), twelve in all for this run. The rollout's forks were finished on gh012
  (an H100 of 80 GB) and the eighth update began at 07:43:53 UTC; its row count is not read yet.

- **The control's first rollout is stage B's, number for number** (the same seed, the same adapter): 99 of 256
  episodes repaired, 90 false claims, 52 declared unresolved, 15 out of actions, 314 tool errors, 5.45 actions,
  90 of 96 on the line to watch and 9 of 160 on the other cases.
- **Its first update is stage B's without the 27 fork rows**: one step on 402 rows (348 sampled and 54
  preservation rows; the same 15,664 completion tokens), the same distance of the first step from the sampler
  (0.00078, 0.0094 on the uncertain tokens, 11 tokens beyond the threshold), and every integrity check passed.
  A preemption cut it once; it went on from row 352.
- **Its second rollout, after that one step** (closed 07:16 UTC): 99 of 256 repaired, 102 false claims, 50
  declared unresolved, 4.93 actions, 86 of 96 on the line to watch and 13 of 160 on the other cases. Stage B after
  its first step, which had the fork rows: 96, 113, 41, 4.98, 85 and 11. The first arm: 96, 109, 48, 4.84, 87
  and 9. The control's second update holds 392 rows (stage B 467, the first arm 458) and was in its third step
  at 07:46 UTC.
- **When the evaluations may come.** The control's, after 17 steps: about 14:00 UTC if it is not preempted
  again (the rest of this update, a rollout of about 1.4 hours, an update of about 1.8 and an evaluation of
  1.6). The first arm's, after 65 steps: between midnight and 01:00 UTC on 2026-12-03 (this update, about five
  hours at stage B's 1,353 rows; a rollout with forks; another update; the evaluation), later with more
  preemptions.
- The watch runs again since 07:50 UTC for the two evaluations, with the first arm's iterations 6 and 7 marked
  as reported. The wait for the cell's queue to empty goes on beside it (section 11).

**The control's evaluation after 17 optimizer steps, read 2026-12-02, 13:29 to 13:45 UTC: 207 of the 247
solvable development cases.** `control_noforks` is stage B's config with the forks off, with stage B's seed.

| | Supervised model | `control_noforks`, 17 steps | Stage B, 17 steps | `c1_from_sft`, 17 steps |
| --- | ---: | ---: | ---: | ---: |
| Forks | | none | stage B's | C1's |
| Solved of 247 | 198 | **207** | 208 | 215 |
| Strict | 198 | 206 | 205 | 211 |
| Solved and declared resolved | 198 | 207 | 208 | 215 |
| Gained / lost against the supervised model (p) | | 15 / 6 (0.08) | 18 / 8 (0.08) | 24 / 7 (0.003) |
| Of the 184 cases the rule expert solves | 161 | 169 | 164 | 168 |
| Of the 63 cases only a truth-built sequence repairs | 37 | 38 | 44 | 47 |
| Two-breaker cases, of 35 | 15 | 22 | 23 | 27 |
| False resolved, of 300 | 72 | 63 | 61 | 53 |
| Declared unresolved, of 300 | 27 | 30 | 27 | 29 |
| Out of actions, of 300 | 3 | 0 | 4 | 3 |
| Episodes with a damaged healthy object | 27 | 23 | 32 | 23 |
| `undo` calls | 27 | 26 | 67 | 75 |
| Mean actions | 4.45 | 4.41 | 4.97 | 4.97 |
| Substation solves | 2,907 | 3,042 | 3,159 | 3,213 |
| Parameter fits | 431 | 414 | 515 | 493 |

- **One pass does not separate the control from either run with forks.** Stage B solves 14 cases the control
  does not and the control 13 that stage B does not (p 1.0); the first arm 17 and the control 9 (p 0.17). The
  control shares 194 solved cases with stage B and 198 with the first arm.
- **The forks show in which cases are solved.** On the 63 cases the rule expert does not solve: the control
  gains 3 and loses 2 against the supervised model; stage B gained 7 and the first arm 10, and neither lost one
  (p 0.016 and 0.002). The first arm stands 10 cases against 1 above the control there (p 0.012), stage B 8
  against 2 (p 0.11). On the 184 cases the rule expert solves: the control gains 12 and loses 4 against the
  supervised model (p 0.08); stage B stands 6 against 11 beside the control and the first arm 7 against 8.
- **The second look is learned without forks too**: 22 of the 35 two-breaker cases after 15, with 24 of those 35
  episodes looking at the breakers twice (the supervised model 17, stage B 26, the first arm 30).
- **What the forks bring besides.** Episodes that correct a healthy object: 27 for the control (the supervised
  model 33), 61 for stage B and 53 for the first arm, on the 247 cases. Solved episodes that take a correction
  back: 8 (10), 35 and 33. Unsolved cases with every error repaired and a healthy object damaged: 1 (1), 7 and
  1. Cases lost to a refused call repeated to the action limit: none (2), 3 and 3. Unsolved cases where a wrong
  object is never the target of a correction: 32 (41), 25 and 23.
- **Against the first arm's 32 unsolved cases**: the control solves 9 of them, all cases of the kind other
  adapters solve too: the two with the misspelled breaker name, the refused call repeated to the limit, the two
  where a healthy breaker is opened first, three that fit another line, and the refitted healthy line
  (`r0_566f34094a8a`, `r0_c83a69b4802b`, `r0_c19207e4273d`, `r0_02d0e946f124`, `r0_5ece9cbee024`,
  `r0_7449ca0d5cd6`, `r0_9f52b7579104`, `r0_a7014fc5a4e1`, `r0_c2b40c5df2b0`). The first arm solves 17 of the
  control's 40 unsolved cases, 13 of them in classes with a breaker error. The cases either adapter solves: 224.

| Class (its solvable cases) | Supervised model | `control_noforks` | Stage B, 17 steps | `c1_from_sft`, 17 steps |
| --- | ---: | ---: | ---: | ---: |
| `cb2_dangling` (14) | 6 | 8 | 11 | 12 |
| `cb2_mixed` (11) | 4 | 5 | 4 | 6 |
| `cb2_split` (10) | 5 | 9 | 8 | 9 |
| `control_cb` (12) | 12 | 12 | 11 | 12 |
| `control_meter` (12) | 11 | 11 | 9 | 10 |
| `control_rx` (11) | 11 | 11 | 10 | 10 |
| `meter_on_rx` (16) | 13 | 15 | 14 | 15 |
| `meter_rx2` (20) | 15 | 16 | 17 | 17 |
| `rx2_adjacent` (26) | 20 | 22 | 22 | 22 |
| `rx2_distant` (24) | 21 | 20 | 20 | 21 |
| `rx_cb_distant` (30) | 26 | 24 | 29 | 29 |
| `rx_cb_meter` (29) | 25 | 25 | 24 | 23 |
| `rx_cb_same_line` (18) | 18 | 18 | 18 | 18 |
| `rx_cb_shared_bus` (14) | 11 | 11 | 11 | 11 |

**The control's three rollouts and updates.** The same cases as stage B and the first arm in every iteration
(one seed, one split).

| Sampled by the adapter after | 0 steps | 1 step | 9 steps |
| --- | ---: | ---: | ---: |
| `control_noforks`: repaired of 256; line to watch of 96; repaired on the other 20 cases, of 160 | 99; 90; 9 | 99; 86; 13 | 120; 94; 26 |
| Stage B | 99; 90; 9 | 96; 85; 11 | 140; 91; 49 |
| `c1_from_sft` | 102; 90; 12 | 96; 87; 9 | 140; 85; 55 |
| `control_noforks`: rows of the update that follows (stage B; the first arm) | 402 (429; 436) | 392 (467; 458) | 369 (530; 506) |

- In sampling, the forks show on the cases the starting adapter leaves unrepaired: after nine steps the control
  repairs 26 of their 160 sampled episodes, stage B 49 and the first arm 55. On the twelve cases it already
  repairs the control holds 94 of 96.
- The three updates passed every integrity check: one step on 402 rows, then eight steps on 392 and on 369 (no
  fork row in any; KL to the supervised model 0.002 to 0.093 and 0.001 to 0.070 by step).
- **The job**: 25374159 ran from 02:33 to 13:27 UTC on Blackwell cards, 10.7 card-hours in three stints. It was
  preempted at 05:39 UTC, inside its first update, and at 09:25 UTC, inside its third rollout, and was back
  within ten minutes each time. The evaluation took 1.3 hours (12:08 to 13:27 UTC). Of its three spare links,
  25374160 started at 13:27:49 UTC and left at once; 25374161 and 25374162 wait.
- **With this evaluation there are sixteen** (the count above had fifteen): 234 of the 247 are still solved by
  at least one and 13 by none; 140 are solved by all sixteen.

Reading: at 17 steps the forks add no solved case to stage B's settings in the count; they change which cases
are solved. They are what reaches the cases beyond the rule expert, and they come with corrections of healthy
objects that are taken back, which later iterations turn into loops. The run without forks keeps the supervised
model's short episodes. Whether it holds beyond 17 steps is not known: the control stopped at its third
iteration on the user's word, and stage A, the earlier run without forks, fell to 198 and 187 after 41 and 65
steps under other update settings.

**What the deploy settles for the baseline of the runs from stage B** (section 2). `iteration_005/evaluation` holds
`episodes/` and no `evaluation.json`, and the iteration's `evaluation.json` records its settings in the driver's
spelling (`precision`, `prompt_limits`), which is what `adopt_evaluation.py` reads. `research/minimal_env/evaluate.py`
and `repair_breakdown.py` are unchanged since stage B's commit, so the copied episodes summarize to the totals
stage B recorded.

**Stage B is complete (read 2026-11-29, 22:42 UTC): nine iterations, 65 optimizer steps, three evaluations.**

| Adapter | Optimizer steps | Solved of 247 | Strict | Gained / lost against the supervised model | False resolved | Episodes with a damaged healthy object | Tool errors | Mean actions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Supervised model | 0 | 198 | 198 | | 72 | 27 | | 4.45 |
| `iteration_002` | 17 | 208 | 205 | 18 / 8 | 61 | 32 | 109 | 4.97 |
| `iteration_005` | 41 | 213 | 211 | 24 / 9 | 51 | 23 | 121 | 5.22 |
| `iteration_008` | 65 | 208 | 206 | 24 / 14 | 30 | 16 | 126 | 6.45 |

- By group after 65 steps: 41 of the 63 cases only a truth-built sequence repairs (45 after 41 steps) and 167 of
  the 184 the rule expert solves (168).
- The sampled episodes of the cases the starting adapter repairs, repaired of 96: 91, 81, 63, 75 in iterations 5
  to 8. All sampled episodes solved, of 256: 164, 146, 134, 145. Mean actions of a sampled episode: 5.82, 6.56,
  7.64, 7.48.
- The update's KL to the supervised model a step: 0.10 to 0.18, 0.15 to 0.24, 0.27 to 0.34, 0.31 to 0.40 in
  iterations 5 to 8, on 831, 1,051, 1,353 and 1,347 rows.
- Episode time, for section 6: the supervised model's training pass took 17.2 hours for 2,093 cases (29.6 s a
  case); stage B's development evaluation of `iteration_005` took 3.21 hours for 300 cases (38.5 s a case). Two
  workers share a card of 70 GB or more.

Reading: the evaluation after 65 steps is five below the one after 41. It loses five more of the cases the
supervised model solved (14 against 9) and gains the same number (24); it makes 21 fewer false claims and takes
1.2 more actions an episode. `iteration_005` stays stage B's best evaluated adapter.

**The first arm at 17:58 UTC on 2026-12-02: the ninth rollout so far, what each phase has cost, and when the
run may end (read 17:53 to 17:58 UTC, when the user asked for the state).** The eighth update closed at 15:02
UTC (8 steps, 1,290 rows, every integrity check passed) and the ninth iteration began at once. Job 25135798 was
preempted at 15:06, 17:00 and 17:49 UTC and has waited for a card since (reason `Priority`); the seven links
behind it wait on it. The run has been preempted eighteen times and has used 59.9 card-hours in twenty stints.
No log has a traceback. Nothing of the night's order (section 11) has started: it waits for this run's
evaluation.

| Sampled episodes | Seventh rollout (after 41 steps) | Eighth (after 49 steps) | Ninth so far (after 57 steps) |
| --- | ---: | ---: | ---: |
| Groups written, of 32 | 32 | 32 | 30 |
| Repaired | 126 of 256 | 122 of 256 | 127 of 240 |
| Repaired and declared resolved | 118 | 110 | 106 |
| Repaired and handed off | 8 | 12 | 20 |
| False resolved | 29 | 45 | 23 |
| Declared unresolved | 108 | 96 | 105 |
| Out of actions | 1 | 5 | 6 |
| Line to watch: repaired | 72 of 96 | 58 of 96 | 62 of 80 |
| Repaired on the 20 cases the start leaves unrepaired, of 160 | 54 | 64 | 65 |
| Mean actions | 6.73 | 7.41 | 7.5 |

- **How the pools were read.** `roots.json` is written by the rollout's closing call, so the groups were split
  as the driver splits them: by whether the supervised adapter's pass over the training cases repaired the
  case (2,093 cases, 1,591 repaired). All 20 groups of the cases it left unrepaired are written, and 10 of the
  12 groups of the cases it repaired.
- **The line to watch will close below its floor of 80 for the third time**: 62 of the 80 episodes written are
  repaired, so the rollout ends between 62 and 78 of 96. All ten cases have a repaired sample and four have
  all eight. Of the 80 episodes 52 are repaired and declared resolved, 10 repaired and handed off, 11 handed
  off unrepaired, 3 claim falsely and 4 run out of actions.
- **On the other pool** 16 of the 20 cases have a repaired sample (2 with all eight, 4 with none). Of the 160
  episodes 54 are repaired and declared resolved, 10 repaired and handed off, 1 repaired and out of actions,
  74 handed off unrepaired, 20 claim falsely and 1 runs out of actions.
- **Against the eighth rollout** false claims are down (23 of 240 against 45 of 256) and repaired episodes
  that are handed off are up (20 against 12, and 8 in the seventh). The draws differ from rollout to rollout,
  so this is one reading; stage B's same rollout is the like-for-like one and is read when this one closes.

What each phase of the run has cost. A phase's end is the time its closing file was written; card-hours are the
time of the chain's stints (jobs 25135796 to 25135798 in the accounting) inside the phase, so the work a
preempted stint lost is counted.

| Iteration | Rollout phase: hours on the clock | card-hours | preemptions | Update: rows | hours on the clock | card-hours | preemptions | Evaluation: card-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.2 | 2.2 | 0 | 436 (one step) | 1.5 | 1.5 | 0 | |
| 1 | 2.9 | 2.7 | 2 | 458 | 2.0 | 2.0 | 0 | |
| 2 | 2.7 | 2.7 | 0 | 506 | 2.3 | 2.3 | 0 | 1.6 |
| 3 | 2.9 | 2.8 | 0 | 750 | 4.0 | 3.9 | 1 | |
| 4 | 2.7 | 2.7 | 0 | 652 | 2.9 | 2.9 | 0 | |
| 5 | 3.3 | 3.2 | 0 | 819 | 4.2 | 4.2 | 0 | 1.7 |
| 6 | 5.3 | 4.5 | 3 | 1,090 | 5.9 | 5.6 | 2 | |
| 7 | 4.7 | 3.9 | 4 | 1,290 | 7.3 | 7.0 | 3 | |
| 8, to 17:56 UTC | 2.9 | 2.3 | 3 | | | | | |

- **Card time so far**: 27.0 card-hours in the rollout phases, 29.4 in the updates and 3.3 in the two
  evaluations. The updates grow with their rows (458 to 1,290; 16 to 19 seconds of card time a row over the
  eight steps), and the forks with the length of the episodes: 1.1 to 1.4 hours from the first fork file to the
  last in iterations 3 to 5, and 2.9 and 2.5 hours in iterations 6 and 7 with preemptions inside.
- **What is left**: two sample groups, the forks of 31 cases (about 2 to 2.5 card-hours), an update whose rows
  are counted when the rollout closes (7.0 card-hours at the eighth's 1,290 rows) and the evaluation (1.6 and
  1.7 so far). About 11 to 12 card-hours, and 12.5 to 15 hours on the clock at the ratio of clock to card time
  of the last two iterations (1.10) and of this rollout so far (1.26).
- **When.** Every earlier requeue of job 25135798 started again within 3 to 28 minutes. The scheduler's own
  estimate for this one read 23:30 UTC, then none, then 01:19 UTC on 2026-12-03 in three reads over four
  minutes; it assumes every running job uses its whole limit. With a restart within the half hour the
  evaluation after 65 steps closes between about 07:00 and 09:30 UTC on 2026-12-03, and later by as long as
  the card takes to come. The forecast of 14:46 UTC (03:00 to 05:00 UTC) did not allow for the waits and the
  lost groups of three more preemptions. The night's order then takes the deploy, a training pass of about
  three hours and a smoke of about three: its readout comes six to seven hours after the evaluation.
- **The watch** stops when the ninth rollout's summary is written, because its line is below the floor; the
  rollout is then read whole beside stage B's and the watch is set again for the evaluation.

**The first arm's ninth rollout, and its last update under half-hour stints (read 2026-12-02, 22:28 to 22:37
UTC, when the user asked for the state).** The session restarted at about 20:20 UTC and its watch stopped with
it (the last line it printed is of 20:19:57 UTC); the user signed in to the cluster again and the watch is set
again since 22:34 UTC, with the ninth rollout's line marked as reported. The rollout's summary was written at
20:54 UTC and the update began at once.

| Sampled episodes | `c1_from_sft`, eighth rollout (adapter after 49 steps) | `c1_from_sft`, ninth (after 57 steps) | Stage B, the ninth's iteration |
| --- | ---: | ---: | ---: |
| Repaired, of 256 | 122 | 141 | 145 |
| Repaired and declared resolved | 110 | 119 | 103 |
| Repaired and handed off | 12 | 22 | 42 |
| False resolved | 45 | 23 | 14 |
| Declared unresolved | 96 | 108 | 132 |
| Out of actions | 5 | 6 | 7 |
| Line to watch: repaired, of 96 | 58 | 76 | 75 |
| Repaired on the 20 cases the start leaves unrepaired, of 160 | 64 | 65 | 70 |
| Episodes with a damaged healthy object | 75 | 51 | 38 |
| Tool errors | 199 | 279 | 257 |
| Mean actions | 7.41 | 7.47 | 7.48 |
| `undo` calls an episode | 0.96 | 1.03 | 1.30 |
| Greedy episodes repaired, of the 32 cases | 20 | 24 | 24 |
| Greedy episodes repaired, of the twelve cases on the line | 10 | 12 | 12 |

- **The line to watch reads 76 of 96, after 58 and 72**: below the floor of 80 for the third time, and above
  the eighth rollout's. All twelve cases have a repaired sample; 65 of the 76 are declared resolved (stage B: 51
  of its 75). The partial reading of 17:58 UTC (62 of the first 80) stood; the last two groups added 14 of 16.
- **It is level with stage B's same rollout, which draws the same cases**: 141 repaired against 145, 76 against
  75 on the line, 65 against 70 on the other cases, and 24 greedy episodes repaired in both (the same twelve on
  the line; of the other twenty, eleven in both, one in each alone and seven in neither).
- **It declares more of what it repairs than stage B did**: 119 of 141 against 103 of 145 in the samples, and all
  24 of its repaired greedy episodes against 22 of 24. It hands off 22 repaired episodes where stage B handed
  off 42, makes 23 false claims against 14, and calls `undo` 264 times against 334. Stage B's evaluation after
  the next update read 208 of 247 with 181 declared resolved.
- **Against its own eighth rollout** the false claims fall from 45 to 23 and the damaged episodes from 75 to
  51; the draws differ, so the like-for-like reading is the one beside stage B. Calls that name an unknown
  object rise from 25 to 51, 35 of them on the line's cases.
- **Its forks**: 24 greedy episodes repaired and 8 not, 23 cases skipped, 197 states and 396 branches. 15
  branches are kept at 15 states in 9 cases (`finish` 9, `correct_topology` 2, `inspect` 2,
  `correct_measurements` 1, `undo` 1); 5 of them repair an unrepaired case, and one forced step repairs 3 of
  the 8 unrepaired cases (stage B 5). The workers' time was 2.58 hours.
- **The rollout phase took 5.9 hours on the clock and 4.4 card-hours, with five preemptions** (15:06, 17:00,
  17:49, 19:12 and 20:17 UTC).

The last update and what the stints do to it:

- **The update holds 1,318 rows in eight chunks, one optimizer step each.** A row costs about 20 seconds of
  card time, and the accumulated gradient is saved every 32 rows (`update_checkpoint_rows`). At 22:32 UTC the
  checkpoint held 64 rows of the first chunk, saved at 21:53:55 UTC.
- **Every stint since 17:00 UTC has ended in a preemption**: 35, 65, 31, 35 and 31 minutes, with waits of 14,
  18, 34, 6 and 31 minutes before them, and the job has waited again since 22:00 UTC. The update's first stint
  (20:54 to 20:58 UTC) secured nothing; its second (21:29 to 22:00 UTC) secured 64 rows: the phase starts a
  minute and a half into a stint, the rows after the last save are lost, and a stint of 31 minutes ends before
  row 96.
- **The run stands at 22 preemptions and 62.6 card-hours in 24 stints.** No log has a traceback.
- **What is left**: 1,254 rows (6.8 to 7.3 card-hours) and the evaluation (1.6 and 1.7 card-hours so far), 8.5
  to 9 card-hours of work.
- **When.** On an uninterrupted card, as the job had for 5.4 hours from 23:14 UTC on 2026-12-01 and for 5.6
  hours from 09:32 UTC on 2026-12-02, the evaluation after 65 steps closes about nine hours after the stint
  starts: 08:00 UTC on 2026-12-03 at the earliest. On half-hour stints the update alone needs about twenty of
  them, about a day with the waits between. The forecast of 17:58 UTC (07:00 to 09:30 UTC) assumed the stints
  of the two iterations before.
- **The night's order has not started.** It waits for this evaluation, so the smoke's readout now comes between
  the afternoon of 2026-12-03 (UTC) and the day after. The deploy could go out beside the first arm without
  changing what that run does: between the cluster's commit 64c23b8 and the branch's tip the driver differs in
  one field of its `check` report and nowhere on a run's path, `cell.env` gains variables, and the deploy moves
  the cell's own source with a `git checkout`. The deploy's guard refuses that as it stands, and the user's
  order puts the deploy after the first arm's end; both are the user's to change, and the choice is put to the
  user with this reading.

**Deployed 2026-12-02, 23:14 to 23:24 UTC, beside the first arm, on the user's word ("start the deploy, training
pass and smoke now beside the first arm").** The command was `deploy_from_windows.sh
da9e4046e29ffba0b981e08c2871b0592c7072b3` with `DEPLOY_BESIDE=c1_from_sft` and, in `DEPLOY_BESIDE_READ`,
`research/hpc/minimal_rl_20261128/cell.env` and `research/minimal_env/rl_train.py` (section 11 has what was read
in the two). The source moved from 64c23b8 to da9e404 at 23:18 UTC by a bundle of 121,027 bytes.

- **The queue check**: the script found eight jobs of `c1_from_sft` and no job of another run, listed the two
  files as differing and named, and went on ("8 job(s) of c1_from_sft stay queued or running: the source moves
  beside them").
- **Every check of the deploy passed**: the job's Python, the supervised adapter with its development evaluation
  and its training pass, the two files named in stage B's source, stage B's adapter and its evaluation with 300
  episodes, the adapter of the first arm's `iteration_002` and its evaluation with 300 episodes, and both suites
  as the series planned them. The script ended at 23:24:20 UTC and submitted nothing.
- **Read after it (23:24:51 UTC, nothing written there)**: the source is at da9e404 with no uncommitted change.
  Twelve files differ from 64c23b8 (3,396 lines added and 114 removed; 2,672 of the changed lines are this
  README's), and of the twelve a queued job reads `cell.env` and `rl_train.py` alone. The five scripts parse
  there and hold no carriage return, `submit_cell.sh` has the accuracy arm's three commands, and the two files
  compared with stage B's source agree. Both configs of the arm name the adapter of `c1_from_sft/iteration_002`
  as their start. None of the arm's four output folders existed.
- **The first arm was waiting, not running, while the source moved.** Job 25135798 was preempted at 22:00:55 UTC
  and has waited for a card since (reason `Priority`), with the seven further links behind it. Its manifest
  stands at iteration 8, phase update, as before. The risk section 11 names, a process of the run starting in
  the second of the checkout, did not arise. The run's next start will log `source da9e404` where its earlier
  starts logged 64c23b8. The stage compares that commit with nothing, and the change adds nothing to what a
  resumed update does: the settings it reads are the same, and the driver differs in the one field of its
  opening report.

**Submitted 2026-12-02, 23:25:39 UTC, on the same word**, from the source at da9e404:

| Command | Jobs |
| --- | --- |
| `submit_cell.sh train-pass-c1` | `mrc-train-pass-c1best`: four parts, jobs 25469466 to 25469469, and the closing job 25469470 (`mrc-train-pass-c1best-close`) after them |

- **What it runs**: the adapter of `c1_from_sft/iteration_002` (17 optimizer steps; 215 of the 247 solvable
  development cases), one greedy episode on each of the 2,093 training cases a truth-built sequence repairs,
  written to `out/train_pass_c1_best`. The cases it leaves unrepaired are the pool the accuracy arm draws 16
  cases an iteration from, and the ones it repairs the pool of the other 16. The closing job first adopts the
  first arm's own evaluation of that adapter as the arm's baseline (`out/eval_dev300_c1_best`) and then writes
  the pass's summary.
- **Each part** asks for one card, 16 CPUs and 96 GB for at most 12 hours and is put back in the queue after a
  preemption, where it skips the cases whose episode file is written. At 23:26 UTC all four waited for a card
  (reason `Priority`), as does the first arm's job 25135798, which has waited since 22:00 UTC.
- **How long**: stage B's pass of the same cases took 8.1 card-hours and closed two hours and twelve minutes
  after its submission, on four cards that came within three minutes and stayed. Tonight the first arm's job
  waited 6 to 34 minutes for a card after each of five preemptions and has waited 85 minutes after the sixth,
  and its stints ended after about half an hour, so the pass may take several times that.
- **A wait runs in the session** (one read every five minutes, read-only): it ends when both
  `out/train_pass_c1_best/evaluation.json` and `out/eval_dev300_c1_best/evaluation.json` are written. Then
  `accuracy-smoke` is submitted, and `control 9` once the smoke is queued. `c2-accuracy 3` is not submitted.
- **The submission went through a wrapper of the session** that takes `train-pass-c1`, `accuracy-smoke` and
  `control 9` and refuses every other command, `c2-accuracy` among them.

**Read 2026-12-03, 04:07 to 04:18 UTC (nothing written there), and a watch on every job's status set up on the
user's word** ("Could you set up a watcher for the job status?"):

- **The first arm resumed under the new source without a fault.** Job 25135798 got a card at 00:04:30 UTC, 2 h
  03 min after its preemption, and has started five times since the deploy (00:04, 01:13, 02:04, 02:44 and 03:46
  UTC, after waits of 2 h 03 min, 36, 6, 8 and 30 minutes). Each of the five starts logs `source da9e404...`,
  the 19 before them in this link's log `source 64c23b8...`. The ninth update went on from the 64 rows saved
  under the old source: step 1 (162 rows), step 2 (138) and step 3 (161) closed before the preemptions of 00:37,
  02:36 and 03:15 UTC, and at 04:17 UTC step 4 of 8 holds 64 rows, 525 of the 1,318 in all. No traceback, no
  integrity stop, manifest at iteration 8, phase update. Four preemptions since the deploy, after 31 to 45
  minutes each: 26 for the run and about 65.5 card-hours.
- **What is left of the first arm**: 793 rows of the update and the evaluation, about 6.5 to 7 card-hours. Since
  00:04 UTC a little over half of the clock turned into work (397 rows in 3 h 11 min, against 15 seconds a row
  in the eighth update), so the evaluation after 65 steps closes about 11:00 UTC at the earliest and around
  17:00 UTC if the night's pace holds.
- **One part of the training pass runs.** Part 25469466 got a card at 01:59:54 UTC (gr106, partition `rtx6000`),
  2 h 34 min after the submission, and runs since without a preemption: 46, 186, 304 and 396 episode files at
  02:12, 02:46, 03:18 and 03:51 UTC, of its quarter of the 2,093 cases (shards 0 and 1 of 8). Parts 25469467 to
  25469469 and the closing job have waited 4 h 50 min at 04:16 UTC (reason `Priority`). The scheduler's guess
  for their start, when it gives one, moved from 04:55 to 05:10 UTC within ten minutes.
- **The watch on the jobs' status** (a third tool of the session, read-only, one read every five minutes): the
  queue and the accounting rows of every job of the user, one row a stint, with the cluster's times in UTC. It
  writes each job's status and the changes of the last 24 hours to a file of the session, and it ends, which
  brings a report in the conversation, at a job's first start, a job's end (completed, failed, cancelled, time
  limit, out of memory), a job that left the queue for good, and a job held or with a dependency that cannot be
  met. A preemption and a restart after one are written down and not reported one by one, as the first arm's
  job alone has had 23 of each on this link. It is set again after every report, and what it has seen is kept
  in a file, so nothing is reported twice or missed in between. It was checked on the read of 04:07 UTC and on
  changes made to that read by hand: a first start, a preemption, a restart, an end, a cancellation while
  waiting, a dependency that cannot be met, a new job, a job gone while the accounting lags, and a read on
  which the accounting does not answer.

**The training pass of the first arm's adapter closed 2026-12-03, 08:17 UTC** (read at 08:19 and 08:24 UTC). No
traceback in any of its five jobs, and two preemptions.

- **The four parts** ran on RTX PRO 6000 Blackwell cards (gr103, gr105 and gr106), two shards at a time each.
  Part 25469466 ran from 01:59:54 to 04:33:07 UTC in one stint. Part 25469467 started at 04:33:19 UTC, was
  preempted at 05:29:35 UTC after 56 minutes, started again at 06:09:27 UTC and ended at 07:49:16 UTC. Part
  25469468 started at 04:45:21 UTC, was preempted at 05:39:34 UTC after 54 minutes, started again at 05:54:43
  UTC and ended at 07:36:34 UTC. Part 25469469 ran from 05:41:05 to 08:16:14 UTC in one stint. They waited 2 h
  34 min, 5 h 07 min, 5 h 19 min and 6 h 15 min for their first card. A part that starts again skips the cases
  whose episode file is written: the two that did took 2.60 card-hours each, the two that did not 2.55 and 2.59.
- **Cost**: 10.36 card-hours for the 2,093 cases (17.8 s of card time a case; stage B's pass took 8.1
  card-hours on H200s, 13.9 s a case), at 95% to 100% mean utilization and 67.3 GB at the peak. The pass closed
  8 h 52 min after its submission and 6 h 18 min after its first start; stage B's closed after 2 h 12 min.
- **The closing job** (25469470) ran from 08:16:41 to 08:17:54 UTC on gr103, 27 seconds after the last part
  ended. Its first step adopted the first arm's evaluation of the adapter: 300 episodes copied to
  `out/eval_dev300_c1_best`, and the totals of the copy are the totals the first arm's driver wrote (compared
  after the job: equal). That is 215 of the 247 development cases a truth-built sequence repairs (168 of the
  184 the rule expert solves, 47 of the 63 only the truth-built sequence repairs), 211 strict, all 215 declared
  resolved, 53 false claims and 4.97 actions an episode. It then wrote the pass's summary. Nothing was written
  in the first arm's `iteration_002`.

The first arm's adapter (`iteration_002`, 17 steps) beside the supervised model and stage B's adapter
(`iteration_005`, 41 steps) on the 2,093 training cases with a truth-built sequence, all three greedy under the
same settings:

| | Supervised model | Stage B's adapter | The first arm's adapter |
| --- | ---: | ---: | ---: |
| Repaired | 1,591 | 1,747 | 1,731 |
| Left unrepaired (the pool a run from the adapter draws from) | 502 | 346 | 362 |
| Gained / lost against the supervised model | | 248 / 92 | 208 / 68 |
| Strict | 1,564 | 1,691 | 1,687 |
| Repaired and declared resolved | 1,590 | 1,681 | 1,716 |
| Repaired, then declared unresolved | 1 | 66 | 15 |
| False resolved | 267 | 149 | 171 |
| Declared unresolved on an unrepaired case | 217 | 175 | 181 |
| Budget exhausted | 18 | 22 | 10 |
| Episodes with a damaged healthy object (objects damaged) | 160 (302) | 171 (265) | 188 (330) |
| Tool errors (episodes with one) | 643 (279) | 667 (239) | 425 (219) |
| True errors repaired, of 4,450 | 3,877 | 4,092 | 4,051 |
| Mean actions | 4.41 | 5.12 | 4.77 |

Repaired cases by class:

| Class | Cases | Supervised model | Stage B's adapter | The first arm's adapter | Its difference to the supervised model |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cb2_dangling` | 120 | 53 | 106 | 98 | +45 |
| `cb2_mixed` | 90 | 40 | 74 | 77 | +37 |
| `cb2_split` | 90 | 44 | 70 | 77 | +33 |
| `meter_rx2` | 201 | 131 | 160 | 146 | +15 |
| `rx_cb_distant` | 273 | 211 | 212 | 222 | +11 |
| `rx_cb_shared_bus` | 114 | 81 | 88 | 91 | +10 |
| `meter_on_rx` | 130 | 110 | 118 | 116 | +6 |
| `rx_cb_meter` | 254 | 194 | 212 | 199 | +5 |
| `rx2_distant` | 201 | 158 | 167 | 160 | +2 |
| `control_cb` | 100 | 98 | 93 | 99 | +1 |
| `rx_cb_same_line` | 150 | 150 | 147 | 147 | -3 |
| `control_rx` | 93 | 90 | 88 | 86 | -4 |
| `rx2_adjacent` | 177 | 142 | 143 | 136 | -6 |
| `control_meter` | 100 | 89 | 69 | 77 | -12 |

- The three two-breaker classes hold 115 of the net gain of 140: 137 of their 300 cases were repaired before
  and 252 are now (stage B's adapter: 250). The three single-error classes lose 15 (277 of 293 before, 262 now;
  stage B's adapter: 250), 12 of them in `control_meter`.
- Against stage B's adapter the first arm's repairs 16 cases fewer in 0.35 actions an episode less: 92 cases
  only the first arm's repairs and 108 only stage B's; 1,463 are repaired by all three models and 222 by none.
  Stage B's adapter is ahead in `meter_rx2` (160 against 146), `rx_cb_meter` (212 against 199) and
  `cb2_dangling` (106 against 98); the first arm's in `rx_cb_distant` (222 against 212), `control_meter` (77
  against 69), `cb2_split` (77 against 70) and `control_cb` (99 against 93).
- It hands off fewer repaired cases than stage B's adapter (15 against 66) and makes more false claims (171
  against 149; the supervised model 267). Its 2,093 episodes hold 397 `undo` calls and 425 tool errors.
- This is not a held-out score. The first arm's three updates up to this adapter drew 96 of these cases (60 the
  supervised model leaves unrepaired and 36 it repairs), and the adapter repairs 60 of the 96. On the other
  1,997 cases it repairs 1,671 against the supervised model's 1,555 (182 gained, 66 lost). The held-out score
  is the development evaluation above: 215 against 198.
- What the accuracy arm reads is there: a pool of 362 unrepaired and 1,731 repaired cases
  (`out/train_pass_c1_best`), of which it draws 16 and 16 an iteration, and the baseline of 215
  (`out/eval_dev300_c1_best`). `submit_cell.sh` no longer refuses `accuracy-smoke` and `c2-accuracy`.

**`accuracy-smoke` and `control 9` submitted 2026-12-03, 08:20 UTC, on the user's word** (the order of 14:35 UTC
on 2026-12-02 as changed at 22:50 UTC, section 11: the smoke when the pass has finished, `control 9` once the
smoke is queued). Both went through the session's wrapper with the deployed `submit_cell.sh`, source da9e404.

| Command | Submitted (UTC) | Jobs |
| --- | --- | --- |
| `submit_cell.sh accuracy-smoke` | 08:20:10 | `mrc-c2_accuracy_smoke`: job 25507702, one job with a four-hour limit |
| `submit_cell.sh control 9` | 08:20:45 | `mrc-control_noforks`: six links from iteration 3 to 9, jobs 25507721, 25507722, 25507723, 25507725, 25507726 and 25507727, each after the one before, 12 hours each |

- **The smoke** is two small iterations of the accuracy arm (2 unrepaired and 3 repaired cases by 2 samples, 8
  development cases) from the first arm's adapter after 17 steps, with a state beam of two in the forks. It is
  read for what section 5 lists, and its readout goes to the user before anything further: peak card memory,
  the states where a beam was refused (`no_call`), the beam candidates that ran against the states, and how
  often the runner-up names a new object. The estimate is about 3 card-hours.
- **The control** goes on from its manifest (iteration 3, phase rollout; 207 of 247 after 17 steps) to nine
  iterations, with evaluations after 41 and 65 steps (`iteration_005` and `iteration_008`), the points the
  first arm and stage B have. The estimate is about 24 card-hours for the six iterations; its first three took
  10.7 with one evaluation.
- **Both wait for a card** at 08:24 UTC (reason `Priority`). Each asks for one card, 16 CPUs and 96 GB and is
  put back in the queue after a preemption. The scheduler's guess for both starts was 11:00 UTC; its guesses
  moved all night, and the pass's parts waited 2.5 to 6 hours.
- **Three waits run in the session** (read-only, one read every five minutes each): the smoke until its log
  says the run is complete; the first arm until its evaluation after 65 steps and the control until its
  evaluation after 41 steps, with the line to watch of both at a floor of 80 of 96; and the watch on every
  job's status, which reported the parts' first starts and ends in the conversation as they came.
- **`c2-accuracy 3` is not submitted**: it waits for the user after the smoke's readout.

**The first arm from 04:18 to 08:24 UTC on 2026-12-03** (from the watch's record of every stint and the run's
files; nothing written there). Six more preemptions (04:40, 05:22, 05:55, 06:45, 07:25 and 08:05 UTC), each
after 30 to 54 minutes on a card, and a card again 2 to 9 minutes after each: 32 preemptions for the run, 30
starts of this link (job 25135798) and about 69 card-hours. The ninth update closed its fourth, fifth and sixth
steps and holds 96 rows of its seventh at 08:23 UTC; no traceback and no integrity stop. Since 03:20 UTC it has
secured about 120 rows an hour of the clock. About 250 rows are left, two hours at that pace, and then the
evaluation (1.6 card-hours for the 300 cases in the third iteration, and six to seven minutes of start-up
after each preemption). So the evaluation after 65 steps may close between about 12:30 and 14:00 UTC, earlier
than the 17:00 UTC read at 04:17 UTC, because the waits between stints have been short since 04:40 UTC.

**The accuracy arm's smoke is complete (job 25507702; read 2026-12-03, 10:49 to 10:54 UTC).** One stint on an RTX
PRO 6000 Blackwell card (gr104, 97,887 MiB) from 08:43:17 to 10:47:59 UTC, 23 minutes after its submission:
2.08 card-hours (the estimate was about 3; the deterrence smoke took 2.5), no preemption, no traceback, the log
ends `mrc-c2_accuracy_smoke-complete` and the manifest is at iteration 2. Source da9e404, two workers, a prompt
limit of 32,768 tokens, 2 unrepaired and 3 repaired cases by 2 samples an iteration, every case forked with
`state_beam_size` 2. It was read with two read-only scripts of the session from the fork files, the update
reports, the card's one-minute samples and the log; nothing was written on the cluster.

| | Iteration 0 | Iteration 1 |
| --- | --- | --- |
| Phases (UTC): rollout with forks; update; evaluation | 08:50 to 09:26; to 09:41; to 09:47 | 09:47 to 10:25; to 10:43; to 10:48 |
| Sampled episodes repaired, of 10; mean actions | 7; 5.7 | 7; 5.6 |
| Cases forked; states; branches (all ran) | 5 of 5; 26; 166 | 5 of 5; 26; 162 |
| Branches by who wrote the call: a forced tool with the policy's arguments; `finish` given whole; the beam | 109; 47; 10 | 104; 46; 12 |
| States where the beam was refused (`no_call`) | 0 | 0 |
| States with a beam candidate that ran; its rank | 10 of 26; rank 1, the runner-up, each time | 12 of 26; rank 1 each time |
| Beam candidates: the policy's own tool with other arguments; another tool | 10; 0 | 12; 0 |
| Beam candidates that are corrections; of them naming an object no other call at the state names | 4; 4 | 8; 8 |
| Beam candidates the environment carried out; refused | 6; 4 | 6; 6 |
| Beam candidates ending repaired; where the policy's own episode does not | 2; 1 | 4; 0 |
| Rows the forks teach (better branches); from a beam candidate | 3 (`correct_parameters` 1, `finish` 2); 0 | 3 (`correct_topology` 2, `finish` 1); 0 |
| Harmful branches; from a beam candidate | 21; 1 | 49; 1 |
| Deterrence rows in the update, of the harmful branches; below the probability 0.05 | 0 of 21; 21 | 2 of 49; 47 |
| Fork time: worker-seconds; a branch; a case (the longest) | 3,438; 20.7 s; 688 s (1,595 s) | 2,898; 17.9 s; 580 s (906 s) |
| Update: optimizer steps; rows; seconds; KL by step | 1; 49; 761; 0.0 | 4; 49; 822; 0.0019, 0.0004, 0.0031, 0.0008 |
| Forced prefixes canonical, of those checked; integrity checks | 109 of 109; passed, no warning | 104 of 104; passed, no warning |
| Evaluation of the 8 development cases: solved (the starting adapter: 6); mean actions | 6; 5.75 | 6; 5.75 |
| Card memory, peak by phase: rollout with forks; update; evaluation | 82,434 MiB; 39,261 MiB; 66,330 MiB | 77,734 MiB; 40,045 MiB; 66,490 MiB |

- **Peak card memory: 82,434 MiB of the card's 97,887 MiB, with two workers, in the fork phase of iteration 0**
  (19 of the 125 one-minute samples lie above 80,000 MiB, all in that phase; the second fork phase peaked at
  77,734 MiB). The phases of the same job that decode no beam peak at 66,330 to 66,490 MiB (the baseline and the
  two evaluations), and the training pass peaked at 67,250 MiB. So the beam adds about 16,000 MiB for two
  workers, where section 11 guessed up to 20,000; 15,453 MiB stayed free on this card. Two workers with a beam
  would not fit an 80 GB card (81,559 MiB), so the stage's rule of one worker below 90,000 MiB is needed.
- **No beam was refused**: `no_call` is 0 at all 52 states, for the prompt's length and for the card's memory
  alike (a prompt the card cannot hold is refused by the same route), and `prompt_limit` is 0 in the rollouts
  and the evaluations.
- **Beam candidates against states: 10 of 26 and 12 of 26.** The beam's first candidate never ran as a branch:
  each time it repeated a call already at the state, as the policy's own call does. Its second, the runner-up,
  ran at 22 of the 52 states. At the other 30 it added nothing: it parsed to a call already at the state (the
  policy's own, a `finish`, or what a forced tool writes) or to no valid call. The fork files do not record
  which.
- **How often the runner-up names a new object**, by the policy's own call at the state, both iterations:

| The policy's own call at the state | States | The runner-up ran as a branch | What it was | Carried out |
| --- | --- | --- | --- | --- |
| `correct_topology` | 7 | 6 | another breaker | 5 |
| `correct_parameters` | 13 | 5 | another line | 3 |
| `correct_measurements` | 5 | 1 | another meter | 1 |
| `inspect` | 14 | 7 | the look at the breakers with a `flip` list added | 0: every list names things that are no breaker (`line 1`, `17`, `CB_17_9_14`) and is refused as an unknown object |
| `undo` | 3 | 3 | `undo` without a version | 3 |
| `finish` | 10 | 0 | | |

  So the runner-up is the policy's own tool on another object at 12 of the 25 states where its own call is a
  correction (breakers 6 of 7, lines 5 of 13, meters 1 of 5), and it is never another tool. All 12 name an
  object that no other call at the state names; the environment carried out 9 and refused 3.
- **What the 12 other objects did.** None repaired a case the policy's own episode leaves unrepaired, and none
  became a row. In the four cases the own episode leaves unrepaired the runner-up's line ended level or worse
  twice (-0.82 against -0.59, -0.81 against -0.79), was refused once, and ended better once without a repair
  (-0.34 against -0.59). Three of those four cases are repaired by the forced call of another tool, the branch
  the first arm's forks already make (`correct_parameters` on line 17, `correct_topology` on `CB_6_L613_B1` and
  on `CB_12_B1_L1213`); the three are rows. Two runner-up breakers were harmful in cases the own episode repairs
  (-0.39 against 0.97, -0.33 against 0.95); both lie below the probability 0.05, so neither is a deterrence row
  (the two rows of the second update are forced calls, at 0.075 and 0.062).
- **One case shows what the arm is after.** In `r0_93fbd70075f6` (`cb2_split`) the policy opens `CB_3_L32_B2`,
  takes it back, and reaches the right breaker `CB_3_L34_B2` five actions later. The runner-up at that first
  correction is `CB_3_L34_B2`, and its branch ends repaired with 0.95 against the own 0.90. It teaches no row:
  the own episode repairs the case, and a gain of 0.05 is under `min_gain` 0.1.
- **The one beam branch that repairs where the own episode does not** is `undo` without a version in
  `r0_d1ddf2bb1e4c` (0.90 against -0.08). The row kept in that case is the forced `correct_parameters` on line
  17 one state later, which reaches the same return: a state before a later branch that is as good teaches
  nothing (`better_branches`).
- **The rest of what section 5 lists.** The stage chose two workers (the card has over 90,000 MiB). A branch
  took 20.7 and 17.9 s against the deterrence smoke's 17 to 18 s, a forked case 688 and 580 s; a beam call the
  environment refuses ends its branch in 0.13 s, and one it carries out runs like any branch (22 and 38 s in
  the two that were read); the seconds of the beam's own decoding are not written. The first update took one
  step and the second four with the
  optimizer carried. The KL is 0.0 in the first step, as it must be when the reference is the adapter the run
  starts from (`kl_reference` names `c1_from_sft/iteration_002/adapter`), and 0.0004 to 0.0031 after it. The
  three evaluations of the 8 development cases agree in every count, which is what two updates of 49 rows
  leave on 8 greedy episodes; the smoke is not read for a score.
- **What this says for `c2-accuracy 3`.** Nothing technical holds the run: the beam decodes at every state, the
  memory fits with two workers on the 96 GB and 141 GB cards, and the updates and checks behave as in the
  deterrence smoke. What ten forked cases cannot settle is whether the beam earns rows. It taught none of the
  six; the runner-up never changes the tool; at a look it is a malformed look; and a right runner-up in a case
  the policy repairs anyway stays under `min_gain`. The run forks 32 cases an iteration, about 165 states at the
  smoke's 5.2 a case and about 40 other objects at its 12 in 52, so its first iteration counts what the smoke
  cannot. **`c2-accuracy 3` is not submitted: it waits for the user.**

**The first arm and the control from 08:24 to 10:57 UTC on 2026-12-03** (the watch's record and the runs' files;
nothing written there).

- **The smoke and the control's first link (job 25507721) got a card at 08:43 UTC** (08:43:17 on gr104 and
  08:43:40 on gr105), 23 and 22 minutes after their submission; the pass's parts had waited 2.5 to 6 hours.
- **The first arm closed its ninth update** (8 steps on 1,318 rows, the integrity checks passed) and began its
  evaluation after 65 steps at 09:51:01 UTC. Three more preemptions since 08:24 UTC (08:40:26, 10:19:17 and
  10:55:50 UTC; 35 for the run), the second after 1 h 36 min on gr103. The evaluation keeps its episodes: 72 of
  the 300 cases at 10:19 UTC and 161 at 10:56 UTC, after 31 minutes on an H100 (gh001). About 40 minutes of
  work on a card are left.
- **The control** closed the rollout of its fourth iteration with 94 of 96 on the line to watch (90, 86 and 94
  before it) and is in the fourth of the eight steps of its update of 425 rows at 10:56 UTC, in its first stint
  (2.1 card-hours by 10:48 UTC, no preemption since its start).

**The first arm's evaluation after 65 steps (`c1_from_sft`, `iteration_008`; read 2026-12-03, 11:59 to 12:01
UTC).** The ninth update closed at 09:50 UTC (8 steps on 1,318 rows), the 300 development cases were evaluated
from 09:52 to 11:54 UTC across two preemptions, and `evaluation.json` was written at 11:55:12 UTC. The manifest
is at iteration 9, so the run is complete. Read with the session's read-only scripts (the evaluation beside its
baseline and stage B's, the pairs case by case, the pairs on solved and declared, the union of every stored
evaluation); nothing was written on the cluster but the cancellation below.

| Evaluation, greedy, 300 cases | Solved of the 247 solvable | Gained; lost against the supervised model | Solved and declared resolved | Solved, then handed off | Strict | Mean actions | `undo` calls | False resolved | Episodes with a damaged healthy object |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model (the baseline) | 198 | | 198 | 0 | 198 | 4.45 | 27 | 72 | 27 |
| First arm after 17 steps (`iteration_002`) | 215 | 24; 7 | 215 | 0 | 211 | 4.97 | 75 | 53 | 23 |
| First arm after 41 steps (`iteration_005`) | 208 | 21; 11 | 205 | 3 | 202 | 5.38 | 126 | 50 | 34 |
| **First arm after 65 steps (`iteration_008`)** | **211** | **27; 14** | **189** | **22** | 202 | 5.99 | 200 | 41 | 31 |
| Stage B after 41 steps | 213 | 24; 9 | 211 | 2 | 211 | 5.22 | 91 | 51 | 23 |
| Stage B after 65 steps | 208 | 24; 14 | 181 | 27 | 206 | 6.45 | 307 | 30 | 16 |

- **The count does not move: 215, 208 and 211 after 17, 41 and 65 steps.** From 17 to 65 steps 13 cases are
  gained and 17 lost (sign test p 0.58), from 41 to 65 steps 13 gained and 10 lost (p 0.68); against the
  supervised model the 27 gained and 14 lost give p 0.06. One pass does not rank adapters fewer than about ten
  cases apart.
- **How the solved cases end does move.** Solved and declared resolved: 215, 205, 189 (17 against 65 steps: 36
  only the first, 10 only the second, p 0.0002). After 65 steps 22 solved cases end handed off, every one with an
  `undo`, in 7.27 actions on average; there were none after 17 steps and 3 after 41. The `undo` calls go from 75
  to 126 to 200, the episodes with one from 72 to 109 to 150, the mean actions from 4.97 to 5.38 to 5.99, and the
  episodes of 12 or more actions from 3 to 7 to 18. Seven episodes end with every error repaired and a healthy
  object damaged (1 after 17 steps, 7 after 41).
- **What the 17 lost and the 13 gained are (17 against 65 steps).** Of the 17 lost, 11 make the solved episode's
  calls and go on, usually with an `undo` and another correction, and 6 part from it after two or three shared
  calls; they end declared unresolved 11 times, false resolved 4 and out of budget 2, and 6 of them have every
  error repaired with a healthy object damaged. Of the 13 gained, three were the loops of one `correct_topology`
  call to the end of the budget (`r0_566f34094a8a`, `r0_c83a69b4802b`, `r0_c19207e4273d`), solved now in four
  to five calls and a `finish`; by class the gains are `cb2_mixed` 4, `rx_cb_meter` 3, `rx2_distant` 2 and
  four single ones.
- **By class, of the solvable cases** (the supervised model, then this adapter): the two-breaker classes 15 to
  30 of 35 (`cb2_dangling` 6 to 12 of 14, `cb2_mixed` 4 to 10 of 11, `cb2_split` 5 to 8 of 10); the single-error
  classes 34 to 30 of 35 (`control_meter` 11 to 8 of 12, `control_rx` 11 to 10 of 11); `rx_cb_same_line` 18 to
  16 of 18; `meter_rx2` 15 to 18 of 20; `rx2_distant` 21 to 23 of 24. By reference: 165 of the 184 cases the
  rule expert solves (161; 168 after 17 steps) and 46 of the 63 only a truth-built sequence repairs (37; 47).
- **Against stage B at the same point**: 211 against 208 solved (17 gained, 14 lost, p 0.72), 189 against 181
  declared, 5.99 against 6.45 actions, 200 against 307 `undo` calls, 5 against 20 episodes out of budget. The
  same drift with a milder slope: in both runs the adapter after 65 steps declares fewer solved cases resolved
  than any earlier one, and neither is above its run's best in the count (215 and 213).
- **The union of the stored evaluations** (17 now, with the control's and this one): 236 of the 247 solvable
  cases are solved by at least one adapter and 11 by none (234 and 13 with the 15 of 2026-12-02). This adapter
  is the only one that solves `r0_34bc891080a4` and `r0_d17f8671b359`.
- **What it says.** The adapter after 17 steps (215, all declared resolved, 4.97 actions) stays the best one
  evaluated, and it is where the accuracy arm starts. Forty-eight further steps of the same training repaired
  more errors in all (541 of 643 against 520 for the supervised model) and solved two cases nothing else
  solves, and paid for it in solved cases taken back or handed off: the reading of 2026-12-02 for the 41-step
  adapter, with a second point.
- **Cost.** About 72 card-hours for the nine iterations through 35 preemptions, on three links (jobs 25135796
  to 25135798; the last had 33 starts and 42.2 card-hours). The evaluation took 1.9 card-hours in three stints.
- **The spare links.** Job 25135799 started at 11:55:50 UTC and left after 38 seconds, the target being
  reached. The six links still waiting (jobs 25135800 to 25135805) were cancelled at 11:59:46 UTC with the
  session's script, which first read the manifest (iteration 9) and the evaluation (300 cases, 211 solved):
  the user's word of 14:35 UTC on 2026-12-02 for a run that has reached its target. Nothing of
  `mrc-c1_from_sft` is in the queue. The control runs on (job 25507721, in its fourth update; five links wait
  behind it), and its waiter is set again for its evaluation after 41 steps.

**`c2-accuracy 3` is submitted (2026-12-03, 15:37 UTC; the user's word: "Yes, submit it").** The question put to
the user at 11:10 and 12:10 UTC was "should I submit `c2-accuracy 3` as drafted?".

- **Read before the call (15:37 UTC, read-only).** The source on the cluster is at da9e404 with no tracked file
  changed; this branch's tip differs from it in this README alone. The run had no folder and no log. The
  deployed config reads as drafted: start `c1_from_sft/iteration_002/adapter` (262,373,216 bytes of weights), no
  other KL reference, seed 20261202, 8 samples a case, 16 unrepaired and 16 repaired cases an iteration from
  `out/train_pass_c1_best` (2,093 cases, 1,731 repaired, 2,093 episode files), the baseline
  `out/eval_dev300_c1_best` (215 of the 247 solvable, 300 episode files), an evaluation every iteration,
  learning rate 1.5e-5, 8 steps a batch and 1 in the first, `forks.min_gain` 0.1, `state_beam_size` 2,
  `tool_beam_size` 1, deterrence weight 0.5.
- **The call** (15:37:33 to 15:38:11 UTC): the deployed `submit_cell.sh c2-accuracy 3`, through a script of the
  session that takes this one command and stops if the source is not at da9e404 or the run has a folder. Its
  record: `mrc-c2_accuracy from=0 target=3 links=25538557 25538558 25538559 25538560 25538561 source=da9e404
  submitted_at=2026-12-03T15:37:34Z`. Five links of 12 hours, each after the one before (three iterations at 12
  hours each, 11 hours counted a link, plus one spare); one card, 16 CPUs and 96 GB of host memory a link,
  requeued after a preemption. The first link waits for a card (`Priority`), the four others for the link
  before them.
- **What it will cost.** About 10 to 12 card-hours an iteration, so about 30 to 36 for the three (section 6);
  with the pass (10.4) and the smoke (2.1) the arm comes to about 43 to 49. A card of 90,000 MiB or more runs
  two workers and a smaller one runs one (section 11), so the phases that run episodes take longer on an 80 GB
  card.
- **What is read, and when.** After the first rollout: the line to watch (episodes repaired of 128 on the 16
  cases the starting adapter repairs; the watch's floor is 107, the share the first arm's 80 of 96 was), and of
  the forks how many beam candidates ran, how many named another object and how many taught a row, which the
  smoke's ten forked cases could not settle. After each evaluation: solved of 247 against the start's 215 with
  the cases gained and lost, solved and declared resolved, and the guard counts of section 11. The first
  update holds one optimizer step, so the first evaluation is of an adapter one step from the start.
- **The control at 15:38 UTC**: its fifth update (8 steps on 290 rows) passed its checks, the rollout before it
  read 96 of 96 on the line to watch (90, 86, 94 and 94 before), and the rollout of its sixth iteration has 27
  of its 32 groups written. Its evaluation after 41 steps follows that iteration's update. Job 25507721 runs on
  gr105 since 08:43 UTC without a preemption (6.9 card-hours).
- **The watches**, both read-only, one read of the cluster every five minutes each: the watch on the runs now
  covers the control (its evaluation after 41 steps, floor 80 of 96) and the arm (its first update and its
  first evaluation, floor 107 of 128); the watch on the status of every job reports a first start, an end and
  trouble. They end with the session.

**The accuracy arm's first hours, and the control, at 19:15 UTC on 2026-12-03** (read from 19:14 to 19:18 UTC on
the user's request, "Check the job status."; nothing written on the cluster).

- **The session restarted at about 16:08 UTC and both watches ended with it.** They were set again at 19:14 and
  19:17 UTC, with the sign-in to the cluster in place again. The job watch's first read gave what had happened in
  between: the arm's first start and three preemptions.
- **The arm's first link (job 25538557) got a card at 17:03:13 UTC**, 1 h 25 min after its submission, and has
  started three times: on gh115 (an H200 of 143,771 MiB, two workers) until a preemption at 17:38:37 UTC, after
  35 minutes; on gh012 (an H100 of 81,559 MiB, **one worker**, the rule of section 11 at work for the first
  time) from 17:55:00 to 18:25:43 UTC, 31 minutes; on gr102 (an RTX PRO 6000 Blackwell of 97,887 MiB, two
  workers) since 18:34:35 UTC. 1.8 card-hours by 19:15 UTC, no traceback. The baseline was adopted in 9 seconds
  (215 of 247; nothing is evaluated a second time).
- **Its first rollout is sampled: 126 of the 256 episodes repaired, 5.60 actions an episode** (groups written
  from 17:11 to 19:05 UTC, across both preemptions). On the 16 cases the starting adapter repairs, **107 of 128
  episodes are repaired**, with a repaired sample in each of the 16: the line to watch, before any update. On the
  16 cases it leaves unrepaired, 19 of 128, with a repaired sample in 9 of the 16. The first rollouts of the
  other starts read: the supervised model 90 of 96 and 12 of 160 (a repaired sample in 6 of its 20 cases), stage
  B's adapter 87 of 96 and 38 of 160 (in 13 of its 20).
- **The line to watch starts lower than the other runs' did**: 84%, where the first arm's start read 94% (90 of
  96) and the runs from stage B's adapter 91% (87 of 96). The episodes are the starting adapter's own, sampled at
  temperature 1 on cases its greedy episode repairs, so the reading is the level this run's later rollouts are
  compared with, not a drift. The watch's floor of 107 of 128 was set before the run had a reading (the share
  the first arm's 80 was of 96); for the later rollouts it is 95, the share of the start that the first arm's
  floor was of its own (80 of 90).
- **The forks began at 19:04 UTC**: 2 of the 32 cases are written by 19:13 UTC, about nine minutes apart with
  two workers, and the card stands at 80,854 MiB (the smoke's fork phase peaked at 82,434 MiB). At that pace the
  forks close at about 22:00 UTC on an uninterrupted card; the update, one step over all its rows, takes about
  three hours and the evaluation about two, so the first evaluation falls at about 03:00 UTC on 2026-12-04 at
  the earliest, and later with preemptions like the two of the first hour and a half.
- **The card samples of the arm's chain are written in UTC**, those of the cell's other jobs in the nodes' local
  time (UTC-5): the chain was submitted from a shell that had `TZ=UTC` set for the queue's printout, and
  `--export=ALL` hands it to the jobs. The stage's script and the driver ask for UTC by name and read no local
  time (searched in the code a run executes), so nothing else changes; a read that sets the samples against the
  log's phase times takes this chain's without the shift of five hours.
- **The control** closed the rollout of its sixth iteration at 15:46 UTC (151 of 256 sampled episodes repaired,
  90 of 96 on the line to watch, 61 of 160 on the other 20 cases, 5.07 actions an episode) and its sixth update
  at 17:58 UTC (8 steps on 468 rows in 2.18 hours, the integrity checks passed). Its evaluation after 41 steps
  began at 17:58:55 UTC and held 251 of the 300 cases when job 25507721 was preempted at 19:10:21 UTC, after
  10 h 26 min on gr105 (10.4 card-hours, its first preemption). The job waits for a card; the episodes written
  are kept, so 49 cases are left.
- **The watches**: the one on the runs now ends at the control's evaluation after 41 steps, at the arm's first
  rollout summary (written when its forks close) or at the arm's first evaluation; the one on the status of
  every job is set again.

**The control's evaluation after 41 steps (`control_noforks`, `iteration_005`; read 2026-12-03, 19:39 to 19:41
UTC).** Job 25507721 got a card again at 19:24:14 UTC (gh114, an H200), 13 minutes after its preemption,
evaluated the 49 cases that were left and wrote `evaluation.json` at 19:37:37 UTC; it is in the rollout of its
seventh iteration since 19:38 UTC. Read with the session's read-only scripts (the evaluation beside its baseline
and stage B's, the pairs case by case, the pairs on solved and declared, the union of every stored evaluation);
nothing was written on the cluster.

| Evaluation, greedy, 300 cases | Solved of the 247 solvable | Gained; lost against the supervised model | Solved and declared resolved | Solved, then handed off | Strict | Mean actions | `undo` calls | False resolved | Episodes with a damaged healthy object |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model (the baseline) | 198 | | 198 | 0 | 198 | 4.45 | 27 | 72 | 27 |
| Control after 17 steps (`iteration_002`) | 207 | 15; 6 | 207 | 0 | 206 | 4.41 | 26 | 63 | 23 |
| **Control after 41 steps (`iteration_005`)** | **207** | **18; 9** | **207** | **0** | 206 | 4.65 | 42 | 62 | 26 |
| First arm after 17 steps | 215 | 24; 7 | 215 | 0 | 211 | 4.97 | 75 | 53 | 23 |
| First arm after 41 steps | 208 | 21; 11 | 205 | 3 | 202 | 5.38 | 126 | 50 | 34 |
| Stage B after 41 steps | 213 | 24; 9 | 211 | 2 | 211 | 5.22 | 91 | 51 | 23 |

- **The count stays at 207.** From 17 to 41 steps 5 cases are gained and 5 lost, and 206 of the 247 episodes
  make the same calls; against the supervised model the 18 gained and 9 lost give p 0.12. Against the first arm
  after 41 steps: 13 gained and 14 lost; against stage B after 41 steps: 11 gained and 17 lost (p 0.34); against
  the first arm after 17 steps: 8 gained and 16 lost (p 0.15). One pass does not tell these apart.
- **How the solved cases end does not move either.** All 207 are declared resolved at both points and none is
  handed off. The `undo` calls go from 26 to 42 (the first arm: 75 to 126), the mean actions from 4.41 to 4.65
  (4.97 to 5.38); no episode has 12 or more actions (7 in the first arm after 41 steps) and none runs out of
  its budget. Two episodes end with every error repaired and a healthy object damaged (1 after 17 steps; 7 in
  the first arm after 41).
- **The cases only a truth-built sequence repairs stay near the supervised model's count**: 39 of 63 (38 after
  17 steps; the supervised model 37), where the first arm reads 47 and 42 and stage B 44 and 45 at the two
  points. Of the 184 cases the rule expert solves: 168 (the first arm 166, stage B 168; the supervised model
  161).
- **By class, of the solvable cases** (the supervised model, then this adapter): the two-breaker classes 15 to
  26 of 35 (`cb2_dangling` 6 to 11 of 14, `cb2_mixed` 4 to 6 of 11, `cb2_split` 5 to 9 of 10; 22 after 17
  steps); the single-error classes 34 to 32 of 35 (`control_meter` 11 to 9 of 12); `rx_cb_distant` 26 to 24 of
  30; `rx_cb_meter` 25 to 23 of 29; `meter_on_rx` 13 to 15 of 16; `meter_rx2` 15 to 16 of 20.
- **What the 5 gained and the 5 lost are (17 against 41 steps).** Four of the gained are two-breaker cases now
  solved by a second look at the breakers and the second breaker (`inspect`, `correct_topology`, `inspect`,
  `correct_topology`, `finish` in three of them), where the episode after 17 steps fitted a line after the first
  breaker and stopped. Of the lost, two are single-meter cases in which an `undo` now follows the first meter
  correction and the episode ends with an error left or a healthy object damaged, and one makes the same tools'
  calls and ends declared unresolved.
- **The union of the stored evaluations** (18 with this one) stays at 236 of the 247 solvable cases solved by
  at least one adapter and 11 by none: this adapter adds no case.
- **What it says.** Without forks 24 further steps add no solved case and bring little of what the forked runs
  showed at this point: no solved case is handed off, and the `undo` calls stand at 42 where the first arm had
  75 after 17 steps and 126 after 41, though two of the five lost cases are a meter correction taken back. They
  also leave the cases beyond the rule expert where the supervised model had them, while the two-breaker
  classes rise from sampled episodes alone (15, 22, 26 of 35). Both halves of the reading of 2026-12-02, with a
  second point: the forks are what reaches the truth-only cases, and what brings the `undo` habit.
- **Cost.** Iterations 3 to 5 of the control: rollouts of 1.1 to 1.4 hours, updates of 1.2 to 2.2 hours on 290
  to 468 rows, and the evaluation 1.4 card-hours in two stints. Link 25507721 had 10.4 card-hours at its first
  preemption (19:10 UTC).
- **The watch on the runs** is set again: the control's evaluation after 65 steps (floor 80 of 96 on its line
  to watch), the arm's first rollout summary and the arm's first evaluation.

**The accuracy arm's first forks, and what the beam's candidates did (`c2_accuracy`, `iteration_000`; read
2026-12-03, 22:10 to 22:18 UTC).** The watch on the runs ended at 22:08 UTC on the arm's rollout summary,
written at 22:05:42 UTC; the update began at 22:06:11 UTC. Read with the session's read-only scripts from the 32
fork files, the rollout summary, the card's one-minute samples (in UTC for this chain) and the log. The rule of
`better_branches` was applied a second time to each case's branches without the beam's, to see which rows the
beam changed; with the beam's branches kept it gives the stored rows in all 32 cases. Nothing was written on the
cluster.

| | The run's first rollout (32 cases) | The smoke, both iterations (10 cases) |
| --- | --- | --- |
| Cases forked; states; branches | 32 of 32; 163; 1,023 (2 of them invalid calls, the rest ran) | 10 of 10; 52; 328 (all ran) |
| Branches by who wrote the call: a forced tool with the policy's arguments; `finish` given whole; the beam | 670; 290; 63 | 213; 93; 22 |
| States where the beam was refused (`no_call`) | 0 | 0 |
| States with a beam candidate that ran; its rank | 63 of 163; rank 1, the runner-up, at 61 and rank 0 at 2 | 22 of 52; rank 1 each time |
| Beam candidates: the policy's own tool with other arguments; another tool | 58; 5 | 22; 0 |
| Beam candidates that are corrections; of them naming an object no other call at the state names | 43; 43 | 12; 12 |
| Beam candidates the environment carried out; refused | 44; 19 | 12; 10 |
| Beam candidates ending repaired; where the policy's own episode does not | 20; 7 | 6; 1 |
| Rows the forks teach (better branches); from a beam candidate | 26 (`finish` 12, `correct_topology` 6, `correct_parameters` 4, `undo` 3, `inspect` 1); 2 | 6; 0 |
| Unrepaired cases that a branch repairs; without the beam's branches | 12 of 16; 11 of 16 | 3 of 4; 3 of 4 |
| Harmful branches; from a beam candidate | 151; 4 | 70; 2 |
| Deterrence rows in the update, of the harmful branches | 6 of 151, none of them the beam's | 2 of 70, neither the beam's |
| Fork time: worker-seconds; a branch; a case (the longest) | 21,608; 21.1 s; 675 s (1,614 s) | 6,336; 19.3 s; 634 s (1,595 s) |
| Forced prefixes canonical, of those checked | 668 of 668 | 213 of 213 |
| Card memory at the peak of the fork phase, two workers | 84,594 MiB | 82,434 MiB |

- **The sampled part stands as read at 19:15 UTC**: 126 of 256 episodes repaired (122 of them declared
  resolved), 107 of 128 on the line to watch, 19 of 128 on the 16 cases of the unrepaired pool, 5.60 actions an
  episode; 31 of the 32 groups carry an advantage.
- **No beam was refused** (`no_call` 0 at all 163 states), and `prompt_limit` is 0 in the rollout. The forks ran
  whole on the third card (gr102, 97,887 MiB, two workers), from 18:52 to 22:05 UTC without a preemption; the
  stints on the H200 and the H100 ended in the sampling. So the rule of one worker under 90,000 MiB has held in
  sampling (33,657 MiB at the peak on the H100, against 67,047 and 66,550 MiB with two workers) and has not met
  a fork phase yet.
- **Peak card memory: 84,594 MiB of 97,887 MiB**, in the forks from 21:01 to 21:06 UTC, 2,160 MiB above the
  smoke's peak; the fork phase's mean is 78,624 MiB, and 161 of its 194 one-minute samples lie above 80,000 MiB.
  The beam adds about 18,000 MiB to two workers' sampling (the smoke: about 16,000); 13,293 MiB stayed free.
- **Where a beam candidate ran**, by the policy's own call at the state:

| The policy's own call at the state | States | A beam candidate ran | What it was | Carried out |
| --- | --- | --- | --- | --- |
| `correct_topology` | 20 | 19 | another breaker | 16 |
| `correct_parameters` | 41 | 15 | another line 12 times, a breaker 3 times | 13 |
| `correct_measurements` | 21 | 8 | another set of meters 7 times, a line fit once | 8 |
| `inspect` | 40 | 13 | the look at the breakers with a `flip` list added | 0: each list names things that are no breaker and is refused |
| `undo` | 9 | 7 | `undo` without a version where the own call names one (6), or with one where it names none (1) | 7 |
| `finish` | 32 | 1 | a line fit | 0 |

  So the runner-up is another object of the policy's own tool at 38 of the 82 states where its own call is a
  correction (breakers 19 of 20, lines 12 of 41, meters 7 of 21; the smoke: 12 of 25), and it is another tool at
  5 states, which the smoke did not show: a breaker where the policy fits a line (3), a line fit where it
  corrects a meter (1) or finishes (1). All 43 corrections name an object that no other call at the state
  names; the environment carried out 37 and refused 6. Twice the candidate that ran is the beam's first, not
  its second (`r0_3a27bf8c143a` state 6, `r0_7dbba063a660` state 2): the best whole call under the beam was not
  the call the policy's greedy decoding wrote. Neither repaired.
- **In the 16 cases the own episode leaves unrepaired, 35 candidates ran, 22 of them corrections, and seven end
  repaired, in six cases:**

| Case (class) | The policy's own call at the state | The beam's candidate | Return, against the own | The row the forks keep |
| --- | --- | --- | --- | --- |
| `r0_f5d7f3f5e205` (`rx_cb_shared_bus`) | state 1: opens `CB_2R3_2R4` | opens `CB_2R2_2R3` | 0.96 against -1.10 | the beam's, at state 1 (margin 1.56, the rollout's largest); no other branch repairs the case |
| `r0_23e0833cd758` (`rx2_adjacent`) | states 2 and 3: fits lines 16 and 18, both end in an error | fits line 11 | 0.96 and 0.93 against -0.09 | the beam's, at state 3; without the beam, a forced look at the breakers there (0.92) |
| `r0_1726e94c6745` (`meter_rx2`) | state 2: fits line 20 | fits line 19 | 0.95 against -0.56 | a forced line fit at state 4, which decodes line 19 (0.93) |
| `r0_38e333c59278` (`rx_cb_meter`) | state 1: fits line 3 | opens `CB_12_B1_L1213` | 0.95 against -0.17 | a forced breaker call at state 3, which decodes that breaker (0.92), and a forced look at state 7 |
| `r0_c3dd0dd56d37` (`cb2_dangling`) | state 1: opens `CB_5_L52_B1` | opens `CB_12_B1_L1213` | 0.95 against -0.56 | a forced breaker call at state 3, which decodes that breaker (0.93) |
| `r0_d1ddf2bb1e4c` (`rx2_distant`) | state 4: `undo` to version 0 | `undo` without a version | 0.90 against -0.08 | a forced line fit at state 5 (line 17, 0.90) |

  In four of the six the beam names the right call at the state where the policy took another object or another
  tool, and the row still goes to a later state. `better_branches` keeps a state's branch only when it beats
  what a branch kept at a later state reaches by more than `min_gain` (0.1), and repairing one or two states
  sooner is worth 0.00 to 0.03. The other 16 corrections of the beam in these cases repair nothing: one is
  refused (`CB_19`, no breaker), one ends better without a repair (line 1 in `r0_6cd5e5abefc5`, -0.34 against
  -0.59), four end level and ten worse, by 0.01 to 0.63. Seven of the 16 fall in the four cases no branch
  repairs (`r0_1d03fff5b5ee`, `r0_3db3c2b006c7`, `r0_626a19a6f6d5`, `r0_6cd5e5abefc5`).
- **In the 16 cases the own episode repairs, 28 candidates ran, 21 of them corrections, and none earns a row**:
  the best gains 0.03 (`CB_4_N6_B2` in `r0_cc2828550bb8`, 0.95 against 0.92). Twelve end repaired at a return
  between 0.13 lower and 0.03 higher, five are refused, and four are carried out and harmful (`CB_1_N1_N2`,
  -0.31 against 0.97; `CB_4_B1_N3`, -0.35 against 0.95 and -0.39 against 0.97; line 2, -0.69 against 0.96).
  Those four are the beam's share of the 151 harmful branches; none of them is among the update's six
  deterrence rows (probabilities 0.072 to 0.189 under the policy, in six of the repaired cases).
- **The 26 rows.** All lie in the 16 unrepaired cases: 12 are `finish` given whole with the outcome unresolved,
  12 a forced tool with the policy's own arguments (`correct_topology` 5, `correct_parameters` 3, `undo` 3,
  `inspect` 1) and 2 the beam's. Thirteen repair, in 12 of the 16 cases; 12 sit at the last state of the own
  episode. The five forced breaker calls decode one breaker, `CB_12_B1_L1213`, in five cases where the own
  episode fits line 19 and does not look at the breakers again (`r0_3317daa4ec93`, `r0_38e333c59278`,
  `r0_728f512c1209`, `r0_8b7a55d67684`, `r0_c3dd0dd56d37`). The margins run from 0.11 to 1.56, with the median
  at 0.50 and 14.32 of their total of 18.58 in the 13 rows that repair.
- **What it says.** The beam does at scale what the smoke showed in small: it decodes at every state, fits two
  workers on the 96 GB card, and its runner-up is a new object at nearly half the correction states (19 of 20
  for breakers). New here: in five of the 16 unrepaired cases the beam's candidate, at the state where the policy
  takes another object, ends in a repair, which is the miss this arm is after; in a sixth an `undo` does. The
  beam changes the rows of two cases: one gets its only repair, one gets the line in place of a look. The other
  four calls teach nothing, because the row rule prefers the latest state that still repairs: there the forks
  teach how to get back from the wrong object, not to take the right one first. So this update differs from one
  without the beam by 2 of its 26 fork rows, and the first evaluation, after one step, is unlikely to show the
  beam by itself. Whether a later arm should give the row to the earlier state is open and the user's (section
  9); the running arm is not changed.
- **The control at 22:17 UTC.** Its link was preempted a second time at 20:04 UTC, after 40 minutes on gh114,
  and runs on gr105 again since 20:07 UTC. The seventh rollout reads 163 of 256 sampled episodes repaired, 91 of
  96 on the line to watch, 72 of 160 on the other 20 cases and 5.70 actions an episode; the seventh update (533
  rows) began at 21:13 UTC and has three of its eight steps. Two iterations follow before its evaluation after
  65 steps.
- **What comes next for the arm.** The first update is one optimizer step over all its rows, the fork rows (26
  kept) and the deterrence rows (6 selected) among them, and the evaluation of the 300 cases follows: at about
  02:00 to 03:00 UTC on 2026-12-04 at the earliest, later with a preemption.
- **The watch on the runs** is set again for the arm's first evaluation and the control's after 65 steps, with
  the arm's floor on the line to watch at 95 of 128.

**The accuracy arm's first evaluation, after one optimizer step: 212 of the 247 solvable cases, against the start's
215 (`c2_accuracy`, `iteration_000`; read 2026-12-04, 03:12 to 03:20 UTC).** The watch on the runs ended at 03:11
UTC on the arm's `evaluation.json`, written at 03:10:30 UTC. Read with the session's read-only scripts: the
evaluation beside the run's baseline (the first arm's adapter after 17 steps) and stage B's, the two paired case by
case, the update's report and the union of the stored evaluations. Nothing was written on the cluster.

| | The start (`c1_from_sft`, `iteration_002`) | After one step (`c2_accuracy`, `iteration_000`) |
| --- | --- | --- |
| Solved, of the 247 solvable cases | 215 | 212 (gained 2, lost 5; sign test p 0.45) |
| Solved in the strict reading | 211 | 209 |
| Solved and declared resolved; solved and handed off | 215; 0 | 211; 1 |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 13; 16; 3 | 16; 16; 3 |
| Episodes with a damaged healthy object, of the 247 (of all 300) | 16 (23) | 20 (26) |
| Every error repaired and a healthy object damaged, of all 300 | 1 | 2 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 538 (475) | 536 (475) |
| Cases only a truth-built sequence repairs, of 63 | 47 | 45 |
| Cases the rule expert solves, of 184 | 168 | 167 |
| Mean actions over the 300 (over the solved episodes) | 4.97 (4.47) | 4.98 (4.50) |
| Episodes with an `undo`, of the 300 (of the 247) | 72 (50) | 75 (53) |
| Mean reward over the 300 | 0.545 | 0.527 |

- **The count does not separate the adapter from its start.** 210 cases are solved by both, 2 are gained and 5 lost
  (p 0.45). The calls are the same in 221 of the 247 cases, and in 198 of the 210 solved by both; in those 210 the
  episode is longer in 8 and shorter in 3, with more `undo` calls in 5 and fewer in 1, and all are declared resolved
  in both.
- **Gained 2.** `r0_e916c7abf277` (`rx_cb_meter`; only a truth-built sequence repairs it): the start fits two lines
  first and hands off after seven calls with 1 of 3 errors repaired; now `inspect`, `correct_topology`,
  `correct_parameters`, `correct_measurements`, `finish`: all 3 repaired, declared resolved. No earlier evaluation
  solves this case. `r0_02d0e946f124` (`rx2_distant`; the rule expert solves it, and 14 of the 18 earlier
  evaluations): the start takes a breaker first and leaves 0 of 2 repaired with four healthy objects damaged; now
  four line fits with one `undo` between them, both errors repaired and nothing damaged, but declared unresolved:
  the one solved case handed off.
- **Lost 5**, three declared unresolved and two declared resolved, four of them with a healthy object damaged.
  `r0_37d75bce0a1b` (`cb2_split`; truth only): after the first breaker it takes a second breaker without the look
  between, and goes on for 11 calls with two `undo`, 1 of 2 repaired. `r0_8bb7615c144d` (`rx_cb_distant`; expert):
  the start's six calls and then one more breaker call before `finish`; 1 of 2 repaired at the end.
  `r0_a73e92f976d4` (`rx_cb_meter`; truth only): after the same three calls it looks again and hands off, where the
  start corrected the meter; 1 of 3 repaired at the end. `r0_e11f8bc262e2` (`control_meter`; expert): after
  `inspect`, `correct_measurements`, `undo` it fits a line before it corrects the meter again; the error is
  repaired, a healthy object is damaged and the case is declared resolved. `r0_fad53590c254` (`cb2_mixed`; truth
  only): after the first breaker it fits a line, where the start looked again and took the second breaker; 1 of 2
  repaired, declared resolved.
- **By class**, against the start: `rx2_distant` 22 (21); `cb2_mixed` 5 (6), `cb2_split` 8 (9), `control_meter` 9
  (10), `rx_cb_distant` 28 (29); the other nine classes the same. Against stage B's best adapter (213 after 41
  steps): gained 7, lost 8.
- **The update behind it, one optimizer step** (report written at 01:37:42 UTC): 717 rows, each once: 680 policy
  rows, 5 preservation rows and 32 supervised rows, which are the 26 fork rows (weights 0.11 to 1.56, 18.58 in all,
  14.32 of it in the 13 rows whose branch repairs) and 6 deterrence rows (of the 151 harmful branches; 145 lie under
  the probability floor of 0.05). 31 of the 32 groups carry an advantage; 713 shared steps are merged. Gradient norm
  3.44 before the bound of 1.0, 14 of the 717 rows at the row bound; policy loss 0.054, supervised loss 0.167, KL 0
  against the start adapter. Against the sampler's record the mean absolute log ratio is 0.0038 (limit 0.2), with
  117 of 21,208 tokens beyond the clip range and none taken out by the dual clip. The integrity checks are applied
  and pass. 12,118 s (3 h 22 min) on the 96 GB card.
- **The clock.** Update 22:06:11 to 01:37:42 UTC, evaluation 01:38:12 to 03:10:30 UTC (1 h 32 min for the 300
  cases), second rollout since 03:10:56 UTC. Link 25538557 runs on gr102 since 18:34:35 UTC without a preemption;
  its 12 hours end at about 06:34 UTC, in the second rollout, where the next link takes over. About 9.9 card-hours
  by 03:20 UTC.
- **The union of the stored evaluations**, now 19 (18 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one (236 before this one), 235 are declared resolved by at least one, 132 are solved
  by every one and 10 by none. Of those 10 the rule expert solves 2; by class `rx2_adjacent` 3, `meter_rx2` 2,
  `rx_cb_shared_bus` 2, `cb2_dangling` 1, `cb2_split` 1, `rx2_distant` 1.
- **What it says.** One step from the best evaluated adapter changes the calls in 26 of the 247 cases and moves
  seven across, two in and five out: a difference of three on seven is no signal (p 0.45). The guard counts move a
  little the wrong way: 211 solved and declared against 215, 16 declared resolved with an error left against 13, 20
  episodes with damage against 16. As the read of the forks said, this update differs from one without the beam by 2
  of its 26 fork rows, so this evaluation says little about the beam. The evaluations after 9 and 17 steps are the
  ones to read against the 215.
- **The control at 03:20 UTC.** Its eighth rollout (23:58 to 01:01 UTC) reads 172 of 256 sampled episodes repaired,
  88 of 96 on the line to watch, 84 of 160 on the other 20 cases and 5.23 actions an episode. The eighth update (426
  rows) began at 01:01 UTC, was cut by preemptions at 01:46 and 02:46 UTC and was in the sixth of its eight steps at
  03:12 UTC. The link is in its seventh stint, on gh103 since 03:03 UTC, with 17.3 card-hours used. One iteration
  follows before the evaluation after 65 steps.
- **The watch on the runs** is set again for the arm's second evaluation (floor 95 of 128 on its line to watch) and
  the control's after 65 steps (floor 80 of 96).

**The control's evaluation after 65 steps: 216 of the 247 solvable cases, and the end of its run (`control_noforks`,
`iteration_008`; read 2026-12-04, 09:10 to 09:14 UTC).** The watch on the runs ended at 09:09 UTC on the control's
`evaluation.json`, written at 09:07:27 UTC. Read with the session's read-only scripts: the evaluation beside its
baseline and stage B's, seven pairs case by case, the same pairs on solved and declared, and the union of the stored
evaluations. One thing was changed on the cluster: a waiting spare link of the control was cancelled (below).

| Evaluation, greedy, 300 cases | Solved of the 247 solvable | Gained; lost against the supervised model | Solved and declared resolved | Solved, then handed off | Strict | Cases only a truth-built sequence repairs, of 63 | Mean actions | `undo` calls | False resolved | Episodes with a damaged healthy object |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model (the baseline) | 198 | | 198 | 0 | 198 | 37 | 4.45 | 27 | 72 | 27 |
| Control after 17 steps (`iteration_002`) | 207 | 15; 6 | 207 | 0 | 206 | 38 | 4.41 | 26 | 63 | 23 |
| Control after 41 steps (`iteration_005`) | 207 | 18; 9 | 207 | 0 | 206 | 39 | 4.65 | 42 | 62 | 26 |
| **Control after 65 steps (`iteration_008`)** | **216** | **23; 5** | **215** | **1** | 214 | 43 | 4.63 | 39 | 57 | 20 |
| First arm after 17 steps | 215 | 24; 7 | 215 | 0 | 211 | 47 | 4.97 | 75 | 53 | 23 |
| First arm after 41 steps | 208 | 21; 11 | 205 | 3 | 202 | 42 | 5.38 | 126 | 50 | 34 |
| First arm after 65 steps | 211 | 27; 14 | 189 | 22 | 202 | 46 | 5.99 | 200 | 41 | 31 |
| Stage B after 41 steps | 213 | 24; 9 | 211 | 2 | 211 | 45 | 5.22 | 91 | 51 | 23 |
| Stage B after 65 steps | 208 | 24; 14 | 181 | 27 | 206 | 41 | 6.45 | 307 | 30 | 16 |

- **The count rises in the last 24 steps.** From 17 to 41 steps the control stood at 207; from 41 to 65 it gains 11
  cases and loses 2 (sign test p 0.02), with the same calls in 214 of the 247 episodes; against its point after 17
  steps it gains 12 and loses 3 (p 0.04). Against the supervised model: 23 gained and 5 lost (p 0.0009), 542 of the
  643 errors repaired against 520, and 20 episodes with a damaged healthy object against 27.
- **Against the other adapters the count does not separate.** The first arm after 17 steps (215): 11 gained and 10
  lost. The first arm after 65 steps (211): 15 and 10 (p 0.42). Stage B after 41 steps (213): 13 and 10 (p 0.68).
  Stage B after 65 steps (208): 16 and 8 (p 0.15). The accuracy arm after one step (212): 13 and 9 (p 0.52). It is
  the highest count of the 20 stored evaluations, by one case.
- **Solved and declared resolved does separate it from the forked runs after the same 65 steps**: 215 against the
  first arm's 189 (34 cases one way and 8 the other; p 0.0001) and against stage B's 181 (42 and 8). Against the
  first arm after 17 steps it is 215 and 215, ten cases each way, and against stage B after 41 steps 215 and 211 (13
  and 9).
- **How the episodes end.** One solved case is handed off, `r0_02d0e946f124` (`rx2_distant`: two line fits, both
  errors repaired, declared unresolved), the case the accuracy arm's first evaluation also solves and hands off. No
  episode runs out of its actions (3 in the first arm after 17 steps, 17 in stage B after 65) and one has 12 or
  more. There are 39 `undo` calls, one each in 39 of the 300 episodes, and 4.63 actions an episode (4.32 over the
  solved ones). In the 205 cases this adapter and the first arm's after 17 steps both solve, the control's episode
  is shorter in 29 and longer in 8, with fewer `undo` calls in 25 and more in 4. Of the 247, 15 unsolved episodes
  are declared resolved and 16 declared unresolved; 15 episodes damage a healthy object (16 in the first arm after
  17 steps).
- **By group.** Of the 63 cases only a truth-built sequence repairs it solves 43, after 38 and 39 (the supervised
  model 37); the first arm reads 47, 42 and 46 at its three points and stage B 44, 45 and 41. Of the 184 the rule
  expert solves it solves 173, after 169 and 168 (the supervised model 161); the first arm 168, 166 and 165, stage B
  164, 168 and 167. Against the first arm after 17 steps the 10 cases it loses are 6 truth-only and 4 expert cases,
  and the 11 it gains are 2 truth-only and 9 expert cases.
- **By class, of the solvable cases** (the supervised model, then this adapter): the two-breaker classes 15 to 28 of
  35 (`cb2_dangling` 6 to 11 of 14, `cb2_mixed` 4 to 8 of 11, `cb2_split` 5 to 9 of 10; 22 after 17 steps and 26
  after 41); the single-error classes 34 and 34 of 35 (32 after 41 steps); `meter_on_rx` 13 to 16 of 16;
  `rx_cb_meter` 25 to 26 of 29; `rx2_adjacent` 20 to 22 of 26; `meter_rx2` 15 to 16 of 20; `rx2_distant` 21 and 21
  of 24; `rx_cb_shared_bus` 11 and 11 of 14; `rx_cb_distant` 26 to 25 of 30; `rx_cb_same_line` 18 to 17 of 18.
- **What the 23 gained are.** Thirteen are two-breaker cases, each with a second look at the breakers before the
  second breaker: `inspect`, `correct_topology`, `inspect`, `correct_topology`, `finish` in ten of them, and the
  same with a line fit after the first breaker in three. In two of the thirteen the supervised model spent all 16
  actions on breaker calls. The other ten: three `meter_on_rx` cases, two `rx2_adjacent`, two `rx_cb_meter`, and one
  each of `control_meter`, `meter_rx2` and `rx2_distant`. Eight of the 23 are cases only a truth-built sequence
  repairs.
- **What the 5 lost are.** `r0_007c37519b53` (`control_meter`; expert): the first meter correction is taken back,
  and a meter correction, a line fit and another meter correction follow; 2 of 3 repaired, a healthy object damaged,
  declared unresolved. `r0_94ed7eef5c97` (`rx_cb_same_line`; expert): a line fit after the breaker; both errors
  repaired, a healthy object damaged, declared resolved. `r0_a73e92f976d4` (`rx_cb_meter`; truth only): a second
  look, a meter correction taken back and two line fits; 1 of 3 repaired, declared unresolved. `r0_d14ddf8d991f`
  (`rx_cb_distant`; expert): three line fits and no breaker; 1 of 2 repaired, declared unresolved. `r0_ee184f6d4f8c`
  (`rx2_distant`; truth only): the second line fit is taken back and the episode ends; 1 of 2 repaired, declared
  resolved.
- **Where it differs from the first arm's adapter after 17 steps** (21 cases; the calls are the same in 168 of the
  247). Behind in 10: three `rx_cb_distant` cases only a truth-built sequence repairs (`r0_7f542ba59050`,
  `r0_9c85ff49a8e0`, `r0_fb40b893a044`), where the control stops after the breaker (`inspect`, `correct_topology`,
  `finish`; 1 of 2 repaired, declared resolved) and the first arm goes on to fit the line; four of the five cases it
  loses against the supervised model (all but `r0_007c37519b53`); and one case each of `cb2_dangling`, `cb2_mixed`
  and `meter_rx2`. Ahead in 11: three cases in which the first arm's adapter runs out of its 16 actions repeating
  breaker calls (`r0_566f34094a8a`, `r0_c83a69b4802b`, `r0_c19207e4273d`), and eight in which the first arm's
  episode ends with a healthy object damaged (three of them `rx_cb_meter` cases).
- **The union of the stored evaluations**, now 20 (19 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one, as before, so this adapter adds no case; 236 are declared resolved by at least
  one (235 before), 132 are solved by every one and 10 by none, the same ten. Of this adapter's 31 unsolved cases 21
  are solved by at least one other evaluation; 22 have one error left, 8 have two, and one has none but a damaged
  healthy object; the rule expert solves 11 of the 31.
- **What it says.** (a) Without forks the last 24 steps add solved cases where the 24 before them added none: 207,
  207 and 216. The earlier run without forks, stage A in cell `minimal_rl_20261122`, read 205, 198 and 187 at the
  same three points. The two cells' update code and settings differ and no run isolates which difference matters, so
  one curve of either kind is weak ground. (b) On the count the forks' lead after 17 steps (215 against 207) is not
  there after 65: the control reaches that level from sampled episodes alone, and neither forked run holds it (211
  and 208). What the forked runs lose with more steps (solved cases handed off, `undo` calls, long episodes) the
  control shows at none of its three points. (c) The reading of 2026-12-02 and 2026-12-03, that the forks are what
  reaches the cases beyond the rule expert, gets a third point: the control stands at 43 of 63 there, above the
  supervised model's 37, below the first arm's 47 after 17 steps and between the two forked runs after 65 (46 and
  41). The forks reach those cases sooner; with enough steps the sampled episodes reach most of them. (d) For the
  aim, accuracy: no stored adapter is above 216, the three best (216, 215 and 213) are not told apart by one pass,
  and this one differs from each of the other two on 21 and 23 cases. It ends its episodes the cleanest of the
  three. Nothing has been run from it, so whether it is a better start for forks or a beam than the first arm's
  adapter after 17 steps is not known.
- **The ninth iteration and the clock.** Rollout from 03:33 UTC, cut by a preemption at 03:35 UTC and run again on
  gr102 from 03:45 to 05:17 UTC: 89 of 96 on the line to watch. Update 05:17:51 to 07:42:07 UTC, eight steps on 502
  rows, with the integrity checks passed. Evaluation 07:42:36 to 09:07:27 UTC, 1 h 25 min for the 300 cases. Job
  25507721 completed at 09:07:45 UTC: eight starts, seven preemptions and 23.0 card-hours for iterations 3 to 8 and
  the evaluations after 41 and 65 steps.
- **The spare links.** Jobs 25507722, 25507723, 25507725 and 25507726 each got a card within a minute of the link
  before it, found the run at its target and left after 31 to 35 seconds (09:08 to 09:12 UTC). Job 25507727, the one
  still waiting when the queue was read at 09:11:32 UTC, was cancelled at 09:11:33 UTC with the session's script, on
  the user's standing word of 2026-12-02: the manifest stood at iteration 9 and the evaluation of `iteration_008`
  was written with its 300 cases. Nothing of the control is queued, and the order of 2026-12-02 for it (`control 9`)
  is carried out.
- **The accuracy arm at 09:09 UTC.** Its first link ended at its 12 hours at 06:34:40 UTC (13.1 card-hours), in the
  forks of the second rollout with 13 of the 32 cases forked; the second link, 25538558, got a card 41 minutes later
  and runs on gr102 since 07:16:16 UTC. The second rollout reads 112 of 128 on the line to watch (107 in the first),
  all 32 cases are forked, and the second update, eight steps, was loading its model at 09:09 UTC. The evaluation
  after 9 steps follows that update.
- **The watch** is set again on the arm's second evaluation (floor 95 of 128 on its line to watch) and on the jobs'
  status.

**`control 15` submitted 2026-12-04, 14:58 UTC, on the user's word.** The report of the control's evaluation after
65 steps closed with the question "Should I submit the control for six more iterations (about 23 card-hours)?", and
the user answered "Yes, submit it". The call went through the session's wrapper with the deployed `submit_cell.sh`,
source da9e404; nothing was redeployed and no file of the run was changed.

| Command | Submitted (UTC) | Jobs |
| --- | --- | --- |
| `submit_cell.sh control 15` | 14:58:04 | `mrc-control_noforks`: six links from iteration 9 to 15, jobs 25665731, 25665732, 25665734, 25665735, 25665736 and 25665737, each after the one before, 12 hours each |

- **Before the call** the wrapper read, and would have stopped on any of them: the source at da9e404 with no tracked
  file changed; the manifest at iteration 9, phase rollout; the evaluation of `iteration_008` written with its 300
  cases (216 of the 247 solvable); nine iteration folders; the adapter of `iteration_008` (262,373,216 bytes); no
  job of the run's name in the queue. It takes no command but `control 15`.
- **What runs.** The control's config as it was (`rl_control_noforks.json`: no forks, eight optimizer steps an
  update with the optimizer carried, learning rate 2e-5), from the run's own manifest and adapter. Six more
  iterations, 9 to 14, with evaluations of `iteration_011` and `iteration_014`, after 89 and 113 optimizer steps. An
  iteration draws 20 unrepaired and 12 repaired training cases from the same seeded order as before; the supervised
  model's pass leaves 502 and 1,591 of them, so no case comes twice in fifteen iterations.
- **The links.** Six, by the script's rule for six iterations at eight hours each (11 hours of each 12-hour link,
  plus one spare). The request is the one `control 9` made: one card, 16 CPUs, 96 GB, 12 hours, requeued after a
  preemption. The estimate is about 23 card-hours, what iterations 3 to 8 took with their two evaluations.
- **What it is read for.** Whether the count holds or rises past 216 with the episodes still clean (solved cases
  declared resolved, `undo` calls, actions), or turns down with more steps, as the earlier run without forks did
  (stage A: 205, 198, 187) and as both forked runs did after their best point. One pass told 216 from 207 and not
  from 215, so two more points on the same curve are what shows whether the rise is real. Each evaluation is read
  case by case against the supervised model's 198, the control's own 216 and the other stored adapters.
- **At 15:00 UTC** the first link waits for a card (reason: Resources) and the five others each for the link before
  them. The accuracy arm runs beside it (job 25538558 on gr102, 7 h 43 min into its 12 hours): its second update
  closed with eight steps on 861 rows and the integrity checks passed, and its evaluation after 9 steps holds 296 of
  the 300 cases. The watch is set on the control's evaluation after 89 steps (floor 80 of 96 on its line to watch),
  on the arm's second evaluation (floor 95 of 128) and on the jobs' status.

**The accuracy arm's second evaluation, after 9 optimizer steps: 214 of the 247 solvable cases, against the start's
215 (`c2_accuracy`, `iteration_001`; read 2026-12-04, 15:05 to 15:12 UTC).** The watch on the runs ended at 15:06
UTC on the arm's `evaluation.json`, written at 15:02:07 UTC. Read with the session's read-only scripts: the
evaluation beside the run's baseline, six pairs case by case, the same pairs on solved and declared resolved, the
update's report, the union of the stored evaluations and the fork records without their observations. Nothing was
written on the cluster.

| | The start (`c1_from_sft`, `iteration_002`) | After one step (`iteration_000`) | After 9 steps (`iteration_001`) |
| --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 215 | 212 (gained 2, lost 5) | 214 (gained 9, lost 10; sign test p 1.0) |
| Solved in the strict reading | 211 | 209 | 210 |
| Solved and declared resolved; solved and handed off | 215; 0 | 211; 1 | 207; 7 |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 13; 16; 3 | 16; 16; 3 | 12; 20; 1 |
| Episodes with a damaged healthy object, of the 247 (of all 300) | 16 (23) | 20 (26) | 24 (33) |
| Every error repaired and a healthy object damaged, of all 300 | 1 | 2 | 6 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 538 (475) | 536 (475) | 545 (482) |
| Cases only a truth-built sequence repairs, of 63 | 47 | 45 | 45 |
| Cases the rule expert solves, of 184 | 168 | 167 | 169 |
| Mean actions over the 300 (over the solved episodes) | 4.97 (4.47) | 4.98 (4.50) | 5.34 (4.79) |
| Episodes with an `undo`, of the 300 (of the 247); `undo` calls over the 300 | 72 (50); 75 | 75 (53); 80 | 102 (77); 122 |
| Episodes of 12 or more actions, of the 300 | 3 | 4 | 6 |
| Mean reward over the 300 | 0.545 | 0.527 | 0.524 |

- **The count does not separate the adapter from its start.** 205 cases are solved by both, 9 are gained and 10 lost
  (p 1.0). Against the evaluation after one step (212) it gains 10 and loses 8 (p 0.81).
- **The episodes changed, in the direction the forked runs took before.** The calls are the same as the start's in
  174 of the 247 cases (221 after one step). In the 205 cases solved by both, the episode is longer in 28 and
  shorter in 9, has more `undo` calls in 22 and fewer in 5, and 199 are declared resolved where all 205 were. Over
  the 300 cases: 122 `undo` calls against 75, 43 episodes declared unresolved against 29, 33 with a damaged healthy
  object against 23, and six that repair every error and damage a healthy object against one. The seven solved cases
  handed off are three `rx2_distant`, two `control_meter`, one `meter_rx2` and one `rx_cb_same_line`; five of them
  hold an `undo`. On solved and declared resolved the adapter stands at 207 against the start's 215 (8 cases one
  way, 16 the other, p 0.15).
- **Gained 9**, eight of them cases the rule expert solves: five `rx_cb_meter`, three `cb2_mixed`, one
  `rx2_distant`. Three are the cases the start loses by repeating a breaker call until its actions run out
  (`r0_566f34094a8a`, `r0_c83a69b4802b`, `r0_c19207e4273d`): two now end after `inspect`, `correct_topology`,
  `inspect`, `correct_topology`, `finish`, and the third after ten calls with two `undo`. The control's adapter
  after 65 steps solves the same three. `r0_e916c7abf277`, solved for the first time after one step, is solved
  again, and `r0_02d0e946f124` is again solved and handed off.
- **Lost 10**: three `control_meter`, two `rx_cb_distant`, one each `cb2_split`, `control_rx`, `meter_rx2`,
  `rx2_distant` and `rx_cb_meter`; seven are cases the rule expert solves. Five are declared resolved, four declared
  unresolved and one runs out of actions; four of them repair every error and damage a healthy object. **In five of
  the ten the adapter makes the start's calls, which solve the case, and then goes on.** In two meter cases
  (`r0_93c36fcc3387`, `r0_b148f259473a`) it takes the right meter correction back, fits a line that damages a
  healthy object and corrects the meter again: `inspect`, `correct_measurements`, `undo`, `correct_parameters`,
  `correct_measurements`, `finish`. In `r0_9c85ff49a8e0` it takes the right line fit back and declares the case
  resolved. In `r0_c35a1e4bfa40` and `r0_f960dcb302a9` it adds a meter correction or a line fit to a repaired case.
  In four others it parts from the start after two or three shared calls: a line fit in a meter case
  (`r0_dbf4ff9bc9d9`, the same six calls as the two above), a second breaker without the look between
  (`r0_37d75bce0a1b`, lost after one step as well), a meter correction taken back after a second look
  (`r0_a73e92f976d4`, lost after one step as well) and an `undo` with a third line fit (`r0_e802f3b2ab39`). The
  tenth, `r0_a9592bdf3a0f`, repeats a breaker call until its actions run out. That case and `r0_93c36fcc3387` are
  solved by all 20 other stored evaluations.
- **By class**, against the start: `rx_cb_meter` 27 (23) and `cb2_mixed` 9 (6); `control_meter` 7 (10),
  `rx_cb_distant` 27 (29), `cb2_split` 8 (9), `control_rx` 9 (10) and `meter_rx2` 16 (17); the other seven classes
  the same. The three single-error classes together: 28 of their 35 solvable cases, where the start has 32 and the
  control's adapter after 65 steps 34. The three two-breaker classes together: 29 of 35 (start 27, control 28).
- **Against the other adapters** (cases gained and lost by this one): the control after 65 steps (216) 10 and 12 (p
  0.83), with the same calls in 149 of the 247 cases; stage B's best, after 41 steps (213), 10 and 9; the first arm
  after 41 steps (208), which is the same starting adapter trained on for 24 steps, 12 and 6 (p 0.24); the
  supervised model (198) 24 and 8 (p 0.007). On solved and declared resolved: 207 against the control's 215 (9 one
  way, 17 the other, p 0.17), stage B's 211 (9 and 13), the first arm's 205 after 41 steps (12 and 10) and the
  supervised model's 198 (24 and 15). The first arm after 41 steps read 126 `undo` calls, 5.38 actions and 34
  episodes with damage over the 300 cases: this adapter's 122, 5.34 and 33 are the same picture after 9 steps of its
  own.
- **The update behind it, eight optimizer steps** (09:07:14 to 13:20:40 UTC; 14,640 s, 4 h 4 min): 861 rows, each
  once, in steps of 112, 89, 112, 150, 121, 108, 109 and 60: 827 policy rows, 3 preservation rows and 31 supervised
  rows, which are the 23 fork rows and 8 deterrence rows (of 153 harmful branches; 144 lie under the probability
  floor of 0.05). 31 of the 32 groups carry an advantage; 706 shared steps are merged. Gradient norms 1.12 to 3.57
  before the bound of 1.0, KL against the start adapter 0.002 to 0.029 by step. The integrity checks are applied and
  pass. The rollout it reads repairs 135 of 256 sampled episodes (126 in the first): 112 of 128 on the cases the
  start repairs, the line to watch (107), and 23 of 128 on the 16 it leaves unrepaired (19).
- **The second forks, and the beam.** 1,171 branches in the 32 cases (1,023 in the first forks), over 187 states
  (163); a beam candidate ran at 67 of them (63). Four candidates end repaired where the policy's own episode does
  not, in three of the 16 unrepaired cases (seven in six before). The forks give 23 rows, all in the 16 unrepaired
  cases and at least one in each; 14 of them belong to a branch that repairs, in 13 of the 16 cases (13 rows in 12
  cases before), with weights of 0.11 to 1.55, 20.07 in all and 16.41 in those 14. **None of the 23 rows is the
  beam's**: in each of the three cases the call the beam proposes is taught at a later state, where the forced call
  of the same tool repairs as well. Over both updates 2 of 49 fork rows are the beam's: the beam has entered the
  arm's training through two rows of the first update.
- **What the fork rows teach, by tool.** Second forks: `finish` 9, `correct_topology` 5, `undo` 5,
  `correct_parameters` 2, `inspect` 2. First forks: `finish` 12, `correct_topology` 6, `correct_parameters` 4,
  `undo` 3, `inspect` 1. All 21 `finish` rows are `finish` with `unresolved` in a case the branch does not repair:
  the hand-off where the policy went on to declare a case resolved with an error left. The five `undo` rows of the
  second forks each belong to a branch that repairs, and in four of them the policy's own call at the state was a
  meter correction. The evaluation moves the same way on both: 43 episodes declared unresolved against the start's
  29, seven of them solved, and 122 `undo` calls against 75, with the right meter correction taken back in two of
  the lost meter cases. No run separates these rows from the policy rows of the same updates, so this is where to
  look, not a cause shown.
- **The drafted row option on these forks** (`forks.earlier_beam_rows`, section 12; not deployed, this arm runs
  without it): the repository's row function gives 26 rows in place of 23, with a weight of 23.88 in place of 20.07.
  The three added rows are the beam's candidates at an earlier state in `r0_0567f498b2cd` (a breaker at state 1; the
  stored row teaches that breaker at state 3), `r0_43c68a4e4a9f` (`undo` at state 4; stored at state 7) and
  `r0_d13365d3c3bd` (line 11 at state 2; stored at state 4). A fourth candidate ends level with what going on
  reaches and is not taught.
- **The clock.** Second rollout and forks from 03:10:56 UTC, cut at the first link's 12 hours (06:34:40 UTC) and
  closed by the second link at 09:07 UTC; update 09:07:14 to 13:20:40 UTC; evaluation 13:21:09 to 15:02:07 UTC (1 h
  41 min for the 300 cases); third rollout since 15:02:37 UTC. Link 25538558 runs on gr102 since 07:16:16 UTC
  without a preemption and reaches its 12 hours at about 19:16 UTC, inside the third rollout or its forks, where the
  next link takes over. About 20.9 card-hours by 15:06 UTC (13.1 in the first link).
- **The union of the stored evaluations**, now 21 (20 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one, as before this one, 236 are declared resolved by at least one, 130 are solved by
  every one (132 before) and the same 10 by none. Of the 33 solvable cases this adapter leaves unsolved, 23 are
  solved by another evaluation; the rule expert solves 15 of the 33 and the supervised model 8; 21 end with one
  error left, 7 with two and 5 with none left and a healthy object damaged. The best single adapter is still the
  control's after 65 steps, at 216.
- **What it says.** (a) For the aim, accuracy: after 9 steps the arm stands where it started, 214 against 215, and
  level with the control's 216; one pass separates none of the three. (b) What moved is how the episodes end, and it
  moved the wrong way: fewer solved cases declared resolved (207 against 215), more `undo` calls, more damage. The
  first arm showed the same between 17 and 41 steps from the same adapter, and stage B after its best point: every
  run trained with fork rows so far drifts this way with more steps, and the control without them does not at 65
  steps. The arm's other settings (the deterrence rows, the even draw, the KL term held to its start) did not hold
  the drift off. (c) The gains and the losses are different kinds of case: more cases with a breaker and a line or a
  meter are solved, fewer of the single-error cases the start had right. (d) The beam has given 2 of 49 rows, so
  neither evaluation of this arm is a reading of the beam. (e) The evaluation after 17 steps is the last of the run
  and is read the same way, against 215; the adapter after 17 steps of the first arm stays the arm's best evaluated
  one, and the control's after 65 steps the best stored.
- **The control's first new link.** Job 25665731 got a card at 15:02:06 UTC, four minutes after its submission
  (gr105, an RTX 6000). Its log reads the source at da9e404 and a target of 15 iterations, two workers, and the
  rollout of iteration 9 since 15:03:35 UTC. The five links behind it wait.
- **The watch** is set again: the runs' on the control's evaluation after 89 steps (floor 80 of 96 on its line to
  watch) and the arm's third evaluation (floor 95 of 128), and the jobs' status.

**The accuracy arm's third and last evaluation, after 17 optimizer steps: 215 of the 247 solvable cases, the count
of its start; the run is complete (`c2_accuracy`, `iteration_002`; read 2026-12-05, 16:33 to 16:37 UTC).** The
`evaluation.json` was written at 04:01:04 UTC on 2026-12-05 and the watch on the runs ended on it at 04:03 UTC; the
read followed at 16:33 UTC, when the connection to the cluster was open again. Read with the session's read-only
scripts: the evaluation beside the run's baseline, six pairs case by case, the same pairs on solved and declared
resolved, the update's report, the union of the stored evaluations and the fork records without their observations
(copied on 2026-12-04 at 23:49 UTC, after the third forks had closed). Nothing was written on the cluster.

| | The start (`c1_from_sft`, `iteration_002`) | After one step (`iteration_000`) | After 9 steps (`iteration_001`) | After 17 steps (`iteration_002`) |
| --- | --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 215 | 212 (gained 2, lost 5) | 214 (gained 9, lost 10) | 215 (gained 11, lost 11; sign test p 1.0) |
| Solved in the strict reading | 211 | 209 | 210 | 210 |
| Solved and declared resolved; solved and handed off | 215; 0 | 211; 1 | 207; 7 | 212; 3 |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 13; 16; 3 | 16; 16; 3 | 12; 20; 1 | 13; 18; 1 |
| Episodes with a damaged healthy object, of the 247 (of all 300) | 16 (23) | 20 (26) | 24 (33) | 22 (29) |
| Every error repaired and a healthy object damaged, of all 300 | 1 | 2 | 6 | 5 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 538 (475) | 536 (475) | 545 (482) | 542 (480) |
| Cases only a truth-built sequence repairs, of 63 | 47 | 45 | 45 | 48 |
| Cases the rule expert solves, of 184 | 168 | 167 | 169 | 167 |
| Mean actions over the 300 (over the solved episodes) | 4.97 (4.47) | 4.98 (4.50) | 5.34 (4.79) | 5.33 (4.78) |
| Episodes with an `undo`, of the 300 (of the 247); `undo` calls over the 300 | 72 (50); 75 | 75 (53); 80 | 102 (77); 122 | 102 (78); 127 |
| Episodes of 12 or more actions, of the 300 | 3 | 4 | 6 | 6 |
| Mean reward over the 300 | 0.545 | 0.527 | 0.524 | 0.535 |

- **The count is the start's.** 204 cases are solved by both, 11 are gained and 11 lost (p 1.0). Against the
  evaluation after 9 steps (214) it gains 9 and loses 8. The run's three evaluations read 212, 214 and 215 against
  215: the arm has not raised the count.
- **The episodes stay less clean than the start's.** The calls are the same as the start's in 172 of the 247 cases
  (174 after 9 steps). In the 204 cases solved by both, the episode is longer in 30 and shorter in 7, has more
  `undo` calls in 23 and fewer in 4, and 202 are declared resolved. Over the 300 cases: 127 `undo` calls against 75,
  36 episodes declared unresolved against 29 (43 after 9 steps), 29 with a damaged healthy object against 23 (33),
  and five that repair every error and damage a healthy object against one (six). The three solved cases handed off
  are two `rx2_distant` and one `meter_rx2`, each with an `undo`. On solved and declared resolved the adapter stands
  at 212 against the start's 215 (10 cases one way, 13 the other, p 0.68) and against 207 after 9 steps (12 and 7, p
  0.36). From 9 to 17 steps the hand-offs and the damage came part of the way back; the `undo` calls did not.
- **Gained 11**, nine of them cases the rule expert solves: five `rx_cb_meter`, three `cb2_mixed`, one each
  `control_rx`, `meter_on_rx` and `rx2_distant`. Eight of the nine cases gained after 9 steps are gained again (all
  but `r0_2546ce486b9d`), among them the three the start loses by repeating a breaker call until its actions run out
  (`r0_566f34094a8a`, `r0_c83a69b4802b`, `r0_c19207e4273d`): two end after `inspect`, `correct_topology`, `inspect`,
  `correct_topology`, `finish`, the third after a breaker call, a line fit and a meter correction. New are
  `r0_5ece9cbee024`, `r0_7449ca0d5cd6` and `r0_8e583286604f`. `r0_02d0e946f124` is once more solved and handed off.
- **Lost 11**, ten of them cases the rule expert solves: three `rx_cb_distant`, two `control_meter`, two
  `meter_rx2`, one each `rx2_adjacent`, `rx2_distant`, `rx_cb_same_line` and `rx_cb_shared_bus`. Five are declared
  resolved, five declared unresolved and one runs out of actions; five repair every error and damage a healthy
  object. **The loss moves from case to case**: of the ten cases lost after 9 steps four stay lost
  (`r0_9c85ff49a8e0`, `r0_a9592bdf3a0f`, `r0_dbf4ff9bc9d9`, `r0_e802f3b2ab39`), six are solved again, and seven
  others are lost. In three of the eleven the adapter makes the start's calls, which solve the case, and then goes
  on: it takes the right line fit back and declares the case resolved (`r0_9c85ff49a8e0`, as after 9 steps), adds a
  line fit and a meter correction to a repaired case (`r0_94ed7eef5c97`, three healthy objects damaged), or takes
  its second line fit back and makes another, with neither error repaired at the end (`r0_a04d7fb1791e`). In the two
  `control_meter` cases it puts a line fit into the start's meter corrections, which damages a healthy object
  (`r0_dbf4ff9bc9d9`, `r0_e11f8bc262e2`). Two open with a breaker call in a case that has no breaker error
  (`r0_5bae721d68ba`, `r0_79891c50e1ab`), two make a further breaker call where the start fits the line
  (`r0_61642a8b78bf`, `r0_9e194029e755`), one takes its second line fit back, fits a line again and adds one more
  after the meter correction (`r0_e802f3b2ab39`, every error repaired and a healthy object damaged), and
  `r0_a9592bdf3a0f` repeats a breaker call until its actions run out, as after 9 steps. Three of the eleven are
  solved by 21 of the 22 other stored evaluations (`r0_61642a8b78bf`, `r0_79891c50e1ab`, `r0_a9592bdf3a0f`).
- **By class**, against the start: `rx_cb_meter` 28 (23), `cb2_mixed` 9 (6), `control_rx` 11 (10) and `meter_on_rx`
  16 (15); `rx_cb_distant` 26 (29), `control_meter` 8 (10), `meter_rx2` 15 (17), `rx2_adjacent` 21 (22),
  `rx_cb_same_line` 17 (18) and `rx_cb_shared_bus` 10 (11); the other four classes the same. The three single-error
  classes together: 31 of their 35 solvable cases (the start 32, 28 after 9 steps, the control 34 after 65 steps).
  The three two-breaker classes together: 30 of 35 (27, 29, the control 28).
- **Against the other adapters** (cases gained and lost by this one): the control after 65 steps (216) 11 and 12 (p
  1.0), with the same calls in 149 of the 247 cases, and in the 204 cases solved by both more `undo` calls in 41 and
  a longer episode in 47; stage B's best, after 41 steps (213), 11 and 9 (p 0.82); the first arm after 41 steps
  (208) 14 and 7 (p 0.19); the supervised model (198) 26 and 9 (p 0.006). On solved and declared resolved: 212
  against the control's 215 (10 one way, 13 the other, p 0.68), stage B's 211 (11 and 10), the first arm's 205 after
  41 steps (16 and 9, p 0.23) and the supervised model's 198 (26 and 12, p 0.034).
- **The update behind it, eight optimizer steps** (20:35:54 UTC on 2026-12-04 to 02:19:24 UTC; 5.7 h on the clock
  and 5.4 card-hours, with two preemptions and a resume from its checkpoint): 955 rows, each once, in steps of 173,
  141, 51, 140, 164, 116, 87 and 83: 913 policy rows, 3 preservation rows and 39 supervised rows, which are the 25
  fork rows and 14 deterrence rows (of 160 harmful branches; the report of the resumed update does not carry the
  count under the probability floor). 31 of the 32 groups carry an advantage; 643 shared steps are merged. Gradient
  norms 1.39 to 3.13 before the bound of 1.0, KL against the start adapter 0.008 to 0.039 by step. The integrity
  checks are applied and pass. The rollout it reads repairs 151 of 256 sampled episodes (135 and 126 in the two
  before): 108 of 128 on the cases the start repairs, the line to watch (112, 107), and 43 of 128 on the 16 it
  leaves unrepaired (23, 19).
- **The third forks, and the beam.** 1,106 branches in the 32 cases (1,171 in the second forks), over 179 states
  (187); a beam candidate ran at 68 of them (67). The policy's own episode repairs 19 of the 32 cases and leaves 13.
  Six beam candidates end repaired where the own episode does not, in five of the 13 unrepaired cases (four in three
  before). The forks give 25 rows in 16 cases: 22 in the 13 unrepaired cases and 3 in cases the own episode repairs
  and hands off. Twelve rows belong to a branch that repairs an unrepaired case, in 11 of the 13; weights of 0.12 to
  1.72, 19.39 in all and 14.05 in those twelve. **None of the 25 rows is the beam's.** Over the three updates 2 of
  74 fork rows are the beam's: the beam has entered the arm's training through two rows of the first update, and the
  run is not a reading of the beam.
- **What the fork rows teach, by tool.** Third forks: `finish` 14, `undo` 5, `correct_topology` 4,
  `correct_parameters` 1, `inspect` 1. Nine of the 14 `finish` rows are `finish` with `unresolved` in a case the
  branch does not repair, as all 21 of the first two sets were. **Five are `finish` with `resolved` at a repaired
  state, the first such rows**: three where the own episode repairs the case and declares it unresolved, two where
  it goes on from a repaired state and loses the repair. Four of the five `undo` rows belong to a branch that
  repairs. Over the three updates the 74 rows are `finish` 35 (30 with `unresolved`, 5 with `resolved`),
  `correct_topology` 15, `undo` 13, `correct_parameters` 7 and `inspect` 4. After the third update the solved cases
  handed off go from seven to three and the solved cases declared resolved from 207 to 212, the way the five new
  rows point; the `undo` calls go from 122 to 127. No run separates these rows from the policy rows of the same
  updates, so this is where to look, not a cause shown.
- **The drafted row option on these forks** (`forks.earlier_beam_rows`, section 12; not deployed, this arm ran
  without it): the repository's row function gives 29 rows in place of 25, with a weight of 26.66 in place of 19.39.
  The four added rows are the beam's candidates at an earlier state in `r0_26045b7c74e8` (line 6 at state 2; the
  stored row teaches `undo` at state 3), `r0_d5937b4a8469` (a breaker at state 1; stored `undo` at state 3),
  `r0_e7ad3ad35311` (line 6 at state 1; stored `undo` at state 2) and `r0_d939af3a0999` (`undo` at state 4; the
  stored row teaches a breaker at state 7). Two further candidates, both in `r0_7885e299b89f`, end below what a
  stored row reaches and are not taught. Over the three sets of forks the option adds 11 rows to 74.
- **The clock.** Third rollout and forks from 15:02:37 UTC on 2026-12-04, cut at the second link's 12 hours
  (19:16:45 UTC) and closed by the third link at 20:35:30 UTC; update 20:35:54 to 02:19:24 UTC, through the
  preemptions of 21:46 and 22:25 UTC; evaluation 02:19:53 to 04:01:04 UTC (1 h 41 min for the 300 cases). Job
  25538559 ended COMPLETED at 04:01:29 UTC. The two spare links started at 04:12:20 and 04:21:49 UTC and left within
  33 seconds each, as a link does when the manifest stands at the target, so nothing was left to cancel. The run:
  three iterations, 17 optimizer steps, 33.5 card-hours over five jobs, four preemptions and two links ended at
  their 12 hours.
- **The union of the stored evaluations**, now 23 (22 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one, as before, 236 are declared resolved by at least one, 130 are solved by every
  one and the same 10 by none. Of the 32 solvable cases this adapter leaves unsolved, 22 are solved by another
  evaluation; the rule expert solves 17 of the 32 and the supervised model 9; 18 end with one error left, 8 with
  two, one with three and 5 with none left and a healthy object damaged. The best single adapter is still the
  control's after 65 steps, at 216.
- **What it says.** (a) For the aim, accuracy: the arm ends where it started. Its three evaluations read 212, 214
  and 215 against 215, level with the control's 216 after 65 steps; one pass separates none of them. (b) Its
  episodes are less clean than its start's at every evaluation. After 17 steps the hand-offs and the damage are part
  of the way back (three solved cases handed off after seven, 29 damaged episodes after 33), the `undo` calls are
  not (127 against the start's 75). (c) The gains hold and the losses move: eight of the nine gains of the second
  evaluation are gains of the third, in the classes with a breaker and a line or a meter, while four of its ten
  losses stay and seven new ones come, in cases the start had right. The lost episodes go on after a repair, put a
  wrong correction into a right sequence, or open with a breaker call in a case without a breaker error. (d) The
  beam gave 2 of 74 fork rows: the run does not say what a beam is worth. On the three stored sets of forks the
  drafted row option gives 13 rows from the beam in place of 2. (e) The best evaluated adapters stay the first arm's
  after 17 steps (215, every solved case declared resolved, 75 `undo` calls) and the control's after 65 steps (216,
  39 `undo` calls).

**The control's evaluation after 89 optimizer steps: 211 of the 247 solvable cases, where it read 216 after 65
(`control_noforks`, `iteration_011`; read 2026-12-05, 16:35 to 16:37 UTC).** The `evaluation.json` was written at
04:38:07 UTC on 2026-12-05. Read with the session's read-only scripts: the evaluation beside its baseline, four
pairs case by case, the same pairs on solved and declared resolved, the update's report and the union of the stored
evaluations. Nothing was written on the cluster.

| Evaluation, greedy, 300 cases | Solved of the 247 solvable | Gained; lost against the supervised model | Solved and declared resolved | Solved, then handed off | Strict | Cases only a truth-built sequence repairs, of 63 | Mean actions | `undo` calls | False resolved | Episodes with a damaged healthy object |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model (the baseline) | 198 | | 198 | 0 | 198 | 37 | 4.45 | 27 | 72 | 27 |
| Control after 17 steps (`iteration_002`) | 207 | 15; 6 | 207 | 0 | 206 | 38 | 4.41 | 26 | 63 | 23 |
| Control after 41 steps (`iteration_005`) | 207 | 18; 9 | 207 | 0 | 206 | 39 | 4.65 | 42 | 62 | 26 |
| Control after 65 steps (`iteration_008`) | 216 | 23; 5 | 215 | 1 | 214 | 43 | 4.63 | 39 | 57 | 20 |
| **Control after 89 steps (`iteration_011`)** | **211** | **20; 7** | **211** | **0** | 211 | 40 | 4.60 | 41 | 57 | 18 |
| First arm after 17 steps | 215 | 24; 7 | 215 | 0 | 211 | 47 | 4.97 | 75 | 53 | 23 |
| Accuracy arm after 17 steps of its own (`c2_accuracy`, `iteration_002`) | 215 | 26; 9 | 212 | 3 | 210 | 48 | 5.33 | 127 | 51 | 29 |

- **The count is five lower than after 65 steps, and one pass does not separate the two.** Against its adapter after
  65 steps: 209 cases solved by both, 2 gained and 7 lost (sign test p 0.18), the same calls in 208 of the 247
  cases. Against the supervised model: 20 gained and 7 lost (p 0.019), 540 of the 643 errors repaired against 520,
  and 18 episodes with a damaged healthy object against 27. The control's four evaluations read 207, 207, 216 and
  211.
- **Lost 7 against its point after 65 steps**: two `rx_cb_meter` (`r0_1949d8421390`, `r0_2546ce486b9d`), two
  `meter_on_rx` (`r0_541cab424867`, `r0_54ca6c4b445c`), one each `control_meter` (`r0_2f8c7818f0fc`), `rx2_adjacent`
  (`r0_806c78976f7b`) and `meter_rx2` (`r0_e802f3b2ab39`); four are declared resolved and three declared unresolved.
  Two go on after the calls that solved the case after 65 steps: `r0_2f8c7818f0fc` by four calls, with its meter
  correction taken back and three made after it, and `r0_806c78976f7b` by six, with line fit after line fit.
  **Gained 2**: `r0_17b04fcf34bb` (`meter_rx2`) and `r0_94ed7eef5c97` (`rx_cb_same_line`). Of the cases only a
  truth-built sequence repairs it solves 40 of 63 (43 after 65 steps, 37 for the supervised model), and of those the
  rule expert solves 171 of 184 (173, 161).
- **The episodes stay clean.** All 211 solved cases are declared resolved, no episode runs out of actions, and over
  the 300 cases there are 41 `undo` calls (39 after 65 steps), 4.60 actions (4.63) and one episode of 12 or more
  actions (1). In the 209 cases solved at both points the episode is longer in 11 and shorter in 3 and has more
  `undo` calls in 4 and fewer in none. The unsolved of the 247: 16 declared resolved and 20 declared unresolved (15
  and 16 after 65 steps).
- **By class**, against the supervised model: `cb2_dangling` 11 (6), `cb2_mixed` 8 (4) and `cb2_split` 9 (5), 28 of
  the 35 solvable two-breaker cases against 15; `control_cb` 12 (12), `control_meter` 10 (11) and `control_rx` 11
  (11), 33 of the 35 single-error cases against 34; `meter_on_rx` 14 (13), `meter_rx2` 16 (15), `rx2_adjacent` 21
  (20), `rx2_distant` 21 (21), `rx_cb_distant` 25 (26), `rx_cb_meter` 24 (25), `rx_cb_same_line` 18 (18) and
  `rx_cb_shared_bus` 11 (11). The gain over the supervised model is the second breaker, as at every point of this
  run.
- **Against the other adapters** (cases gained and lost by this one): the first arm after 17 steps (215) 10 and 14
  (p 0.54), and in the 201 cases solved by both fewer `undo` calls in 25 and more in 7, a shorter episode in 26 and
  a longer one in 13; the accuracy arm's last (215) 11 and 15 (p 0.56), with fewer `undo` calls in 38 of the 200
  cases solved by both and a shorter episode in 43. On solved and declared resolved: 211 against 215 for its own
  point after 65 steps (3 one way, 7 the other, p 0.34), 215 for the first arm (10 and 14) and 212 for the accuracy
  arm (13 and 14).
- **The rollouts and updates since 65 steps** (iterations 9 to 14, no forks, eight optimizer steps each): 476, 485,
  474, 453, 567 and 428 rows; every update's integrity checks are applied and pass. The line to watch, sampled
  episodes repaired on the cases the starting adapter repairs, reads 92, 89, 80, 93, 87 and 91 of 96 (86 to 96 in
  the nine rollouts before): the 80 of iteration 11 is the run's lowest and stands at the floor of the watch, not
  below it. On the cases the starting adapter leaves unrepaired the rollouts of iterations 9, 10, 11 and 14 repair
  44, 41, 58 and 82 of 160 sampled episodes, on different cases each time.
- **The clock.** Iteration 11's evaluation ran from 03:04:44 to 04:38:07 UTC through two preemptions; iteration 12
  closed at 08:13 UTC, iteration 13 at 12:33 UTC; iteration 14's rollout ran from 12:34 to 13:55 UTC, its update to
  15:58 UTC, and its evaluation, the run's last, started at 15:59:06 UTC. Job 25665731 was preempted five times
  (21:48, 22:25 and 23:55 UTC on 2026-12-04, 03:42 and 04:25 UTC on 2026-12-05), ran its sixth start on gr102 from
  04:27:55 UTC and ended at its 12 hours at 16:28:12 UTC, half an hour into that evaluation, after 24.6 card-hours.
  The second link, 25665732, got the card at 16:28:19 UTC and took the evaluation up at 16:29:40 UTC (107 of the 300
  episodes written at 16:33 UTC); four links wait behind it. The control has used 47.6 card-hours in all, 24.6 of
  them in the continuation, where the estimate was about 23 for all six iterations.
- **The union of the stored evaluations** (23): this evaluation adds no case to the 237 solved by at least one. Of
  the 36 solvable cases it leaves unsolved, 26 are solved by another evaluation; the rule expert solves 13 of the 36
  and the supervised model 7; 27 end with one error left, 7 with two and 2 with none left and a healthy object
  damaged.
- **What it says.** (a) After 89 steps the control reads 211, not separable from its 216 after 65 steps (2 cases
  against 7), from the first arm's 215 or from the accuracy arm's 215. Its four evaluations, 207, 207, 216 and 211,
  show how far one pass moves at this level: about five cases. (b) Its episodes have not drifted over 89 steps:
  every solved case declared resolved, about 40 `undo` calls, 4.6 actions. The runs trained with fork rows drifted
  within 41 steps. (c) The evaluation after 113 steps is the run's last and is under way.
- **The watch** is set again since 16:33 UTC: the runs' on the control's evaluation after 113 steps (floor 80 of 96
  on its line to watch), and the jobs' status. When that evaluation is written and the manifest stands at 15, the
  control's waiting spare links are cancelled under the user's standing word on spare links.

**The control's last evaluation, after 113 optimizer steps: 218 of the 247 solvable cases, and the end of its run
(`control_noforks`, `iteration_014`; read 2026-12-05, 17:29 to 17:31 UTC).** The watch on the runs ended at 17:28
UTC on the control's `evaluation.json`, written at 17:26:23 UTC. Read with the session's read-only scripts: the
evaluation beside its baseline and stage B's, six pairs case by case, the same pairs on solved and declared
resolved, the update's report and the union of the stored evaluations. One thing was changed on the cluster: the
control's four waiting spare links were cancelled (below).

| Evaluation, greedy, 300 cases | Solved of the 247 solvable | Gained; lost against the supervised model | Solved and declared resolved | Solved, then handed off | Strict | Cases only a truth-built sequence repairs, of 63 | Mean actions | `undo` calls | False resolved | Episodes with a damaged healthy object |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model (the baseline) | 198 | | 198 | 0 | 198 | 37 | 4.45 | 27 | 72 | 27 |
| Control after 17 steps (`iteration_002`) | 207 | 15; 6 | 207 | 0 | 206 | 38 | 4.41 | 26 | 63 | 23 |
| Control after 41 steps (`iteration_005`) | 207 | 18; 9 | 207 | 0 | 206 | 39 | 4.65 | 42 | 62 | 26 |
| Control after 65 steps (`iteration_008`) | 216 | 23; 5 | 215 | 1 | 214 | 43 | 4.63 | 39 | 57 | 20 |
| Control after 89 steps (`iteration_011`) | 211 | 20; 7 | 211 | 0 | 211 | 40 | 4.60 | 41 | 57 | 18 |
| **Control after 113 steps (`iteration_014`)** | **218** | **21; 1** | **218** | **0** | 218 | 42 | 4.61 | 49 | 55 | 18 |
| First arm after 17 steps | 215 | 24; 7 | 215 | 0 | 211 | 47 | 4.97 | 75 | 53 | 23 |
| Accuracy arm after 17 steps of its own (`c2_accuracy`, `iteration_002`) | 215 | 26; 9 | 212 | 3 | 210 | 48 | 5.33 | 127 | 51 | 29 |
| Stage B after 41 steps | 213 | 24; 9 | 211 | 2 | 211 | 45 | 5.22 | 91 | 51 | 23 |

- **The count is the highest stored, and one pass does not separate it from the next ones.** Against the supervised
  model: 197 cases solved by both, 21 gained and 1 lost (sign test p 0.00001), the same calls in 179 of the 247
  cases; 545 of the 643 errors repaired against 520, 18 episodes with a damaged healthy object against 27, 44 tool
  errors against 88. Against its own point after 65 steps (216): 7 gained and 5 lost (p 0.77), the same calls in 205
  cases. Against its point after 89 steps (211): 9 gained and 2 lost (p 0.065), the same calls in 214. The control's
  five evaluations read 207, 207, 216, 211 and 218.
- **Against the supervised model one case is lost**, `r0_007c37519b53` (`control_meter`; expert): the first meter
  correction is taken back and two more are made; 2 of 3 repaired, nothing damaged, declared unresolved. It is lost
  at each of the control's last three points. **The 21 gained**: 14 two-breaker cases (seven `cb2_dangling`, four
  `cb2_split`, three `cb2_mixed`), two each of `meter_rx2` and `rx2_adjacent`, and one each of `control_meter`,
  `meter_on_rx` and `rx_cb_meter`; 16 are cases the rule expert solves and 5 are cases only a truth-built sequence
  repairs. In them the supervised model's episode ends declared unresolved in 10, declared resolved in 9 and out of
  actions in 2.
- **Against its point after 65 steps.** Lost 5: `r0_2546ce486b9d` (`rx_cb_meter`: a second line fit where the second
  look and the breaker call were), `r0_541cab424867` and `r0_54ca6c4b445c` (`meter_on_rx`), all three lost after 89
  steps as well; `r0_c35a1e4bfa40` (`rx2_distant`: after its two line fits it adds a meter correction, takes it back
  and makes another; 1 of 2 repaired, two healthy objects damaged) and `r0_ea0fd1033801` (`cb2_mixed`: it stops
  before the second look and the second breaker). Gained 7: two `cb2_dangling` cases (`r0_09e8d14e13ab`, where it
  now stops after the second breaker, and `r0_44d9696ceea6`, where it now goes on to it), `r0_17b04fcf34bb`
  (`meter_rx2`), `r0_94ed7eef5c97` (`rx_cb_same_line`), `r0_a73e92f976d4` (`rx_cb_meter`), `r0_d14ddf8d991f`
  (`rx_cb_distant`: a breaker call first, where it made three line fits) and `r0_ee184f6d4f8c` (`rx2_distant`). Four
  of the five cases the control lost against the supervised model after 65 steps are among the seven. Of the seven
  cases lost between 65 and 89 steps four are solved again (`r0_1949d8421390`, `r0_2f8c7818f0fc`, `r0_806c78976f7b`,
  `r0_e802f3b2ab39`).
- **The episodes stay clean.** All 218 solved cases are declared resolved and all are solved in the strict reading
  (214 of 216 after 65 steps). No episode runs out of actions and one has 12 or more. Over the 300 cases: 49 `undo`
  calls in 48 episodes (41 after 89 steps, 39 after 65) and 4.61 actions an episode (4.40 over the solved ones). In
  the 211 cases solved after 65 steps and now, the episode has more `undo` calls in 9 and fewer in none, and is
  longer in 12 and shorter in 4. Of the 247, the 29 unsolved are 16 declared resolved and 13 declared unresolved (16
  and 20 after 89 steps); none repairs every error and damages a healthy object.
- **By group.** Of the 184 cases the rule expert solves it solves 176 (173 and 171 at the two points before, the
  supervised model 161, the first arm's best 168). Of the 63 only a truth-built sequence repairs it solves 42 (43
  and 40; 37; 47). The errors left in the 247 solvable cases number 34: 21 line, 11 breaker and 2 meter errors. The
  supervised model leaves 60: 30 line, 29 breaker and one meter error.
- **By class, of the solvable cases** (the supervised model, then this adapter): the two-breaker classes 15 to 29 of
  35 (`cb2_dangling` 6 to 13 of 14, `cb2_mixed` 4 to 7 of 11, `cb2_split` 5 to 9 of 10; 28 at the two points
  before); the single-error classes 34 and 34 of 35; `meter_rx2` 15 to 17 of 20; `rx2_adjacent` 20 to 22 of 26;
  `meter_on_rx` 13 to 14 of 16; `rx_cb_meter` 25 to 26 of 29; `rx2_distant` 21 and 21 of 24; `rx_cb_distant` 26 and
  26 of 30; `rx_cb_same_line` 18 and 18 of 18; `rx_cb_shared_bus` 11 and 11 of 14.
- **Against the other adapters** (cases gained and lost by this one): the first arm after 17 steps (215) 10 and 7 (p
  0.63), with the same calls in 174 of the 247 cases, and in the 208 cases solved by both fewer `undo` calls in 23
  and more in 10, a shorter episode in 26 and a longer one in 14; the accuracy arm's last (215) 12 and 9 (p 0.66),
  with fewer `undo` calls in 38 of the 206 cases solved by both and a shorter episode in 48; stage B's best, after
  41 steps (213), 13 and 8 (p 0.38). On solved and declared resolved: 218 against its own 215 after 65 steps (8 one
  way, 5 the other, p 0.58) and 211 after 89 steps (9 and 2, p 0.065), the first arm's 215 (10 and 7), the accuracy
  arm's 212 (15 and 9, p 0.31) and stage B's 211 (14 and 7, p 0.19). Six of the seven cases it loses against the
  first arm are cases only a truth-built sequence repairs: three `rx_cb_distant` cases in which it stops after the
  breaker (`r0_7f542ba59050`, `r0_9c85ff49a8e0`, `r0_fb40b893a044`: `inspect`, `correct_topology`, `finish`; 1 of 2
  repaired, declared resolved), the two `meter_on_rx` cases above and `r0_fad53590c254` (`cb2_mixed`).
- **The last three rollouts and updates** (iterations 12 to 14, no forks, eight optimizer steps each): 453, 567 and
  428 rows, the integrity checks applied and passed in each. The last update: 403 policy rows and 25 preservation
  rows in steps of 75, 60, 54, 43, 55, 51, 64 and 26; 25 of the 32 groups carry an advantage; gradient norms 0.06 to
  1.37 before the bound of 1.0; KL against the supervised model 0.006 to 0.064 by step; 7,155 s. The line to watch
  reads 93, 87 and 91 of 96. The last rollout repairs 173 of 256 sampled episodes, 82 of 160 on the cases the
  starting adapter leaves unrepaired.
- **The clock and the cost.** The evaluation started at 15:59:06 UTC under job 25665731, was cut at that link's 12
  hours (16:28:12 UTC) and taken up by job 25665732 at 16:29:40 UTC; the 300 episodes were written from 16:01:16 to
  17:25:54 UTC and `evaluation.json` at 17:26:23 UTC. Job 25665732 ended COMPLETED at 17:26:46 UTC after 58 minutes
  on gr102. The continuation (iterations 9 to 14 with two evaluations) took 25.6 card-hours in two jobs, with five
  preemptions and one link ended at its 12 hours; the estimate was about 23. The control's run in all: 15
  iterations, 113 optimizer steps, five evaluations, 48.6 card-hours.
- **The spare links.** With the manifest at iteration 15 and the evaluation of `iteration_014` written (300 cases,
  218 solved), the four waiting links (25665734 to 25665737) were cancelled at 17:29:21 UTC with the session's
  script, under the user's standing word on spare links of 2026-12-02. After it no job of the user is in the queue,
  and the watch on the runs and on the jobs has ended.
- **The union of the stored evaluations**, now 24 (23 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one, as before this one, 236 are declared resolved by at least one, 130 are solved by
  every one and the same 10 by none. Of the 29 solvable cases this adapter leaves unsolved, 19 are solved by another
  evaluation; the rule expert solves 8 of the 29 and the supervised model one; 24 end with one error left and 5 with
  two, 12 of them with a healthy object damaged. Of the 218 it solves, 88 are unsolved in at least one other
  evaluation and 45 in three or more. The best single adapter is now this one, at 218.
- **What it says.** (a) For the aim, accuracy: the control's last adapter has the highest count of the stored
  evaluations, 218, with every solved case declared resolved and one case lost against the supervised model. One
  pass does not separate it from its own 216 after 65 steps, the first arm's 215, the accuracy arm's 215 or stage
  B's 213 (at most 13 cases against 8). (b) Its five evaluations read 207, 207, 216, 211 and 218: a rise over 113
  steps, with about five cases of movement from one pass to the next. Against the supervised model it gains 15, 18,
  23, 20 and 21 cases and loses 6, 9, 5, 7 and 1. (c) Its episodes have not drifted in 113 steps: 26, 42, 39, 41 and
  49 `undo` calls, 4.41 to 4.65 actions, at most one solved case handed off. Each run trained with fork rows lost
  declared cases within 24 steps of its best point. (d) The two lines differ in the kind of case: the control solves
  more of the cases the rule expert solves (176 against the first arm's 168) and fewer of those only a truth-built
  sequence repairs (42 against 47), where it stops after the first correction. (e) Both runs of the cell are
  complete and nothing of the cell is in the queue. What runs next is the user's decision.

**Deployed 2026-12-05, 21:41 to 21:49 UTC, and `train-pass-control` submitted at 21:49 UTC, both on the user's
word** (about 21:35 UTC: "1. Deploy commit `ee7c325` to the cluster now while the queue is empty. 2. Submit
`train-pass-control`."; section 13 has the whole message).

- **Before the deploy** (read 21:40 UTC, read-only): no job of the user in the queue; the source at da9e404 with no
  tracked file changed; none of `out/train_pass_control_best`, `out/eval_dev300_control_best`, `out/c2_from_control`
  and `out/c2_from_control_smoke` there; `out/control_noforks/iteration_014` with its adapter (262,373,216 bytes,
  written 15:58 UTC), `evaluation.json` and 300 episodes; the control's manifest at iteration 15.
- **The deploy** (`deploy_from_windows.sh` at ee7c325ba104ffedf0ce9afeaa7d547baeb5f1b8, from 21:41:09 to 21:48:54
  UTC, exit 0). Its checks of the commit passed, the ten configs load and the file of truth-built sequences holds
  2,093 cases. A bundle of 99,693 bytes (da9e404 to ee7c325) went in through the SSH master with its checksum
  verified, and the source moved to ee7c325 at about 21:44 UTC. Read in place after it: the Python environment, the
  supervised model's adapter and its two evaluations, stage B's adapter and evaluation (300 episodes), the first
  arm's adapter and evaluation (300 episodes), the control's adapter and evaluation (300 episodes), the two files
  the configs name in stage B's source (the same in both sources) and both suites (as the series planned them). It
  submitted nothing.
- **What the deploy changed on the cluster**: 17 files between da9e404 and ee7c325. Two are code a job reads,
  `psse_env/minimal/forks.py` (the row option `earlier_beam_rows`; off unless a config names it) and
  `research/minimal_env/rl_train.py` (the option passed on to the stored forks, and the counts of the beam's rows in
  the update report). The others are the cell's files (`cell.env`, the two new configs, the two stages, the submit,
  status and deploy scripts, this file) and tests. No job was queued or running, so nothing read a file while it
  moved.
- **The submission** (21:49:30 to 21:51:26 UTC, with the deployed `submit_cell.sh`, through a script of the session
  that first checks the source's commit, that no tracked file differs, that the control's adapter and evaluation are
  there, that neither folder of the pass holds a summary and that no job of the pass is queued). The line it added
  to `submitted_jobs.txt` names `mrc-train-pass-controlbest`, the parts 25763092, 25763093, 25763094 and 25763095,
  the closing job 25763096, the source ee7c325 and the time 2026-12-05T21:49:37Z. Each job: one card, 16 CPUs, 96
  GB, 12 hours, requeued when preempted, the cell's four card types and no partition named. The closing job waits
  for the four parts (`afterany`).
- **The start** (read 21:52 UTC). All four parts started at 21:50:20 UTC, 44 to 47 seconds after they were queued,
  on gr106, gr102, gr103 and gr103: RTX PRO 6000 Blackwell cards (97,887 MiB), two shards of the eight at a time on
  each. Each log opens with `of controlbest`, the source ee7c325ba104ffedf0ce9afeaa7d547baeb5f1b8, a prompt limit of
  32,768 tokens, the adapter `out/control_noforks/iteration_014/adapter`, the training suite and the file of
  truth-built sequences. The eight shards were loading the model's weights; no traceback.
- **The watch** (set 21:52 UTC, read-only, one read every five minutes through the SSH master): one on the pass,
  which ends when `out/train_pass_control_best/evaluation.json` and `out/eval_dev300_control_best/evaluation.json`
  are both written, or when no job of the pass is left without them; and the watch on the status of every job, which
  reports a first start, an end and a held job. Both end when the SSH master does; the jobs go on without it.
- **What follows.** When the pass has closed, its two folders are read against the conditions of section 13. If both
  hold, `c2-from-control 3` is submitted at once on the user's standing word, and the watch moves to the run's
  evaluations after 1, 9 and 17 optimizer steps. If one does not hold, nothing is submitted and the user is told
  what was found. The pass took 10.4 card-hours for the first arm's adapter on the same kind of card, so with four
  parts it may close about two and a half to three hours after its start if no part is preempted.

**The training pass closed on 2026-12-06 at 00:18 UTC, its two folders were read against the conditions of section
13, and `c2-from-control 3` was submitted at 00:21 UTC on the user's standing word** (2026-12-05, about 21:35 UTC:
"Once `train-pass-control` finishes cleanly and `out/train_pass_control_best` + `out/eval_dev300_control_best` are
verified in place, you have my standing approval to immediately submit `c2-from-control 3` without waiting for
another prompt").

- **The pass's jobs** (read 00:19 UTC). The four parts COMPLETED at 00:13:49 (25763092, gr106), 00:14:08 (25763093,
  gr102), 00:12:37 (25763094, gr103) and 00:16:25 UTC (25763095, gr103), after 2 h 22 min to 2 h 26 min, each in one
  stint with no preemption and exit code 0. The closing job 25763096 started 68 seconds after the last part, at
  00:17:33 UTC on gr105 (the same kind of card), and COMPLETED at 00:18:45 UTC after 72 seconds: it wrote the
  adopted development evaluation at 00:18:10 UTC and the pass's summary at 00:18:44 UTC and printed
  `mrc-train-pass-complete`. 9.61 card-hours in all (2.39, 2.40, 2.37, 2.43 and 0.02), where the first arm's pass
  took 10.4.
- **The first condition, a clean finish: holds.** The five jobs have ended, the closing job COMPLETED with
  `mrc-train-pass-complete` in its log, and none of the pass's 13 logs (eight shards, four parts, the closing job)
  holds a traceback or a failed shard. No part was preempted.
- **The second, the pass's folder: holds.** `out/train_pass_control_best/evaluation.json` (619,812 bytes, written
  00:18:43 UTC) names the adapter `out/control_noforks/iteration_014/adapter`, the training suite of the earlier
  passes (`ieee14_train.json`) and their settings: greedy decoding, `load_in_4bit` false, 16 actions, a prompt limit
  of 32,768 tokens, 256 new tokens, the 12b model, tables of version 2. It holds 2,093 episodes for 2,093 distinct
  cases, the same 2,093 cases as each of the three earlier passes, and its folder holds 2,093 episode files. Read
  before the submission: the count of the files. Read after it, at 00:24 UTC: the files' names are the summary's
  cases one for one, none missing and none extra.
- **The third, the adopted evaluation: holds.** `out/eval_dev300_control_best/evaluation.json` (103,369 bytes,
  written 00:18:09 UTC) names the same adapter and the development suite, adopted from iteration 14 in
  `out/control_noforks/iteration_014`. Its totals equal those of the control's own evaluation, each of its 300
  episodes has the same solved flag, declaration and calls as the control's, and its 300 episode files carry the
  same names. 218 solved, all among the 247 solvable cases (176 of the 184 the rule expert solves, 42 of the 63 only
  a truth-built sequence repairs, none of the 53 that neither repairs); 273 declared resolved (the 218 and 55 false
  claims) and 27 declared unresolved; 49 `undo` calls, 4.61 actions a case and 18 episodes with a damaged healthy
  object. This is the start the run's three evaluations are read against.
- **The fourth, the control's own folder: holds.** The newest entries under `out/control_noforks` are its own last
  evaluation and its manifest, of 2026-12-05, 17:26:23 UTC, more than four hours before the pass was submitted.
  `iteration_014` holds what it held: the adapter of 15:58 UTC, the optimizer's state, the update's reports and its
  evaluation.
- **What the pass reads: the control's adapter repairs 1,784 of the 2,093 training cases and leaves 309, the pool
  this run draws its 16 unrepaired cases an iteration from.** The four passes of the same cases, each greedy:

| Pass of the 2,093 training cases | Repaired | Left unrepaired | Declared resolved | False claims | Declared unresolved | At the limit of 16 actions | Mean actions | `undo` calls | Episodes with a damaged healthy object | Episodes with a tool error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The supervised model | 1,591 | 502 | 1,857 | 267 | 218 | 18 | 4.41 | 156 | 160 | 279 |
| Stage B's adapter (41 steps) | 1,747 | 346 | 1,830 | 149 | 241 | 22 | 5.12 | 550 | 171 | 239 |
| The first arm's adapter (17 steps) | 1,731 | 362 | 1,887 | 171 | 196 | 10 | 4.77 | 397 | 188 | 219 |
| The control's adapter (113 steps) | 1,784 | 309 | 1,938 | 160 | 155 | 0 | 4.51 | 232 | 117 | 179 |

- **The control's episodes in that pass.** Of its 1,784 repaired cases 1,778 are declared resolved and 6 are handed
  off; of the 309 it leaves, 160 end with a false claim and 149 are declared unresolved. Of those 309, 16 have every
  error repaired and a healthy object damaged, 253 have some errors repaired and 40 none; 4,099 of the 4,450 true
  errors are repaired. Its calls: 2,517 `inspect`, 2,238 `correct_parameters`, 1,447 `correct_topology`, 906
  `correct_measurements`, 232 `undo` and 2,093 `finish`; 4.51 a case. Against the supervised model it gains 233
  cases and loses 40; against stage B's adapter 135 and 98; against the first arm's 122 and 69. 1,438 cases are
  repaired by all four adapters and 191 by none.
- **The pass is not held out.** The control's 15 updates drew 480 of these cases. Of those 480 the supervised model
  repairs 180 and the control's adapter 324; of the other 1,613 the supervised model repairs 1,411 and the control's
  adapter 1,460 (87 gained, 38 lost).
- **By class.** The 309 cases the control's adapter leaves sit mostly in five classes: `meter_rx2` 54,
  `rx_cb_distant` 53, `rx_cb_meter` 45, `rx2_distant` 35 and `rx2_adjacent` 34 (221 of the 309).

| Class | Cases | The supervised model | Stage B's adapter | The first arm's adapter | The control's adapter | Left by the control's adapter |
| --- | --- | --- | --- | --- | --- | --- |
| `cb2_dangling` | 120 | 53 | 106 | 98 | 105 | 15 |
| `cb2_mixed` | 90 | 40 | 74 | 77 | 80 | 10 |
| `cb2_split` | 90 | 44 | 70 | 77 | 82 | 8 |
| `control_cb` | 100 | 98 | 93 | 99 | 100 | 0 |
| `control_meter` | 100 | 89 | 69 | 77 | 84 | 16 |
| `control_rx` | 93 | 90 | 88 | 86 | 90 | 3 |
| `meter_on_rx` | 130 | 110 | 118 | 116 | 117 | 13 |
| `meter_rx2` | 201 | 131 | 160 | 146 | 147 | 54 |
| `rx2_adjacent` | 177 | 142 | 143 | 136 | 143 | 34 |
| `rx2_distant` | 201 | 158 | 167 | 160 | 166 | 35 |
| `rx_cb_distant` | 273 | 211 | 212 | 222 | 220 | 53 |
| `rx_cb_meter` | 254 | 194 | 212 | 199 | 209 | 45 |
| `rx_cb_same_line` | 150 | 150 | 147 | 147 | 149 | 1 |
| `rx_cb_shared_bus` | 114 | 81 | 88 | 91 | 92 | 22 |
| All | 2,093 | 1,591 | 1,747 | 1,731 | 1,784 | 309 |

- **The submission** (00:20:55 to 00:21:47 UTC, with the deployed `submit_cell.sh`, through a script of the session
  that stops before anything is submitted unless: the command is `c2-from-control 3`; the source is at ee7c325 with
  no tracked file changed; the queue answers and holds no job of the pass or of the run (it was empty); the run has
  no folder; and, read from the files on the cluster, the pass's summary names the config's `initial_adapter` with
  2,093 episodes for 2,093 distinct cases and the adopted evaluation holds 300 distinct episodes with 218 solved).
  The config as that script read it on the cluster: the control's adapter as the start and no other KL reference;
  the draw of 16 unrepaired and 16 repaired cases by `out/train_pass_control_best`; the baseline from
  `out/eval_dev300_control_best`; an evaluation of every iteration; the seed 20261202 and eight samples a case; a
  rate of 1.5e-05, eight optimizer steps a batch with one in the first update, `beta_kl` 0.04; and for the forks
  `min_gain` 0.1, `min_target_return` 0.55, `earlier_beam_rows` true, a state beam of 2, a tool beam of 1, a
  deterrence weight of 0.5 and no case left out. The line it added to `submitted_jobs.txt` names
  `mrc-c2_from_control`, from iteration 0 to the target 3, the links 25774145, 25774146, 25774147, 25774149 and
  25774150, the source ee7c325 and the time 2026-12-06T00:20:59Z. Each link: one card, 16 CPUs, 96 GB, 12 hours,
  requeued when preempted, the cell's four card types, no partition named by the job and preemption opted in. Each
  link waits for the one before it (`afterany`): five links for three iterations at the accuracy arm's 12 hours an
  iteration.
- **After the submission** (read 00:24 UTC): the first link waits for a card, with no log yet and the run's folder
  not made yet; the other four wait for the link before them. No other job of the user is in the queue.
- **The start** (read 00:29 UTC). The first link, 25774145, started at 00:25:34 UTC on gr104, an RTX PRO 6000
  Blackwell card (97,887 MiB), 4 min 36 s after it was queued. Its log opens with the source
  ee7c325ba104ffedf0ce9afeaa7d547baeb5f1b8, the target of 3 iterations and a prompt limit of 32,768 tokens. The
  driver's check before the run reads `ok` with no problem listed: the control's adapter as the start and as the KL
  reference, 16 actions, bf16, tables of version 2, 2,093 cases with a truth-built sequence of which the starting
  adapter leaves 309 unrepaired, 32 cases drawn for the first iteration, 256 episodes an iteration and 300
  development cases. The baseline was adopted from `out/eval_dev300_control_best` in 10 seconds (218 solved of 300,
  273 declared resolved, 27 declared unresolved, 18 episodes with a damaged healthy object), and the first rollout
  began at 00:28:09 UTC. No traceback; the other four links wait for the one before them.
- **The watch** (read-only, one read every five minutes through the SSH master): set at 00:22 UTC on the run's first
  evaluation (`iteration_000`, after one optimizer step) and at 00:23 UTC again on the status of every job. The
  evaluation's line gives the solved cases of the 247 with those gained and lost against the control's 218, the
  declared counts (resolved, solved and declared, false claims, unresolved), the `undo` calls, the mean actions and
  the episodes with a damaged healthy object. It is set again for the evaluations after 9 and 17 steps. The
  session's SSH master was started on 2026-12-05 at 16:34 UTC, and none has outlasted about eight hours: when it
  ends both watches end, the jobs go on, and reading waits for the user's sign-in.
- **What follows.** The evaluations after 1, 9 and 17 optimizer steps, read as section 13 says. When the manifest
  stands at iteration 3 with the evaluation of `iteration_002` written, the chain's waiting spare links may be
  cancelled on the user's standing word of 2026-12-02. Nothing else on the cluster has the user's word.

**The fork run's first evaluation, after one optimizer step: 217 of the 247 solvable cases, against the start's 218
(`c2_from_control`, `iteration_000`; written 2026-12-06 at 09:47:05 UTC, read 15:45 to 15:51 UTC).** The evaluation
was written while the session had no connection to the cluster (below), and was read after the user's sign-in with
the session's read-only scripts: the evaluation beside the run's baseline (the control's adapter after 113 steps),
the two paired case by case, the episodes by the stint of the link that wrote them, the update's report, the stored
fork rows and the union of the stored evaluations. Nothing was written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After one step (`c2_from_control`, `iteration_000`) |
| --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 217 (gained 1, lost 2; sign test p 1.0) |
| Solved in the strict reading | 218 | 217 |
| Solved and declared resolved; solved and handed off | 218; 0 | 216; 1 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 273; 57 |
| Declared unresolved, of the 300 | 27 | 27 (1 of them on a solved case) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 18; 12; 0 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 52 (37) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 50 (35) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 4.72 (4.41) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 21 (14) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 2 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 546 (484) |
| Cases the rule expert solves, of 184 | 176 | 174 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 43 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 2; 0 |
| Episodes with a tool error (tool errors) | 29 (44) | 35 (59) |
| Mean reward over the 300 | 0.564 | 0.551 |

- **The count does not separate the adapter from its start.** 216 cases are solved by both, 1 is gained and 2 are
  lost (p 1.0). The calls are the same in 227 of the 247 cases (in 269 of the 300), and in 204 of the 216 solved by
  both; in those 216 the episode is longer in 7 and shorter in 3, with more `undo` calls in 2 and fewer in 2, and
  215 are declared resolved where all 216 were. The 32 more calls over the 300 cases are mostly line fits:
  `correct_parameters` 346 to 366, `inspect` 358 to 365, `undo` 49 to 52, `correct_topology` 186 to 187,
  `correct_measurements` 145 to 146.
- **Gained 1.** `r0_7f542ba59050` (`rx_cb_distant`; only a truth-built sequence repairs it): the start stops after
  the breaker with 1 of 2 errors repaired and a false claim; now `inspect`, `correct_topology`,
  `correct_parameters`, `finish`: both repaired, declared resolved. An earlier evaluation solves it too (the union
  below stays at 237).
- **Lost 2**, both among the cases the rule expert solves, both declared resolved, and both with every error
  repaired and a healthy object damaged: a line fit added after an `undo`. `r0_c2b40c5df2b0` (`control_meter`; 9 of
  the 24 other evaluations solve it): after `inspect`, `correct_measurements`, `undo` it fits a line before it
  corrects the meter again, where the start corrected the meter at once; 2 of 2 repaired, 1 healthy object damaged.
  The accuracy arm's first evaluation lost `r0_e11f8bc262e2` of the same class in the same way. `r0_e802f3b2ab39`
  (`meter_rx2`; 14 of 24): the start's calls with one more line fit after the first (`inspect`,
  `correct_measurements`, `undo`, `correct_parameters`, `correct_parameters`, `correct_measurements`,
  `correct_parameters`, `finish`); 3 of 3 repaired, 1 healthy object damaged.
- **The declarations.** One solved case is handed off: `r0_02d0e946f124` (`rx2_distant`), with the start's four
  calls (`inspect`, two line fits, `finish`), both errors repaired and nothing damaged, but the `finish` now
  declares unresolved; the accuracy arm's first evaluation handed off the same case. One solvable case that the
  start left unrepaired and declared unresolved is now declared resolved. So the false claims go from 55 to 57 (the
  two lost cases and that one, less the gained case), and the 27 declared unresolved are 26 unsolved cases and the
  one solved.
- **By class**, against the start: `rx_cb_distant` 27 (26); `control_meter` 10 (11), `meter_rx2` 16 (17); the other
  eleven classes the same. Against stage B's best adapter (213 after 41 steps): gained 12, lost 8.
- **The cards that wrote the evaluation.** Preemptions cut the evaluation into three stints: 19 episodes on gr106
  and 166 on gr102, both RTX PRO 6000 Blackwell cards, and 115 on gh001, an H100. The start's 300 episodes were all
  written on a Blackwell card (gr102). Greedy decoding can differ in a few episodes between card types, so the
  pairing is not card for card. What can be read: the calls differ from the start's in 10 of the H100's 115 episodes
  (8.7%) and in 21 of the 185 of the Blackwell cards (11.4%), so the H100's share is not the more changed one. The 2
  lost cases are among the H100's; the gained case and the handed-off case among the Blackwell's. Whether the 2
  would be lost on a Blackwell card is not known.
- **The update behind it, one optimizer step** (report written at 08:11:41 UTC): 560 rows, each once: 510 policy
  rows, 27 preservation rows (7 groups) and 23 supervised rows, which are the 16 fork rows (weights 0.11 to 1.79,
  21.22 in all) and 7 deterrence rows (of 168 candidate branches, at half weight; the policy gives their calls 0.09
  to 0.23; 4 `correct_topology`, 1 each `correct_measurements`, `correct_parameters` and `inspect`). 25 of the 32
  groups carry an advantage; 639 shared steps are merged. Gradient norm 3.54 before the bound of 1.0, 7 of the 560
  rows at the row bound; policy loss 0.057, supervised loss 0.364, KL 0 against the start adapter. Against the
  sampler's record the mean absolute log ratio is 0.0012 (limit 0.18), with 22 of 19,644 tokens beyond the clip
  range and none taken out by the dual clip. The integrity checks are applied and pass. The update was cut twice by
  preemptions and went on from the rows already done each time, the last time from row 320; that last stint took
  3,928 s for its 240 rows and the step.
- **The fork rows of that update: 16, every one with a branch that ends repaired, and no `finish`.** The first
  rollout (256 sampled episodes of 32 cases) repairs 136: 23 of 128 on the 16 cases the start leaves unrepaired (10
  of them with a repaired sample, 6 with none) and 113 of 128 on the 16 it repairs; 5.33 actions an episode, 60
  false claims, 60 declared unresolved, 38 episodes with a damaged healthy object. The forks ran 1,026 branches at
  166 states of the 32 greedy episodes, 42 of them from the beam; one forced step repairs 12 of the 16 unrepaired
  cases. 16 branches pass the gain of 0.1 and the return floor of 0.55, in 11 cases: 5 `correct_parameters`, 4
  `undo`, 3 `correct_topology`, 2 `correct_measurements` and 2 `inspect` (gains 0.98 to 1.79). 7 sit at the last
  state of their episode and 9 before it; 4 come from the beam, all four at an earlier state, which are the rows
  `earlier_beam_rows` adds: 6.37 of the weight of 21.22. The 4 `undo` rows carry 6.53 of the weight and are trained
  as they come, as the user's go-ahead says. No row is under the floor, since the floor is applied where the rows
  are made: where the accuracy arm's first update had 13 of its 26 fork rows on a branch that does not repair, this
  one has none.
- **The clock, and the link's stints.** First rollout with its forks 00:28:09 to 04:55 UTC (4 h 27 min), update
  04:55:15 to 08:11:41 UTC, evaluation 08:12:07 to 09:47:05 UTC (1 h 35 min for the 300 cases, through two
  preemptions), second rollout 09:47:32 to 14:11 UTC, second update since 14:11:21 UTC. Link 25774145 is in its
  seventh stint: gr104 from 00:25:34 (5 h 14 min), gr103 from 05:43:00 (1 h 15 min), gr106 from 07:00:59 (1 h 20
  min), gh001 from 08:24:38 (30 min), gr102 from 08:57:27 (2 h 08 min), gr102 from 11:10:06 (35 min) and gr106 since
  11:50:58 UTC. Six preemptions (05:39:59, 06:58:02, 08:21:04, 08:55:05, 11:05:17 and 11:45:06 UTC), each followed 2
  to 6 minutes later by a restart from the saved files; every stint has its own 12 hours. 15.0 card-hours by 15:45
  UTC. No traceback; the other four links wait.
- **The second rollout** (sampled with the adapter after one step; summary written at 14:10:57 UTC, on other cases
  than the first): 148 of 256 sampled episodes repaired; 23 of 128 on the 16 cases the start leaves unrepaired (1
  with every sample repaired, 7 with some, 8 with none) and 125 of 128 on the 16 it repairs; 5.07 actions an
  episode, 55 false claims, 53 declared unresolved, 46 episodes with a damaged healthy object. Its forks: 931
  branches at 151 states, 49 from the beam; one forced step repairs 10 of the 14 cases the greedy episode leaves
  unrepaired; 11 branches pass, in 10 cases, every one ending repaired and none a `finish`: 4 `correct_parameters`,
  3 `correct_topology`, 2 `inspect`, 2 `undo` (gains 0.99 to 1.74, 14.53 in all); 3 at the last state, 2 from the
  beam, 1 of them at an earlier state. The second update, eight steps, had done five by about 15:27 UTC (32, 39, 72,
  49 and 78 rows; KL 0.0002 to 0.009 against the start adapter).
- **The union of the stored evaluations**, now 25 (24 RL adapters and the supervised model): 237 of the 247 solvable
  cases are solved by at least one, as before this one; 236 are declared resolved by at least one, 130 are solved by
  every one and 10 by none. Of the 30 solvable cases this adapter leaves, 20 are solved by at least one other
  evaluation and 10 by none; 18 end with a false claim and 12 are declared unresolved.
- **What it says.** One step from the control's adapter changes the calls in 20 of the 247 cases and moves three
  across, one in and two out: no reading of the count (p 1.0). Of the lines the user asked to follow, the two
  declared totals stay (273 resolved, 27 unresolved) and the others move a little the wrong way: 216 solved and
  declared against 218, 57 false claims against 55, 52 `undo` calls against 49, 4.72 actions against 4.61, 21
  episodes with damage against 18. Both lost cases are a line fit added after an `undo`, with the errors repaired
  and a healthy object damaged, a kind of episode the start did not have (0, now 2). One step is the smallest change
  the run makes, and part of the evaluation ran on another card type; the evaluations after 9 and 17 steps are the
  ones to read against the 218.
- **The connection.** The session's SSH master of 2026-12-05, 16:34 UTC, ended at about 09:15 UTC, 16 h 40 min old
  (longer than any before it), when the WSL distribution stopped on its own; the Windows System log has its VM
  removed at 09:18:14 UTC. Both watches ended with it: the one on the evaluation on a read that did not return
  (09:16:52 UTC), the one on the jobs at 09:18:02 UTC. The jobs went on. A local wait was set at 09:19 UTC (it asks
  the WSL service for the distribution's state, and checks the master only while the distribution runs); the user
  signed in at 15:44 UTC and the master answers since. So this evaluation, written at 09:47:05 UTC, was read at
  15:45 UTC.
- **The watch** is set again: on the jobs since 15:45 UTC, and since 15:51 UTC on the run's second evaluation, after
  9 optimizer steps (`iteration_001`). Before the connection was lost the job watch also reported a job that is not
  this cell's and that this session did not submit (`psse-e0-score`: 25797215 cancelled while waiting, 25797539 on
  gr104 from 05:36 to 07:36 UTC, ended at its two-hour limit); nothing of it was read or touched.

**The fork run's second evaluation, after 9 optimizer steps: 220 of the 247 solvable cases, against the start's 218
(`c2_from_control`, `iteration_001`; written 2026-12-06 at 17:59:13 UTC, read 18:04 to 18:08 UTC).** The watch on
the run ended at 18:03:54 UTC on the evaluation. Read with the session's read-only scripts as the first: the
evaluation beside the run's baseline, the pairing case by case with the start and with the first evaluation, the
episodes by the stint that wrote them, the update's report, the stored fork rows, the union of the stored
evaluations, and the KL term of each step beside earlier runs'. Nothing was written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After one step (`iteration_000`) | After 9 steps (`iteration_001`) |
| --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 217 (gained 1, lost 2) | 220 (gained 7, lost 5; sign test p 0.77) |
| Solved in the strict reading | 218 | 217 | 218 |
| Solved and declared resolved; solved and handed off | 218; 0 | 216; 1 | 219; 1 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 273; 57 | 272; 53 |
| Declared unresolved, of the 300 | 27 | 27 | 26 (1 of them on a solved case) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 18; 12; 0 | 12; 14; 1 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 52 (37) | 62 (44) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 50 (35) | 60 (42) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 4.72 (4.41) | 4.94 (4.46) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 21 (14) | 21 (14) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 2 | 2 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 546 (484) | 547 (485) |
| Cases the rule expert solves, of 184 | 176 | 174 | 175 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 43 | 45 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 2; 0 | 4; 2 |
| Episodes with a tool error (tool errors) | 29 (44) | 35 (59) | 37 (96) |
| Mean reward over the 300 | 0.564 | 0.551 | 0.563 |

- **The count is the highest stored, and one pass does not separate it from the start's.** 213 cases are solved by
  both, 7 are gained and 5 lost (p 0.77); against the first evaluation 8 gained and 5 lost. The calls are the same
  as the start's in 198 of the 247 cases (in 229 of the 300), and in 187 of the 213 solved by both; in those 213 the
  episode is longer in 17 and shorter in 8, with more `undo` calls in 10 and fewer in 8, and 212 are declared
  resolved where all 213 were. 220 is above every one of the 25 other stored evaluations (the control's 218 was the
  highest), which is still inside the range one pass cannot rank.
- **Gained 7, six of them among the cases only a truth-built sequence repairs**, and five of the seven a false claim
  at the start. Four go on where the start stopped: `r0_7f542ba59050` and `r0_9c85ff49a8e0` (`rx_cb_distant`) fit
  the line after the breaker, where the start claimed after the breaker alone; `r0_541cab424867` (`meter_on_rx`)
  adds the line fit after its meter correction; `r0_270fcc1c6800` (`rx_cb_shared_bus`) keeps the start's three line
  fits, then looks again and takes the breaker, where the start handed off with 1 of 2 repaired. The other three
  change the middle: `r0_d9e94844595d` (`meter_rx2`) fits a second line, takes it back, corrects the meter and fits
  a line again, all 3 repaired where the start claimed with 2; `r0_fad53590c254` (`cb2_mixed`) takes its line fit
  back, looks again and takes the second breaker, with nothing damaged where the start left 2 healthy objects
  damaged; `r0_c35a1e4bfa40` (`rx2_distant`; the rule expert solves it) stops after its two line fits, where the
  start went on to a meter correction, an `undo` and a hand-off.
- **Lost 5**, three handed off and two with a false claim; other evaluations solve all five (23, 15, 13, 22 and 16
  of the other 25). `r0_1949d8421390` (`rx_cb_meter`; truth only): after the start's first four calls it takes the
  line fit back, takes a second breaker and goes on for 14 calls with two `undo`; 2 of 3 repaired, 2 healthy objects
  damaged, declared unresolved. `r0_a04d7fb1791e` (`rx2_adjacent`; expert): a meter correction and an `undo` in
  place of the second line fit; 0 of 2, declared unresolved. `r0_a73e92f976d4` (`rx_cb_meter`; truth only): the
  start's first seven calls, then it looks again and fits a line where the start corrected the meter; 1 of 3,
  declared unresolved (the accuracy arm's first evaluation lost this case too, also by looking again where its start
  corrected the meter). `r0_eabf11b17302` (`control_cb`; expert): a line fit after the breaker damages a healthy
  object; the error is repaired and the case is declared resolved. `r0_ee184f6d4f8c` (`rx2_distant`; truth only):
  after its two right line fits an `undo` and another fit; 1 of 2, declared resolved. Two of the five go on past a
  finished repair and three part from the start's calls midway; in two a right correction is taken back with `undo`.
  Both kinds have shown in the forked runs before.
- **The declarations hold.** 219 of the 220 solved cases are declared resolved; the one handed off is
  `r0_02d0e946f124` again, with the start's own four calls. Solved and declared, against the start: 212 in both, 6
  only at the start, 7 only now (p 1.0). The false claims fall from 55 to 53 over the 300 and from 16 to 12 over the
  247; 25 unsolved cases are declared unresolved (27 at the start) and 2 end at the limit of 16 actions (0). At the
  same point the accuracy arm, which had no return floor, had 207 of its 214 solved cases declared resolved and 7
  handed off (above; its start had 215 and 215); here no fork row teaches a hand-off, and 1 is handed off.
- **The episodes are longer.** 4.94 actions a case against 4.61 (4.46 against 4.40 over the solved episodes): 98
  more calls over the 300 cases, of them 77 line fits (`correct_parameters` 346 to 423), 14 `inspect` (358 to 372),
  13 `undo` (49 to 62) and 4 `correct_topology` (186 to 190), with 8 fewer `correct_measurements` (145 to 137) and
  298 `finish` for 300. 60 episodes hold an `undo` (48), 4 have 12 or more actions (1) and 2 end at the limit (0).
  Tool errors rise from 44 to 96, in 37 episodes (29). The episodes with a damaged healthy object stay at the first
  evaluation's 21 (18 at the start), and 2 again have every error repaired and a healthy object damaged.
- **By class**, against the start: `rx_cb_distant` 28 (26), `cb2_mixed` 8 (7), `meter_on_rx` 15 (14), `meter_rx2` 18
  (17), `rx_cb_shared_bus` 12 (11); `rx_cb_meter` 24 (26), `control_cb` 11 (12), `rx2_adjacent` 21 (22); the other
  six classes the same. Against stage B's best adapter (213 after 41 steps): gained 14, lost 7 (p 0.19).
- **The card.** All 300 episodes were written in one stint on gr106, an RTX PRO 6000 Blackwell card, between
  16:29:25 and 17:58:49 UTC; the start's were written on the same kind of card. The pairing is card for card in
  kind, which the first evaluation's was not.
- **The update behind it, eight optimizer steps** (the run's steps 2 to 9; report written at 16:27:08 UTC): 467
  rows, each once (32, 39, 72, 49, 78, 82, 67 and 48 a step): 417 policy rows, 34 preservation rows (9 groups) and
  16 supervised rows, which are the 11 fork rows of the second rollout (weights 0.99 to 1.74, 14.53 in all; 4
  `correct_parameters`, 3 `correct_topology`, 2 `inspect`, 2 `undo`; every branch ends repaired, none is a `finish`;
  2 from the beam, 1 of them at an earlier state with 1.01 of the weight) and 5 deterrence rows (of 165 candidate
  branches, 160 under the probability floor of 0.05; 3 `correct_topology`, 1 `correct_measurements`, 1
  `correct_parameters`). 23 of the 32 groups carry an advantage; 608 shared steps are merged. The optimizer is
  carried from the first update. Gradient norms 1.18 to 3.29 before the bound of 1.0, 19 of the 467 rows at the row
  bound. Against the sampler's record the mean absolute log ratio grows from 0.0005 to 0.0143 over the eight steps,
  with 0 to 57 tokens of a step beyond the clip range and none taken out by the dual clip. The integrity checks are
  applied and pass. 7,607 s in one stint, with at most 40,241 MiB of the card's memory in use (42,397 MiB stood here
  until 2026-12-08: a sample of the fork phase before the update, see the fifth evaluation's record).
- **The KL term of that update**, against the start adapter: 0.0002, 0.0020, 0.0090, 0.0020, 0.0047, 0.0087 and
  0.0047 in the first seven steps, and 0.156 in the eighth (48 rows, with one token at a log ratio of 5.47). A
  single step of that size is not new: the first arm's second update read 0.58, 0.12 and 0.07 in its last three
  steps, the control's second update 0.093 in one, and the accuracy arm's second 0.002 to 0.029. So the one value
  says little by itself; the third update's steps show whether the adapter has left the start's neighbourhood.
- **The clock.** Second update 14:11:21 to 16:27:08 UTC (2 h 16 min), evaluation 16:27:34 to 17:59:13 UTC (1 h 32
  min for the 300 cases), third rollout since 17:59:39 UTC. Link 25774145 is still in its seventh stint, on gr106
  since 11:50:58 UTC with no preemption since; that stint's 12 hours end at 23:50:58 UTC, in the third update by the
  pace so far, where the next link takes over from the saved files. 17.3 card-hours by 18:03 UTC. No traceback.
- **The union of the stored evaluations**, now 26 (25 RL adapters and the supervised model): 238 of the 247 solvable
  cases are solved by at least one, where it was 237: `r0_270fcc1c6800` (`rx_cb_shared_bus`; only a truth-built
  sequence repairs it) is solved for the first time. 237 are declared resolved by at least one, 130 are solved by
  every one and 9 by none; of those 9 the rule expert solves 2 (by class `rx2_adjacent` 3, `meter_rx2` 2,
  `cb2_dangling`, `cb2_split`, `rx2_distant` and `rx_cb_shared_bus` 1 each). Of the 27 solvable cases this adapter
  leaves, 18 are solved by at least one other evaluation and 9 by none; 12 end with a false claim, 14 are declared
  unresolved and 1 ends at the limit.
- **What it says.** Nine steps from the control's adapter change the calls in 49 of the 247 cases and move twelve
  across, seven in and five out: no reading of the count (p 0.77), though it is the highest stored and the union
  grows by one. What the lines show is where the change sits. The gains are where the fork rows point: six of seven
  among the cases only a truth-built sequence repairs (42 to 45 of 63), four of them by going on after the
  correction at which the start stopped, and the false claims fall (55 to 53; 16 to 12 over the 247) with the
  declarations intact (219 of 220). The price is in the length of the episodes: 4.94 actions against 4.61, 77 more
  line fits and 13 more `undo` calls, 2 episodes at the limit, and five losses of the two kinds the forked runs have
  shown before. The cases the rule expert solves stay within one of the start (175, 176). The evaluation after 17
  steps shows whether the length keeps growing while the count holds.
- **The watch** is set again since 18:04 UTC on the run's third and last evaluation, after 17 optimizer steps
  (`iteration_002`); the one on the jobs runs since 15:45 UTC. When that evaluation is written and the manifest
  stands at iteration 3, the chain's waiting links may be cancelled on the user's standing word of 2026-12-02.

**The fork run is complete; its third evaluation, after 17 optimizer steps: 222 of the 247 solvable cases, against
the start's 218 (`c2_from_control`, `iteration_002`; written 2026-12-07 at 02:40:41 UTC, read 02:46 to 02:53 UTC).**
The watch on the jobs reported the chain's end at 02:45:43 UTC, and the watch on the run ended on the evaluation at
02:46:03 UTC. Read with the session's read-only scripts as the first two: the evaluation beside the run's baseline,
the pairing case by case with the start and with the second evaluation, the episodes by the stint that wrote them,
the update's report, the KL term of each step of the three updates, the stored fork rows, the union of the stored
evaluations, and the queue. Nothing was written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After one step (`iteration_000`) | After 9 steps (`iteration_001`) | After 17 steps (`iteration_002`) |
| --- | --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 217 (gained 1, lost 2) | 220 (gained 7, lost 5) | 222 (gained 12, lost 8; sign test p 0.50) |
| Solved in the strict reading | 218 | 217 | 218 | 217 |
| Solved and declared resolved; solved and handed off | 218; 0 | 216; 1 | 219; 1 | 221; 1 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 273; 57 | 272; 53 | 274; 53 |
| Declared unresolved, of the 300 | 27 | 27 | 26 | 26 (1 of them on a solved case) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 18; 12; 0 | 12; 14; 1 | 13; 12; 0 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 52 (37) | 62 (44) | 75 (56) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 50 (35) | 60 (42) | 71 (52) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 4.72 (4.41) | 4.94 (4.46) | 5.01 (4.62) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 21 (14) | 21 (14) | 22 (17) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 2 | 2 | 6 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 546 (484) | 547 (485) | 554 (492) |
| Cases the rule expert solves, of 184 | 176 | 174 | 175 | 174 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 43 | 45 | 48 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 2; 0 | 4; 2 | 3; 0 |
| Episodes with a tool error (tool errors) | 29 (44) | 35 (59) | 37 (96) | 39 (65) |
| Calls over the 300: `correct_parameters`; `inspect`; `correct_topology`; `correct_measurements` | 346; 358; 186; 145 | 366; 365; 187; 146 | 423; 372; 190; 137 | 413; 379; 196; 140 |
| Mean reward over the 300 | 0.564 | 0.551 | 0.563 | 0.571 |

- **The count is again the highest stored, and one pass does not separate it from the start's.** 210 cases are
  solved by both, 12 are gained and 8 lost (p 0.50); against the second evaluation 6 gained and 4 lost (p 0.75). The
  calls are the same as the start's in 176 of the 247 cases (in 200 of the 300), and in 170 of the 210 solved by
  both; in those 210 the episode is longer in 32 and shorter in 7, with more `undo` calls in 19 and fewer in 7, and
  209 are declared resolved where all 210 were. The three counts rise with the steps, 217, 220 and 222, and each
  stays within the five of 218 that section 13 set down beforehand as no reading of the count. Against stage B's
  adapter after the same 17 steps (208): gained 18, lost 4 (p 0.004); against stage B's best (213 after 41 steps):
  gained 15, lost 6 (p 0.08).
- **Gained 12, nine of them among the cases only a truth-built sequence repairs**; eight were a false claim at the
  start and four a hand-off. All seven gains of the second evaluation are kept, and five are new (`r0_086cbd0c49c4`,
  `r0_2546ce486b9d`, `r0_54ca6c4b445c`, `r0_ea0fd1033801`, `r0_fb40b893a044`). Five go on where the start stopped:
  `r0_7f542ba59050`, `r0_9c85ff49a8e0` and `r0_fb40b893a044` (`rx_cb_distant`) fit the line after the breaker;
  `r0_541cab424867` (`meter_on_rx`) adds the line fit after its meter correction; `r0_086cbd0c49c4` (`cb2_mixed`;
  the rule expert solves it) looks again after its line fit and takes the second breaker, where the start handed
  off. Five part from the start midway: `r0_270fcc1c6800` (`rx_cb_shared_bus`) looks again after two line fits and
  takes the breaker; `r0_2546ce486b9d` (`rx_cb_meter`; expert) looks again after the first line fit, fits the line,
  takes the breaker and corrects the meter, 3 of 3 where the start claimed with 2 and a damaged object;
  `r0_d9e94844595d` (`meter_rx2`) as after 9 steps; `r0_fad53590c254` and `r0_ea0fd1033801` (`cb2_mixed`) look again
  after the first breaker and take the second where the start fitted a line, the latter after one breaker taken
  back. `r0_c35a1e4bfa40` (`rx2_distant`; expert) stops after its two line fits, and `r0_54ca6c4b445c`
  (`meter_on_rx`) calls the same tools in the same order as the start, so with other arguments (the pairing compares
  the tools, not their arguments): 2 of 2 where the start handed off with 1.
- **Lost 8, five of them of one kind: every error repaired, and a healthy object damaged by one correction more.**
  Six end with a false claim and two are handed off; other stored evaluations solve all eight, and the number of the
  other 26 that do stands with each case. Four are the second evaluation's losses again: `r0_1949d8421390`
  (`rx_cb_meter`; truth only; 23; the same 14 calls, 2 of 3 repaired, 2 objects damaged, handed off),
  `r0_a73e92f976d4` (`rx_cb_meter`; truth only; 13; it now parts after two shared calls, 1 of 3, handed off),
  `r0_eabf11b17302` (`control_cb`; expert; 22; the line fit after the breaker damages a healthy object) and
  `r0_ee184f6d4f8c` (`rx2_distant`; truth only; 16; an `undo` and another fit after its two right fits, 1 of 2). The
  second evaluation's fifth loss, `r0_a04d7fb1791e`, is solved again. Four are new, all of them cases the rule
  expert solves and all with every error repaired: `r0_8be12b10e84e` (`control_rx`; 26, which is every other stored
  evaluation) fits a second line after the repair; `r0_b148f259473a` (`control_meter`; 17) fits a line before its
  meter correction and leaves it in effect; `r0_c2b40c5df2b0` (`control_meter`; 10) fits a line, takes it back and
  fits one again between its two meter corrections; `r0_e802f3b2ab39` (`meter_rx2`; 15) adds one line fit to the
  start's corrections. The last two were lost after one step as well and solved after 9.
- **The declarations hold, and the false claims change their make-up.** 221 of the 222 solved cases are declared
  resolved; the one handed off is `r0_02d0e946f124` a third time, now after eight calls (an `undo`, a look and two
  more line fits after its two line fits). Solved and declared, against the start: 209 in both, 9 only at the start,
  12 only now (p 0.66). The false claims are 53 over the 300 (55 at the start): 40 on the 53 cases nothing repairs
  (39) and 13 on the solvable cases (16), and 6 of those 13 are the episodes with every error repaired, where the
  claim is false only by the healthy object the last correction damaged (none at the start, 2 after 9 steps). 25
  unsolved cases are declared unresolved (27), and no episode ends at the limit of 16 actions (2 after 9 steps).
- **In the cases the rule expert solves more errors are repaired and fewer cases are solved.** 374 of their 380
  errors are repaired (370 at the start) and 174 of the 184 cases are solved (176): six end with every error
  repaired and a healthy object damaged, two with no error repaired and two with some. In the cases only a
  truth-built sequence repairs 118 of the 137 errors are repaired (113) and 48 of the 63 cases are solved (42);
  their unsolved episodes end with a false claim in 6 (13 at the start) and a hand-off in 9 (8).
- **The episodes are longer again.** 5.01 actions a case against 4.61 (4.62 against 4.40 over the solved episodes):
  119 more calls over the 300 cases than the start, of them 67 line fits (`correct_parameters` 346 to 413; 423 after
  9 steps), 26 `undo` (49 to 75), 21 `inspect` (358 to 379) and 10 `correct_topology` (186 to 196), with 5 fewer
  `correct_measurements` (145 to 140). 71 episodes hold an `undo` (48; 60 after 9 steps) and 3 have 12 or more
  actions (1). Tool errors read 65 in 39 episodes (44 in 29 at the start; 96 in 37 after 9 steps). 22 episodes
  damage a healthy object (18), 17 of them among the 247 (12).
- **By class**, against the start: `cb2_mixed` 10 (7), `rx_cb_distant` 29 (26), `meter_on_rx` 16 (14) and
  `rx_cb_shared_bus` 12 (11) are up; `control_meter` 9 (11), `control_cb` 11 (12), `control_rx` 10 (11) and
  `rx_cb_meter` 25 (26) are down; the other six classes are the same. The three `control_` classes lose four cases
  between them, each to a line fit the case did not need.
- **The card.** 291 episodes were written in the ninth stint on gr103 and 9 in the tenth on gr102, after the ninth
  preemption; both are RTX PRO 6000 Blackwell cards, the kind that wrote the start's. The pairing is card for card
  in kind, as the second evaluation's was.
- **The third rollout.** 156 of the 256 sampled episodes end repaired (148 in the second): 123 of 128 on the cases
  the start adapter repairs (125) and 33 of 128 on those it leaves (23). Of the 32 own greedy episodes 13 are
  unrepaired, and one forced step repairs 12 of them; 922 branches at 150 states give 17 better branches in 12
  cases, each of which repairs. One stint of the rollout, 57 minutes between two preemptions, ran on an H200
  (gh115); the first step of the update agrees with the sampler's record all the same (mean absolute log ratio
  0.0009).
- **The update behind it, eight optimizer steps** (the run's steps 10 to 17; report written 2026-12-07 at 00:54:06
  UTC): 561 rows, each once (73, 115, 70, 46, 63, 97, 50 and 47 a step): 511 policy rows, 24 preservation rows (6
  groups) and 26 supervised rows, which are the 17 fork rows of the third rollout (weights 0.98 to 1.77, 24.05 in
  all; 7 `correct_parameters`, 5 `correct_topology`, 4 `undo`, 1 `inspect`; every branch ends repaired, none is a
  `finish`; 7 from the beam, 5 of them at an earlier state with 7.62 of the weight) and 9 deterrence rows (of 179
  candidate branches, 170 under the probability floor of 0.05; 3 `correct_parameters`, 2 `finish`, 2 `undo`, 1
  `correct_measurements`, 1 `correct_topology`). 26 of the 32 groups carry an advantage; 617 shared steps are
  merged. The optimizer is carried from the second update. Gradient norms 0.46 to 4.95 before the bound of 1.0, 31
  of the 561 rows at the row bound. Against the sampler's record the mean absolute log ratio grows from 0.0009 to
  0.0157 over the eight steps, with 0 to 50 tokens of a step beyond the clip range and 1 token taken out by the dual
  clip, in the last step. The integrity checks are applied and pass, with no warning. 9,297 s in one stint on gr103,
  with at most 40,527 MiB of the card's 97,887 MiB in use, as in the second update (40,241 MiB). Until 2026-12-08
  this place read 84,106 MiB, twice the second update's and more than the 80 GB an H100 holds: that was the fork
  phase before the update, taken in by a reading window that slid back on the finished job (see the fifth
  evaluation's record).
- **The KL term of the three updates**, against the start adapter. First update: 0.0000 in its one step. Second:
  0.0002 to 0.0090 in seven steps and 0.156 in the eighth. Third: 0.026, 0.012, 0.022, 0.048, 0.015, 0.026, 0.015
  and 0.048, so every step lies between 0.012 and 0.048 and none stands out (largest log ratio of a token 4.20, in
  the last step). The second update's 0.156 was one step's value, as read then; the third update gives the level, a
  few times the second's quiet steps and well under the first arm's against the supervised model (0.07 to 0.58 in
  the last three steps of its second update). With `beta_kl` at 0.04 the term weighs at most about 0.002 in the loss
  at that level.
- **The clock and the chain.** Third rollout 17:59:39 to 22:09:00 UTC, over three stints (preempted on gr106 at
  19:31:28 UTC and on gh115 at 20:30:36 UTC; on gr103 from 20:33:37 UTC); update 22:09:23 to 00:54:06 UTC;
  evaluation 00:54:36 to 02:40:41 UTC, preempted at 02:25:10 UTC with 291 episodes written and finished in the tenth
  stint, on gr102 from 02:34:45 UTC. The target of 3 iterations was reached at 02:40:58 UTC and link 25774145 ended
  COMPLETED at 02:40:59 UTC: 10 stints, 9 preemptions, 25.6 card-hours, 26 h 15 min after its first start; no stint
  reached its time limit and no log holds a traceback. The four spare links, jobs 25774146, 25774147, 25774149 and
  25774150, started one after the other between 02:41:10 and 02:45:13 UTC, found the target reached and ended
  COMPLETED after 31 to 33 s each. So nothing was cancelled, and the user's standing word of 2026-12-02 on spare
  links was not needed. The manifest stands at iteration 3, and the queue holds no job of the cell since 02:45:44
  UTC.
- **The union of the stored evaluations**, now 27 (26 RL adapters and the supervised model): still 238 of the 247
  solvable cases solved by at least one, since this adapter adds no case; 237 declared resolved by at least one, and
  the same 9 solved by none. 129 are solved by every one where 130 were: `r0_8be12b10e84e` is lost here alone. Of
  the 25 solvable cases this adapter leaves, 16 are solved by at least one other evaluation and 9 by none; the rule
  expert solves 10 of the 25; 13 end with a false claim and 12 are declared unresolved.
- **What the three evaluations say.** The count: 217, 220 and 222 against 218, the last two the highest stored,
  rising with the steps, and none of them a reading of the count by the rule section 13 wrote down before the result
  (p 1.0, 0.77 and 0.50). Where the change sits: in the cases only a truth-built sequence repairs, 42, then 43, 45
  and 48 of 63, where the fork rows were expected to teach, mostly by going on after the first correction or by
  looking again; the cases the rule expert solves read 176, then 174, 175 and 174. The declarations hold in all
  three evaluations (216 of 217, 219 of 220, 221 of 222), which no earlier forked run kept through its three (the
  first arm 215 of 215, 205 of 208 and 189 of 211; the accuracy arm 211 of 212, 207 of 214 and 212 of 215): under
  the return floor no fork row taught a hand-off. The false claims stay where they were (55, then 57, 53 and 53).
  The lines that drifted in every forked run drift here too, more slowly: `undo` calls 49, 52, 62 and 75, mean
  actions 4.61, 4.72, 4.94 and 5.01, episodes with a damaged healthy object 18, 21, 21 and 22. One line names the
  cost: 0, 2, 2 and 6 episodes repair every error and then damage a healthy object. My reading, not a finding: one
  habit makes both sides, a correction more after a repair, which solves the cases the start left half repaired and
  spoils cases that were finished. After 17 steps the run is four cases ahead of its start, which one pass cannot
  confirm. Whether more steps add to it or begin to take away, as they did in stage B and in the first arm after
  their best evaluation, these three evaluations do not show.
- **The watch.** Both watches ended with exit code 4 at about 23:58 UTC on 12-06 (last reads 23:53 and 23:57 UTC),
  when the session ended, and were set again at 00:12 UTC on 12-07 on the user's word ("Restore the watcher."),
  after WSL and the SSH master were found up. With the run complete and the queue empty nothing is left to watch,
  and no watch is set. What follows the run is the user's (section 9).

**`c2-from-control 6` submitted 2026-12-07, 03:08 UTC, on the user's word.** The report of the fork run's third
evaluation closed with the question "Shall I submit `c2-from-control 6` to continue this run for three more
iterations (evaluations after 25, 33 and 41 steps)?", and the user answered "Yes, submit it". The call went through
the session's wrapper with the deployed `submit_cell.sh`, source ee7c325; nothing was redeployed and no file of the
run was changed. Between ee7c325 and this branch's tip only this README differs.

| Command | Submitted (UTC) | Jobs |
| --- | --- | --- |
| `submit_cell.sh c2-from-control 6` | 03:08:34 | `mrc-c2_from_control`: five links from iteration 3 to 6, jobs 25871622, 25871623, 25871626, 25871627 and 25871628, each after the one before, 12 hours each |

- **Before the call** the wrapper read, and would have stopped on any of them: the source at ee7c325 with no tracked
  file changed; the manifest at iteration 3, phase rollout; the evaluation of `iteration_002` written with its 300
  cases (222 of the 247 solvable); three iteration folders and none of iteration 3 or later; the adapter of
  `iteration_002` (262,373,216 bytes) and its optimizer (525,109,621 bytes); no job of the run's name in the queue,
  which held no job of the user at all. It takes no command but `c2-from-control 6`. Beside these it printed the
  settings of the deployed config, and they are section 13's: the control's adapter as the start, the draw of 16 and
  16 by `out/train_pass_control_best`, eight samples a case, a rate of 1.5e-05, eight optimizer steps an update (one
  when the optimizer is new), `beta_kl` 0.04, `forks.min_gain` 0.1, `forks.min_target_return` 0.55,
  `earlier_beam_rows` true, a state beam of 2, a tool beam of 1 and `deterrence_weight` 0.5.
- **What runs.** The run's config as it was (`rl_stage_c2_from_control.json`), from the run's own manifest: the
  adapter after 17 steps (`iteration_002`) and its optimizer, which is carried, so every update of the continuation
  has eight steps. Three more iterations, 3 to 5, with evaluations of `iteration_003`, `iteration_004` and
  `iteration_005`, after 25, 33 and 41 optimizer steps. The KL term stays against the control's adapter
  (`control_noforks/iteration_014`), the run's start and not the adapter the continuation goes on from; the link's
  first lines name it. The baseline of every evaluation stays the control's 218. An iteration draws 16 unrepaired
  and 16 repaired training cases from the same seeded order as before; the control's pass leaves 309 and 1,784 of
  them, so no case comes twice in six iterations.
- **The links.** Five, by the script's rule for three iterations at twelve hours each (11 hours of each 12-hour
  link, plus one spare). The request is the one the run's first chain made: one card, 16 CPUs, 96 GB, 12 hours,
  requeued after a preemption, with no kind of card picked among the cell's. The estimate is about 26 to 28
  card-hours: the first three iterations took 25.6, and their first update had one optimizer step where each of
  these has eight (the third update took 2.6 card-hours). By the clock an iteration took 8.2 to 9.4 hours in the
  first chain, with nine preemptions in all, so the evaluation after 25 steps may be written at about 11:30 to 12:30
  UTC if this chain is preempted about as often.
- **One thing to watch in the updates.** The third update held up to 84,106 MiB of a card of 97,887 MiB, more than
  the 80 GB an H100 holds, and whether it needed that much was not read. The request leaves the kind of card open,
  as every request of the cell does. An update of the continuation that runs on a smaller card shows which it is:
  its report names the peak, and a link that ends in an update is reported by the watch on the jobs, with the next
  link going on from the saved files. **Closed on 2026-12-08:** the 84,106 MiB was the fork phase's, read with a
  window that slid back on the finished job; the third update peaked at 40,527 MiB and every update of the run at
  40.2 to 40.6 GB, so an update fits an 80 GB card (the fifth evaluation's record).
- **What it is read for.** Whether the count goes on rising past 222 with more steps or turns down, as stage B's did
  after its best evaluation (208, 213 and 208 after 17, 41 and 65 steps) and the first arm's after its first (215,
  208 and 211), and what the episode lines do meanwhile: the solved cases declared resolved (221 of 222), the false
  claims (53), the `undo` calls (75), the mean actions (5.01), the episodes with a damaged healthy object (22) and
  those among them that repair every error first (6). One pass separates a count from the 218 only at a net gain of
  about ten to twelve cases (with eight cases lost, twenty gained), so a count within about five of 218 stays no
  reading of the count (section 13). Each evaluation is read case by case against the control's 218, against the
  run's own 222 after 17 steps and against the other stored adapters.
- **At 03:11 UTC** the first link runs on gr105, an RTX PRO 6000 Blackwell card, since 03:09:11 UTC, after 42 s in
  the queue. Its first lines name the source ee7c325, the target of 6 iterations, the run at iteration 3 in its
  rollout phase and the control's adapter as the KL reference; the fourth rollout began at 03:10:38 UTC, and no log
  of the chain holds a traceback. The four other links each wait for the link before them. The watch is set since
  03:10 UTC on the evaluation after 25 steps (`iteration_003`) and on the jobs' status.

**The fourth evaluation, after 25 optimizer steps: 224 of the 247 solvable cases, against the start's 218
(`c2_from_control`, `iteration_003`; written 2026-12-07 at 14:12:03 UTC, read 15:19 to 15:27 UTC).** No watch was
running when it was written (last bullet), so it was read after the user's sign-in, with the session's read-only
scripts as the first three: the evaluation beside the run's baseline, the pairing case by case with the start and
with the third evaluation, the update's report, the KL term of each step, the stored fork rows, the union of the
stored evaluations, the solved cases not declared resolved, and the queue. Nothing was written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After 17 steps (`iteration_002`) | After 25 steps (`iteration_003`) |
| --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 222 (gained 12, lost 8; sign test p 0.50) | 224 (gained 12, lost 6; sign test p 0.24) |
| Solved in the strict reading | 218 | 217 | 217 |
| Solved and declared resolved; solved and handed off | 218; 0 | 221; 1 | 223; 1 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 274; 53 | 272; 49 |
| Declared unresolved, of the 300 | 27 | 26 (1 of them on a solved case) | 28 (1 of them on a solved case) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 13; 12; 0 | 11; 12; 0 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 75 (56) | 91 (68) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 71 (52) | 86 (65) |
| Episodes that end with `undo` and then `finish`, of the 300 (of them solved) | 3 (1) | 18 (15) | 22 (19) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 5.01 (4.62) | 5.14 (4.74) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 22 (17) | 20 (14) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 6 | 3 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 554 (492) | 550 (489) |
| Cases the rule expert solves, of 184 | 176 | 174 | 176 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 48 | 48 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 3; 0 | 2; 0 |
| Episodes with a tool error (tool errors) | 29 (44) | 39 (65) | 42 (78) |
| Calls over the 300: `correct_parameters`; `inspect`; `correct_topology`; `correct_measurements` | 346; 358; 186; 145 | 413; 379; 196; 140 | 432; 386; 199; 135 |
| Mean reward over the 300 | 0.564 | 0.571 | 0.583 |

- **The count is again the highest stored, and one pass still does not separate it from the start's.** 212 cases are
  solved by both, 12 are gained and 6 lost (p 0.24); against the third evaluation 5 gained and 3 lost (p 0.73). The
  calls are the same as the start's in 164 of the 247 cases, and in 161 of the 212 solved by both; in those 212 the
  episode is longer in 41 and shorter in 8, with more `undo` calls in 28 and fewer in 7, and 211 are declared
  resolved where all 212 were. Against the third evaluation the calls are the same in 206 of the 247. The four
  counts rise with the steps: 217, 220, 222 and 224. The last is six above the 218, one more than the five that
  section 13 set down as no reading of the count, and a net gain of six on 18 changed cases is not the ten to twelve
  that one pass needs. Against stage B's best adapter (213 after 41 steps): gained 12, lost 1 (p 0.003); against
  stage B's last (208 after 65 steps): gained 19, lost 3 (p 0.0009).
- **Gained 12, eleven of them the third evaluation's gains again.** Eight are among the cases only a truth-built
  sequence repairs; eight were a false claim at the start and four a hand-off. The new one is `r0_8e583286604f`
  (`rx_cb_meter`; the rule expert solves it): after the breaker it looks again, fits a line, takes the fit back,
  fits again and corrects the meter, 3 of 3 where the start handed off with 2 and two damaged objects. The third
  evaluation's twelfth gain, `r0_54ca6c4b445c` (`meter_on_rx`), is lost again: its last correction is a second line
  fit where it was a meter correction, 1 of 2 with a damaged object, handed off. Of the twelve, five go on where the
  start stopped (`r0_086cbd0c49c4`, `r0_541cab424867`, `r0_7f542ba59050`, `r0_9c85ff49a8e0`, `r0_fb40b893a044`), six
  part from it midway (`r0_2546ce486b9d`, `r0_270fcc1c6800`, `r0_8e583286604f`, `r0_d9e94844595d`,
  `r0_ea0fd1033801`, `r0_fad53590c254`) and one stops earlier (`r0_c35a1e4bfa40`, after its two line fits). By
  class: three each in `cb2_mixed` and `rx_cb_distant`, two in `rx_cb_meter`, one each in `meter_on_rx`,
  `meter_rx2`, `rx2_distant` and `rx_cb_shared_bus`.
- **Lost 6: four of the third evaluation's eight again, and two new.** Four end with a false claim and two are
  handed off; other stored evaluations solve all six, and the number of the other 27 that do stands with each case.
  Lost again: `r0_a73e92f976d4` (`rx_cb_meter`; truth only; 13; 1 of 3 repaired, handed off), `r0_ee184f6d4f8c`
  (`rx2_distant`; truth only; 16; an `undo` and another fit after its two right fits, 1 of 2), `r0_b148f259473a`
  (`control_meter`; expert; 17) and `r0_c2b40c5df2b0` (`control_meter`; expert; 10): the last two begin with a line
  fit, take it back and fit a line again before or between their meter corrections, which stays, so every error is
  repaired and a healthy object is damaged. New: `r0_9f52b7579104` (`rx_cb_meter`; expert; 17) fits a line between
  the breaker and the meter correction, 2 of 3 with a damaged object, and `r0_a04d7fb1791e` (`rx2_adjacent`; expert;
  16; the second evaluation's fifth loss, solved after 17 steps) takes its second fit back after a look and fits
  again, 0 of 2, handed off. The third evaluation's other four losses are solved again: `r0_8be12b10e84e`
  (`control_rx`) and `r0_eabf11b17302` (`control_cb`) by an `undo` of the correction they did not need, directly
  before `finish`; `r0_e802f3b2ab39` (`meter_rx2`) in six calls with nothing damaged; `r0_1949d8421390`
  (`rx_cb_meter`) in 5 calls where it took 13.
- **A correction more, taken back.** 22 episodes end with an `undo` and then `finish`, and 19 of them are solved (3
  and 1 at the start; 18 and 15 after 17 steps). The `undo` calls read 91 in 86 episodes, where the start had 49
  calls in 48 episodes. Two of the third evaluation's losses come back this way (above), and the episodes with every
  error repaired and a healthy object damaged fall from 6 to 3. All three are `control_meter` cases the rule expert
  solves (`r0_007c37519b53`, `r0_b148f259473a`, `r0_c2b40c5df2b0`), where a line fit stays in effect beside the
  meter corrections; the class reads 9 of 12 (11 at the start).
- **The declarations hold, and the false claims fall.** 223 of the 224 solved cases are declared resolved; the one
  handed off is `r0_02d0e946f124` a fourth time, with the same eight calls as after 17 steps. Solved and declared,
  against the start: 211 in both, 7 only at the start, 12 only now (p 0.36); against the third evaluation 218 in
  both, 3 and 5 (p 0.73). The false claims are 49 over the 300 (55 at the start, 53 after 17 steps): 38 on the 53
  cases nothing repairs (39; 40) and 11 on the solvable cases (16; 13), 3 of those 11 being the episodes with every
  error repaired. 27 unsolved cases are declared unresolved (27; 25): 12 of the solvable (13; 12) and 15 of the 53
  (14; 13). No episode ends at the limit of 16 actions.
- **The cases the rule expert solves are back at the start's count.** 176 of the 184 are solved (176 at the start,
  174 after 17 steps) with 371 of their 380 errors repaired (370; 374): of the eight unsolved, three end with every
  error repaired and a healthy object damaged, four with no error repaired and one with some. In the cases only a
  truth-built sequence repairs 48 of the 63 are solved (42; 48) with 118 of the 137 errors repaired (113; 118);
  their unsolved episodes end with a false claim in 6 and a hand-off in 9, as after 17 steps.
- **The episodes are longer again.** 5.14 actions a case against 4.61 at the start and 5.01 after 17 steps (4.74
  against 4.40 and 4.62 over the solved episodes): 159 more calls over the 300 cases than the start, of them 86 line
  fits (`correct_parameters` 346 to 432), 42 `undo` (49 to 91), 28 `inspect` (358 to 386) and 13 `correct_topology`
  (186 to 199), with 10 fewer `correct_measurements` (145 to 135). 86 episodes hold an `undo` (48; 71 after 17
  steps) and 2 have 12 or more actions (1; 3). Tool errors read 78 in 42 episodes (44 in 29; 65 in 39). 20 episodes
  damage a healthy object (18; 22), 14 of them among the 247 (12; 17), with 30 objects in all (27 at the start).
- **By class**, against the start: `cb2_mixed` 10 (7), `rx_cb_distant` 29 (26), `meter_on_rx` 15 (14), `meter_rx2`
  18 (17) and `rx_cb_shared_bus` 12 (11) are up; `control_meter` 9 (11) and `rx2_adjacent` 21 (22) are down; the
  other seven classes are the same. Among them are `control_cb` (12), `control_rx` (11) and `rx_cb_meter` (26),
  which had each lost a case after 17 steps.
- **The card.** All 300 episodes were written in one stint on gr105, an RTX PRO 6000 Blackwell card, the kind that
  wrote the start's; the link had no preemption.
- **The fourth rollout**, from the adapter after 17 steps. 127 of the 256 sampled episodes end repaired (156 in the
  third, 148 in the second): 97 of 128 on the cases the start adapter repairs (123; 125) and 30 of 128 on those it
  leaves (33; 23). Five of the 16 cases of the repaired pool have every sample repaired (12 in the third), and 31 of
  the 32 groups carry an advantage (26). The sampled episodes are longer, 6.16 actions against 5.16, and more of
  them go wrong: 72 damage a healthy object (28), 80 end with a false claim (65) and 48 are handed off (34), with
  141 tool errors (96); the mean reward is 0.162 (0.369). The two rollouts draw different cases, 16 and 16 from the
  seeded order, and 10 of this draw's 32 cases are `rx_cb_distant`, 6 `rx_cb_meter` and 5 `rx2_adjacent`; how much
  of the difference is the draw and how much the adapter was not read. Of the 32 own greedy episodes 13 are
  unrepaired, and one forced step repairs 11 of them; 1,020 branches at 166 states give 12 better branches in 11
  cases, each of which repairs.
- **The update behind it, eight optimizer steps** (the run's steps 18 to 25; report written 2026-12-07 at 12:34:31
  UTC): 866 rows, each once (97, 121, 118, 95, 125, 167, 68 and 75 a step): 836 policy rows, 4 preservation rows (1
  group) and 26 supervised rows, which are the 12 fork rows of the fourth rollout (weights 1.07 to 1.75, 17.6 in
  all; 5 `undo`, 4 `correct_parameters`, 2 `correct_topology`, 1 `inspect`; every branch ends repaired, none is a
  `finish`; 2 from the beam, 1 of them at an earlier state with 1.1 of the weight) and 14 deterrence rows (of 212
  candidate branches, 196 of them under the probability floor of 0.05; 3 `correct_parameters`, 3 `correct_topology`,
  3 `finish`, 2 `correct_measurements`, 2 `undo`, 1 `inspect`). The rows are half as many again as the third
  update's 561 because the sampled episodes are longer and less alike: 1,550 steps of 249 trajectories with 710
  shared steps merged, against 1,152 steps of 214 with 617 merged. The optimizer is carried from the third update
  (17 steps before, 25 after). Gradient norms 1.14 to 4.21 before the bound of 1.0, 33 of the 866 rows at the row
  bound; one row of the first step has a gradient norm of 1,313 before its bound, where 38 is the largest of the
  other steps. Against the sampler's record the mean absolute log ratio reads 0.0034 in the first step and 0.006 to
  0.016 after it, with 13 to 87 tokens of a step beyond the clip range and none taken out by the dual clip. The
  integrity checks are applied and pass, with no warning. 15,262 s in one stint on gr105 (9,297 s for the third),
  with at most 40,647 MiB of the card's 97,887 MiB in use (40,527 MiB in the third), so the peak does not follow the
  number of rows. Until 2026-12-08 this place read 84,594 MiB and left open whether an update fits the 80 GB of an
  H100: that figure was the fork phase's (see the fifth evaluation's record), and an update does fit.
- **The KL term**, against the control's adapter: 0.116, 0.104, 0.111, 0.235, 0.495, 0.461, 0.164 and 0.079 over the
  eight steps, where the third update's read 0.012 to 0.048 and the second's stayed under 0.01 in seven steps: two
  to ten times the third's level, and already 0.10 to 0.12 in the first three steps, before most of this update's
  change. Each step's value is taken on that step's rows, and the rows of this rollout differ from the third's
  (above), so the rise is the adapter's distance and the draw together, and the report does not part them. It is the
  level the first arm's term had against the supervised model in the last three steps of its second update (0.07 to
  0.58). With `beta_kl` at 0.04 the term weighs at most about 0.02 in the loss. The largest log ratio of a token
  against the sampler's record: 0.58 to 3.94 by step.
- **The clock and the chain.** Link 25871622 ran from 03:09:11 to 15:09:36 UTC on gr105 in one stint, without a
  preemption, and ended at its time limit of 12 hours. Fourth rollout 03:10:38 to 08:07:04 UTC (the 32 sample groups
  by 04:55, the forks of the 32 cases from 05:02 to 08:06); update 08:07:32 to 12:34:31 UTC; evaluation 12:34:59 to
  14:12:03 UTC; fifth rollout from 14:12:30 UTC. So the iteration took 11 hours of the card, where the estimate
  before the submission counted on about nine for each: the update over 866 rows took 4.2 hours where the third took
  2.6. Link 25871623 started at 15:09:41 UTC on gr105 and went on with the fifth rollout at 15:11:00 UTC from the
  sample groups already written (13 of 32 at 15:19 UTC). The three other links wait. If the next two iterations take
  as long, the continuation comes to about 33 card-hours, within the five links' 60, with the evaluation after 33
  steps at about 23:30 to 01:30 UTC and the one after 41 steps at about 08:30 to 12:30 UTC on 12-08; preemptions
  move both.
- **The union of the stored evaluations**, now 28 (27 RL adapters and the supervised model): still 238 of the 247
  solvable cases solved by at least one, since this adapter adds no case; 237 declared resolved by at least one, the
  same 9 solved by none, and 129 solved by every one. Of the 23 solvable cases this adapter leaves, 14 are solved by
  at least one other evaluation and 9 by none; the rule expert solves 8 of the 23; 11 end with a false claim and 12
  are declared unresolved; 3 have every error repaired and a damaged healthy object, 11 have errors left and a
  damaged object, and 9 errors left with nothing damaged.
- **What the four evaluations say.** The count: 217, 220, 222 and 224 against 218, from the second on each the
  highest stored when it was read, and none of them a reading of the count in one pass (p 1.0, 0.77, 0.50 and 0.24).
  After 25 steps the run is six cases ahead of its start. Of the two lines section 13 named beforehand for what more
  steps keep or cost, the declarations hold (223 of 224) and the episodes with every error repaired and a healthy
  object damaged read 0, 2, 2, 6 and now 3. The false claims read 55, 57, 53, 53 and 49, the lowest of the run. The
  lines that drift go on: `undo` calls 49, 52, 62, 75 and 91, mean actions 4.61, 4.72, 4.94, 5.01 and 5.14; the
  episodes with a damaged healthy object read 18, 21, 21, 22 and 20. My reading, not a finding: the habit of one
  correction more after a repair is still there, and part of it now ends in an `undo` that takes the correction
  back, which costs two calls and keeps the case; the `control_meter` cases are where it still spoils a finished
  repair. Two things the update's report shows and the evaluation does not: the sampled episodes of the fourth
  rollout were clearly worse than the third's, and the KL term stands several times higher; either can be the draw.
  Stage B's count turned down after its best evaluation and the first arm's after its first; whether this run's does
  is what the evaluations after 33 and 41 steps are for.
- **The watch.** The SSH master that had been open since about 00:11 UTC ended by itself at about 12:04 UTC (the
  last good read of the jobs at 12:02:27 UTC; the WSL VM went down at 12:05:25 UTC; the computer neither slept nor
  restarted), and both watches ended with exit code 3 at 12:07:27 UTC, so the evaluation was written at 14:12:03 UTC
  with no watch on it. The loss was reported at about 12:15 UTC, with the estimate of the evaluation's time
  corrected (it had been 11:30 to 12:30 UTC) and a sign-in asked for; a local waiter for the sign-in was set at
  12:09 UTC. The user signed in at about 15:18 UTC ("Done, signed in"), and the master answered at 15:18:52 UTC.
  Both watches are set again since 15:20 UTC, on the jobs' status and on the evaluation after 33 steps
  (`iteration_004`). A master has now ended near its twelfth hour twice, so another sign-in will probably be needed
  from about 03:00 UTC on 12-08, before the evaluation after 41 steps.

**The fifth evaluation, after 33 optimizer steps: 216 of the 247 solvable cases, against the start's 218 and the
fourth evaluation's 224 (`c2_from_control`, `iteration_004`; written 2026-12-08 at 02:36:25 UTC, read 02:39 to 02:51
UTC).** The waiter on it ended at 02:38:09 UTC, and it was read with the session's read-only scripts as the four
before it: the evaluation beside the run's baseline, the pairing case by case with the start and with the third and
fourth evaluations, the episodes by the stint that wrote them, the update's report, the KL term of each step, the
stored fork rows, the union of the stored evaluations, the solved cases not declared resolved, the card's samples
inside each update's window, and the queue. Nothing was written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After 25 steps (`iteration_003`) | After 33 steps (`iteration_004`) |
| --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 224 (gained 12, lost 6; sign test p 0.24) | 216 (gained 11, lost 13; sign test p 0.84) |
| Solved in the strict reading | 218 | 217 | 208 |
| Solved and declared resolved; solved and handed off | 218; 0 | 223; 1 | 215; 1 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 272; 49 | 270; 55 |
| Declared unresolved, of the 300 | 27 | 28 (1 of them on a solved case) | 30 (1 of them on a solved case) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 11; 12; 0 | 15; 16; 0 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 91 (68) | 109 (79) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 86 (65) | 102 (74) |
| Episodes that end with `undo` and then `finish`, of the 300 (of them solved) | 3 (1) | 22 (19) | 27 (19) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 5.14 (4.74) | 5.29 (4.79) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 20 (14) | 25 (20) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 3 | 6 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 550 (489) | 542 (482) |
| Cases the rule expert solves, of 184 | 176 | 176 | 170 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 48 | 46 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 2; 0 | 3; 0 |
| Episodes with a tool error (tool errors) | 29 (44) | 42 (78) | 44 (91) |
| Calls over the 300: `correct_parameters`; `inspect`; `correct_topology`; `correct_measurements` | 346; 358; 186; 145 | 432; 386; 199; 135 | 461; 385; 195; 138 |
| Mean reward over the 300 | 0.564 | 0.583 | 0.542 |
| The cards that wrote the 300 episodes | RTX PRO 6000 Blackwell (gr102) | RTX PRO 6000 Blackwell (gr105) | H200 (gh109) |

- **The count turned down, and one pass does not say how far.** 205 cases are solved by both the start and this
  adapter, 11 are gained and 13 lost (p 0.84): against the start the count is two under it, inside the five that
  section 13 set down as no reading of the count. Against the fourth evaluation 215 are solved by both, 1 is gained
  and 9 are lost (p 0.02); against the third 212, 4 and 10 (p 0.18). The p of 0.02 is the first under 0.05 among the
  many pairings read in this run, and it lies between two evaluations written on different kinds of card (below), so
  it is not a finding by itself. The calls are the same as the start's in 154 of the 247 cases, and in 151 of the
  205 solved by both; in those 205 the episode is longer in 46 and shorter in 6, with more `undo` calls in 30 and
  fewer in 5, and 204 are declared resolved where all 205 were. Against the fourth evaluation the calls are the same
  in 202 of the 247. The five counts: 217, 220, 222, 224 and 216. Against stage B's best adapter (213 after 41
  steps): gained 12, lost 9 (p 0.66); against stage B's last (208 after 65 steps): gained 15, lost 7 (p 0.13).
- **Gained 11: ten of the fourth evaluation's twelve, and one that comes back.** Eight are among the cases only a
  truth-built sequence repairs; seven were a false claim at the start and four a hand-off. `r0_54ca6c4b445c`
  (`meter_on_rx`; truth only), gained after 17 steps and lost after 25, is solved again with the call names of the
  start's episode and a meter correction as its last, 2 of 2. Two of the fourth evaluation's gains are lost again:
  `r0_2546ce486b9d` (`rx_cb_meter`; expert) fits a line where it corrected the breaker, 2 of 3 with a damaged object
  and a resolved claim, and `r0_270fcc1c6800` (`rx_cb_shared_bus`; truth only) fits six lines in a row after its
  `undo`, where it had looked, fitted once and corrected the breaker: 1 of 2, handed off after ten calls. Of the
  eleven, five go on where the start stopped (`r0_086cbd0c49c4`, `r0_541cab424867`, `r0_7f542ba59050`,
  `r0_9c85ff49a8e0`, `r0_fb40b893a044`), four part from it midway (`r0_8e583286604f`, `r0_d9e94844595d`,
  `r0_ea0fd1033801`, `r0_fad53590c254`), one stops earlier (`r0_c35a1e4bfa40`) and one has the same call names
  (`r0_54ca6c4b445c`). By class: three each in `cb2_mixed` and `rx_cb_distant`, two in `meter_on_rx`, one each in
  `meter_rx2`, `rx2_distant` and `rx_cb_meter`.
- **Lost 13: the fourth evaluation's six again, and seven new.** Nine end with a resolved claim and four are handed
  off; nine are cases the rule expert solves. Other stored evaluations solve all thirteen, and the number of the
  other 28 that do stands with each case. Lost after 25 steps and still: `r0_9f52b7579104` (`rx_cb_meter`; expert;
  17), `r0_a04d7fb1791e` (`rx2_adjacent`; expert; 16), `r0_a73e92f976d4` (`rx_cb_meter`; truth only; 13),
  `r0_b148f259473a` (`control_meter`; expert; 17), `r0_c2b40c5df2b0` (`control_meter`; expert; 10) and
  `r0_ee184f6d4f8c` (`rx2_distant`; truth only; 16). New, and five of the seven are solved by at least 25 of the
  other 28: `r0_8deee51089f0` (`control_meter`; expert; all 28) takes its meter correction back, makes it again and
  then fits a line, which stays: the one error repaired, line 11 damaged, resolved declared. `r0_37ff7e1aa3c5`
  (`control_meter`; expert; 26) fits a line where the start made its second meter correction: 2 of 2 with a damaged
  object. `r0_eabf11b17302` (`control_cb`; expert; 23) took its line fit back directly before `finish` after 25
  steps and now fits again after the `undo`: the breaker repaired, an object damaged. `r0_ca814be57a8b`
  (`rx2_distant`; truth only; 26) takes nine calls where the start took six: both line errors repaired and an object
  damaged. `r0_3448b63924ab` (`rx_cb_distant`; expert; 25) takes the breaker correction back and fits two lines, 1
  of 2 with a damaged object. `r0_a17c1281ddca` (`rx2_adjacent`; expert; 25) takes its first fit back and fits
  twice, 0 of 2, handed off. `r0_7b9e211f46d8` (`rx2_adjacent`; truth only; 22) takes ten calls where the start took
  three: 1 of 2 with four damaged objects, handed off.
- **The correction more now stays more often.** 27 episodes end with an `undo` and then `finish`, and 19 of them are
  solved (22 and 19 after 25 steps; 3 and 1 at the start): as many solved as before, and 8 unsolved against 3 then.
  The `undo` calls read 109 in 102 episodes (91 in 86; 49 in 48 at the start). The episodes with every error
  repaired and a healthy object damaged are 6, the third evaluation's count again: four `control_meter` cases
  (`r0_37ff7e1aa3c5`, `r0_8deee51089f0`, `r0_b148f259473a`, `r0_c2b40c5df2b0`), `r0_eabf11b17302` (`control_cb`) and
  `r0_ca814be57a8b` (`rx2_distant`). All six are among the 13 lost, all six end with a resolved claim, and five are
  cases the rule expert solves; in the four `control_meter` cases and the `control_cb` case a line fit stays in
  effect in a case that has no line error. `control_meter` reads 7 of 12 (11 at the start, 9 after 25 steps). The
  fourth evaluation's third such case, `r0_007c37519b53`, is now handed off with 1 of 3 repaired.
- **The declarations hold, and the false claims are back at the start's count.** 215 of the 216 solved cases are
  declared resolved; the one handed off is `r0_02d0e946f124` a fifth time, with the same eight calls. Solved and
  declared, against the start: 204 in both, 14 only at the start, 11 only now (p 0.69); against the fourth
  evaluation 214 in both, 9 and 1 (p 0.02). The false claims are 55 over the 300 (55 at the start, 49 after 25
  steps): 40 on the 53 cases nothing repairs (39; 38) and 15 on the solvable cases (16; 11), 6 of those 15 being the
  episodes with every error repaired. 29 unsolved cases are declared unresolved (27; 27): of the solvable cases 16
  (13; 12), of the 53 others 13 (14; 15). No episode ends at the limit of 16 actions.
- **The cases the rule expert solves fall by six.** 170 of the 184 are solved (176 at the start and after 25 steps,
  174 after 17) with 365 of their 380 errors repaired (370; 371): three gained and nine lost against the start. Of
  the 14 unsolved, five end with every error repaired and a healthy object damaged, five with no error repaired and
  four with some; eight end with a resolved claim and six are handed off. In the cases only a truth-built sequence
  repairs 46 of the 63 are solved (42; 48) with 117 of the 137 errors repaired (113; 118): eight gained and four
  lost against the start; their 17 unsolved episodes end with a false claim in 7 and a hand-off in 10.
- **The episodes are longer again.** 5.29 actions a case against 4.61 at the start and 5.14 after 25 steps (4.79
  against 4.40 and 4.74 over the solved episodes): 204 more calls over the 300 cases than the start, of them 115
  line fits (`correct_parameters` 346 to 461), 60 `undo` (49 to 109), 27 `inspect` (358 to 385) and 9
  `correct_topology` (186 to 195), with 7 fewer `correct_measurements` (145 to 138). 102 episodes hold an `undo`
  (48; 86 after 25 steps) and 3 have 12 or more actions (1; 2). Tool errors read 91 in 44 episodes (44 in 29; 78 in
  42). 25 episodes damage a healthy object (18; 20), 20 of them among the 247 (12; 14), with 36 objects in all (27;
  30): 16 lines, 7 line ends, 4 line statuses, 5 meters and 4 objects of the operator's model. The `undo` calls, the
  mean actions and the damaged episodes are each the highest of the run.
- **By class**, against the start: `cb2_mixed` 10 (7), `rx_cb_distant` 28 (26), `meter_on_rx` 16 (14) and
  `meter_rx2` 18 (17) are up; `control_meter` 7 (11), `rx2_adjacent` 19 (22), `control_cb` 11 (12), `rx2_distant` 20
  (21) and `rx_cb_meter` 25 (26) are down; the other five classes are the same. Against the fourth evaluation only
  `meter_on_rx` is up (16 against 15), and seven classes are down: `control_meter` (7 against 9), `rx2_adjacent` (19
  against 21), and by one case each `control_cb`, `rx2_distant`, `rx_cb_distant`, `rx_cb_meter` and
  `rx_cb_shared_bus`.
- **The card: an H200, for the first time in a whole evaluation of this run.** Link 25871623 was preempted twice in
  the fifth rollout and came back at 20:03:28 UTC on gh109, an H200 (143,771 MiB by the log's card line); the update
  and all 300 evaluation episodes ran there (episodes written 01:26:07 to 02:36:02 UTC, 1.17 hours where the
  Blackwell cards took 1.5 to 1.8). The start's 300 episodes and the evaluations after 9, 17 and 25 steps were
  written on RTX PRO 6000 Blackwell cards, and the first evaluation had 115 episodes on an H100. So this pairing is
  not card for card in kind, and greedy decoding can differ in a few episodes between card types. Three things the
  stored files say about how much. First, the update's first step ran on the H200 over tokens the Blackwell card
  gr105 had sampled: the recomputed log-probabilities lie 0.0043 from the sampled ones on average and 0.029 on the
  469 decision tokens, with 12 of 3,197 tokens beyond the clip range, where the fourth update, sampled and trained
  on that one Blackwell card, read 0.0034, 0.031 and 13 of 2,788. So the H200 does not read these prompts further
  from the sampling card than that card does itself. Second, in the first evaluation the calls differed from the
  start's in 8.7% of the H100's episodes and in 11.4% of the Blackwell cards'. Third, an evaluation's episode files
  keep no probabilities (token counts and seconds a step), so how close the choice was at the steps where a lost
  case parts from its solved episode cannot be read. None of the three excludes that some of the nine cases lost
  against the fourth evaluation are the card's. The request names no kind of card, as every request of the cell, so
  which card writes the evaluation after 41 steps is open.
- **The fifth rollout**, from the adapter after 25 steps; its 32 sample groups were all written on gr105, the
  Blackwell card. 142 of the 256 sampled episodes end repaired (127 in the fourth, 156 in the third): 107 of 128 on
  the cases the start adapter repairs (97; 123) and 35 of 128 on those it leaves (30; 33). Six of the 16 cases of
  the repaired pool have every sample repaired (5; 12), and 31 of the 32 groups carry an advantage. The sampled
  episodes are longer again, 6.82 actions against 6.16 and 5.16: 63 damage a healthy object (72; 28), 55 end with a
  false claim (80; 65) and 60 are handed off (48; 34), with 161 tool errors (141; 96) and 2 episodes at the limit of
  16 actions; the mean reward is 0.261 (0.162; 0.369). The draw holds 9 `rx_cb_meter` cases, 5 `meter_rx2`, 4 each
  of `rx2_adjacent` and `rx_cb_shared_bus`, 2 each of `control_cb`, `control_meter`, `rx_cb_distant` and
  `rx_cb_same_line`, and 1 each of `meter_on_rx` and `rx2_distant`; how much of the difference between rollouts is
  the draw and how much the adapter was not read. Of the 32 own greedy episodes 11 are unrepaired, and one forced
  step repairs 10 of them; 1,210 branches at 202 states give 13 better branches in 11 cases, 12 of which repair an
  unrepaired case.
- **The update behind it, eight optimizer steps** (the run's steps 26 to 33; report written 2026-12-08 at 01:24:04
  UTC): 1,133 rows, each once (140, 134, 182, 122, 141, 140, 174 and 100 a step): 1,093 policy rows, 3 preservation
  rows (1 group) and 37 supervised rows, which are the 13 fork rows of the fifth rollout (weights 0.11 to 1.75,
  16.55 in all; 5 `undo`, 3 `correct_parameters`, 3 `correct_topology`, 1 `correct_measurements`, 1 `finish`; every
  branch ends repaired; 2 from the beam, 1 of them at an earlier state with 1.59 of the weight) and 24 deterrence
  rows (of 265 candidate branches, 240 of them under the probability floor of 0.05; 9 `undo`, 4
  `correct_parameters`, 4 `correct_topology`, 4 `finish`, 3 `correct_measurements`). The `finish` row is the run's
  first: a resolved claim whose branch ends repaired, with a gain and a weight of 0.5, which is what the reward
  takes for a repaired case that is not declared resolved; it is the kind of `finish` row section 13 allowed for.
  The rows are a third more than the fourth update's 866: 1,724 steps of 249 trajectories with 628 shared steps
  merged, against 1,550 steps of 249 with 710 merged. The preservation rows come from the groups whose eight samples
  are all alike, and they read 34, 24, 4 and 3 over the last four updates (9, 6, 1 and 1 groups of 32). The
  optimizer is carried from the fourth update (25 steps before, 33 after). Gradient norms 1.53 to 3.85 before the
  bound of 1.0, 35 of the 1,133 rows at the row bound; the largest gradient norm of a row before its bound is 206,
  in the first step (1,313 in the fourth update). Against the sampler's record the mean absolute log ratio reads
  0.0043 in the first step and 0.005 to 0.014 after it, with 12 to 89 tokens of a step beyond the clip range and
  none taken out by the dual clip. The integrity checks are applied and pass, with no warning. 15,528 s in one stint
  on gh109, 13.7 s a row where the fourth update took 17.6 s a row on a Blackwell card, with at most 40,567 MiB of
  the card's memory in use (next bullet).
- **A correction of the records before this one: an update's card memory.** The reader took the samples between the
  rollout summary and the update report by counting back from the last sample with the clock's time. That is right
  while the job runs; read after the job's end, the window slides back by the time since the end and takes in the
  last minutes of the fork phase, where two workers hold about 84 GB and one alone 42 GB. Read again on 2026-12-08
  with the files' own times: 40,241 MiB in the second update (written as 42,397), 40,527 MiB in the third (written
  as 84,106), 40,647 MiB in the fourth (written as 84,594) and 40,567 MiB in the fifth, with no sample above 50,000
  MiB inside any of the four windows. So an update takes about 40.5 GB whatever its rows (467, 561, 866 and 1,133)
  and on either kind of card, it fits the 80 GB of an H100, and the thing the continuation's record set down to
  watch is closed. The three records and that note are corrected where they stand, each with its date, and the
  reader now takes the window from the files' times.
- **The KL term**, against the control's adapter: 0.193, 0.152, 0.160, 0.194, 0.109, 0.166, 0.193 and 0.134 over the
  eight steps, so every step lies between 0.11 and 0.19. The fourth update's ran from 0.08 to 0.50 with two steps
  near 0.5 and a median of 0.14 (0.16 here), and the third's from 0.012 to 0.048: the fourth update's level stays,
  without its peaks, on the rows of another draw. With `beta_kl` at 0.04 the term weighs under 0.01 in the loss. The
  largest log ratio of a token against the sampler's record: 0.43 to 1.39 by step (0.58 to 3.94 in the fourth).
- **The clock and the chain.** Link 25871623 started at 15:09:41 UTC on gr105, was preempted at 19:10:55 UTC after 4
  h 01 min, ran on gr102 (another Blackwell card) from 19:13:47 to 19:59:27 UTC, was preempted again, and runs on
  gh109 since 20:03:28 UTC. Fifth rollout 14:12:30 to 20:51:52 UTC (the 32 sample groups 14:21 to 16:31, the forks
  of the 32 cases 16:25 to 20:51, going on from the saved files after the link change and each preemption): 6.5
  card-hours where the fourth took 5.0. Update 20:52:18 to 01:24:04 UTC, 4.5 hours; evaluation 01:24:28 to 02:36:25
  UTC, 1.2 hours; sixth rollout from 02:36:48 UTC, with 5 of its 32 sample groups written by 02:48 UTC. So the
  iteration took 12.2 card-hours, and the continuation 23.6 by 02:51 UTC (12.0 in the first link, 11.6 in the
  second). A requeued link's limit of 12 hours counts from its last start, so link 25871623 ends at about 08:03 UTC
  and link 25871626 goes on from the saved files; 25871627 and 25871628 wait behind it. If the last iteration takes
  about as long, the evaluation after 41 steps is written at about 13:00 to 15:00 UTC on 12-08, and the continuation
  comes to about 35 card-hours of the five links' 60; preemptions move both.
- **The union of the stored evaluations**, now 29 (28 RL adapters and the supervised model): still 238 of the 247
  solvable cases solved by at least one, since this adapter adds no case; 237 declared resolved by at least one, the
  same 9 solved by none, and 128 solved by every one (129 before: `r0_8deee51089f0`, which the other 28 all solve,
  is lost here). Of the 31 solvable cases this adapter leaves, 22 are solved by at least one other evaluation and 9
  by none; the rule expert solves 14 of the 31; 15 end with a false claim and 16 are declared unresolved; 6 have
  every error repaired and a damaged healthy object, 14 have errors left and a damaged object, and 11 errors left
  with nothing damaged.
- **What the five evaluations say.** The count: 217, 220, 222, 224 and 216 against 218. It rose through four
  evaluations and fell under its start in the fifth, and none of the five is a reading of the count against the 218
  in one pass (p 1.0, 0.77, 0.50, 0.24 and 0.84). The fall from 224 to 216 is 9 cases lost for 1 gained, between two
  evaluations written on different kinds of card. Of the two lines section 13 named beforehand for what more steps
  keep or cost, the declarations hold (215 of 216) and the episodes with every error repaired and a healthy object
  damaged read 0, 2, 2, 6, 3 and now 6. The false claims read 55, 57, 53, 53, 49 and 55. The lines that drift go on
  without a break: `undo` calls 49, 52, 62, 75, 91 and 109; mean actions 4.61, 4.72, 4.94, 5.01, 5.14 and 5.29; line
  fits 346 at the start, 432 after 25 steps and 461 now; the episodes with a damaged healthy object 18, 21, 21, 22,
  20 and 25. The two groups of cases part: those only a truth-built sequence repairs read 42, 43, 45, 48, 48 and 46
  of 63, and those the rule expert solves 176, 174, 175, 174, 176 and 170 of 184. My reading, not a finding: the run
  taught the policy to try one correction more. That repairs cases the start left (the truth-only cases,
  `cb2_mixed`, `rx_cb_distant`), and it now also spoils cases the start finished in two or three calls, where a line
  fit is added to a case with no line error and resolved is declared; up to 25 steps the first outweighed the
  second, and after 33 steps it does not. That is the order of events in stage B and in the first arm, whose counts
  turned down after their best evaluation, and it fits what the sampled rollouts showed before this evaluation, both
  sampled on a Blackwell card: 6.16 and 6.82 actions an episode and 72 and 63 damaged episodes of 256 in the fourth
  and fifth, against 5.16 and 28 in the third. The card is the other reading, and one pass does not exclude it for
  some of the nine. The evaluation after 41 steps is the second look: a count near 216 or under it, on whatever
  card, makes the turn the adapter's, and a count back near 224 leaves the 216 as this pass's. Either way the
  adapter after 25 steps (`iteration_003`, 224 of 247) is the best stored one, and it stays in the run's folder.
- **The watch.** The waiter on this evaluation ended at 02:38:09 UTC with the evaluation's totals. The waiter on the
  evaluation after 41 steps (`iteration_005`) is set since 02:38 UTC, and the watch on the jobs' status, kept to the
  cell's `mrc-` jobs since other sessions queue jobs of their own, runs since 16:05 UTC on 12-07. The SSH master is
  the one of the user's sign-in at 15:18 UTC on 12-07: it answered at 02:50 UTC, eleven and a half hours on, and the
  two before it ended by themselves near their twelfth hour, so the watches will probably stop before the evaluation
  after 41 steps and need another sign-in; the jobs do not depend on it. Under the standing word of 2026-12-02 the
  waiting links may be cancelled once the run stands at its target with the last evaluation written; they also end
  by themselves.

**The sixth and last evaluation, after 41 optimizer steps: 218 of the 247 solvable cases, the count of the start
(`c2_from_control`, `iteration_005`; written 2026-12-08 at 17:21:20 UTC, read 2026-12-12 from 17:48 UTC).** The
session's waiter on it and its watch on the jobs had ended before it was written, so it was read four days later,
when the user asked for a review of the experiments run since then, with the read-only scripts of the five before
it: the evaluation beside the run's baseline, the pairing case by case with the start and with the fourth and fifth
evaluations, the episodes by the stint that wrote them, the update's report, the KL term of each step, the stored
fork rows, the union of the stored evaluations, the solved cases not declared resolved, and the queue. Nothing was
written on the cluster.

| | The start (`control_noforks`, `iteration_014`) | After 25 steps (`iteration_003`) | After 33 steps (`iteration_004`) | After 41 steps (`iteration_005`) |
| --- | --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 224 (gained 12, lost 6; sign test p 0.24) | 216 (gained 11, lost 13; sign test p 0.84) | 218 (gained 11, lost 11; sign test p 1.00) |
| Solved in the strict reading | 218 | 217 | 208 | 211 |
| Solved and declared resolved; solved and handed off | 218; 0 | 223; 1 | 215; 1 | 216; 2 |
| Declared resolved, of the 300; of them false claims | 273; 55 | 272; 49 | 270; 55 | 269; 53 |
| Declared unresolved, of the 300 | 27 | 28 (1 of them on a solved case) | 30 (1 of them on a solved case) | 30 (2 of them on solved cases) |
| Unsolved, of the 247: declared resolved; declared unresolved; out of actions | 16; 13; 0 | 11; 12; 0 | 15; 16; 0 | 13; 15; 1 |
| `undo` calls over the 300 (over the 247) | 49 (36) | 91 (68) | 109 (79) | 129 (97) |
| Episodes with an `undo`, of the 300 (of the 247) | 48 (35) | 86 (65) | 102 (74) | 120 (90) |
| Episodes that end with `undo` and then `finish`, of the 300 (of them solved) | 3 (1) | 22 (19) | 27 (19) | 25 (19) |
| Mean actions over the 300 (over the solved episodes) | 4.61 (4.40) | 5.14 (4.74) | 5.29 (4.79) | 5.47 (5.01) |
| Episodes with a damaged healthy object, of all 300 (of the 247) | 18 (12) | 20 (14) | 25 (20) | 21 (16) |
| Every error repaired and a healthy object damaged, of all 300 | 0 | 3 | 6 | 5 |
| Errors repaired, of the 643 (of the 517 in the solvable cases) | 545 (483) | 550 (489) | 542 (482) | 544 (485) |
| Cases the rule expert solves, of 184 | 176 | 176 | 170 | 173 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 48 | 46 | 45 |
| Episodes of 12 or more actions; out of actions | 1; 0 | 2; 0 | 3; 0 | 4; 1 |
| Episodes with a tool error (tool errors) | 29 (44) | 42 (78) | 44 (91) | 39 (87) |
| Calls over the 300: `correct_parameters`; `inspect`; `correct_topology`; `correct_measurements` | 346; 358; 186; 145 | 432; 386; 199; 135 | 461; 385; 195; 138 | 491; 393; 192; 137 |
| Mean reward over the 300 | 0.564 | 0.583 | 0.542 | 0.550 |
| The cards that wrote the 300 episodes | RTX PRO 6000 Blackwell (gr102) | RTX PRO 6000 Blackwell (gr105) | H200 (gh109) | RTX PRO 6000 Blackwell 252 (gr105 24, gr106 228), A100 48 (ga009) |

- **The count is the start's, with other cases.** 207 cases are solved by both the start and this adapter, 11 are
  gained and 11 lost (p 1.0). Against the fourth evaluation 212 are solved by both, 6 are gained and 12 lost (p
  0.24); against the fifth 209, 9 and 7 (p 0.80). The calls are the same as the start's in 138 of the 247 cases, and
  in 135 of the 207 solved by both; in those 207 the episode is longer in 63 and shorter in 7, with more `undo`
  calls in 44 and fewer in 4, and 205 are declared resolved where all 207 were. Against the fifth evaluation the
  calls are the same in 198 of the 247, against the fourth in 181. The six counts: 217, 220, 222, 224, 216 and 218.
- **Gained 11: eight of the fifth evaluation's eleven, and three new.** Six are among the cases only a truth-built
  sequence repairs; five were a false claim at the start and six a hand-off. The eight: `r0_086cbd0c49c4`,
  `r0_541cab424867`, `r0_54ca6c4b445c`, `r0_7f542ba59050`, `r0_8e583286604f`, `r0_9c85ff49a8e0`, `r0_c35a1e4bfa40`
  and `r0_fad53590c254`. New: `r0_1b950eb7a106` (`rx_cb_shared_bus`; truth only) stops after the breaker correction
  and one line fit, four calls where the start took eight and handed off with three damaged objects;
  `r0_da130a141d41` (`rx_cb_shared_bus`; expert) takes its second line fit back, fits again, corrects the breaker,
  looks and fits once more, nine calls where the start took six and claimed resolved with 1 of 2 repaired;
  `r0_e4795a2919c4` (`rx2_adjacent`; expert) takes its first fit back and fits twice, six calls where the start took
  eight and handed off. The fifth evaluation's `r0_d9e94844595d`, `r0_ea0fd1033801` and `r0_fb40b893a044` are lost
  again. By class: two each in `cb2_mixed`, `meter_on_rx`, `rx_cb_distant` and `rx_cb_shared_bus`, one each in
  `rx2_adjacent`, `rx2_distant` and `rx_cb_meter`.
- **Lost 11: seven that the fifth evaluation lost, and four new.** Six end with a resolved claim and five are handed
  off; eight are cases the rule expert solves. Again: `r0_8deee51089f0` (`control_meter`) repeats its episode of the
  fifth evaluation, the meter correction taken back and made again and then a line fit that stays; `r0_c2b40c5df2b0`
  (`control_meter`) now begins with a line fit, takes it back and fits again between its two meter corrections: 2 of
  2 repaired and a healthy object damaged; `r0_ee184f6d4f8c` (`rx2_distant`) takes its second fit back and fits
  another line, 1 of 2; `r0_a04d7fb1791e` (`rx2_adjacent`) ends after a meter correction and an `undo` with nothing
  repaired, handed off; `r0_a73e92f976d4` (`rx_cb_meter`) stops one meter correction short of the start's episode, 1
  of 3, handed off; `r0_a17c1281ddca` and `r0_7b9e211f46d8` (`rx2_adjacent`) end as after 33 steps, handed off with
  0 of 2 and with 1 of 2 and four damaged objects. New: `r0_33cae026fe79` (`rx2_distant`; expert), which the other
  29 stored evaluations all solve, takes its first line fit back and fits twice: 1 of 2, resolved declared.
  `r0_74bf95d27ee5` (solved by the other 29 as well) and `r0_f960dcb302a9` (both `control_rx`; expert) fit a second
  line after the first, take it back and fit a third, which stays: the one error repaired, a healthy object damaged,
  resolved declared. `r0_ed9c5add6539` (`rx_cb_distant`; expert) fits a line where the start corrected the breaker:
  ten calls, 0 of 2 with two damaged objects, handed off. Six of the fifth evaluation's thirteen lost cases are
  solved again (`r0_3448b63924ab`, `r0_37ff7e1aa3c5`, `r0_9f52b7579104`, `r0_b148f259473a`, `r0_ca814be57a8b` and
  `r0_eabf11b17302`).
- **Every error repaired and a healthy object damaged: five, all of them control cases.** `r0_007c37519b53`,
  `r0_8deee51089f0` and `r0_c2b40c5df2b0` (`control_meter`) and `r0_74bf95d27ee5` and `r0_f960dcb302a9`
  (`control_rx`): all five end with a resolved claim, all five are cases the rule expert solves, and each holds one
  or two line fits beside the repair. `control_meter` reads 9 of 12 (11 at the start, 7 after 33 steps) and
  `control_rx` 9 of 11 (11 at the start, 11 after 33 steps). 25 episodes end with an `undo` and then `finish`, 19 of
  them solved (27 and 19 after 33 steps; 3 and 1 at the start). The `undo` calls read 129 in 120 episodes (109 in
  102; 49 in 48 at the start).
- **The declarations: two solved cases are handed off, and the false claims read 53.** 216 of the 218 solved cases
  are declared resolved. The two handed off: `r0_02d0e946f124` a sixth time, with the same eight calls, and
  `r0_ca814be57a8b` (`rx2_distant`), ten calls where the start took seven, with both line errors repaired and
  nothing damaged. Solved and declared, against the start: 205 in both, 13 only at the start, 11 only now (p 0.84).
  The false claims are 53 over the 300 (55 at the start and after 33 steps, 49 after 25): 40 on the 53 cases nothing
  repairs (39; 40; 38) and 13 on the solvable cases (16; 15; 11), 5 of those 13 being the episodes with every error
  repaired. 28 unsolved cases are declared unresolved (27 at the start, 29 after 33 steps): of the solvable cases 15
  (13; 16), of the 53 others 13 (14; 13). One episode ends at the limit of 16 actions, the run's first since the
  evaluation after 9 steps: `r0_270fcc1c6800` (`rx_cb_shared_bus`), 1 of 2 repaired.
- **The two groups of cases.** 173 of the 184 cases the rule expert solves are solved (176 at the start, 170 after
  33 steps) with 370 of their 380 errors repaired (370; 365): five gained and eight lost against the start. Of the
  11 unsolved, five end with every error repaired and a healthy object damaged, four with no error repaired and two
  with some; seven end with a resolved claim and four are handed off. In the cases only a truth-built sequence
  repairs 45 of the 63 are solved (42; 46) with 115 of the 137 errors repaired (113; 117): six gained and three lost
  against the start; their 18 unsolved episodes end with a false claim in 6, a hand-off in 11 and at the limit of 16
  actions in 1.
- **The episodes are the longest of the run.** 5.47 actions a case against 4.61 at the start and 5.29 after 33 steps
  (5.01 against 4.40 and 4.79 over the solved episodes): 257 more calls over the 300 cases than the start, of them
  145 line fits (`correct_parameters` 346 to 491), 80 `undo` (49 to 129), 35 `inspect` (358 to 393) and 6
  `correct_topology` (186 to 192), with 8 fewer `correct_measurements` (145 to 137) and one `finish` fewer. 120
  episodes hold an `undo` (48; 102) and 4 have 12 or more actions (1; 3). Tool errors read 87 in 39 episodes (44 in
  29; 91 in 44). 21 episodes damage a healthy object (18; 25), 16 of them among the 247 (12; 20), with 35 objects in
  all (27; 36): 18 lines, 3 line ends, 3 line statuses, 9 meters and 2 objects of the operator's model. The `undo`
  calls and the mean actions are again the highest of the run; the episodes with a damaged healthy object fell back
  from 25.
- **By class**, against the start: `cb2_mixed` 9 (7), `meter_on_rx` 16 (14), `rx_cb_shared_bus` 13 (11) and
  `rx_cb_distant` 27 (26) are up; `control_meter` 9 (11), `control_rx` 9 (11), `rx2_adjacent` 20 (22) and
  `rx2_distant` 20 (21) are down; the other six classes are the same.
- **The cards: Blackwell cards and, for the first time in an evaluation of this run, an A100.** The evaluation began
  at 15:10:53 UTC on gr105 (24 episodes), went on from 15:27:49 UTC on ga009, an A100 with 81,920 MiB by the log's
  card line (48 episodes), and from 16:01:25 UTC on gr106 (228 episodes), each time from the saved files after a
  preemption. The calls differ from the start's in 25 of the A100's 48 episodes and in 122 of the Blackwell cards'
  252 (52% and 48%), so the A100's episodes do not stand apart there. Of the 22 cases whose solved flag differs from
  the start's, 5 lie in the A100's 48: one gain (`r0_fad53590c254`) and four losses, all four of them control cases
  with every error repaired and a healthy object damaged. Two of the four (`r0_8deee51089f0`, `r0_c2b40c5df2b0`)
  were lost in earlier evaluations on other cards as well; the two `control_rx` cases are new, and one pass does not
  part the adapter from the card there. The request named no kind of card, as every request of the cell.
- **The sixth rollout**, from the adapter after 33 steps, on the H200 gh109. 130 of the 256 sampled episodes end
  repaired (142 in the fifth, 127 in the fourth): 95 of 128 on the cases the start adapter repairs (107; 97) and 35
  of 128 on those it leaves (35; 30). Four of the 16 cases of the repaired pool have every sample repaired (6; 5),
  and 31 of the 32 groups carry an advantage. The sampled episodes are the longest of the run, 7.27 actions against
  6.82 and 6.16: 89 damage a healthy object (63; 72), 50 end with a false claim (55; 80) and 77 are handed off (60;
  48), with 160 tool errors (161; 141); the mean reward is 0.191 (0.261; 0.162). None of the 16 sampled episodes of
  the draw's one `control_meter` and one `control_rx` case ends repaired (which pool the two cases are of was not
  read). The draw holds 7 `rx_cb_meter` cases, 4 `rx2_adjacent`, 3 each of `meter_on_rx`, `meter_rx2`,
  `rx_cb_distant` and `rx_cb_shared_bus`, 2 each of `cb2_mixed` and `rx2_distant`, and 1 each of `cb2_dangling`,
  `cb2_split`, `control_cb`, `control_meter` and `control_rx`. Of the 32 own greedy episodes 12 are unrepaired;
  1,244 branches (1,243 ran) give 13 better branches in 10 cases, every one of which repairs an unrepaired case; 3
  are from the beam, 2 of them at an earlier state. The fork workers report 21,265 s in all.
- **The update behind it, eight optimizer steps** (the run's steps 34 to 41; report written 2026-12-08 at about
  15:10 UTC): 1,264 rows, each once (179, 133, 152, 115, 227, 169, 221 and 68 a step): 1,218 policy rows, 4
  preservation rows (1 group) and 42 supervised rows, which are the 13 fork rows of the sixth rollout (weights 0.13
  to 2.29, 20.26 in all; 4 `correct_topology`, 3 `correct_measurements`, 2 `correct_parameters`, 2 `undo`, 1
  `inspect` and 1 `finish`, a resolved claim; every branch ends repaired) and 29 deterrence rows (of 286 candidate
  branches). The rows are the most of the run's six updates (560, 467, 561, 866, 1,133 and 1,264). The optimizer is
  carried from the fifth update (33 steps before, 41 after). Gradient norms 1.60 to 4.41 before the bound of 1.0, 38
  of the 1,264 rows at the row bound; the first step's largest gradient norm of a row before its bound is 100.
  Against the sampler's record the mean absolute log ratio reads 0.0020 in the first step and 0.004 to 0.019 after
  it, with 3 to 121 tokens of a step beyond the clip range and one token taken out by the dual clip. The integrity
  checks are applied and pass. The report gives 11,610 s; by the clock the update ran from 07:10 to 15:10 UTC across
  the link change and six preemptions, going on from the saved steps each time (the last resumption after four
  completed steps). The card's memory was not read this time.
- **The KL term**, against the control's adapter: 0.208, 0.161, 0.138, 0.191, 0.207, 0.239, 0.285 and 0.131 over the
  eight steps, so every step lies between 0.13 and 0.29: the highest level of the six updates (0.11 to 0.19 in the
  fifth; 0.08 to 0.50 with a median of 0.14 in the fourth). With `beta_kl` at 0.04 the term weighs about 0.01 in the
  loss. The largest log ratio of a token against the sampler's record: 0.24 to 1.71 by step.
- **The clock and the chain.** Sixth rollout 02:36:48 to 07:09:43 UTC on 12-08, 4.5 hours on gh109. Link 25871623
  ended at its time limit at 08:03:48 UTC, in the update. Link 25871626 started at 08:08:28 UTC on gr106 and was
  preempted seven times (on gr106, gr101, gr102, gr101, the A100 ga043, gr105 and the A100 ga009, after 31 to 55
  minutes in the first five), each time going on from the saved files; it finished the update at about 15:10 UTC on
  gr105, wrote the evaluation from 15:10:53 to 17:21:20 UTC across the last two preemptions, and completed at
  17:21:39 UTC on gr106. So the last iteration took 14.7 hours by the clock, the preemptions included. Links
  25871627 and 25871628 started at 17:22 and 17:28 UTC, found the run at its target of six iterations and completed
  within a minute each: nothing was cancelled. The manifest stands at iteration 6, and the continuation ran from
  2026-12-07 at 03:08 UTC to 2026-12-08 at 17:21 UTC.
- **The union of the stored evaluations of this cell and the earlier cells**, now 30 (29 RL adapters and the
  supervised model): 240 of the 247 solvable cases are solved by at least one (238 before: this adapter solves two
  cases none of the others does), 239 are declared resolved by at least one, 7 are solved by none
  (`r0_1646218543f6`, `r0_220e9e133e72`, `r0_61ff59be19e0`, `r0_72c33dbda5f8`, `r0_8c4965543d5c`, `r0_da58f3ffd54e`
  and `r0_fec4957bd714`), and 126 are solved by every one (128 before: `r0_33cae026fe79` and `r0_74bf95d27ee5`,
  which the other 29 all solve, are lost here). Of the 29 solvable cases this adapter leaves, 22 are solved by at
  least one other evaluation and 7 by none. With the 18 evaluations of the other sessions' runs (section 14) the
  union of 48 is the same 240, and the same 7 are solved by none.
- **How the hardest cases end in all 48 stored evaluations (read 2026-12-13 at 02:56 UTC; read-only).** The 48
  are the 30 of the item above and the 18 of the other sessions' runs (that item said 19 until this read). By the
  number of evaluations that solve a case: all 48 solve 126, 24 to 47 solve 93, 10 to 23 solve 10, 3 to 9 solve 4,
  one or two solve 7, none solves 7. So 219 are solved by at least half of the evaluations and 209 by at least
  three in four; the eight highest single evaluations read 224, 223, 222, 222, 220, 220, 220 and 220.
  - The seven solved by none, 336 episodes. `r0_1646218543f6` and `r0_220e9e133e72` end resolved with the
    estimator passing in 48 of 48. `r0_8c4965543d5c` ends so in 47 and unresolved with the estimator passing in 1.
    `r0_da58f3ffd54e` ends resolved with the estimator passing in 34 and unresolved with it passing in 14.
    `r0_72c33dbda5f8` ends resolved with the estimator passing in 41, unresolved with it failing in 6 and out of
    actions in 1. `r0_61ff59be19e0` ends unresolved with the estimator failing in 45 and out of actions in 3.
    `r0_fec4957bd714` ends unresolved in 33, resolved with the estimator failing in 12 and out of actions in 3.
    So in four of the seven the estimator's test passes at the stop of every episode (192 of 192) with one error
    left, and in 233 of the 336 together. No episode repairs every error: the most is 2 of 3, 1 of 2, 1 of 2,
    1 of 2, 2 of 3, 1 of 2 and 0 of 2, in the order of the list in the item above.
  - The seven solved by one or two evaluations, each time by an adapter trained with fork rows: `r0_1b950eb7a106`
    (`c1_from_stageb/iteration_002` and `c2_from_control/iteration_005`), `r0_34bc891080a4` and `r0_d17f8671b359`
    (`c1_from_sft/iteration_008`), `r0_4a9088b1e7b2` (`c1_deterrence/iteration_002`), `r0_da130a141d41` and
    `r0_e4795a2919c4` (`c2_from_control/iteration_005`), `r0_ded57e1e226d` (`c1_from_stageb/iteration_002`). The
    union's six additions since 2026-12-02 (234 to 240) each came from an adapter trained with fork rows. The 14
    evaluations since then of runs without them (the control's five, the screened A's six, the full-suite A's
    three) added none, and G-R's nine added none.
  - The order of two line fits. In six of the 247 the truth-built sequence failed in its first order and repaired
    in the other: `r0_220e9e133e72`, `r0_34bc891080a4`, `r0_9cc4b5971f05`, `r0_d17f8671b359`, `r0_da58f3ffd54e`
    and `r0_e4795a2919c4`. The control's adapter and all 24 evaluations from it solve `r0_9cc4b5971f05`; three are
    solved by one evaluation each and two by none.
  - How this run's last adapter solves three of the seven, beside the control's adapter. `r0_e4795a2919c4`: it
    fits line 17, takes it back, fits line 20 and then 17 (the control's fits 17, has the fit of 20 refused twice
    and hands off). `r0_1b950eb7a106`: it opens `CB_2R2_2R3` at once (the control's opens `CB_2R3_2R4`).
    `r0_da130a141d41`: it fits line 1, has the fit of line 5 refused, takes line 1's fit back, opens `CB_2R2_2R3`,
    looks, and fits line 1 again (the control's opens the breaker last, with line 1 fitted before it).
  - Resolved declared without a repair: the eight highest evaluations declare resolved on 37 to 41 of the 53
    unsolvable cases and on 8 to 13 solvable cases they leave unsolved; the supervised model on 45 and on 27.
- **What the six evaluations say.** The count: 217, 220, 222, 224, 216 and 218 against 218, none of them a reading
  of the count against the start in one pass (p 1.0, 0.77, 0.50, 0.24, 0.84 and 1.0); their mean is 219.5. The fifth
  record named this evaluation as the second look at the turn after the 224: a count near 216 would make the turn
  the adapter's, a count back near 224 would leave the 216 as that pass's. It reads 218 on other cards, 6 gained and
  12 lost against the 224 and 9 gained and 7 lost against the 216: the run did not come back to the 224, and one
  pass each does not say whether the 224 was a level or a pass. The lines that drift went on to the end: `undo`
  calls 49, 52, 62, 75, 91, 109 and 129; mean actions 4.61, 4.72, 4.94, 5.01, 5.14, 5.29 and 5.47; line fits 346 at
  the start and 491 now; the KL term of the last three updates 0.08 to 0.50, 0.11 to 0.19 and 0.13 to 0.29. The
  strict reading falls away from the count: 218, 217, 218, 217, 217, 208 and 211, so 5, 7, 8 and 7 solved episodes
  keep a correction on a healthy target after 17, 25, 33 and 41 steps. The episodes with every error repaired and a
  healthy object damaged read 0, 2, 2, 6, 3, 6 and 5; the false claims 55, 57, 53, 53, 49, 55 and 53; the cases the
  rule expert solves 176, 174, 175, 174, 176, 170 and 173 of 184; the cases only a truth-built sequence repairs 42,
  43, 45, 48, 48, 46 and 45 of 63. The run's own sampled rollouts read a mean reward of 0.298, 0.337, 0.369, 0.162,
  0.261 and 0.191. My reading, not a finding: the fork rows taught the policy to try one correction more. That
  repairs cases the start left with errors (the truth-only cases, `cb2_mixed`, `meter_on_rx`, `rx_cb_distant`), and
  it spoils cases the start finished in two or three calls, the control cases first, where a line fit is added and
  resolved is declared; up to 25 steps the first outweighed the second in the count, and after it the two are even
  while the episodes go on growing. The adapter after 25 steps (`iteration_003`, 224 of 247, strict 217) stays the
  run's highest stored reading. Section 14 sets the run beside four runs without its fork rows.
- **The watch.** None is set: the run is complete, no job of the cell is queued or running, and the cell's folder on
  the cluster is as the last link left it.

## 11. The accuracy arm (drafted 2026-12-02, deployed 2026-12-02 at 23:18 UTC, submitted 2026-12-03 at 15:37 UTC)

**Why.** The user's aim since 2026-12-02 is accuracy ("We aim at improving the accuracy right now"), and asked for
this draft ("Yes, draft it"). The read of the 32 cases the best adapter leaves unsolved (section 10) says what an
arm has to do. In 23 of the 32 a wrong object is never the target of a correction, so the failures are of
identification. The first 17 optimizer steps cut such cases from 41 to 23, and training beyond them has not cut
them further: it adds cases that were repaired and then undone, damaged or handed off (1 after 17 steps, 12
after 41, 33 for stage B after 65). So the arm starts from the adapter after 17 steps, gives the forks other
calls to try at a state, guards against those added cases, and prices nothing that the solved cases need.

**What it is.** `rl_stage_c2_accuracy.json` is the deterrence arm's config with ten leaves changed (section 3,
and `test_cell.py`).

| Setting | Value | Why |
| --- | --- | --- |
| Start | `c1_from_sft`, `iteration_002`: 17 steps, 215 of 247 solved, all declared resolved, 75 `undo` calls | the adapter with one case of the kind further training adds |
| KL reference | the starting adapter (none other named), weight 0.04 | the arm is held to the adapter that solves 215, not to the supervised model it has left |
| Reward | C1's: `action_cost` 0.01, no solver cost, `repeat_tool_error` 0.05 | a look at the breakers is not priced: every solved two-breaker case looks twice, and the largest group of failures lacks the second look |
| Draw | that adapter's own pass over the training cases; 16 it leaves unrepaired and 16 it repairs, by 8 samples | C1 drew 20 and 12 by the supervised model's pass; more repaired cases are the guard, and the unrepaired pool is this adapter's own |
| Forks | every case; `min_gain` 0.1; no return floor; `state_beam_size` 2 | the beam's second candidate is the policy's runner-up call at the state: another object of its own tool, or another tool |
| Deterrence rows | weight 0.5, harm 0.25, own return 0.5, probability 0.05, as `c1_deterrence` | in that run they kept solved cases from being handed off (15 against its twin's 27) |
| Update | as the runs from stage B: learning rate 1.5e-5, dual clip, the cap, 8 steps a batch, 1 in the first | unchanged, so the arm differs from `c1_deterrence` in what this table names |
| Length | three iterations (17 optimizer steps), every adapter evaluated | the first arm's own run from this adapter lost cases within 24 steps; one evaluation a step shows where |
| Seed | 20261202 | a new draw: the pools are another adapter's |

**The beam, and what it replaces.** I told the user on 2026-12-02 that `argument_samples` "already does this"
(tries another object of the policy's own tool). It does, by sampling, and that is the weaker way: stage B ran
the same thing as `own_tool_samples` 2, the workplan counts about 90% of those branches as repeats of the own
call, and a case's eight sampled episodes already try sampled calls. What the samples do not give is the call the
policy ranks second when it is sure of its first. `state_beam_size` gives that one, decoded without sampling
(`psse_env/minimal/forks.py`, `policy.act_candidates`; tested with stand-ins in
`tests/test_minimal_candidates_beam.py`, where the beam finds the right meter behind a wrong one). It is in the
build and off in every other config. **It has never run on the 12B model** (section 5 has what the smoke is read
for). `tool_beam_size` stays 1: it beams the other tools, not the own one.

**What the arm can reach, by the groups of section 10's read.** The 8 cases that fit the line for its breaker
with no second look (a look is a forced call the forks already try at every state; nothing here prices it); the
12 that take a neighbouring line or breaker, where the right object is the runner-up; and the 4 that take two
right lines in the order that fails, where the other line first is the truth-built sequence's own first step.
It cannot reach the misspelled breaker name (the right spelling lay 6 to 11 nats down: no beam of two holds it),
nor the cases that end with the estimator passing and nothing left to see. An arm that kept the 215 and added
the cases other adapters commonly solve would stand in the low to middle 220s; that is my judgment, not a
measurement, and no run has added cases without losing others.

**What it reads, and what has to exist first.**

- The first arm's `iteration_002`: its adapter, `evaluation.json` and 300 episodes (there since 2026-11-30).
- `out/train_pass_c1_best`: that adapter, greedy, on the 2,093 training cases a truth-built sequence repairs.
  `submit_cell.sh train-pass-c1` makes it (the stage of the stage B pass, told `PASS_OF=c1best`).
- `out/eval_dev300_c1_best`: the first arm's evaluation of the adapter in the form a baseline is read in. The
  closing job of that pass writes it; nothing is evaluated a second time.
- A deploy of this branch. The deploy refuses while a job of the cell is queued or running, so it waits for the
  first arm's chain and the control's to end.

**How it will be read.** Each of the three evaluations against the starting adapter's 215: solved of 247 with
the cases gained and lost, and solved and declared resolved. Beside them the guard counts of section 10: solved
and then handed off, repaired at some state and then undone, every error repaired with a healthy object damaged
(1 in the starting adapter; 12 in the first arm's own adapter 24 steps on). Also `undo` calls (75), mean actions
(4.97), and of each rollout how many beam candidates ran and how many taught a row. The first arm's own run from
this adapter is the comparison: 208 solved, 205 declared, 5.38 actions after 24 further steps, and 211 solved,
189 declared, 5.99 actions after 48 (read 2026-12-03, section 10). One pass does not
rank adapters fewer than about ten cases apart, so three evaluations a few cases apart say nothing by themselves.

**The choices the draft makes, each one line of the config.**

1. The draw of 16 and 16. A plan the user passed on asked for 10 and 22; C1 used 20 and 12. Fewer unrepaired
   cases guard more and teach less.
2. The beam of two. Three gives a second runner-up and needs one worker on cards under 120 GB.
3. The KL reference at the starting adapter. The runs from stage B kept the supervised model.
4. The learning rate of 1.5e-5, the warm starts' rate; the first arm ran at 2e-5.
5. Three iterations with every adapter evaluated (about 5 card-hours of evaluation in about 33).

**What the arm does not do.** It adds no cost on actions or solver calls, lowers no `min_gain`, changes nothing
in the environment, the tools, the demonstrations or the scoring, and adds no rule about which object or tool to
try: the beam's candidates are the policy's own, the forks are a training-time measurement on training cases, and
an evaluated episode is one greedy pass as before.

**Card memory.** The cell's jobs peak at 68 GB with two workers on one card, 34 GB each (read from the jobs'
one-minute samples on 2026-12-02). A beam of two holds a second copy of a prompt's cache while it decodes, about
10 GB at the longest prompts, so two workers may reach 88 GB. The stage therefore runs this arm with two workers
from 90,000 MiB of card memory (the 96 GB and 141 GB cards) and with one below it (the 80 GB cards). A beam that
does not fit is refused at that state and counted (`no_call`); the job goes on. **Measured in the smoke on
2026-12-03** (section 10): 82,434 MiB with two workers on a 97,887 MiB card, about 16,000 MiB over the phases
without a beam, and no beam refused.

**The user's go-ahead (2026-12-02, about 06:20 UTC).** I asked: "Should I deploy and start the training pass once
both chains have ended, or do you want any of the five choices changed first?" The answer: "Yes, deploy". I read
it as the answer to the question as asked, so it covers the deploy of this branch and `train-pass-c1`, both after
the first arm's chain and the control's have ended, with the draft's five choices as they are. It does not cover
`accuracy-smoke` or `c2-accuracy`. What was done on it so far, none of it on the cluster:

- **The deploy's own guard was tightened** (ca81aeb). It counted the job names `squeue` printed, so a call that
  failed printed nothing and read as an empty queue. The call now prints a marker after the list, and a list
  without it stops the deploy before anything is written.
- **The deploy's local half was run dry at ca81aeb**, with a stand-in for the connection that answers the first
  check and the queue and nothing else: every listed file is in the commit, the code has what the configs ask
  of it, the eight configs load, the 2,093 truth-built sequences read. The guard refused both a queue that gave
  no answer and one that listed two jobs of the cell, and no remote call beyond it was made.
- **A wait runs in the session** (one read of the queue every ten minutes, read-only): it ends when two reads in
  a row list no job of the cell. Then the deploy goes out, then `train-pass-c1`. A run that has reached its
  target leaves its spare links in the queue; each has to start once to see that nothing is left and end, so
  the queue empties some time after the last evaluation. I asked the user whether those spare links may be
  cancelled then.

**The user's instructions for the night (2026-12-02, about 14:35 UTC), in the user's words but for the
punctuation.**

- "Spare links: Yes, whenever any run has reached its target iteration in `manifest.json` (with its target
  evaluation written), you may cancel its remaining spare chain links immediately (including `control_noforks`'s
  two waiting spare links right now, and `c1_from_sft`'s spare links as soon as its 65-step evaluation closes
  tonight)."
- "`c1_from_sft`: Let it finish its 9th iteration (65-step evaluation tonight) rather than cancelling early, so we
  have the complete 17 / 41 / 65-step curve."
- "Overnight sequence for the accuracy arm: Once `c1_from_sft` finishes and its spare links are cleared tonight,
  you have my word to run three steps in order: Deploy the branch, Submit and finish `train-pass-c1`, and Submit
  and finish `accuracy-smoke`, then stop and report its readout (peak GPU memory, any `no_call` beam refusals,
  and `branches_beam` vs `states` / how often rank-2 yields a new target object) before we launch
  `c2-accuracy 3`."
- "Continuing `control_noforks` to 9 iterations: Yes, please also submit `control 9` (~24 card-hours) so we get
  the matched 41-step and 65-step no-fork evaluations, but submit `control 9` only after `train-pass-c1` has
  finished and `accuracy-smoke` is queued, so `control` does not compete with `train-pass-c1`'s four parallel
  jobs."

What was done on them by 14:46 UTC, and the order for the night:

- **The control's spare links needed no cancelling.** At 14:40 UTC its manifest stood at iteration 3 with the
  evaluation of `iteration_002` written (300 cases, 207 solved), and no job of its name was in the queue: the two
  links that waited had started and left by themselves. Nothing was cancelled. The queue held the first arm's
  chain alone (job 25135798 running, seven links waiting).
- **The order for the night**, each step read before the next:
  1. The first arm's evaluation of `iteration_008` closes and its manifest reaches iteration 9: the evaluation
     is read and recorded, and the links of its chain that still wait are cancelled.
  2. With no job of the cell in the queue: `deploy_from_windows.sh` at the branch's tip.
  3. `train-pass-c1`, and the wait until both the pass's evaluation and the adopted development evaluation are
     written.
  4. `accuracy-smoke`; once it is queued, `control 9`.
  5. When the smoke's log says the run is complete: its readout, as the user listed it, and nothing further.
     `c2-accuracy 3` is not submitted.
- **When.** The first arm has been preempted fifteen times and is in the last step of its eighth update (1,290
  rows) at 14:32 UTC. Its ninth iteration and the evaluation may take until 03:00 to 05:00 UTC on 2026-12-03;
  the training pass about three hours after the deploy, the smoke about three more.
- **When, as it stands at 17:58 UTC.** Three more preemptions (15:06, 17:00 and 17:49 UTC) and a ninth update
  of about the eighth's size move that: the evaluation after 65 steps may close between about 07:00 and 09:30
  UTC on 2026-12-03 if the job starts again within the half hour, and the smoke's readout six to seven hours
  after it (section 10, the first arm at 17:58 UTC).
- **When, as it stands at 22:37 UTC.** The first arm's last update holds 1,318 rows and gets stints of about
  half an hour, each securing 64 rows. Its evaluation after 65 steps may close at 08:00 UTC on 2026-12-03 at the
  earliest (an uninterrupted card) and about a day from now otherwise. Nothing of the order has started (section
  10, the first arm's ninth rollout).
- All of it runs from this session: its waiters end if the session or the cluster sign-in ends, and the order
  is then picked up from where the cluster stands.

**The user's word of about 22:50 UTC on 2026-12-02: "start the deploy, training pass and smoke now beside the
first arm".** It answers the choice put at 22:45 UTC (section 10, the first arm's ninth rollout): the first
arm's last update gets stints of half an hour, its evaluation may be a day away, and the order of 14:35 UTC put
the deploy after it.

- **What changes**: the deploy, `train-pass-c1` and `accuracy-smoke` go out now. The first arm is not touched and
  goes on to its evaluation after 65 steps.
- **What stands**: each step is read before the next; `control 9` is submitted once the training pass has
  finished and the smoke is queued; the smoke's readout is reported and nothing further is submitted
  (`c2-accuracy 3` has no go-ahead); the first arm's waiting links are cancelled when its evaluation has closed.
- **How the deploy goes out beside a queued run.** The deploy's queue check stopped whenever a job of the cell
  was queued or running. It now takes two settings: `DEPLOY_BESIDE` names the runs whose jobs may stay, and
  `DEPLOY_BESIDE_READ` names every changed file a job of those runs reads (the settings its stage sources, its
  config, the two files it compares with stage B's source, and the code). The script lists those files from the
  difference between the cluster's commit and the new one and stops if one is not named; a job of any other run
  stops it as before, and with neither setting the check is what it was.
- **What a job of the first arm reads of this change, and what was read in it**: two files.
  `research/hpc/minimal_rl_20261128/cell.env` gains five settings (`C1_BEST_ITERATION`, `C1_BEST_ADAPTER`,
  `TRAIN_PASS_C1_BEST`, `DEV_PASS_C1_BEST`, `RL_TWO_WORKERS_FROM_MIB_BEAM`) and comment lines; no setting or
  function a job of the first arm uses is changed. `research/minimal_env/rl_train.py` differs in the
  `kl_reference` field of the `check` report, which now names `kl_reference_adapter` when a config has one; the
  first arm's config has none, so its report is the same, and no other line of the driver differs. The first
  arm's config, the library under `psse_env/` and the two compared files are the same in both commits. The
  stage's script differs, and a queued job runs the copy the scheduler took when it was submitted; that copy
  sources `cell.env`, reads `rl_stage_c1_from_sft.json` and runs the driver, and pins no commit.
- **The risk that is left**: the source moves with a `git checkout` of the new commit, which rewrites the
  changed files in place. A job of the first arm that starts a Python process in that second could read a file
  half written and end; the chain's next link would go on from the manifest.

What was done on it by 23:26 UTC (section 10 has the record):

- **The deploy's opt-in was committed and tested** (da9e404; 35 tests, and six dry runs with a stand-in for the
  connection, section 8).
- **The deploy went out from 23:14 to 23:24 UTC** with `DEPLOY_BESIDE=c1_from_sft` and the two files named. The
  source moved at 23:18 UTC while the first arm's job waited for a card, so the risk above did not arise.
- **`train-pass-c1` was submitted at 23:25:39 UTC**: parts 25469466 to 25469469 and the closing job 25469470.
- **By 04:17 UTC on 2026-12-03** one part of the pass ran (since 01:59:54 UTC) and three waited for a card; the
  first arm had started five times under da9e404 and its update had gone on without a fault (section 10).
- **The pass closed at 08:17:54 UTC on 2026-12-03**: the adapter repairs 1,731 of the 2,093 training cases and
  leaves 362 unrepaired, the pool this arm draws 16 cases an iteration from, and the baseline of 215 of 247 is
  adopted (section 10).
- **`accuracy-smoke` was submitted at 08:20:10 UTC** (job 25507702) and **`control 9` at 08:20:45 UTC** (six
  links, jobs 25507721 to 25507723 and 25507725 to 25507727), in the order the user set.
- **The smoke completed at 10:47:59 UTC on 2026-12-03** and its readout went to the user (section 10): 82,434
  MiB at the peak with two workers, no beam refused, a runner-up branch at 22 of 52 states, another object at
  12 of the 25 states where the policy's own call is a correction, and no row from the beam in 10 forked cases.
- **The first arm's evaluation after 65 steps closed at 11:55 UTC on 2026-12-03** (211 of 247, 189 declared
  resolved; section 10), and its six waiting links were cancelled at 11:59 UTC. The adapter after 17 steps
  stays the best evaluated one, so the arm's start stands.
- **The user's word on the run came on 2026-12-03 at about 15:35 UTC: "Yes, submit it"**, in answer to "should
  I submit `c2-accuracy 3` as drafted?". The chain was submitted at 15:37:34 UTC: `mrc-c2_accuracy`, jobs
  25538557 to 25538561, three iterations with the draft's five choices as they are (section 10).
- **The first link got a card at 17:03 UTC on 2026-12-03.** By 19:15 UTC the first rollout is sampled: 107 of
  128 episodes repaired on the 16 cases the start repairs, 19 of 128 on the 16 it leaves unrepaired; the forks
  have begun (section 10).
- **The first forks closed at 22:05 UTC on 2026-12-03** (section 10): no beam refused, 84,594 MiB at the peak,
  a beam candidate at 63 of 163 states, another object of the own tool at 38 of the 82 correction states. Seven
  candidates repair, in six of the 16 unrepaired cases; 2 of the 26 rows are the beam's, and the forks repair
  12 of the 16 with it against 11 without.
- **The first evaluation, after one optimizer step, closed at 03:10 UTC on 2026-12-04** (section 10): 212 of 247
  against the start's 215, gained 2 and lost 5 (p 0.45), 211 declared resolved, the start's calls in 221 of the 247
  cases. One gained case, `r0_e916c7abf277`, is solved by no earlier evaluation. The step's 717 rows hold 26 fork
  rows, 2 of them the beam's, and 6 deterrence rows.
- **A row option for the beam's candidate at an earlier state is drafted** (`forks.earlier_beam_rows`, section 12),
  on the user's word of 2026-12-03 ("Yes, draft it"): code and tests on this branch, off by default, not on the
  cluster. This arm runs without it.
- **The control's evaluation after 65 steps closed at 09:07 UTC on 2026-12-04** (section 10): 216 of 247 without
  forks, 215 declared resolved. This arm's start, the first arm's adapter after 17 steps (215, all declared
  resolved), was chosen as the best evaluated adapter; it is now one of two at that level, which differ on 21 cases
  (11 one way, 10 the other).
- **The second evaluation, after 9 optimizer steps, closed at 15:02 UTC on 2026-12-04** (section 10): 214 of 247
  against the start's 215, gained 9 and lost 10 (p 1.0), with 207 declared resolved, seven solved cases handed off,
  122 `undo` calls against 75 and 33 episodes with damage against 23. The eight steps' 861 rows hold 23 fork rows,
  none of them the beam's, and 8 deterrence rows. The count has not moved and the episodes drift as the forked runs'
  did.
- **The control was submitted for six more iterations at 14:58 UTC on 2026-12-04**, on the user's word
  (`control 15`, section 10), and runs beside this arm since 15:02 UTC.
- **The third and last evaluation, after 17 optimizer steps, closed at 04:01 UTC on 2026-12-05** (section 10): 215
  of 247, the count of the start, gained 11 and lost 11 (p 1.0), with 212 declared resolved, three solved cases
  handed off, 127 `undo` calls against 75 and 29 episodes with damage against 23. The third update's 955 rows hold
  25 fork rows, none of them the beam's, and 14 deterrence rows.
- **The run is complete**: three iterations, 17 optimizer steps, 33.5 card-hours, four preemptions; its two spare
  links left at once. Its three evaluations read 212, 214 and 215 against the start's 215. The arm did not raise the
  count, its episodes are less clean than its start's, and with 2 of 74 fork rows from the beam it is not a reading
  of the beam. The best evaluated adapter on this line stays the arm's start, the first arm's after 17 steps.

## 12. A row option for the beam's candidate at an earlier state (`forks.earlier_beam_rows`; drafted 2026-12-04, not deployed)

Drafted on the user's word. After the read of the accuracy arm's first forks (2026-12-03, section 10) I asked
"Should I draft a row option that also teaches the beam's candidate where it repairs and the policy's own call does
not (code and tests here, nothing on the cluster)?", and the answer was "Yes, draft it". The option is code and
tests on this branch. Nothing was deployed, submitted or changed on the cluster: the cluster's source (da9e404) does
not hold it, and the accuracy arm runs on as it was submitted. Whether an arm uses it is the user's decision (the
end of this section).

**What the first forks showed.** With a state beam the forks hold, at every state, the call the policy ranks next:
the beam's candidate. In six of the 16 cases the starting adapter leaves unrepaired, such a candidate ends in a
repair. `better_branches` keeps a state's best branch only where its return lies more than `min_gain` (0.1) above
what a branch kept at a later state reaches. In four of the six cases a forced call one or two states later repairs
the case as well, and the better call taken first is worth the actions of the detour it saves, 0.02 to 0.03. So the
row goes to the later state: the forks teach the way back from the wrong object and never the better call first. Two
of the 26 rows are the beam's.

**What the option does.** The rows of the comparison are kept as before, with their weights. Then, at each state
they leave without a row, from the last state to the first, the state's best beam candidate is read: of the branches
the state beam wrote, which ran, which the environment carried out and which are no look that changes nothing (and
which meet `min_target_return` where one is set), the one with the highest return, the earlier of two equal ones. It
becomes a row when both hold:

1. its return lies more than `min_gain` above the own episode's return;
2. its return lies above what going on can still reach, by any amount: the highest return among the rows at later
   states, the added ones counted, or the own return where there is none.

The row's weight is its gain over the own return. It carries `earlier_beam`, and `reach` for what going on could
still reach. Every row of a case then returns more than every row after it.

**What it reads, and what it does not.** A branch's return, its three execution flags and the label of who wrote its
call. No truth field enters (a test flips every `solved` flag and gets the same rows), and no kind of tool. So
"repairs where the policy's own call does not" is read through the return: the candidate ends more than 0.1 above
the own episode and above everything a later row reaches. In a case the own episode repairs, a candidate that saves
an action or two gains 0.01 to 0.03 and gets no row. A forced tool or an outcome of `finish` at an earlier state
gets none either: a forced tool is the harness's choice and not the policy's next call, and the outcomes of `finish`
judged against the own return are the contradiction the module's notes describe (in a failed episode, stopping at
once scores above going on at every state). The option needs `state_beam_size` above 0 and `tool_beam_size` 1, since a
per-tool beam writes forced tools under the same label, and the settings are refused otherwise.

**The choices in it**, each tried against the stored first forks:

- *Above what going on reaches by any amount, not by `min_gain`.* The actions of a detour are the whole difference
  between the better call first and the way back, so a margin of `min_gain` there is the rule that leaves these rows
  out.
- *Above, not level.* A candidate that ends level with what going on reaches is no better than the own call, which
  leads there. In `r0_d1ddf2bb1e4c` the beam's `undo` without a version returns 0.90, and so does the forced line
  fit one state after the own `undo` to version 0: no row.
- *Not within `min_gain` below it either.* That reading adds the fit of line 1 in `r0_6cd5e5abefc5` (-0.34, where a
  later row reaches -0.33), a call that repairs nothing.
- *The weight is the gain over the own return.* It is what the candidate is worth against the call the policy made
  at that state, as for a row at the last state. Under `supervised_normalization` `groups`, which the arms use, a
  row's weight is not shared out among the other rows, and `supervised_max_seq_logprob` ends the push on a call once
  the policy gives it probability 0.75.
- *The beam's candidates only.* They are the policy's own next calls at the state, the question this arm asks. What
  a wider reading adds is listed after the tables: among it, at the first state of `r0_23e0833cd758`, a forced fit
  of line 13 in place of the first look.

**On the stored first forks.** The 32 fork records of `c2_accuracy`, `iteration_000` were copied without their
observations (read-only; 1,023 branches), and the repository's `better_branches` was run on them with `min_gain`
0.1. Without the option it gives the stored 26 rows in all 32 cases. With it, four rows are added and none is
changed:

| Case (class) | State; the policy's own call | The added row: the beam's candidate | Its return; the own; going on reaches | Weight | The rows after it, unchanged (weight) |
| --- | --- | --- | --- | --- | --- |
| `r0_1726e94c6745` (`meter_rx2`) | 2; fits line 20 | fits line 19 | 0.95; -0.56; 0.93 | 1.51 | state 4, a forced fit of line 19 (0.99); state 5, `finish` unresolved (0.50) |
| `r0_23e0833cd758` (`rx2_adjacent`) | 2; fits line 16, which ends in an error | fits line 11 | 0.96; -0.09; 0.93 | 1.05 | state 3, the beam's fit of line 11 (1.02) |
| `r0_38e333c59278` (`rx_cb_meter`) | 1; fits line 3 | opens `CB_12_B1_L1213` | 0.95; -0.17; 0.92 | 1.12 | state 3, a forced call on that breaker (0.11); state 7, a forced look at the breakers (0.98) |
| `r0_c3dd0dd56d37` (`cb2_dangling`) | 1; opens `CB_5_L52_B1` | opens `CB_12_B1_L1213` | 0.95; -0.56; 0.93 | 1.51 | state 3, a forced call on that breaker (1.49) |

| | Without the option | With it |
| --- | --- | --- |
| Rows | 26 | 30 |
| Rows from a beam candidate | 2 | 6 |
| Rows whose branch repairs an unrepaired case | 13 | 17 |
| Unrepaired cases with a row that repairs, of 16 | 12 | 12 |
| Unrepaired cases with a beam row that repairs, of the six with such a candidate | 2 | 5 |
| Rows added in the 16 cases the own episode repairs | | 0 |
| Weight of the rows | 18.58 | 23.77 |

So the option adds no case to those the rows repair (12 of 16 either way). It changes what four of them teach: the
better call at the state where the policy took another object or another tool, beside the way back. The sixth case
with a repairing candidate, `r0_d1ddf2bb1e4c`, gets no row from it. The arm's first update would have held 36
supervised rows in place of 32, of 721 rows in place of 717. What these rows do to an adapter is not known: that
takes a run, and four rows an iteration are few.

**What it leaves untaught, on the same forks.** A reading that takes the best call of any writer at an earlier
state, under the same two conditions, adds 30 rows, the option's 4 among them, all in unrepaired cases. Eighteen are
`finish` with the outcome unresolved, in five cases: they hand off a state sooner and repair nothing. Eight are
forced tools with the policy's own arguments that end repaired, in seven cases, each before a kept row that repairs
as well: a line fit three times (state 3 of `r0_1726e94c6745`, state 0 of `r0_23e0833cd758`, state 2 of
`r0_d1ddf2bb1e4c`), the look at the breakers four times (states 4 and 6 of `r0_38e333c59278`, state 2 of
`r0_532c55149920` and of `r0_8b7a55d67684`) and `undo` once (state 3 of `r0_3a27bf8c143a`). The option leaves those
eight out, as the rows did before it: there the harness chose the tool, and with them one case would be taught the
same repair at up to three states in a row. Whether they should be taught is open (section 9).

**The weight of a case.** The rows of the comparison share a case's best gain among them. An added row comes on top:
`r0_1726e94c6745` and `r0_c3dd0dd56d37` carry 3.00 with the option against 1.49 without, `r0_23e0833cd758` 2.07
against 1.02 and `r0_38e333c59278` 2.21 against 1.09.

**The limit.** A runner-up that is the very call another branch of the state has run (a forced tool whose arguments
the policy's own decoding wrote, or an outcome of `finish`) is not run a second time, so no branch of that state
carries the beam's label, and the option does not read that branch as the beam's. At 100 of the first forks' 163
states no beam branch ran, and the stored records do not say at how many of them the runner-up was such a repeat.
From this change on `fork_case` marks such a branch with the beam's rank (`state_beam_rank`; `summarize` counts them
as `branches_the_state_beam_also_proposed`). Nothing reads the mark: it is there so that the next forks can be read
both ways. Whether such a call should count is open (section 9).

**The arm's second forks (read 2026-12-04, section 10).** None of the stored 23 rows is the beam's. With the option
the row function gives 26: a beam candidate at an earlier state in three of the 16 unrepaired cases, each the tool,
and for a breaker and a line the object, that a stored row teaches two or three states later. The rows' weight goes
from 20.07 to 23.88; a fourth candidate ends level with what going on reaches and is not taught. Over the two sets
of forks the option adds 7 rows to 49, every one a call that repairs the case one to three states before the state
where a stored row does.

**The arm's third forks (read 2026-12-04 and 2026-12-05, section 10).** None of the stored 25 rows is the beam's.
With the option the row function gives 29, with a weight of 26.66 in place of 19.39: a beam candidate at an earlier
state in four of the 13 unrepaired cases. In three of them the stored row teaches `undo` one or two states later,
and the added row teaches the line fit or the breaker call that repairs the case before the wrong call is made; in
the fourth the added row teaches `undo` three states before the stored breaker row. Over the three sets of forks the
option adds 11 rows to 74, and the run's stored rows hold two of the beam's.

**What is in the code.**

- `psse_env/minimal/forks.py`: the setting `ForkSettings.earlier_beam_rows` (off by default) and its check;
  `better_branches(..., earlier_beam_rows=False)`; `fork_case` passes the setting on and marks the repeats;
  `summarize` counts `better_branches_from_the_beam`, `better_branches_from_the_beam_at_an_earlier_state` and
  `branches_the_state_beam_also_proposed`.
- `research/minimal_env/rl_train.py`: `stored_forks` passes the setting on, and the fork rows' report counts
  `rows_from_the_beam`, `rows_from_the_beam_at_an_earlier_state` and the weight of the latter. A row's weight was
  the stored `margin` before, so an added row is weighted by its gain with no other change.
- With the option off the rows are what they were: the tests compare them, and the stored 26 rows come out again.
  The tests are in section 8.

**What using it would take, each step on the user's word.** A config whose `forks` block sets `earlier_beam_rows`
to true beside a state beam; the accuracy arm's config with that one line is the arm to set beside `c2_accuracy`. A
deploy of this branch, which changes two files every job of a running arm reads (`psse_env/minimal/forks.py` and
`research/minimal_env/rl_train.py`), so it goes out when no run is queued or through the deploy's opt-in, after what
a queued job reads of the change is listed. And a run. None of it is prepared: no config, no command of the cell and
no cost. Asked on 2026-12-04 whether to prepare such an arm on this branch (nothing on the cluster), the user
answered "Not now": the option stays as drafted, off by default, and the question is not put again unless the user
raises it.

**2026-12-05: the user raised it.** The fork run from the control's last adapter is drafted with the option on
(section 13). Beside the floor that run has, the option adds 11 rows to the accuracy arm's three stored fork sets,
as it does without the floor.

## 13. A fork run from the control's last adapter (`c2_from_control`; drafted and deployed 2026-12-05, submitted 2026-12-06, continued 2026-12-07)

Drafted on the user's word. The report of the control's last evaluation (section 10) closed with the question
"Should I draft that fork run from the control's last adapter (config, job entries and tests, nothing submitted)?".
The answer (2026-12-05, about 19:50 UTC): "Yes, let's draft that 3-iteration fork run starting from the control's
113-step adapter (`control_noforks/iteration_014`, 218/247)", with the accuracy arm's config as the base in place of
the first arm's settings I had proposed, three comments to check and a row check to run. The draft is a config, a
smoke's config, the cell's job entries and tests on this branch. For the draft nothing was deployed, submitted or
changed on the cluster, and every read of the cluster was read-only. The deploy, the training pass and the run's
submission followed on the user's go-ahead of about 21:35 UTC (the steps, below).

**The settings, as the user gave them.** The base is `rl_stage_c2_accuracy.json`, "so it forms a clean controlled
step from `c2_accuracy`":

1. Start and KL reference (`beta_kl` 0.04): `control_noforks/iteration_014/adapter` (218 of 247), with its own
   greedy training pass (`train-pass-control`), a draw of 16 unrepaired and 16 repaired cases at a rate of 1.5e-5,
   and an evaluation after each of the three iterations (1, 9 and 17 optimizer steps).
2. A floor on the scalar return of the branch a fork row teaches, `forks.min_target_return` 0.55, so that no row
   teaches a `finish` with `unresolved` or another branch that does not repair, read from the reward alone.
3. The state beam with its rows placed early (`state_beam_size` 2, `earlier_beam_rows` true, `tool_beam_size` 1) and
   `deterrence_weight` 0.5.

**The config.** `rl_stage_c2_from_control.json` differs from the accuracy arm's config in six settings and in
nothing else; `test_cell.py` asserts it leaf by leaf.

| Setting | `c2_accuracy` | `c2_from_control` |
| --- | --- | --- |
| `initial_adapter` | `out/c1_from_sft/iteration_002/adapter` (215 of 247) | `out/control_noforks/iteration_014/adapter` (218 of 247) |
| `focus.evaluation`, the pass the cases are drawn by | `out/train_pass_c1_best` | `out/train_pass_control_best` (made 2026-12-06: 1,784 of the 2,093 cases repaired, 309 left) |
| `baseline_from` | `out/eval_dev300_c1_best` | `out/eval_dev300_control_best` (made 2026-12-06: the control's 218 of 247) |
| `forks.min_target_return` | not set | 0.55 |
| `forks.earlier_beam_rows` | not set (off) | true |
| `output_dir` | `out/c2_accuracy` | `out/c2_from_control` |

No `kl_reference_adapter` is named, so the driver holds the run to the adapter it starts from, the control's
(`config.kl_reference_adapter or config.initial_adapter`), at the KL weight every run of the cell has, 0.04; with
`kl_on_supervised` the term is on the fork rows as well. Unchanged from the accuracy arm: the seed (20261202), eight
samples a case, the draw of 16 and 16, the rate, the clip of 0.2 and the dual clip of 3.0, eight optimizer steps a
batch with one in the first update, the state beam of two, `forks.min_gain` 0.1, the deterrence rows (weight 0.5, a
margin of 0.25, a call probability of 0.05 or more), forks of every case, C1's reward and an evaluation of every
iteration. The seed is the same and the split is another one, the control's pass, so the cases drawn are not the
accuracy arm's. The floor's value is the one the build's later arm (`rl_stage_c2_efficiency.json`) names. The smoke,
`rl_stage_c2_from_control_smoke.json`, differs from the run in size alone, as the accuracy arm's does.

**What the floor reads, and what it means at this reward.** `better_branches` leaves out a branch whose return is
under the floor before any comparison is made, for the rows of the comparison and for the beam's rows at earlier
states alike. It reads the return, one number; no truth field and no kind of tool. At the run's reward an episode
that ends repaired, undamaged and declared resolved gets 1.0 less 0.01 an action and the cost of its refused calls,
and any other episode gets 0.5 at most (repaired and not declared), less the same costs. So a branch at 0.55 or more
ends repaired, undamaged and declared resolved. The reverse holds short of refused calls: at the 16 actions a run
allows, a declared repair returns 0.84 or more unless refused calls cost it more than 0.29. On the stored fork rows
of the accuracy arm the two readings give the same 41 rows; of the first arm's 102 rows whose branch ends repaired,
98 return 0.55 or more.

**The three comments, checked on the stored fork records** (read-only, 2026-12-05: every fork record of the four
forked runs of the cell, with the fork settings stored beside them).

| Run | Forked cases | Fork rows | `finish` with `unresolved` among them | Share of the rows | Share of the rows' weight | Rows whose branch returns under 0 | Rows whose branch returns 0.55 or more |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `c1_from_sft`, nine iterations | 288 | 173 | 63 | 36.4% | 19.7% (29.48 of 149.74) | 71 (41.0%) | 98 |
| `c1_from_stageb`, three iterations and 14 cases of a fourth | 110 | 91 | 37 | 40.7% | 24.4% (17.16 of 70.25) | 41 (45.1%) | 44 |
| `c1_deterrence`, three iterations and 5 cases of a fourth | 101 | 93 | 36 | 38.7% | 20.6% (14.62 of 70.98) | 38 (40.9%) | 49 |
| `c2_accuracy`, three iterations | 96 | 74 | 30 | 40.5% | 19.2% (11.12 of 58.04) | 32 (43.2%) | 41 |

1. *`min_target_return` was left unset.* It holds, and not for the first arm alone: the fork settings stored with
   every forked run's records read `min_target_return` null, the accuracy arm's included.
2. *About 40% of the fork rows teach a negative-return `finish` with `unresolved`.* It holds by count: 36% to 41% of
   the rows in each run, every one a branch that returns under 0 and none that ends repaired. By weight the share is
   about half of that, 19% to 24%, because such a row lies 0.1 to 0.5 above what going on reaches and a repairing
   row about 1.0 to 1.5. In the first arm 42 of the 63 are at a state of an episode that went on to declare the case
   resolved (the hand-off in place of a false claim) and 21 in an episode that ends unresolved itself (the hand-off
   some actions sooner).
3. *The first arm was held to the supervised model.* It holds: the first arm starts from the supervised adapter (198
   of 247) and names no other reference, and the two runs from stage B name that adapter as `kl_reference_adapter`.
   The accuracy arm named none and was held to its own start, the first arm's adapter after 17 steps. The drafted
   run is held to the control's adapter in the same way.

**The row check on the accuracy arm's three stored fork sets.** The 96 fork records of `c2_accuracy`
(`iteration_000` to `iteration_002`, copied without their observations, read-only) were read with this branch's
`better_branches`. With the run's own settings the function gives the stored rows again, 26, 23 and 25. Then
`better_branches(record, min_gain=0.1, min_target_return=0.55, earlier_beam_rows=True)`, and each setting alone:

| Over the three sets (96 cases, 45 with an unrepaired greedy episode) | As run | The floor alone | The early rows alone | The floor and the early rows |
| --- | --- | --- | --- | --- |
| Fork rows | 74 | 41 | 85 | **52** |
| `finish` with `unresolved` | 30 | 0 | 30 | **0** |
| `finish` with `resolved` | 5 | 5 | 5 | 5 |
| `correct_topology` | 15 | 15 | 19 | 19 |
| `correct_parameters` | 7 | 7 | 12 | 12 |
| `undo` | 13 | 10 | 15 | 12 |
| `inspect` | 4 | 4 | 4 | 4 |
| Rows from a beam candidate | 2 | 2 | 13 | 13 |
| of them at an earlier state | 0 | 0 | 11 | **11** |
| Rows whose branch ends repaired and declared resolved | 41 | 41 | 52 | **52** |
| Rows whose branch returns under 0 | 32 | 0 | 32 | 0 |
| Cases with a row | 48 | 39 | 48 | 39 |
| Unrepaired cases with a row that repairs, of 45 | 36 | 36 | 36 | 36 |
| Weight of the rows | 58.04 | 53.29 | 74.31 | 69.56 |

- **All 30 hand-off rows drop out** (a weight of 11.12). So do 3 `undo` rows (1.64): two whose branch ends
  unrepaired (returns of -0.40 and -0.10) and one whose branch ends repaired and handed off (0.43; the claim two
  states earlier in that case stays a row).
- **41 rows stay, each a branch that ends repaired and declared resolved.** 25 are as they were. 16 carry more
  weight (45.28 becomes 53.29 over the 41): with the hand-off after them gone, they are measured against the greedy
  episode's own return and not against that hand-off.
- **11 rows are added from the beam at an earlier state** (a weight of 16.27), four, three and four by set: a line
  fit five times, a breaker call four times and `undo` twice, each one to three states before the row that repairs
  the case as run.
- **By set**: 26, 23 and 25 rows become 17, 17 and 18, and their weight 18.58, 20.07 and 19.39 becomes 22.03, 22.38
  and 25.15.
- The rows repair no more cases than before: 36 of the 45 unrepaired cases have a row whose branch repairs, under
  every reading. Nine cases with a row as run have none: the cases no branch repairs. Every row's state has a stored
  observation, so each row can be rendered.

**What the check also shows.**

- *The floor does not touch the way back.* Twelve of the 52 rows are `undo` (a weight of 18.63 of 69.56, 27%): ten
  that stay and two the beam adds. They end repaired, and the forked runs' drift showed as `undo` calls and longer
  episodes as well as hand-offs (the accuracy arm's last adapter: 127 `undo` calls over the 300 cases against its
  start's 75; the control's: 49). So `undo` calls, mean actions and episodes with a damaged healthy object are lines
  to watch at each evaluation, beside the solved cases handed off.
- *No fork row teaches the hand-off any more.* The control's last adapter ends 55 of the 300 development cases with
  a false claim: 16 of the 29 solvable cases it leaves unsolved and 39 of the 53 no sequence repairs. Under the
  floor the reward of the sampled episodes (-0.5 for the claim) is what still presses on it; the deterrence rows
  concern branches below a greedy episode that ends well. Whether that is wanted is the user's (section 9).
- *A case weighs more.* The fork weight of an update rises by 12% to 30% on the three sets. A single row reaches
  2.06 and one case 4.02 (`r0_d5937b4a8469`: the beam's breaker at its second state, 2.02, and the forced `undo` two
  states later, 2.00), where it carried 2.00 as run. The cap at a call probability of 0.75
  (`supervised_max_seq_logprob`) ends the push on a row.
- *Three things change at once against the accuracy arm*: the start, the floor and the early rows. One run of three
  evaluations does not tell them apart, and one pass over the 247 cases moves by about five (section 10).
- *The early rows are few.* Three or four an update, in an update of 700 to 950 rows; and what such rows do to an
  adapter is not known, since no run has had the option.

**What was added to the cell.**

- `rl_stage_c2_from_control.json` and `rl_stage_c2_from_control_smoke.json`.
- `cell.env`: `CONTROL_BEST_ITERATION` (`out/control_noforks/iteration_014`), `CONTROL_BEST_ADAPTER`,
  `TRAIN_PASS_CONTROL_BEST` (`out/train_pass_control_best`) and `DEV_PASS_CONTROL_BEST`
  (`out/eval_dev300_control_best`).
- `stage_train_pass.sbatch`: `PASS_OF=controlbest`, the same greedy pass over the 2,093 training cases with a
  truth-built sequence, of the control's adapter, in folders of its own; its closing job writes the control's own
  evaluation of the adapter in the form a baseline is read in. Nothing is evaluated a second time and nothing is
  written to the control's run.
- `stage_rl.sbatch`: the runs `c2_from_control` and `c2_from_control_smoke`, which start from `controlbest`, wait
  for the adapter, the pass and (but for the smoke) the adopted evaluation, and share a card between two workers
  from the beam's memory threshold on, as the accuracy arm does.
- `submit_cell.sh`: `train-pass-control [PARTS]` (jobs `mrc-train-pass-controlbest` and a closing job),
  `from-control-smoke` (one job, two small iterations) and `c2-from-control ITERATIONS [LINKS]` (a chain at the
  accuracy arm's 12 hours an iteration: five links for three iterations). The last two are refused until the pass
  has finished.
- `status_cell.sh`: the control's adapter among the starts, its pass and adopted evaluation, the two runs, and for a
  report that holds the count, the fork rows from the beam and those at an earlier state.
- `deploy_from_windows.sh`: the two configs among the files it names, and four more things it asks of the commit
  before anything is uploaded (`min_target_return` and `earlier_beam_rows` in `forks.py`, the row option passed on
  in `rl_train.py`, `controlbest` in the pass's stage).
- Tests: section 8.

**What the run would read and write on the cluster** (read 2026-12-05, 20:07 UTC, read-only). The source is at
da9e404 and no job of the user is in the queue. The control's manifest stands at iteration 15, and
`out/control_noforks/iteration_014` holds the adapter (262 MB), `evaluation.json` and its 300 episodes: 218 solved,
all declared resolved, 55 false claims and 27 cases declared unresolved. The four folders the draft would write are
not there: `out/train_pass_control_best`, `out/eval_dev300_control_best`, `out/c2_from_control` and
`out/c2_from_control_smoke`. The passes made so far leave 502 (the supervised model), 346 (stage B's adapter) and
362 (the first arm's) of the 2,093 training cases unrepaired; what the control's adapter leaves is the pool this run
draws its 16 unrepaired cases an iteration from, and is known when its pass has run. Since 2026-12-06 it is
known: the control's adapter leaves 309 (section 10).

**The cost, and a correction.** My question named "about 15 to 20 card-hours" for the run. That was for the first
arm's fork settings, which decode no beam and leave out the cases no branch can beat. With the accuracy arm's
settings, which the user chose, the run is about 30 to 35 card-hours for three iterations with three evaluations
(the accuracy arm took 33.5 through four preemptions), after a training pass of about 10 (the first arm's adapter
took 10.4) and, if wanted, a smoke of about 2: about 40 to 47 in all (section 6).

**The steps, each on the user's word.** The user gave it on 2026-12-05 at about 21:35 UTC for steps 1, 2 and 4 and
left out step 3 (the go-ahead, below), and on 2026-12-07 at about 03:03 UTC for step 5 (the continuation, at the end
of this section).

1. The deploy of this branch's commit (`deploy_from_windows.sh <commit40>`, with the SSH master the user started).
   It submits nothing. The queue was empty, so no job read the two code files it changes
   (`psse_env/minimal/forks.py`, `research/minimal_env/rl_train.py`) while they moved. **Done 2026-12-05, 21:41 to
   21:49 UTC, at ee7c325** (section 10).
2. `submit_cell.sh train-pass-control`: four parts and a closing job, about 10 card-hours. **Submitted 2026-12-05 at
   21:49 UTC**: jobs 25763092 to 25763095 and the closing job 25763096; the four parts started at 21:50 UTC.
   **Complete 2026-12-06 at 00:18 UTC** after 9.6 card-hours and no preemption: 1,784 of the 2,093 cases repaired,
   309 left (section 10).
3. If wanted, `submit_cell.sh from-control-smoke`: two small iterations in one job, about 2 card-hours. The cell has
   had a smoke before every new start. This run adds no path through the model that has not run: the beam is the
   accuracy arm's, and the two settings change which stored branches become rows, in code that reads records and
   that was run here on the 96 stored ones. What a smoke would add is one update with such rows on the real model
   before the run is committed; the run's own first update shows the same after about ten card-hours, and stops the
   run if a check fails. **Left out on the user's word.**
4. `submit_cell.sh c2-from-control 3`: three iterations, an evaluation after 1, 9 and 17 optimizer steps. It had the
   user's standing word for the moment the pass has finished cleanly and its two folders are verified in place.
   **Submitted 2026-12-06 at 00:21 UTC**, with the conditions below read and holding: `mrc-c2_from_control`, jobs
   25774145 to 25774147, 25774149 and 25774150 (section 10).
5. `submit_cell.sh c2-from-control 6`: three more iterations from the run's manifest at iteration 3, an evaluation
   after 25, 33 and 41 optimizer steps. It has the user's word of 2026-12-07, given after the three evaluations were
   read (the continuation, at the end of this section). **Submitted 2026-12-07 at 03:08 UTC**:
   `mrc-c2_from_control`, jobs 25871622, 25871623 and 25871626 to 25871628 (section 10).

**The user's go-ahead (2026-12-05, about 21:35 UTC), in the user's words.**

- "Approved. Please go ahead with the following sequence (skipping `from-control-smoke`):"
- "1. Deploy commit `ee7c325` to the cluster now while the queue is empty."
- "2. Submit `train-pass-control`."
- "3. Once `train-pass-control` finishes cleanly and `out/train_pass_control_best` + `out/eval_dev300_control_best`
  are verified in place, you have my standing approval to immediately submit `c2-from-control 3` without waiting for
  another prompt (keep the `undo` rows untouched under the 0.55 return floor, and leave false-claim pressure to
  Channel 1 GRPO as drafted)."
- "Please set watchers on `train-pass-control` and then on the 1-, 9-, and 17-step evaluations of `c2_from_control`,
  tracking solved/declared counts alongside `undo` calls, mean actions, and damaged-healthy-object episodes."

**What the go-ahead covers, and what it does not.** It covers the deploy of ee7c325, the submission
`train-pass-control` and, once and without another question, the submission `c2-from-control 3` when the two
conditions below hold. The config is the drafted one: nothing in it is changed for the `undo` rows or for the false
claims. Watching is read-only. Nothing else on the cluster has the user's word: no other submission, no cancellation
of a running job, no change of a config and no second try of a step that failed. The user's standing word of
2026-12-02 on the waiting spare links of a run that has reached its target holds for this run's chain as for the
others.

**How the two conditions are read**, written down before the pass has closed so that the reading is not fitted to
what it finds. If one of them does not hold, the run is not submitted and the user is told what was found.

- **The pass has finished cleanly**: the four part jobs and the closing job have ended, the closing job COMPLETED
  with `mrc-train-pass-complete` in its log, and no log of the pass holds a traceback or a failed shard that a later
  stint did not make good. Preemptions do not count against it: a part goes on from the episodes already written.
- **`out/train_pass_control_best` is in place**: its `evaluation.json` names the adapter
  `out/control_noforks/iteration_014/adapter`, the training suite and the settings of the earlier passes (greedy,
  bf16, 16 actions, a prompt limit of 32,768 tokens), and holds one episode for each of the 2,093 training cases
  with a truth-built sequence, each with its file.
- **`out/eval_dev300_control_best` is in place**: its `evaluation.json` is adopted from
  `out/control_noforks/iteration_014` and holds the control's 300 development episodes unchanged: the same totals
  (218 solved, all of them among the 247 solvable cases), and in every episode the same solved flag, declaration and
  calls.
- **Nothing of the pass is written into the control's own folder.**

**The reading (2026-12-06, 00:19 to 00:25 UTC): all four hold**, and the run was submitted at 00:20:59 UTC. Section
10 has what was read for each. One part of the second condition was read after the submission and not before it:
before it, the count of the episode files (2,093 for 2,093 distinct cases); after it, at 00:24 UTC, that the files'
names are the summary's cases one for one.

**How the result would be read.** Solved of the 247 solvable cases, with the cases gained and lost against the
control's 218, which the driver compares case by case; solved and declared resolved (218 of 218 at the start); the
184 cases the rule expert solves (176) and the 63 only a truth-built sequence repairs (42), where the control's
adapter stops after the first correction and a fork row has the most to teach; and the lines that drifted in every
forked run so far: `undo` calls (49 over the 300 cases at the start), mean actions (4.61), episodes with a damaged
healthy object (18), solved cases handed off (0) and false claims (55). In each update's report: the fork rows by
tool (a `finish` row can only be a claim at a repaired state), the rows from the beam and those at an earlier state.
One pass does not separate 218 from the adapters at 213 to 216, so a count within about five of 218 is no reading of
the count, and the episode lines are what the three evaluations can show.

**The result (2026-12-07, all three evaluations).** The lines above by evaluation, over the 300 development cases
where nothing else is said. The count reads 217, 220 and 222 against the start's 218: each within the five of 218
that the paragraph above set down as no reading of the count, the last two the highest stored counts. The cases only
a truth-built sequence repairs rise from 42 to 48 of 63, and of the 184 cases the rule expert solves 174 to 176 are
solved throughout. All but one solved case are declared resolved in each evaluation, and the false claims stay where
they were. The lines that drifted in every forked run drift here too, more slowly: `undo` calls from 49 to 75, mean
actions from 4.61 to 5.01, episodes with a damaged healthy object from 18 to 22; and after 17 steps 6 episodes
repair every error and then damage a healthy object with one correction more, where the start had none. No fork row
is a `finish`. Section 10 has the three readings; what follows the run is the user's.

| | The start (the control's adapter) | After 1 step | After 9 steps | After 17 steps | After 25 steps | After 33 steps | After 41 steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Solved, of the 247 solvable cases (gained, lost against the start) | 218 | 217 (1, 2) | 220 (7, 5) | 222 (12, 8) | 224 (12, 6) | 216 (11, 13) | 218 (11, 11) |
| Solved in the strict reading | 218 | 217 | 218 | 217 | 217 | 208 | 211 |
| Solved and declared resolved | 218 | 216 | 219 | 221 | 223 | 215 | 216 |
| Solved cases handed off | 0 | 1 | 1 | 1 | 1 | 1 | 2 |
| False claims | 55 | 57 | 53 | 53 | 49 | 55 | 53 |
| Declared unresolved | 27 | 27 | 26 | 26 | 28 | 30 | 30 |
| `undo` calls | 49 | 52 | 62 | 75 | 91 | 109 | 129 |
| Mean actions | 4.61 | 4.72 | 4.94 | 5.01 | 5.14 | 5.29 | 5.47 |
| Episodes with a damaged healthy object | 18 | 21 | 21 | 22 | 20 | 25 | 21 |
| Every error repaired and a healthy object damaged | 0 | 2 | 2 | 6 | 3 | 6 | 5 |
| Episodes at the limit of 16 actions | 0 | 0 | 2 | 0 | 0 | 0 | 1 |
| Cases the rule expert solves, of 184 | 176 | 174 | 175 | 174 | 176 | 170 | 173 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 43 | 45 | 48 | 48 | 46 | 45 |
| Fork rows of the update before it; from the beam at an earlier state; `finish` rows | | 16; 4; 0 | 11; 1; 0 | 17; 5; 0 | 12; 1; 0 | 13; 1; 1 | 13; 2; 1 |
| KL term of the update before it against the control's adapter, lowest and highest step | | 0.0000 | 0.0002; 0.156 | 0.012; 0.048 | 0.079; 0.495 | 0.109; 0.194 | 0.131; 0.285 |
| The cards that wrote the 300 episodes | Blackwell | Blackwell 185, H100 115 | Blackwell | Blackwell | Blackwell | H200 | Blackwell 252, A100 48 |

**The continuation to six iterations (2026-12-07, on the user's word).** The report of the result above closed with
the question "Shall I submit `c2-from-control 6` to continue this run for three more iterations (evaluations after
25, 33 and 41 steps)?", and the user answered "Yes, submit it" at about 03:03 UTC. The word covers that one
submission, which was made at 03:08 UTC with the deployed source, ee7c325, and the config unchanged (section 10).
The run goes on from its own adapter after 17 steps with the optimizer carried, held by the KL term to the control's
adapter as before, and its evaluations after 25, 33 and 41 optimizer steps join the table above as they are written.
Nothing else on the cluster has the user's word; the standing word of 2026-12-02 on the waiting spare links of a run
that has reached its target holds for this chain as for the others.

**How the three further evaluations are read**, written down before the first of them. As the first three: solved of
the 247 solvable cases with the cases gained and lost against the control's 218, and beside it against the run's own
222 after 17 steps. A count within about five of 218 stays no reading of the count; one pass separates a count from
the 218 only at a net gain of about ten to twelve cases (with eight cases lost, twenty gained). The episode lines
are the ones above, and two of them say what more steps keep or cost: the solved cases declared resolved, which held
in all three evaluations here and slipped in the later evaluations of both earlier forked runs, and the episodes
that repair every error and then damage a healthy object, none at the start and 2, 2 and 6 after 1, 9 and 17 steps.
In each update's report: the fork rows by tool, where a `finish` row can only be a claim at a repaired state, the
rows from the beam and those at an earlier state, and the KL term of each step against the control's adapter (0.012
to 0.048 in the third update).

**The first of the three, after 25 steps (2026-12-07): 224, with 12 gained and 6 lost against the control's 218, and
5 gained and 3 lost against the run's own 222.** Six above the 218 on 18 changed cases is not the net gain of ten to
twelve that one pass needs (p 0.24), so the count stays unread; it is the highest stored. Of the two lines named
above, the declarations hold (223 of the 224 solved cases) and the episodes with every error repaired and a healthy
object damaged are 3, where they were 6. The false claims are 49, the lowest of the run; `undo` calls (91) and mean
actions (5.14) go on rising, and 22 episodes end with an `undo` and then `finish`, 19 of them solved. The update's
report: 12 fork rows, none a `finish`, 2 from the beam and 1 of them at an earlier state; the KL term reads 0.079 to
0.495 over its eight steps against the third update's 0.012 to 0.048, on the rows of a rollout whose sampled
episodes were longer and worse than the third's (127 of 256 repaired against 156). Section 10 has the reading; the
evaluations after 33 and 41 steps follow.

**The second of the three, after 33 steps (2026-12-08): 216, with 11 gained and 13 lost against the control's 218,
and 1 gained and 9 lost against the run's own 224.** The count turned down after the highest stored one, as stage
B's and the first arm's did. Against the 218 it is no reading (p 0.84); against the 224 the pairing reads p 0.02,
between two evaluations written on different kinds of card (this one whole on an H200, the one after 25 steps on a
Blackwell card), so one pass does not part the adapter from the card. Of the two lines named above, the declarations
hold (215 of the 216 solved cases), and the episodes with every error repaired and a healthy object damaged are 6
again: all six with a resolved claim, five of them on cases the rule expert solves, which fall to 170 of 184. The
false claims are back at 55; `undo` calls (109), mean actions (5.29) and the episodes with a damaged healthy object
(25) are the highest of the run. The update's report: 13 fork rows, one of them the run's first `finish` (a resolved
claim whose branch ends repaired), 2 from the beam and 1 of them at an earlier state; the KL term reads 0.109 to
0.194 over its eight steps. Section 10 has the reading, and a correction of the card memory written for the third
and fourth updates; the evaluation after 41 steps follows.

**The third of the three, after 41 steps (written 2026-12-08, read 2026-12-12): 218, with 11 gained and 11 lost
against the control's 218.** The run ends at the count of its start, with other cases; against its own 224 it reads
6 gained and 12 lost (p 0.24), against the 216 9 and 7 (p 0.80). Of the two lines named above, the declarations hold
less well than before (216 of the 218 solved cases; two are handed off), and the episodes with every error repaired
and a healthy object damaged are 5, all of them control cases with a resolved claim. `undo` calls (129) and mean
actions (5.47) are the highest of the run, the strict reading is 211, and the KL term of the last update reads 0.131
to 0.285, the highest level of the six. The run is complete: six iterations, 41 optimizer steps and 82 fork rows in
all (25 `correct_parameters`, 22 `undo`, 20 `correct_topology`, 7 `inspect`, 6 `correct_measurements` and 2
`finish`, every one of a branch that ends repaired). Section 10 has the record, and section 14 sets the run beside
four return-only runs from the same adapter.

## 14. The fork run beside four return-only runs from the same adapter (read 2026-12-12)

On 2026-12-12 the user asked for a review of the experiments run on the cluster since 2026-12-08, "including
Screened A and the G-R experiment with a modified training approach". Those runs are other sessions' work, on branch
`codex/gr-prefilter-20261208` (cells `research/hpc/minimal_gr_20261207` and `research/hpc/minimal_gr_b_20261208`;
cluster folders `/scratch/yx3882/minimal_gr_20261207` and `/scratch/yx3882/minimal_gr_b_20261208`), and this section
only reads them, with read-only scripts of this session: nothing of theirs was changed and nothing was written on
the cluster. All four start from the fork run's start, the control's adapter (`control_noforks`, `iteration_014`,
218 of 247), adopt the same stored evaluation of it (the same solved flag and the same calls in 300 of 300 cases),
and keep the fork run's update settings (learning rate 1.5e-05, `beta_kl` 0.04 against the start, eight optimizer
steps an iteration over four cases each, one step for a new optimizer). They differ in the cases drawn and in what
is added to GRPO.

- **Full-suite A and full-suite G-R** (`minimal_gr_20261207`, three iterations each): every iteration draws 16 cases
  under and 16 at or over a return of 0.55 in the start's greedy pass over all 2,550 training cases (771 under,
  1,779 at or over), with no selection by whether a case can be repaired. A is GRPO alone. G-R adds soft targets at
  fork states, the old distribution over the candidate calls tilted by the return of each (the old logit plus the
  return over 0.25), in two channels: Improve, where the own episode returns under 0.55 and an alternative call
  reaches it, and Preserve, where the own episode reaches it. The two weights are set on the first update so that
  the channels' gradient norms are 0.20 and 0.10 of the base gradient's.
- **Screened G-R and Screened A** (`minimal_gr_b_20261208`, six iterations each): the fork run's own six ordered
  draws, 16 cases the start leaves unrepaired and 16 it repairs, of the 2,093 training cases with a successful
  demonstration (309 and 1,784). Screened G-R is G-R with the Improve norm at 0.30. Screened A is GRPO alone on the
  same draws: no forks, no targets, no deterrence rows.

Solved of the 247 solvable development cases, with the cases gained and lost against the start's 218:

| Run | Cases drawn | Added to GRPO | After 1 step | After 9 steps | After 17 steps | After 25 steps | After 33 steps | After 41 steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The fork run (`c2_from_control`, this cell) | the screened pool, six draws | fork rows on the better branch, deterrence rows | 217 (1, 2) | 220 (7, 5) | 222 (12, 8) | 224 (12, 6) | 216 (11, 13) | 218 (11, 11) |
| Screened A | the same six draws | nothing | 215 (0, 3) | 216 (3, 5) | 220 (7, 5) | 220 (8, 6) | 220 (10, 8) | 223 (9, 4) |
| Screened G-R | the same six draws | soft targets at fork states (Improve 0.30, Preserve 0.10) | 217 (1, 2) | 216 (6, 8) | 222 (8, 4) | 217 (5, 6) | 218 (5, 5) | 216 (5, 7) |
| Full-suite A | all 2,550 training cases, three draws | nothing | 217 (1, 2) | 214 (2, 6) | 214 (3, 7) | | | |
| Full-suite G-R | the same three draws | soft targets at fork states (Improve 0.20, Preserve 0.10) | 217 (1, 2) | 214 (1, 5) | 215 (2, 5) | | | |

The lines of the record at each run's last evaluation, and at the highest count of the fork run and of Screened G-R:

| | The start | Fork run, 25 steps | Fork run, 41 steps | Screened A, 41 steps | Screened G-R, 17 steps | Screened G-R, 41 steps | Full-suite A, 17 steps | Full-suite G-R, 17 steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Solved, of the 247 solvable cases | 218 | 224 | 218 | 223 | 222 | 216 | 214 | 215 |
| Solved in the strict reading | 218 | 217 | 211 | 222 | 222 | 216 | 214 | 215 |
| False claims, of the 300 (on solvable cases) | 55 (16) | 49 (11) | 53 (13) | 48 (8) | 52 (12) | 50 (11) | 52 (14) | 54 (15) |
| Declared unresolved | 27 | 28 | 30 | 30 | 26 | 33 | 35 | 31 |
| `undo` calls | 49 | 91 | 129 | 62 | 67 | 55 | 33 | 40 |
| Mean actions | 4.61 | 5.14 | 5.47 | 4.75 | 4.87 | 4.74 | 4.48 | 4.53 |
| Episodes with a damaged healthy object | 18 | 20 | 21 | 17 | 15 | 15 | 15 | 15 |
| Every error repaired and a healthy object damaged | 0 | 3 | 5 | 0 | 1 | 1 | 0 | 0 |
| Cases the rule expert solves, of 184 | 176 | 176 | 173 | 177 | 175 | 172 | 177 | 177 |
| Cases only a truth-built sequence repairs, of 63 | 42 | 48 | 45 | 46 | 47 | 44 | 37 | 38 |
| Mean reward over the 300 | 0.564 | 0.583 | 0.550 | 0.593 | 0.581 | 0.565 | 0.561 | 0.562 |

- **No run is separated from the start, or from another run, in one pass.** The 24 counts lie between 214 and 224,
  and the smallest p against the start is 0.22. Between two runs after the same number of steps the smallest is
  0.065 (Screened A's 223 against Screened G-R's 216 after 41 steps: 9 cases only the first solves, 2 only the
  second), then 0.092 (the fork run's 224 against Screened G-R's 217 after 25 steps: 10 and 3). Between consecutive
  evaluations of one of the three runs on the six draws, 2 to 16 cases change their solved flag. The mean of a run's
  counts: the fork run 219.5, Screened A 219.0, Screened G-R 217.7, full-suite A 215.0, full-suite G-R 215.3. Over
  all 24 evaluations 131 cases are gained and 135 lost against the start, 5.5 and 5.6 an evaluation.
- **The cases that move.** 187 of the 247 are solved by the start and by all 24 evaluations, 11 by neither the start
  nor any of them, and 49 change in at least one: 31 that the start solves and 18 that it leaves. Of the 18 only
  three are solved in more than half of the 24 (`r0_c35a1e4bfa40` in 21, `r0_7f542ba59050` in 16, `r0_541cab424867`
  in 13), and of the 31 only three are lost in more than half (`r0_a73e92f976d4` is solved in 7, `r0_c2b40c5df2b0`
  in 8, `r0_ee184f6d4f8c` in 10). So what most of the 24 agree on is the start's count again: each evaluation gains
  another part of the 18 and loses another part of the 31. The start and the 24 together solve 236 of the 247; by
  run the union reads 234 (fork run), 229 (Screened A), 228 (Screened G-R) and 220 (each full-suite run). A union is
  the best of many passes, not a count one adapter reaches.
- **The cases drawn matter more than what is added to GRPO.** After 17 steps the screened draws read 220 (A) and 222
  (G-R) with 7 and 8 of the start's 29 unsolved cases gained; the full-suite draws read 214 and 215 with 3 and 2
  gained. Screened against full-suite after 17 steps: for A, 11 cases only the screened run solves and 5 only the
  full-suite run (p 0.21); for G-R, 12 and 5 (p 0.14). The full-suite runs lose by hand-offs: 12 of full-suite A's
  15 lost episodes over its three evaluations and 8 of full-suite G-R's 12 end declared unresolved, and declared
  unresolved rises from 27 to 35 and 31. Of the 771 full-suite cases under 0.55, 456 have no successful
  demonstration, and of the 16 drawn in each iteration only 9, 3 and 8 are of the screened pool. My reading: on a
  case nothing repairs the best return is a hand-off, so those draws teach declining, and the policy does not tell
  such a case from one it could repair.
- **On the same draws the three runs differ only by their updates, and the fork run's sampled policy falls behind.**
  The fork run, Screened A and Screened G-R drew the same 32 cases in every iteration, and their first rollouts are
  the same sample for sample (mean return 0.298), so the later rollouts pair case by case. Mean return of the 256
  sampled episodes of the adapters after 1, 9, 17, 25 and 33 steps: the fork run 0.337, 0.369, 0.162, 0.261 and
  0.191; Screened A 0.316, 0.319, 0.199, 0.359 and 0.415; Screened G-R 0.315, 0.349, 0.252, 0.369 and 0.420. The
  fork run lies 0.098 under Screened A after 25 steps (standard error 0.042) and 0.224 under it after 33 (0.056);
  Screened A and Screened G-R lie within 0.053 of each other in every rollout, at most about 1.2 standard errors.
  After 33 steps, on the 16 drawn cases the start repairs, 95 of the fork run's 128 samples reach 0.55, 119 of
  Screened A's and 111 of Screened G-R's. The KL term against the start reads 0.08 to 0.50, 0.11 to 0.19 and 0.13 to
  0.29 in the fork run's last three updates, 0.001 to 0.059 over Screened A's six, 0.001 to 0.040 over Screened
  G-R's and 0.0001 to 0.011 in the full-suite runs. On the identical rows of the first update the fork run's
  gradient norm is 3.54 where Screened A's is 0.53: its 23 supervised rows (16 fork rows and 7 deterrence rows) set
  the direction of the step. Which of the two kinds of row, or their weight, makes the drift is not parted by these
  runs: the fork run is the only one with either.
- **G-R's two channels add nothing these readings show.** Screened A against Screened G-R after 1, 9, 17, 25, 33 and
  41 steps: 215 and 217, 216 and 216, 220 and 222, 220 and 217, 220 and 218, 223 and 216; full-suite A against
  full-suite G-R: 217 and 217, 214 and 214, 214 and 215. The Preserve channel has almost nothing to move: in its 71
  to 91 target groups an iteration the old policy already puts 0.96 to 0.99 of the candidates' mass on calls that
  reach 0.55 (total variation to the target 0.007 to 0.038). The Improve channel, 20 to 43 target groups an
  iteration in the screened run and 4 to 11 in the full-suite run, has the mass on such calls at 0.03 to 0.10 in the
  old policy and at 0.43 to 0.60 in the target, and is set to 0.30 of the base gradient's norm on the first update
  only (the weights the steps really had are in the next item). The other session's own ablation
  (`/scratch/yx3882/gr_ablate_20261212`) replays Screened G-R's update of steps 18 to 25 from its
  adapter after 17 steps on the same rollouts with both channels off: 220, where the run reads 217 (4 cases only the
  ablation solves, 1 only the run). The channels cost a fork phase of 1.3 to 3.0 hours an iteration and updates of
  4.1 to 5.1 hours where Screened A's take 1.6 to 3.0.
- **What G-R's channels weighed in the steps, and how far the policy moved at their states (read 2026-12-12, after
  the review).** The two coefficients are frozen from the first update. In the screened run the Improve gradient's
  norm is 385 on that update and 47 in the first step of the next one, so its share of the base gradient's norm, set
  to 0.30 on the first step, has a median of 0.05 over the 41 steps: under 0.10 in 29 steps, 0.00 in 9 of them (7
  with no Improve group in the step's four cases), at or over 0.30 in 6. In the full-suite run the Improve channel
  has groups in 5 of the 16 steps after the first (shares 3.87, 1.10, 0.66, 0.30 and 0.00), and the Preserve channel
  is over the base gradient's norm in 7 of the 16 (32.8 and 23.9 times it in the first steps of the second and third
  update). The step reports hold the student's distribution over a group's candidates at the moment the group's step
  comes up, that is after zero to seven steps on other cases. Over the 112 Improve groups of the second to eighth
  steps in the screened run the mass on calls that reach 0.55 has moved by +0.010 on average (by step from -0.019 to
  +0.064) where the targets ask for +0.40 (by step from +0.32 to +0.47); on the Preserve groups the mass on the old
  first call has moved by -0.006 to +0.013. The student after a group's own step is not stored in these reports
  (corrected 2026-12-12: I first wrote here that I had found no later scoring of it; there is one, for the
  full-suite run's first update, in the item after this one). The targets themselves would do more: the forked
  episode is the greedy one, of the 86 drawn cases
  whose greedy episode stays under 0.55 in the six iterations 66 have a rescuing call, in 97 of their 176 Improve
  groups the target's first call reaches 0.55 (the other session's check before the run: 119 of 177), and 56 of the
  66 cases have such a group. In the full-suite run 12 of the 47 such cases have a rescuing call (26 Improve groups,
  14 with such a target, in 9 cases). So these runs show that the channels as weighed change nothing; they do not
  show what a student fitted to these targets would do (my reading).
- **The other session's re-scoring after the full-suite run's first update (found 2026-12-12; it corrects the item
  above).** `research/minimal_env/probe_gr.py` scores an adapter again on one iteration's frozen target groups and
  decodes a free greedy call at each. Its outputs for the first update of the full-suite run, one optimizer step at
  the designed weights (Improve 0.20 and Preserve 0.10 of the base gradient's norm), are `probe_1_A.json` and
  `probe_1_G-R.json` under `/scratch/yx3882/minimal_gr_20261207/audit/seed_20261202`: the same 79 groups for both
  students, 11 Improve groups of 6 cases and 68 Preserve groups of 16 cases. On the Improve groups the mass on calls
  that reach 0.55 is 0.072 before the step and 0.455 in the target; after it, 0.103 in G-R's student and 0.112 in the
  student of GRPO alone, that is 0.031 and 0.040 of the 0.383 the targets ask for. The first call reaches 0.55 in 0
  groups before, in 5 by the target, in 2 for G-R's student and in 1 for GRPO's; the old first call's mass goes from
  0.866 to 0.830 and 0.820. The freely decoded greedy call changed at 2 and at 1 groups, each time to a rescuing call
  of the candidate set, and at no Preserve group; the candidate set holds 0.94 of the policy's probability at Improve
  groups and 0.98 at Preserve groups. On the Preserve groups neither student moved (the first call the same in 68 of
  68, its mass 0.973 before and 0.971 and 0.972 after). So one step at the designed weight moves G-R's student no
  further toward the targets than GRPO alone moves its own. That agrees with the reading above and does not change it.
- **A probe of the targets themselves is drafted, not deployed (2026-12-12).** The user asked for it ("Yes, draft
  it"). It trains the control's adapter on the Improve targets alone, on 33 of the screened run's 66 Improve cases,
  and reads the student at the other 33 and at 36 Preserve cases, on the run's stored fork states. Branch
  `claude/fork-target-probe-20261212` (81b4ddc, on the other session's c7d78bb; committed and not pushed, because that
  base is not on the remote), code `research/minimal_env/fork_target_probe.py`, cell
  `research/hpc/fork_target_probe_20261212` with its README. About 11 to 13 card-hours a run by estimate. Nothing of
  it is on the cluster.
- **What the lost and the gained episodes look like.** On the cases solved by both the start and an evaluation, the
  episode is longer than the start's in 7, 17, 32, 41, 46 and 63 cases for the fork run, in 6, 11, 18, 18, 17 and 21
  for Screened A, in 7, 10, 23, 18, 14 and 16 for Screened G-R, and in 3 to 8 for the full-suite runs. The gained
  episodes mostly go on where the start claimed resolved with errors left (19 of the fork run's 54 gained episodes
  over its six evaluations, 15 of Screened A's 37, 13 of Screened G-R's 30). The lost ones keep a correction the
  case did not need, every error repaired and a healthy object damaged (20 of the fork run's 45, 8 of Screened A's
  31, 6 of Screened G-R's 32), or decline (16, 11 and 18). Two examples from Screened A: `r0_c2b40c5df2b0`
  (`control_meter`), where the start looks, corrects a meter, takes it back and corrects two meters, and the adapter
  after 1 step fits a line after the `undo` and keeps it; `r0_ee184f6d4f8c` (`rx2_distant`), where the start fits
  lines 5 and 18, and the adapter after 17 steps takes the second fit back and fits line 19. My reading, not a
  finding: these updates move a propensity, one correction more on the screened draws and declining on the
  full-suite draws, more than they move a decision made on the evidence of the case; the gains and the losses are
  the two sides of it.
- **Cost**, an iteration, by the files' own times: the fork run 9 to 12.5 card-hours on one card; Screened A about
  4.8 (collection and evaluation on two cards, the update on one); full-suite A 4.2 to 4.8; the G-R runs add the
  fork phase and the longer updates.
- **What follows, as my reading for the user; nothing is submitted.** One pass over the 247 cases cannot part
  differences under about nine cases, and every difference between these runs is under it; the start's greedy pass
  over the 2,093 training cases with a demonstration (`train_pass_control_best`: 1,784 repaired, 309 left) is a
  second measure with seven times the cases for any adapter that is passed over the same cases; 1,901 of them were
  not drawn by the three runs on the six draws. Every adapter here descends from the supervised model trained on the
  demonstrations of these cases, so such a pass pairs adapters and is not a development result. Of the stored
  adapters Screened A's last is the one to build on: 223 with 222 in the strict reading, the fewest false claims
  (48), no episode with every error repaired and a healthy object damaged, the highest mean reward (0.593), the
  least drift and the lowest cost. G-R as built and the fork rows as built are not worth more iterations: the first
  adds nothing measurable, the second gains early and then drifts. Every further run should keep the six ordered
  draws, so that its rollouts pair with these.

## 15. Stops where the estimator's test passes: does what the model reads still show the error? (read 2026-12-13)

The question came out of the user's two questions of 2026-12-12: whether GRPO alone is too thin a method for a
paper, and how to break through on the cases no experiment solves. The 48 stored evaluations of the development
suite solve 240 of the 247 solvable cases between them, 126 are solved by every one, 219 by at least half and 7 by
none. Five of the seven end with the estimator's test passing (four in 48 of 48 evaluations, one in 41), where a
model that finishes on that test has no reason to go on. Whether such a stop can be told from a repaired one by
what the model reads decides which ceiling a paper prints; it was the first step of the path I gave the user, and
their word was "Yes, run step 1" (2026-12-13). The read ran on this computer. Nothing was submitted and nothing was
written on the cluster: the stored episodes were copied read-only on 2026-12-13 at 05:41 UTC (16,665 episode files,
the 48 development evaluations and the control's training pass).

**Code and outputs.** `research/minimal_env/passing_stops.py` (6 tests in `test_passing_stops.py`), on top of
`stopping_states.py` and `evidence_probe.py`. `replay` replays the unrepaired episodes of every stored evaluation,
equal episodes once. `read` fits the evidence probes on one adapter's training pass, out of fold (5 folds grouped
by case), and reads them at the stops. `trial` fits lines once more at stops where the test passes and takes each
fit back. The outputs are under `output/evidence_read_20261213` (not tracked). The probes and the trial fits are
measurements with the truth beside them: none is a rule for demonstrations, a controller or a screen, and nothing
of them reaches a prompt or a training row.

**What was replayed**, every episode reproducing its stored calls, results and score: the development pass of the
control's last adapter (`control_noforks`, `iteration_014`), 300 of 300; its training pass
(`train_pass_control_best`), 2,093 of 2,093; and of the 48 evaluations the 1,651 episodes that leave a solvable
case unrepaired, 610 of them distinct.

**Where the control's episodes stop.** "A way on" is a truth-built continuation that repairs the case, from the
stop or after an `undo`.

| Stops | Development, the 247 solvable | Development, the other 53 | Training pass |
| --- | --- | --- | --- |
| Repaired | 218 (the test passes at 204, fails at 14) | 0 | 1,784 (1,677 and 107) |
| Unrepaired, the test fails | 17: declared unresolved 13, resolved 4; a way on from the stop 9, after an `undo` 8 | 15: declared unresolved 14 | 170: declared unresolved 148, resolved 22; from the stop 78, after an `undo` 89, none 3 |
| Unrepaired, the test passes | 12, all declared resolved; from the stop 5, after an `undo` 7 | 38, all declared resolved; no way on in 37 | 139: declared resolved 138; from the stop 84, after an `undo` 54, none 1 |
| What the stops with the test passing leave | a line 7, a breaker 5 | a line 38 | a line 89, a breaker 33, a breaker and a line 1, a meter 2, every error repaired and a healthy object changed 14 |

**At the stop itself, what the model has in front of it separates few of these stops.** The state probe scores
"unrepaired" from columns of the observation (the estimate's test, the largest residuals, line multipliers and
breaker scores, what the last change did) and flags a stop over the level that flags 5% of the training pass's
repaired finishes. Four readings: the tables as shown at the stop; the same with the counts of the episode so far
(actions used, corrections in effect); and both with the substation estimate of the current version, which is one
`inspect` away.

| Stops where the test passes | Stops | Flagged: as shown | as shown, with counts | with a look | with a look and counts |
| --- | --- | --- | --- | --- | --- |
| Training pass, unrepaired | 139 | 29 | 52 | 73 | 86 |
| Training pass, repaired | 1,677 | 67 | 69 | 67 | 69 |
| Development, unrepaired (the 247) | 12 | 1 | 4 | 6 | 7 |
| Development, repaired | 204 | 4 | 11 | 5 | 6 |
| Development, unrepaired (the other 53) | 38 | 5 | 11 | 11 | 13 |
| The 48 evaluations, unrepaired | 625 (127 distinct, 51 cases) | 147 | 261 | 320 | 403 |

The area under the curve among the stops where the test passes is 0.74, 0.82, 0.83 and 0.87 on the training pass
and 0.63, 0.67, 0.77 and 0.78 on the development pass. Where the test fails the probe adds nothing to the test: it
flags 157 to 166 of the 170 such training stops, 17 of 17 and 15 of 15 on the development pass and 1,007 to 1,017
of 1,026 over the 48 evaluations. The best single columns are both of the substation estimate (the largest breaker
score, 0.77 on the training pass and 0.72 on the development pass; the substation chi-square over its threshold,
0.75 and 0.73); the largest line multiplier reads 0.71 and 0.53, and the chi-square, the largest residual and what
the last change did read 0.41 to 0.63.

**The model never looks at the breakers of the version it finishes on.** At the stops where the test passes, the
breaker table of the current version is in front of the model at 0 of the 1,816 of the training pass, 0 of the 216
of the development pass and 0 of the 625 unrepaired ones of the 48 evaluations. That table is where a breaker left
shows:

| | Training pass | Development (the 247) | The 48 evaluations |
| --- | --- | --- | --- |
| Unrepaired stops that leave a breaker | 96 | 11 | 648 (40 cases) |
| ... with its table not shown | 93 | 10 | 557 |
| ... and the breaker left alone at the largest score of that table | 72 | 8 | 413 |
| of them, the test fails (a way on from the stop, after an `undo`) | 42 (36, 6) | 4 (4, 0) | 255 (220, 35) |
| of them, the test passes (from the stop, after an `undo`) | 30 (15, 15) | 4 (0, 4) | 158 (1, 157) |
| Stops with the test passing that leave a breaker: largest breaker score over 5 | 32 of 34 | 4 of 5 | 158 of 187 |
| Repaired finishes with the test passing: largest breaker score over 5 | 36 of 1,677 | 9 of 204 | |

So one look separates the breaker cases almost completely, and it is the largest single group: 72 of the 309
unrepaired training stops, 8 of the control's 29 unrepaired development cases, 413 of the 1,651 unrepaired episodes
of the 48 evaluations. Where the test fails (42, 4, 255) the model declares unresolved with the wrong breaker first
in a table it did not open, as in `r0_086cbd0c49c4` and `r0_ded57e1e226d` (`cb2_mixed`: one breaker opened, a line
fit refused, `finish` unresolved, `CB_12_B1_L1213` first at a score of 12). One development stop does not show
this way: in `r0_2546ce486b9d` an earlier fit of healthy line 8 has absorbed the breaker error (score 1.5, 35th
candidate).

**A line left with the test passing: the tables show about a third, and one more fit shows most of the rest.**
Flagged by the four readings, by what the stop leaves:

| Left at a stop where the test passes | Training pass | Development (the 247) | The 48 evaluations |
| --- | --- | --- | --- |
| A line | 89: 14, 26, 33, 43 | 7: 0, 3, 2, 3 | 330: 36, 139, 122, 158 |
| A breaker | 33: 9, 17, 32, 32 | 5: 1, 1, 4, 4 | 186: 31, 40, 157, 157 |
| Every error repaired, a healthy object changed | 14: 6, 9, 6, 10 | 0 | 105: 79, 81, 39, 86 |

The line left has the largest multiplier of its table at 35 of the 89, 3 of the 7 and 111 of the 330. Its level
says little: on the training pass its multiplier has the median 2.00 (a quarter under 1.56, a tenth over 3.60, none
over 5), and the largest multiplier at a repaired finish has the median 2.28 (a tenth over 2.94). These are errors
on lightly loaded lines: 75 of the 92 wrong lines are lines 16 to 20, and at two stops the model's values are far
from the clean ones with the test passing (`r0_8c4965543d5c`, line 19: r 0.221 and x 0.200 against 0.039 and 0.085;
`r0_1646218543f6`, line 16: r 0.032 and x 0.085 against 0.011 and 0.212).

`correct_parameters` reads the repeated scans, which no table shows, so a fit can show what the stop does not.
`trial` fitted, at every stop where the test passes, the three lines with the largest multipliers and every line
the truth says is wrong, and took each fit back. Read as the model would read it: the shift (the larger of
|ln(R after / R before)| and |ln(X after / X before)|) and the fall of the chi-square. "Shows a change" is both
over the levels that 5% of the fits of healthy lines at repaired finishes exceed.

| | Development pass (216 stops of the 247) | Training pass (the 139 unrepaired, 500 of the 1,677 repaired) |
| --- | --- | --- |
| The two levels: shift, fall of the chi-square | 0.33 (a factor 1.39), 2.23 | 0.28 (a factor 1.33), 2.20 |
| Repaired finishes, the largest-multiplier line fitted | 204: 22 refused; 44 of the 182 accepted leave the healthy line outside tolerance | 500: 73 refused; 89 of the 427 accepted leave it outside tolerance |
| Repaired finishes where a fit of the top 1, 2, 3 lines shows a change | 1, 1, 2 of 204 | 4, 7, 10 of 500 |
| Stops that leave a line | 7 | 90 |
| ... the wrong line among the top 1, 2, 3 | 3, 6, 6 | 35, 48, 53 |
| ... a fit of the top 1, 2, 3 repairs the case | 2, 4, 4 | 28, 40, 44 |
| ... and shows a change | 2, 4, 4 | 24, 32, 36 |
| Fits of the wrong line, wherever it stands | 7: 1 refused, 5 repair the case | 92: 4 refused, 63 repair the case (shift over its level in 62, the fall in 45, both in 44) |

A fit of a healthy line at a repaired finish moves it little (shift: median 0.03, a tenth over 0.18), but the
tolerance is absolute and 22% of the accepted ones end outside it (284 of 1,295 on the training pass: 33% to 65% on
lines 14, 18, 19 and 20, 12% to 29% on the others). A fit of the wrong line moves it by a median factor of 3.4
(shift 1.23) and the chi-square falls by a median 2.9. So on the training pass one more fit of the first line, kept
whatever it shows, would undo 18% of the repaired finishes (89 of 500 sampled, about 300 of the 1,677) to repair
28 of the 90 stops that leave a line. Kept only where it shows a change, it would stay at 4 of 500 repaired
finishes (one of them with the line outside tolerance) and repair 24 of the 90. Over the 48 evaluations, 332 stops
with the test passing leave a line (16 cases): a fit of the top 1, 2, 3 lines repairs 52, 130 and 140 of them (6
cases), each time showing a change.

**The control's 29 unrepaired solvable cases, by what would show the error.**

| Group | Cases | Which |
| --- | --- | --- |
| A look: the breaker left is first in a table the model did not open | 8 | the test passes, a way on after an `undo`: `r0_4a9088b1e7b2`, `r0_72c33dbda5f8`, `r0_ea0fd1033801`, `r0_fad53590c254`; the test fails, from the stop: `r0_086cbd0c49c4`, `r0_270fcc1c6800`, `r0_ded57e1e226d`, `r0_e916c7abf277` |
| One more fit of the first or second line repairs the case and shows a change | 4 | `r0_7f542ba59050` and `r0_9c85ff49a8e0` (first), `r0_1646218543f6` and `r0_fb40b893a044` (second) |
| The test passes, the line is first in the table, its fit is refused in this order | 1 | `r0_da58f3ffd54e` |
| The test passes, an earlier fit of a healthy line hides the breaker | 1 | `r0_2546ce486b9d` |
| The test passes and nothing the model can read shows the error | 2 | `r0_220e9e133e72`, `r0_8c4965543d5c` |
| The test fails and the model stops; a way on from the stop | 5 | `r0_007c37519b53`, `r0_541cab424867`, `r0_54ca6c4b445c`, `r0_d9e94844595d`, `r0_da130a141d41` (the second, fourth and fifth claim resolved, as does `r0_34bc891080a4` below) |
| The test fails and the model stops; a way on only after an `undo` | 8 | `r0_1b950eb7a106`, `r0_34bc891080a4`, `r0_61ff59be19e0`, `r0_8e583286604f`, `r0_c35a1e4bfa40`, `r0_d17f8671b359`, `r0_e4795a2919c4`, `r0_fec4957bd714` |

In 10 of the last 13 the object left is the candidate probe's first.

**The seven cases no evaluation solves.**

| Case | Class | How the 48 evaluations end | What the evidence says |
| --- | --- | --- | --- |
| `r0_8c4965543d5c` | `meter_rx2` | the test passes in 48; line 19 never fitted | Nothing: line 19 is the 12th line by multiplier (0.77), no reading flags the stop, and the fit that repairs it raises the chi-square by 2.2. Only fitting line after line would find it. |
| `r0_220e9e133e72` | `rx2_adjacent` | the test passes in 48; line 20 fitted, 0.117 off in x against a tolerance of 0.101 | Nothing: the order 13 then 20 ends at a chi-square of 82.0 and the order 20 then 13, which repairs, at 80.6, both passing; a second fit of line 20 changes nothing; at the start line 13 is first (9.19) and line 20 fourth (7.37). |
| `r0_1646218543f6` | `meter_rx2` | the test passes in 48; line 16 never fitted | Only after a fit: line 16 is second by multiplier (2.52) and the stop is flagged only with the counts (28 of 48); its fit changes x by a factor 2.3, lowers the chi-square by 6.3 and repairs the case in 48 of 48. |
| `r0_da58f3ffd54e` | `rx2_distant` | the test passes in 48; line 18 never fitted | Clearly: line 18 is first at 3.46 against 1.72, and three of the four readings flag the stop in 48 of 48. After the fit of line 2 its fit is refused; 18 then 2 repairs. A way on needs the `undo`. |
| `r0_72c33dbda5f8` | `cb2_dangling` | the test passes in 41 | Clearly, after a look: `CB_2R2_2R3` is first at a score of 44, the substation chi-square is 7.2 times its threshold; flagged in 41 of 41 with a look, in 0 without. A way on needs the `undo`. |
| `r0_61ff59be19e0` | `cb2_split` | the test fails in 48 (declared unresolved in 45) | That it is unrepaired, not where to go. At the start three breakers share the largest score (151.4), the wrong `CB_4_N1_N2` and two healthy ones; all 48 evaluations open `CB_9_N1_N2` first, and the way on is an `undo` to the start. |
| `r0_fec4957bd714` | `rx2_adjacent` | the test fails in 48 (declared unresolved in 33) | That it is unrepaired, not where to go. At the start healthy lines 2 and 1 stand first (42.8, 42.2; the wrong lines 5 and 4 are third and fifth); all 48 evaluations fit line 1 first, and the fits of healthy lines 1 and 3 lower the chi-square from 33.6 to 18.1 to 3.6 times its threshold. Both orders of 4 and 5 repair it from the start. |

**The other 53 cases.** No evaluation repairs any of them. The control claims resolved on 38 with the test passing,
and the readings flag 5 to 13 of those 38. One more fit does not help there: of 42 fits of the wrong line 12 are
refused, 21 of the 30 accepted move it by under 1%, and none ends within tolerance. Truth-built continuations from
the control's stops repair two of the 53 by fitting a line a second time (`r0_1a82e45a030d`: lines 4, 7, 4;
`r0_fc36e927b851`: line 3 again after the others), so 247 is the count of the reference search, which makes each
truth correction once, and not a bound.

**What this says (my reading).**

- **The ceiling.** Two of the 247 are out of reach of anything that reads the observation and does not try every
  line or order (`r0_8c4965543d5c`, `r0_220e9e133e72`): 245. In `r0_1646218543f6` the error shows only through a
  fit of the second-ranked line, which a model can make at the cost of an action: 244 without it. The two with the
  test failing are route problems: every evaluation makes the same first correction on each, on an object that
  stands level with or ahead of the wrong one, and this read does not say whether a policy can learn the way back. So
  the four cases where every evaluation stops with the test passing are not one group, as I had counted them
  (243): one is plain in the table, one shows after a fit, two do not show.
- **Why the stop looked unseparable.** The model does not gather the evidence. It finishes without a look at the
  breakers of the version it ends on (at none of the stops with the test passing in the three sets) and it does not
  fit again once the test passes. With a look and one fit, 12 of the control's 29 unrepaired solvable cases show
  the error (8 and 4), and on the training pass 72 and 36 to 44 of 309.
- **The gains and losses of the runs so far.** Sections 13 and 14 read the fork run's and the return-only runs'
  losses as kept corrections the case did not need, beside gains where a false claim was gone on from. This read
  puts numbers on both sides of that one propensity (89 of 500 against 28 of 90 for one more fit) and shows that
  what the fit returns separates them (4 of 500 against 24 of 90). The update moved how often the model fits
  again, not what it does with the answer. (Section 16 corrects the last sentence for the fork run from the
  control: the kept share of forced fits of healthy lines rose too.)
- **Decisions for RL** (the user's list of 2026-10-28): the look before `finish` and after a breaker correction;
  keeping or taking back a fit by its shift and the fall of the chi-square; the order after a refused fit
  (`r0_da58f3ffd54e`, and the 8 that need an `undo`); going on when the test fails and the object is first (5);
  and declining to claim on the other 53, where the evidence flags at most a third of the 38 false claims.
- **Limits of the read.** The probes are weak learners on hand-made columns: a flag shows that the evidence
  carries the error, no flag bounds nothing. The trial fits were made on the control's stops, one adapter; the
  levels come from its repaired finishes. The count of what a look would gain assumes the model then corrects the
  breaker it sees first, as it does in stored episodes that solve such cases (`r0_fad53590c254`: look, open, look,
  open, in 14 of the 16 evaluations that solve it); that was not measured here (section 16 reads it from the
  stored forks). Nothing here is a development result: no adapter was trained or evaluated.

## 16. What a forced look and a forced fit did at the stops: the stored one-step forks, read with the truth (read 2026-12-13)

Section 15 left one count on an assumption: that a model shown the breaker table of the version it finishes on
corrects the breaker it sees first. The runs with forks have stored the answer for the adapters they forked. At every
state of an adapter's greedy episode each other tool was forced once (the model writes the arguments) and the model
went on greedily, so the branches of the last state say what one more look, fit, correction or `undo` led to at that
stop. My closing question to the user was whether to read those records; their word was "Yes, read them" (2026-12-13).
The read ran on this computer. Nothing was submitted and nothing was written on the cluster: the fork records were
copied read-only on 2026-12-13 at 20:32 UTC (1,550 case files of 54 stores).

**Code and outputs.** `research/minimal_env/fork_stops.py` (14 tests in `test_fork_stops.py`), on top of
`stopping_states.py` and `passing_stops.py`. `replay` runs every stored own episode and every stored branch of its
last state again in the numerical kernel (no model: the stored calls are replayed), checks calls, results and scores
against the stored ones, and labels the stop and each branch with the truth: what is left, what is damaged, what the
forced step showed or changed, what the model did next and how the branch ended. `read` groups the stops by adapter
and tabulates. `looks` counts the looks in stored evaluations. The outputs are under
`output/evidence_read_20261213/fork_stops` (not tracked). A forced step is an intervention of the harness and the
truth is the scorer: the tables are measurements, none is a rule for demonstrations, a controller or a screen, and
nothing of them reaches a prompt or a training row.

**What was replayed.** 1,224 records of 37 stores, 688 cases (639 of the training suite, 49 of the development suite
in `probe_dev`), every own episode reproducing its stored calls, results and score. Of the 6,186 stored branches at
the stops, the 3,997 that ran a call the model wrote were replayed step by step, all as stored (a `finish` branch, a
look at tables already shown and a branch that ended at a refused forced call hold nothing to replay). Left out: the
38 records of 8 smoke stores, and the 288 records of the two G-R runs' 9 stores, which hold no continuation. Every
forked case is one a truth-built sequence repairs. An own episode that two stores of one adapter hold counts once:
1,162 records, 1,140 of them ending with `finish` (the other 22 end without one). 956 of those stops have stored
branches (`c1_from_sft` and `c1_from_stageb` do not fork a case their adapter repairs: 184 stops). The runs do not
fork a state that follows two or more refused calls in a row; 75 stops of that kind are read at the latest forked
state with the same environment state (the refused calls changed nothing).

**The adapters.** "Stops" below are stops with stored branches.

| Group | Adapter | Records | Stops | Repaired | Unrepaired |
| --- | --- | --- | --- | --- | --- |
| Supervised | the supervised adapter (iteration 0 of stage B and of `c1_from_sft`, `probe_train`, `probe_dev`) | 183 | 178 | 15 | 163 |
| Control | `control_noforks`, `iteration_014` (iteration 0 of `c2_from_control`) | 32 | 32 | 16 | 16 |
| Fork run from the control | `c2_from_control` after 1, 9, 17, 25 and 33 fork steps | 160 | 160 | 97 | 63 |
| Other fork-trained | stage B iterations 1 to 8, `c1_from_sft` 1 to 8, `c1_from_stageb`, `c1_deterrence`, `c2_accuracy` | 787 | 586 | 259 | 327 |
| All | | 1,162 | 956 | 387 | 569 |

The probes and the runs drew by what their adapter leaves unrepaired, so the shares of repaired stops say nothing
about the adapters. The control's 32 own episodes are those of its training pass as section 15 replayed it (the same
tools in the same order and the same outcome, 32 of 32). The breaker table of the current version is in front of the
model at 51 of the 956 stops.

**A look costs a repaired finish nothing.** A forced `inspect` at the last state of an episode that ends repaired:

| Group | Repaired finishes | Looks that ran | Next call `finish` resolved | `finish` unresolved | A correction | Still repaired at the end |
| --- | --- | --- | --- | --- | --- | --- |
| Supervised | 15 | 15 | 15 | 0 | 0 | 15 |
| Control | 16 | 16 | 16 | 0 | 0 | 16 |
| Fork run from the control | 97 | 96 | 95 | 0 | 1 | 96 |
| Other fork-trained | 259 | 258 | 250 | 4 | 4 | 256 |
| All | 387 | 385 | 376 | 4 | 5 | 383 |

The largest breaker score of the table such a look shows is over 5 at 10 of the 385. Over all stops where the test
passes and the table shows no wrong breaker, 534 of 546 looks are followed by `finish` resolved.

**Where a breaker is left and nothing else is damaged, the model corrects it once it has looked.** "First" is a look
that shows a wrong breaker alone at the largest score of the table; "corrected" is a correction of it in the
continuation, with the ones made at the very next call in brackets.

| Group | The test fails: stops | First | Corrected | Repaired | The test passes: stops | First | Corrected | Repaired |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supervised | 49 | 38 | 38 (37) | 36 | 8 | 8 | 6 (6) | 6 |
| Control | 3 | 2 | 2 (1) | 2 | 1 | 1 | 1 (1) | 1 |
| Fork run from the control | 7 | 5 | 4 (2) | 4 | 3 | 3 | 3 (3) | 3 |
| Other fork-trained | 44 | 29 | 28 (24) | 28 | 16 | 14 | 14 (14) | 14 |
| All | 103 | 74 | 72 (64) | 70 | 28 | 26 | 24 (24) | 24 |

Over the 131 stops the look shows the wrong breaker first in 100, the model corrects it in 96 (at its next call in 88;
in 7 after one or two fits the environment refuses, in 1 after a meter correction it takes back) and the case ends
repaired in 94. In 27 more looks a wrong breaker is in the table without standing first (26 with the test failing, 20
of them repaired). By stop, the forced look repairs 114 of the 131 (90 of 103 and 24 of 28). A forced
`correct_topology` without the look is refused at 40 of the 131 and repairs 68. What the model does with a breaker it
sees follows the score: where the test passes and the wrong breaker stands first (65 looks, the stops of the next
paragraph included), it corrects it at the next call in 50 of the 57 looks that show a score over 7.5 and in 1 of the
8 at 7.5 or less, where it claims resolved in 6.

**Where an earlier fit stands in the breaker's place, the look comes too late.** At 69 stops a breaker is left and a
healthy object is damaged (none of the control's 32 stops is of this kind); where the test passes (41) the damage is a
fitted line in 40, the line of a wrong breaker stands fitted outside tolerance at 34, and a wrong breaker would be
first in the unopened table at 39.

| Group | The test fails: stops | First | Corrected at the next call | Repaired | The test passes: stops | First | Corrected at the next call | Repaired |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supervised | 10 | 7 | 6 | 0 | 14 | 13 | 6 | 0 |
| Fork run from the control | 3 | 2 | 2 | 0 | 6 | 6 | 4 | 0 |
| Other fork-trained | 15 | 4 | 1 | 0 | 21 | 20 | 17 | 0 |
| All | 28 | 13 | 9 | 0 | 41 | 39 | 27 | 0 |

The look shows the wrong breaker first in 52 of 65 looks and the model corrects it at the next call in 36; no branch
ends repaired, and 29 end with no error left and the damage in place. At the 41 stops where the test passes:

- After the look the model corrects the breaker at its next call in 27 of the 39 looks that show it first and claims
  resolved at once in 8. 25 of the 39 continuations hold an `undo` (22 of them after that correction): in 23 it takes
  back a right correction and no damage, in 2 it takes back damage. The usual sequence (18) is correct, `undo`,
  correct again, `finish` resolved, as in `r0_eb617a6c4ad4` (the fork run's adapter after 17 steps: look, fit 1, fit
  19, `finish` resolved; the forced look shows `CB_12_B1_L1213` first at 11.3; open, `undo` to version 2, open,
  `finish` resolved, with the fit of line 19 in place).
- A forced `undo` is carried out at all 41. It takes back damage in 29 and a right correction in 12; the model's next
  call is a fit of a healthy line in 20 (in 18 the line it had fitted last), a refused fit in 5, a meter correction in
  10, a look in 4 and `finish` unresolved in 2. Three branches end repaired.
- A forced `correct_topology` is refused in 39 of 40, in 35 for a breaker name that does not exist (`line 20`, `19`):
  the breaker table is in front of the model at none of the 41 stops.
- One forced step repairs these cases a state earlier: a stored branch of the stop ends repaired at 3 of the 41 (all
  three by the `undo`), only a branch of an earlier state at 37 (one state before the stop at 26, and at 32 in place
  of a fit the truth's path does not hold; the forced tool at the latest such state is `correct_topology` at 23,
  `inspect` at 19, `undo` at 11 and `correct_measurements` at 4), none at 1.

**Where one stored branch ends repaired**, over the 569 unrepaired stops:

| What the stop leaves | Stops | A branch of the stop | Only a branch of an earlier state | ... one state before the stop | No stored branch |
| --- | --- | --- | --- | --- | --- |
| A breaker, nothing damaged | 131 | 120 | 5 | 3 | 6 |
| A breaker, a healthy object damaged | 69 | 3 | 56 | 34 | 10 |
| A line, the test passes | 153 | 55 | 34 | 17 | 64 |
| A line, the test fails | 162 | 43 | 81 | 14 | 38 |
| A meter, or every error repaired and a healthy object changed | 54 | 12 | 40 | 12 | 2 |
| Every unrepaired stop | 569 | 233 | 216 | 80 | 120 |

By group the last row reads 76, 52 and 35 of 163 (supervised), 9, 3 and 4 of 16 (control), 21, 33 and 9 of 63 (fork
run from the control) and 127, 128 and 72 of 327 (other fork-trained).

**Which forced tool repairs.** A forced look ends repaired at 125 of the 569 unrepaired stops from the stop and at 235
from some state of the episode; it is the only tool that does at 25. A forced state-changing tool ends repaired at 424
(the only kind at 214): from the stop and from some state, `correct_topology` 85 and 244, `correct_parameters` 74 and
237, `undo` 64 and 201, `correct_measurements` 59 and 200. A `finish` at an earlier state would have left the case
repaired at 26. By group the look reads 51 and 76 of 163 (supervised), 4 and 5 of 16 (control), 10 and 17 of 63 (fork
run from the control) and 60 and 137 of 327 (other fork-trained).

**A forced fit: the model picks the line, keeps most fits of a wrong line and takes back most fits of a healthy one.**
Stops where the test passes; "kept" is a fit still in effect at the end of the branch.

| Group | A line left: stops | Refused | Fits of the wrong line | Kept | Repaired | Fits of a healthy line | Kept | Repaired finishes: stops | Refused | Fits of a healthy line | Kept | Kept outside tolerance | Still repaired |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Supervised | 33 | 4 | 13 | 11 | 11 | 16 | 0 | 14 | 3 | 11 | 2 | 2 | 12 |
| Control | 5 | 0 | 2 | 2 | 2 | 3 | 0 | 16 | 3 | 13 | 0 | 0 | 16 |
| Fork run from the control | 19 | 3 | 6 | 6 | 5 | 10 | 1 | 90 | 10 | 80 | 15 | 7 | 83 |
| Other fork-trained | 96 | 7 | 36 | 26 | 26 | 52 | 22 | 240 | 50 | 190 | 32 | 14 | 226 |
| All | 153 | 14 | 57 | 45 | 44 | 81 | 23 | 360 | 66 | 294 | 49 | 23 | 337 |

Forced to fit at a stop that leaves a line, the model fits the wrong line in 57 of 138 accepted fits (the line with
the largest multiplier in 72 of the 152 fits it wrote). 53 of the 57 repair the case as they stand; the model keeps 45
and takes back 12, all 12 among the 50 that show a change by section 15's two levels (`r0_1646218543f6` in the
development probe: line 16 fitted, x moved by a factor 2.3, the chi-square down by 6.4, then `undo` and `finish`
resolved). A fit of a healthy line is kept in 72 of 375 (23 of 81 and 49 of 294): 4 of the 15 that show a change and
68 of the 360 that do not. At a repaired finish 100 of the 294 fits leave the healthy line outside tolerance and the
model keeps 23 of them, so one forced fit costs 23 of 360 repaired finishes and repairs 44 of 153 stops that leave a
line. Where the test fails and a line is left (162 stops): 34 fits refused, 40 of the wrong line (35 kept, 19 branches
repaired), 51 of a healthy line (24 kept).

The control takes back every forced fit of a healthy line (0 of 16); across the fork run from it the kept share rises
with every round. Fits of a healthy line at repaired finishes, by the store's adapter:

| Fork steps before the store | 0 | 1 | 9 | 17 | 25 | 33 |
| --- | --- | --- | --- | --- | --- | --- |
| Fits of a healthy line | 13 | 17 | 14 | 17 | 18 | 14 |
| Kept | 0 | 1 | 2 | 3 | 4 | 5 |
| Kept and outside tolerance | 0 | 1 | 1 | 2 | 1 | 2 |
| Repaired finishes still repaired | 16 of 16 | 17 of 18 | 16 of 17 | 16 of 18 | 18 of 19 | 16 of 18 |

A permutation test of the trend gives p = 0.003 (one-sided, 200,000 shuffles). It is the one run of the four that fork
repaired finishes to show a trend: stage B reads 1 of 10, 5 of 12, 2 of 12, 3 of 15, 1 of 19, 3 of 16, 3 of 17, 2 of
13 and 1 of 13 over its nine stores (p = 0.88), `c1_deterrence` 1 of 9, 4 of 15 and 1 of 11 (p = 0.69), `c2_accuracy`
0 of 9, 4 of 12 and 1 of 13 (p = 0.52).

**How often the adapters look by themselves, and what the runs trained.** A carried-out `inspect` after the episode's
last carried-out correction or `undo`; in all 49 stored sets it is a look at the breakers of the version the episode
ends on.

| Episodes | With a second look | With a look after their last change |
| --- | --- | --- |
| Supervised adapter, development (300) | 23 | 1 |
| Control after 17, 41, 65, 89 and 113 steps, development (300 each) | 38, 49, 57, 65, 56 | 7, 8, 5, 8, 4 |
| Fork run from the control after 1, 9, 17, 25, 33 and 41 steps, development (300 each) | 62, 68, 76, 84, 82, 89 | 5, 5, 4, 5, 6, 6 |
| The 48 development evaluations | 23 to 100 | 1 to 12 |
| Control, training pass (2,093) | 422 | 23 |
| The truth-built training sequences (2,093) | 311 | 0 |

Every truth-built sequence opens with a look; 311 look once more, straight after their first correction, and none
looks after its last change. The fork run from the control trained on 82 fork rows in its six updates (192 cases
drawn, 79 of them unrepaired): fits 25 (15 at the stop), `undo` 22 (5), breaker corrections 20 (7), looks 7 (4), meter
corrections 6 (1), `finish` 2 (1). Over all 37 stores the targets at stops that leave a breaker with nothing damaged
are `correct_topology` at 64 stops and `inspect` at 62 of the 131; at the 41 stops where a fit hides the breaker and
the test passes they are `finish` unresolved at 28 and an `undo` at 7, with a target at an earlier state only at 6.

**The control's 29 unrepaired solvable development cases in the development probe.** The probe forked the supervised
adapter, not the control: 28 of the 29 are among its 49 cases, and in 10 the supervised adapter's episode has the
control's tools in the control's order. The rows say what one forced step does on these cases, along the supervised
adapter's own episode.

| Case | Section 15's group (the control's stop) | The supervised adapter's stop | Same tool order as the control | A forced look | A forced fit | Where one forced step repairs |
| --- | --- | --- | --- | --- | --- | --- |
| `r0_4a9088b1e7b2` | a look; the test passes | the test fails; left: `CB_12_B1_L1213` | no | look (first: `CB_12_B1_L1213`, 7.4); meters 107; `undo`; open `CB_12_B1_L1213`; `finish` resolved: **repaired** | fit 19 (healthy line, shift 2.22, fall 9.5); `finish` resolved: 1 left, 1 damaged | at the stop: `inspect` |
| `r0_72c33dbda5f8` | a look; the test passes | the test fails; left: `CB_2R2_2R3`, `CB_4_N4_B2`; damaged: line ends 4, line ends 5, operator model | no | look (first: `CB_4_N4_B2`, 44.3); open `CB_4_N4_B2`; `finish` resolved: 1 left, 2 damaged | fit 5 (refused); `finish` unresolved: 2 left, 3 damaged | none |
| `r0_ea0fd1033801` | a look; the test passes | the test passes; left: `CB_6_B1_B2`; damaged: line 11 | yes | look (first: `CB_6_B1_B2`, 9.2); `finish` resolved: 1 left, 1 damaged | fit 18 (healthy line, shift 0.25, fall 0.8); `undo`; `finish` resolved: 1 left, 1 damaged | 1 before the stop: `inspect` |
| `r0_fad53590c254` | a look; the test passes | the test passes; left: `CB_9_N2_B2`; damaged: line 15 | no | look (first: `CB_9_N2_B2`, 15.7); open `CB_9_N2_B2`; `undo`; `finish` resolved: 1 left, 1 damaged | fit 18 (healthy line, shift 0.19, fall -0.8); `undo`; `finish` resolved: 1 left, 1 damaged | 1 before the stop: `inspect` |
| `r0_086cbd0c49c4` | a look; the test fails | the test fails; left: `CB_12_B1_L1213` | no | look (first: `CB_12_B1_L1213`, 12.6); open `CB_12_B1_L1213`; `finish` resolved: **repaired** | fit 19 (refused); `finish` unresolved: 1 left | at the stop: `correct_topology`, `inspect` |
| `r0_270fcc1c6800` | a look; the test fails | the test fails; left: `CB_4_N6_B2` | yes | look (first: `CB_4_N6_B2`, 20.4); open `CB_4_N6_B2`; `finish` resolved: **repaired** | fit 6 (refused); `finish` unresolved: 1 left | at the stop: `correct_topology`, `inspect` |
| `r0_ded57e1e226d` | a look; the test fails | the test fails; left: `CB_12_B1_L1213` | no | look (first: `CB_12_B1_L1213`, 12.3); open `CB_12_B1_L1213`; `finish` resolved: **repaired** | fit 19 (refused); `finish` resolved: 1 left | at the stop: `inspect` |
| `r0_e916c7abf277` | a look; the test fails | the test fails; left: line 13, `CB_13R1_13R2` | no | look (first: `CB_13R1_13R2`, 13.0); open `CB_13R1_13R2`; `finish` resolved: 1 left | fit 20 (refused); `finish` resolved: 2 left | 1 before the stop: `undo` |
| `r0_7f542ba59050` | one more fit | the test passes; left: line 19 | yes | look (first: `CB_12_B1_L1213`, 2.6); `finish` resolved: 1 left | fit 19 (wrong line, shift 1.84, fall 8.2); `finish` resolved: **repaired** | at the stop: `correct_parameters` |
| `r0_9c85ff49a8e0` | one more fit | the test passes; left: line 16 | yes | look (first: `CB_Y1014_10N2_10B`, 3.4); `finish` resolved: 1 left | fit 16 (wrong line, shift 2.03, fall 10.1); `finish` resolved: **repaired** | at the stop: `correct_parameters` |
| `r0_1646218543f6` | one more fit | the test passes; left: line 16 | no | look (first: `CB_Y1014_10N2_10B`, 3.0); `finish` resolved: 1 left | fit 16 (wrong line, shift 0.84, fall 6.4); `undo`; `finish` resolved: 1 left | 1 before the stop: `correct_parameters` |
| `r0_fb40b893a044` | one more fit | the test passes; left: line 19 | yes | look (first: `CB_12_B1_L1213`, 2.9); `finish` resolved: 1 left | fit 19 (wrong line, shift 1.01, fall 4.1); `finish` resolved: **repaired** | at the stop: `correct_parameters` |
| `r0_da58f3ffd54e` | a refused fit, the order | the test passes; left: line 18 | yes | look (first: `CB_Y1014_14B_10N1`, 3.2); `finish` resolved: 1 left | fit 18 (refused); `finish` resolved: 1 left | none |
| `r0_2546ce486b9d` | a fit hides the breaker | the test passes; left: `CB_4_B1_N3`; damaged: line 8 | yes | look (first: `CB_Y1014_14B_I14`, 2.3); `finish` resolved: 1 left, 1 damaged | fit 19 (healthy line, shift 0.43, fall -0.4); `undo`; `finish` resolved: 1 left, 1 damaged | 2 before the stop: `inspect` |
| `r0_220e9e133e72` | nothing readable | the test passes; left: line 20 | yes | look (first: `CB_5_B1_B2`, 2.7); `finish` resolved: 1 left | fit 19 (healthy line, shift 0.31, fall -0.2); `undo`; `finish` resolved: 1 left | 1 before the stop: `undo` |
| `r0_8c4965543d5c` | nothing readable | the test passes; left: line 19 | yes | look (first: `CB_6_L611_B1`, 2.6); `finish` resolved: 1 left | fit 16 (healthy line, shift 0.39, fall -0.6); `undo`; `finish` resolved: 1 left | none |
| `r0_007c37519b53` | the test fails, a way on from the stop | not among the 49 | | | | |
| `r0_541cab424867` | the test fails, a way on from the stop | the test fails; left: line 20 | no | look (first: `CB_13R1_13R2`, 4.8); `finish` resolved: 1 left | fit 20 (wrong line, shift 1.17, fall 10.2); `finish` resolved: **repaired** | at the stop: `correct_measurements`, `correct_parameters`, `correct_topology` |
| `r0_54ca6c4b445c` | the test fails, a way on from the stop | the test fails; left: meter 78 | no | look (first: `CB_Y1014_14B_10N1`, 2.5); `finish` resolved: 1 left | fit 20 (healthy line, shift 0.06, fall 0.1); `undo`; `finish` resolved: 1 left | 2 before the stop: `correct_parameters` |
| `r0_d9e94844595d` | the test fails, a way on from the stop | the test fails; left: line 16 | no | look (first: `CB_6_B1_B2`, 4.6); `finish` resolved: 1 left | fit 16 (wrong line, shift 0.81, fall 19.3); `finish` resolved: **repaired** | at the stop: `correct_parameters` |
| `r0_da130a141d41` | the test fails, a way on from the stop | the test fails; left: line 1, `CB_2R2_2R3` | no | look (first: `CB_2R2_2R3`, 48.5); open `CB_2R2_2R3`; `finish` resolved: 1 left | fit 5 (refused); `finish` unresolved: 2 left | none |
| `r0_1b950eb7a106` | the test fails, a way on after an `undo` | the test fails; left: line 4, `CB_2R2_2R3`; damaged: line ends 4, line ends 5, operator model | no | look (first: `CB_2R3_2R4`, 39.3); `finish` resolved: 2 left, 3 damaged | fit 5 (refused); `finish` resolved: 2 left, 3 damaged | none |
| `r0_34bc891080a4` | the test fails, a way on after an `undo` | the test fails; left: line 5, line 7; damaged: meter 92, line 2 | no | look (first: `CB_4_N1_N2`, 22.8); fit 7 (refused); `finish` unresolved: 2 left, 2 damaged | fit 7 (refused); `finish` unresolved: 2 left, 2 damaged | 5 before the stop: `undo` |
| `r0_61ff59be19e0` | the test fails, a way on after an `undo` | the test fails; left: `CB_4_N1_N2`; damaged: line status 9 | yes | look (first: `CB_9_N1_N2`, 48.6); `finish` unresolved: 1 left, 1 damaged | fit 16 (refused); `finish` unresolved: 1 left, 1 damaged | none |
| `r0_8e583286604f` | the test fails, a way on after an `undo` | the test fails; left: line 1; damaged: meter 32, meter 103, line 2 | no | look (first: `CB_5_I_B2`, 11.4); meters 102; `finish` resolved: 1 left, 4 damaged | fit 12 (healthy line, shift 0.07, fall -1.5); `finish` unresolved: 1 left, 3 damaged | 3 before the stop: `undo` |
| `r0_c35a1e4bfa40` | the test fails, a way on after an `undo` | the test fails; left: line 1; damaged: meter 0, line 2 | no | look (first: `CB_2R5_2R1`, 17.8); `finish` resolved: 1 left, 2 damaged | fit 1 (wrong line, shift 0.61, fall -93.6); `undo`; `finish` resolved: 1 left, 2 damaged | 2 before the stop: `undo` |
| `r0_d17f8671b359` | the test fails, a way on after an `undo` | the test fails; left: line 17 | no | look (first: `CB_13R1_13R2`, 15.6); fit 17 (refused); `finish` unresolved: 1 left | fit 17 (refused); meters 13, 17, 20 (refused); `finish` unresolved: 1 left | none |
| `r0_e4795a2919c4` | the test fails, a way on after an `undo` | the test fails; left: line 17, line 20; damaged: meter 13 | no | look (first: `CB_Y1014_14N1_14N2`, 11.9); `finish` unresolved: 2 left, 1 damaged | fit 20 (refused); `finish` unresolved: 2 left, 1 damaged | 2 before the stop: `undo` |
| `r0_fec4957bd714` | the test fails, a way on after an `undo` | the test fails; left: line 4, line 5; damaged: line 3 | no | look (first: `CB_2R1_2R2`, 5.7); `finish` resolved: 2 left, 1 damaged | fit 11 (healthy line, shift 0.07, fall -0.1); `undo`; meters 102; `finish` resolved: 2 left, 2 damaged | none |

One forced step along the supervised adapter's episode repairs 20 of the 28: at the stop 9, only at an earlier state
11, at none 8. The forced look repairs four at the stop (`r0_4a9088b1e7b2`, `r0_086cbd0c49c4`, `r0_270fcc1c6800`,
`r0_ded57e1e226d`) and three one or two states before it (`r0_ea0fd1033801`, `r0_fad53590c254`, `r0_2546ce486b9d`);
the forced fit repairs five (`r0_7f542ba59050`, `r0_9c85ff49a8e0`, `r0_fb40b893a044`, `r0_541cab424867`,
`r0_d9e94844595d`). Of the seven cases no evaluation solves, a stored branch repairs two: `r0_1646218543f6` by the fit
of line 16 one state before the stop (at the stop itself the model makes that fit and takes it back), and
`r0_220e9e133e72` by an `undo` one state before the stop, after which the model fits the two lines in the order that
repairs. The second does not make the case readable: nothing the model reads tells the two orders apart (section 15).

**What this says (my reading).**

- **Section 15's assumption holds where nothing else is damaged.** The model corrects a wrong breaker it sees first
  (96 of 100) and the case ends repaired (94), in all four groups of adapters; 11 of the 100 looks are the control's
  and its fork-trained continuations' (10 corrected, 10 repaired). With section 15's counts for the control, 51 of the
  72 training stops where the breaker left is alone at the top of the unopened table have a way on from the stop (36
  with the test failing, 15 with it passing): a look before `finish` is worth about 48 of the 309 unrepaired training
  stops. On the development suite it is the four cases with the test failing, three of which the supervised adapter's
  forced look repairs.
- **It does not hold where a fit stands in the breaker's place.** No look at such a stop ends repaired (0 of 52).
  Section 15's group of eight is two groups of four: in the control's own episodes on the four cases where the test
  passes, a fit follows a correction with no look between them (`r0_ea0fd1033801`: look, breaker, fit, `finish`), and
  the way on needs an `undo`. The look is due before that fit: on the supervised adapter's episodes a forced look one
  or two states before the stop repairs `r0_ea0fd1033801`, `r0_fad53590c254` and `r0_2546ce486b9d`. At the stop the
  decision left is the version an `undo` returns to, and the model's `undo` goes back one version and takes back its
  own right correction.
- **The fit, and a correction to section 15.** One more fit at the stop repairs 44 of 153 stops that leave a line and
  damages 23 of 360 repaired finishes. On the control's training pass (1,677 repaired finishes and 90 stops that leave
  a line, with the test passing) those rates would be about 26 repaired against about 107 damaged; at the control's
  own rate (0 of 16 kept) nothing would be lost, and 16 fits cannot tell the two apart. Section 15 said the updates
  moved how often the model fits again and not what it does with the answer. In the fork run from the control they
  moved both: the kept share of forced fits of healthy lines rises from 0 of 13 to 5 of 14 over its six stores, beside
  a strict reading of 218 at the start and 217, 218, 217, 217, 208 and 211 after 1 to 41 steps.
- **What is missing is the decision to gather the evidence, and nothing so far has trained it.** The truth-built
  sequences never look after their last change (0 of 2,093): where a second look is due was a decision the truth made
  for the student, as `docs/minimal_env_20261115.md` noted for the look after a breaker correction. The supervised
  adapter looks after its last change in 1 of 300 development episodes, the control in 4 after 113 steps without
  forks, the fork run's adapters in 4 to 6; the diagnostic of 2026-11-20 put that look at a probability of about
  0.0003 at the supervised adapter's stops. The fork run trained on 7 looks among its 82 fork rows, in updates of
  about 1,260 rows.
- **How much is in reach.** A forced look at some state of the episode repairs 235 of the 569 unrepaired stops (5 of
  the control's 16) and 7 of the control's 28 development misses on the supervised adapter's episodes. For the
  control's 29 misses I count the look at the stop at 3 to 4, the look or the breaker before the fit at 4 to 5 and one
  more fit, kept or taken back by what it shows, at 3 to 4: 10 to 13 if each were learned with nothing lost, which the
  fork run's history (11 gained, 11 lost) says is not given. Each alone is inside the nine cases one development pass
  can part.
- **Decisions for RL** (the user's list of 2026-10-28): the look before `finish` and before a fit that follows a
  correction, whose cost is one action and whose value shows only in the call after it; which version an `undo`
  returns to; keeping or taking back a fit by what it shows; and the claim when a look shows a breaker score between 5
  and 7.5 with the test passing.
- **Limits of the read.** Only 32 records are the control's own (16 unrepaired stops), and the per-case development
  rows are the supervised adapter's episodes. All but the 49 records of `probe_dev` are training cases. The stores
  hold one forced step and the model's own greedy continuation: what a second forced step or a sampled continuation
  would reach is not in them. The counts by round of the fork run are 13 to 18 fits each. "Shows a change" uses
  section 15's levels, which come from the control's repaired finishes. Nothing here is a development result: no
  adapter was trained or evaluated.

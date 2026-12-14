# Prior work for counterfactual forcing of read-only tool calls (literature check, 2026-12-14)

**The claim checked.** In reinforcement-learning fine-tuning of a tool-using language-model agent with a resettable
simulator:

- **(a)** return-only policy-gradient updates do not learn an information-gathering (read-only) call that the policy
  almost never samples;
- **(b)** forcing such a call at states of the policy's own episode and letting the policy continue measures its value
  under the current policy (a value of information) and gives a safe training target, because a read-only call cannot
  damage the state;
- **(c)** the same forcing applied to state-changing calls teaches base rates and shifts the follow-up decisions, so
  the two kinds of call should be treated differently.

**What the claim rests on** (cell record `research/hpc/minimal_rl_20261128/README.md`, sections 15 and 16, branch
`claude/minimal-rl-c1-cell-20261129` at f4d9e1a). The breaker table of the version an episode finishes on is in front
of the model at 0 of the 1,816 training-pass stops where the estimator's test passes (0 of 216 on the development
pass). The control looks after its last change in 7, 8, 5, 8 and 4 of 300 development episodes over its five stored
adapters, and the truth-built sequences in 0 of 2,093. In the stored one-step forks, 383 of the 385 forced looks at the
last state of a repaired episode leave the case repaired. Where a breaker is left and nothing is damaged, the look shows the wrong
breaker first at 100 of 131 stops and 94 of those end repaired. Where an earlier fit stands in the breaker's place,
none of the 52 looks that show it first ends repaired. Forced fits are different: across the fork run from the control,
the policy kept 0, 1, 2, 3, 4 and 5 of its forced fits of healthy lines at repaired finishes over six stores (p = 0.003).

**How the search was done.** Web searches used generic technical terms only (no project name, person, path or
unpublished number). Abstracts came from the arXiv API and from proceedings or publisher pages. Where a statement below
depends on a paper's body, the body was read (HTML, or the PDF converted to text). Every work named in sections 1 and 2
was checked this way in this session; section 4 lists what could not be opened. Context read first: the cell record
above, the draft `docs/papers/tsg_counterfactual_20261201/{manuscript,method}.tex` and `references.bib` in the
c1-cell worktree (read only), and the 2026-10-06 review in `artifacts/literature_review_20261006/report.html`.

## Verdict in brief

- **(a) Known.** The mechanism is textbook: the expected policy-gradient push on an action is proportional to the
  probability the policy gives it. It is backed by softmax policy-gradient theory and, for language models, by evidence
  that outcome-reward RL stays within what the model already samples. EARL (2025) builds its counterfactual rollouts
  for exactly this reason. New here is only the measurement for this domain: the trained policies almost never make
  the read after their last change. A paper should report that as a finding, not as a contribution.
- **(b) Partly anticipated.** The measurement itself is known: force an action at a restored state of the policy's own
  episode, let the policy finish, and compare returns. It goes back to rollout improvement, TRPO's vine procedure and
  classification-based policy iteration. For language agents it appears in PCCC-RL (2026) for evidence-seeking
  decisions, in C3 (2026) for agent teams, and in EARL (2025) for rarely used tool environments. Reading a branch value
  as a value of information is classical (decision-theoretic troubleshooting); ToolGate and IGPO (2026) use it for tool
  calls. Not found anywhere:
  - forcing a read the policy almost never makes, designated because it only reads, at each state of the policy's own
    greedy episode. EARL also designates its forced call (a routing action selected per task), but forces it at one
    step per rollout, drawn in proportion to the policy's own probability of the call, and uses the result only when
    no rollout of the group has a positive reward. PCCC-RL samples its alternative;
  - training on it with a likelihood target instead of a clipped advantage;
  - the argument that a forced read is a safe target because the state does not change.
- **(c) Partly anticipated.** The mechanism is known in general form. A target chosen with information the policy does
  not observe is learned at its average rate over states that look alike (the imitation gap). Imitating actions picked
  by their outcomes need not improve the policy. Splitting actions into observing and acting is also old: measuring
  versus control actions, observations versus repairs. Not found: using that split to decide which calls get
  counterfactual training targets, with evidence that forced targets for state-changing calls shift later decisions.
- **Power systems (area 4).** No learning-based sequential diagnosis of compound topology, parameter and measurement
  errors was found. The closest learning work is a one-shot graph network for breaker statuses that feeds the
  Lagrange-multiplier method (PES GM 2026).

## 1. The closest works (14)

Each entry gives what the work does (two sentences) and how it differs from the claim (one sentence). The "same family"
lines name further works checked the same way. Works the draft already cites are listed in section 3.

### Branching or forcing from intermediate states in LLM-agent RL

**1. PCCC-RL.** R. Meng, C. Sun, H. Zhang, X. Hou, "Learning Which Evidence-Seeking Decisions Matter: Calibrated
Counterfactual Replay for Language Agents," arXiv 2606.05263v2, 2026. The arXiv comment says it was accepted at ACML
2026; the paper text does not. <https://arxiv.org/abs/2606.05263>
- Does: The agent answers questions with four actions (search, read, verify, final). At a saved decision point the
  method restores the tool state and runs the chosen action and one alternative, drawn from a fixed proposal checkpoint
  that sees only the prefix. The same frozen batch policy finishes both branches, and the score difference is the
  decision's credit. A predictor gives every action a provisional credit, a random subset is replayed, the recorded
  selection probabilities correct the prediction's errors, and the credit enters a clipped PPO-style update
  (HotpotQA, MuSiQue).
- Differs: The alternatives are sampled, not chosen by tool type to reach a call the policy almost never makes, and the
  credit is an advantage in a ratio-clipped update, not a likelihood target. Its actions are all retrieval steps or the
  answer, the paper draws no read-only/state-changing line, and it does not speak of value of information.
- Same family: C3, Y. Chen et al., "The Trace Is the State: Exact Credit Assignment for LLM Agent Teams," arXiv
  2603.06859, 2026. It substitutes one message at a decision point, continues the run to the terminal reward, and uses
  the result as the training advantage of a two-agent team.

**2. EARL.** Z. Yue, W. Wang, Y. Zhan, J. Li, D. Dahlmeier, F. D. Johansson, "Expanding the Action Space of LLMs to
Reason Beyond Language," arXiv 2510.07581v2, 2025. <https://arxiv.org/abs/2510.07581>
- Does: It adds actions that route control into external environments (a calculator; compare and swap environments
  for sorting) to the model's output space. Training uses counterfactual rollouts (Section 4.2). A routing action is
  selected per task to be encouraged (the calculator for arithmetic, in the paper's example). In each factual rollout
  it is forced at one language step, drawn with weight proportional to the policy's probability of the action's
  description, and the rollout continues. When no factual rollout of the group has a positive reward, the
  counterfactual minus factual return becomes the advantage; otherwise the factual group-normalized advantage is used.
  Both go through a standard update with PPO-style clipping and KL regularization (Section 4.3). The stated aim is to
  encourage rarely visited but essential environments.
- Differs: This is the closest prior work for (a) together with the forcing in (b), and like the claim it designates
  the call it forces. What differs is which call and why, where it is forced, and the target:
  - which call and why: a call designated because it only reads, with a downside of one action, beside the finding on
    state-changing calls;
  - where: each state of the policy's own greedy episode, against one step per rollout, drawn in proportion to the
    policy's own probability of the call and used only when the whole group fails;
  - the target: a likelihood target against a clipped, KL-regularized advantage.

  The paper has no value-of-information reading.
- Sorting (bears on c): compare, which reveals the relative order of two hidden items, and swap, which changes the
  hidden state, are separate environments, each with its own routing action. The construction and update rules in
  Sections 4.2 and 4.3 are written for any routing action and treat both kinds alike. The paper does not say which one
  its counterfactual rollouts force in the sorting experiments (section 4).

**3. GiGPO.** L. Feng, Z. Xue, T. Liu, B. An, "Group-in-Group Policy Optimization for LLM Agent Training," NeurIPS
2025. <https://arxiv.org/abs/2505.10978>
- Does: It adds step-level advantages to GRPO by grouping the actions taken from the same environment state ("anchor
  states") wherever that state recurs across a group's trajectories. It needs no extra rollouts and is tested on
  ALFWorld, WebShop and search QA.
- Differs: It credits only actions that were sampled at a recurring state, so a call the policy almost never makes
  gets no step-level group: the failure (a) describes.

**4. Tree-GRPO.** Y. Ji, Z. Ma, Y. Wang, G. Chen, X. Chu, L. Wu, "Tree Search for LLM Agent Reinforcement Learning,"
ICLR 2026. <https://arxiv.org/abs/2509.21240>
- Does: It samples agent rollouts as trees whose nodes are complete interaction steps, so shared prefixes let more
  rollouts fit a fixed budget. It derives step-level relative advantages within and across trees from the outcome
  reward alone, and shows the within-tree objective equivalent to step-level preference learning.
- Differs: Branches are resampled from the policy, so a rarely sampled call stays rarely sampled; there are no forced
  alternatives and no read/write distinction.
- Same family. All of these branch by resampling or search, not by forcing a tool:
  - ARPO (G. Dong et al., arXiv 2507.19849, 2025) branches more at high-entropy steps right after tool calls.
  - RTMC (T. Wang et al., arXiv 2604.11037, 2026) pools returns of rollouts that pass through the same state into
    per-step values.
  - TSR (A. Djuhera et al., arXiv 2602.11767, ICLR 2026 workshop) runs tree-style search while generating training
    rollouts.
  - Agent Q (P. Putta et al., arXiv 2408.07199, 2024) runs Monte Carlo tree search over web pages with self-critique,
    then off-policy DPO on the resulting interactions.

**5. Toolformer.** T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, E. Hambro, L. Zettlemoyer, N. Cancedda,
T. Scialom, "Toolformer: Language Models Can Teach Themselves to Use Tools," NeurIPS 2023.
<https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html>
- Does: It samples candidate API calls (search, calculator, QA, translation, calendar) at positions in text and
  executes them. A call is kept only if the call with its result lowers the model's own loss on the following tokens by
  a threshold, compared with no call and with the call without its result; the model is then fine-tuned on the kept
  calls.
- Differs: It is the closest precedent for inserting a read call, judging it by the model's own continuation and
  training on it as a likelihood target. But the judge is next-token loss on fixed text, not the return of a continued
  episode, and nothing in it is sequential, state-changing or RL.

### Value of information and information gathering

**6. IGPO.** G. Wang, S. Dai, G. Ye, Z. Gan, W. Yao, Y. Deng, X. Wu, Z. Ying, "Information Gain-based Policy
Optimization: A Simple and Effective Approach for Multi-Turn Search Agents," ICLR 2026 (per the arXiv comment).
<https://arxiv.org/abs/2510.14967>
- Does: Each turn of a search agent gets an intrinsic reward: the rise in the policy's own probability of producing the
  correct answer. These rewards are added to the outcome reward in a GRPO-style objective, against advantage collapse
  and coarse credit in multi-turn RL.
- Differs: This is a policy-relative information value, but it is measured on the likelihood of the ground-truth
  answer and only for turns the policy sampled. Nothing is forced, and there is no state a call could damage.
- Same family:
  - InfoPO (F. Kong et al., arXiv 2603.00656, ICLR 2026 workshop poster) credits a turn whose feedback changes the
    agent's next-action distribution, measured against a masked-feedback counterfactual.
  - CIGPO (H. Dou, arXiv 2607.16244, 2026) uses a frozen reference model's likelihood gain per evidence-reading turn,
    to escape zero-advantage lock-in.
  - IGRPO (Y. Zhang et al., arXiv 2607.06223, 2026) expands tree rollouts by node informativeness.

**7. ToolGate.** A. Liu, Y. Song, Z. Chen, Z. Gong, Z. Yu, J. Wang, "ToolGate: Token-Efficient Pre-Call Control for
Tool-Augmented Vision-Language Agents," arXiv 2606.03054, 2026. <https://arxiv.org/abs/2606.03054>
- Does: It frames whether to execute a perception-tool call the agent proposed as a value-of-information decision,
  citing Howard (1966), and trains an external execute/skip controller. A forced-answer probe run just before and after
  each executed call sorts calls into helpful (wrong to right) and harmful (right to wrong), which occur at similar
  rates (11.8% and 9.9%). Because exact counterfactual value of information is unavailable from a single rollout (the
  paper's words), training labels a call positive when the probe flips from wrong to right in a trajectory that ends
  correct.
- Differs: It is an inference-time gate on calls the agent already proposes, labelled by a one-step proxy. It does not
  force calls the agent leaves out, continue episodes, or train the agent.

**8. Look Before You Leap.** Z. Ye, W. Shi, Y. Liu, Y. Wang, Z. Cai, Y. Shi, Q. Gu, X. Cai, F. Feng, "Look Before You
Leap: Autonomous Exploration for LLM Agents," arXiv 2605.16143, 2026. <https://arxiv.org/abs/2605.16143>
- Does: It reports that agents trained with standard task-oriented RL behave narrowly and repetitively, acting on prior
  knowledge before gathering environment-specific information. It interleaves task rollouts with exploration rollouts,
  each with its own verifiable reward, and proposes an explore-then-act protocol that separates gathering from
  execution.
- Differs: It supports (a) and separates gathering from acting, but through separate rollouts and rewards for broad
  exploration. It does not force a specific read at the policy's own states and makes no counterfactual measurement.
- Same family:
  - Paprika (F. Tajwar et al., "Training a Generally Curious Agent," ICML 2025, arXiv 2502.17543) fine-tunes on
    synthetic interaction data from tasks that need strategic information gathering.
  - "Agents Explore but Agents Ignore" (L. Engländer et al., arXiv 2604.17609, 2026) injects task solutions into
    environments: agents find them in most runs but use them far less often. Here the opposite holds: forced looks
    are acted on.

**9. Decision-theoretic troubleshooting.** D. Heckerman, J. S. Breese, K. Rommelse, "Decision-Theoretic
Troubleshooting," Communications of the ACM, 1995
(<https://www.microsoft.com/en-us/research/publication/decision-theoretic-troubleshooting/>; body read from the PDF
linked there); J. S. Breese, D. Heckerman, "Decision-Theoretic Troubleshooting: A Framework for Repair and
Experiment," UAI 1996 (<https://arxiv.org/abs/1302.3563>).
- Does: It plans a sequence of observations and repairs that minimizes expected cost, with fault probabilities from a
  Bayesian network. For an observation outside the base plan it compares the expected cost of repairing now with the
  expected cost of making that one observation first and then following the repair plan; the paper calls this a myopic
  approximation. The 1996 paper adds repair-then-observe and configuration-change actions.
- Differs: This is the classical form of (b)'s quantity (an observation's value against a fixed plan) and of (c)'s
  split (observations apart from repairs). But it is computed from a probability model, not measured by forcing in a
  simulator, and no policy is learned.

**10. Act-Then-Measure.** M. Krale, T. D. Simão, N. Jansen, "Act-Then-Measure: Reinforcement Learning for Partially
Observable Environments with Active Measuring," ICAPS 2023. <https://arxiv.org/abs/2303.08271>
- Does: It studies action-contingent noiselessly observable MDPs, where each action has a control part that changes
  the environment and a measurement part that decides what is observed. Its heuristic picks control actions as if
  future state uncertainty could be ignored and decides measurements by a "measuring value", learned with a Dyna-Q
  variant.
- Differs: It separates measuring from control in the action space and values measurements explicitly, but with a
  model-based learner under a measurement cost, not forced counterfactual targets for a language-model policy.
- Same family:
  - H. A. Nam, S. Fleming, E. Brunskill, "Reinforcement Learning with State Observation Costs in Action-Contingent
    Noiselessly Observable Markov Decision Processes," NeurIPS 2021: the agent pays to observe the state before
    acting; a PAC algorithm for the tabular case.
  - C. Bellinger et al., arXiv 2112.07535 (AAAI workshop on AI to Accelerate Science and Engineering): deep RL agents
    learn when to measure under a costed reward.

### Exploration and improvement targets that do not shrink with the action's probability

**11. Softmax policy-gradient dynamics.** J. Mei, C. Xiao, B. Dai, L. Li, C. Szepesvári, D. Schuurmans, "Escaping the
Gravitational Pull of Softmax," NeurIPS 2020
(<https://proceedings.neurips.cc/paper/2020/hash/f1cf2a082126bf02de0b307778ce73a7-Abstract.html>); J. Mei, C. Xiao,
C. Szepesvári, D. Schuurmans, "On the Global Convergence Rates of Softmax Policy Gradient Methods," ICML 2020
(<https://arxiv.org/abs/2005.06392>).
- Does: The ICML paper proves an O(1/t) rate for softmax policy gradient with exact gradients, with constants that
  depend on the problem and the initialization; the proof bounds the optimal action's smallest probability during
  optimization by its initial value. The NeurIPS paper shows that the softmax makes gradient ascent sensitive to
  initialization and slow ("softmax damping") and proposes the escort mapping.
- Differs: These papers give the theory behind (a)'s mechanism in the tabular, exact-gradient case. Sampling makes it
  worse, because a rarely chosen action is usually absent from the batch. There is no forcing and no tools.
- Same family: G. Li, Y. Wei, Y. Chi, Y. Chen, arXiv 2102.11270 (Mathematical Programming; COLT 2021): softmax policy
  gradient can take exponential time to converge, even from a benign initialization.

**12. Classification-based policy iteration.** A. Lazaric, M. Ghavamzadeh, R. Munos, "Analysis of Classification-based
Policy Iteration Algorithms," JMLR 17(19), 2016. <https://jmlr.org/papers/v17/10-364.html>
- Does: Direct policy iteration estimates the current policy's action value by rollouts for every state of a sampled
  rollout set and every action (body, Section 3). It then fits the next policy as a classifier whose loss weights each
  mistake by its regret, and bounds performance in terms of rollout states, rollouts per state-action pair and
  classifier capacity.
- Differs: This is the generic form of (b)'s machinery: force each action at visited states, continue with the current
  policy, and train toward the best action with a regret weight. The draft's positive-row weight Δ_t plays the role of
  that regret, and a classification target's pull does not scale with the probability the policy currently gives the
  action (my reading). The paper has no language model, no read/write split and no value-of-information reading.
- Same family: C. Dimitrakakis, M. G. Lagoudakis, "Rollout Sampling Approximate Policy Iteration," Machine Learning
  72(3), 2008 (arXiv 0805.2027), which allocates the rollouts as a multi-armed bandit. TRPO's vine procedure (already
  cited) says that in small finite action spaces a rollout can be generated for every action from each state (Section
  5.2, checked this session).

### Targets chosen with information the policy does not see (part c)

**13. Imitation gap.** L. Weihs, U. Jain, I.-J. Liu, J. Salvador, S. Lazebnik, A. Kembhavi, A. Schwing, "Bridging the
Imitation Gap by Adaptive Insubordination," NeurIPS 2021. <https://arxiv.org/abs/2007.12173>
- Does: It shows that when a teacher acts on information the student cannot observe, imitation marginalizes that
  information (the "imitation gap") and can give poor policies. Its remedy, ADVISOR, weights imitation and RL losses per
  state so training can switch between them.
- Differs: It gives (c)'s mechanism in general form. A fork target is chosen by its realized return on a case whose
  truth the policy does not see, so the policy learns the call at the rate it pays among states that look alike. The
  paper does not treat forced counterfactual targets or the read/write split.
- Same family:
  - B. Eysenbach, S. Udatha, S. Levine, R. Salakhutdinov, "Imitating Past Successes can be Very Suboptimal," NeurIPS
    2022 (arXiv 2206.03378): outcome-conditioned imitation need not improve the policy; a modification guarantees
    improvement under assumptions.
  - K. Paster, S. McIlraith, J. Ba, "You Can't Count on Luck," arXiv 2205.15967, 2022: return-conditioned supervised
    learning fails in stochastic environments because a return may be due to luck.

### Power system state estimation (area 4)

**14. GNN breaker-status identification.** T. Yildiz, A. Abur, S. Tripathy, V. Singhvi, M. Patel, J. Dondeti, "Graph
Neural Network-Assisted Methods for Resolving State Estimator Divergence," IEEE PES General Meeting 2026 (conference
index paper PESGM2026-000983). <https://index.mirasmart.com/PESGM2026/PDFfiles/PESGM2026-000983.pdf>
- Does: For an area that a non-divergent estimator has isolated, a graph attention network predicts breaker statuses
  from measurements. The prediction is the starting point of the Lagrange-multiplier topology method, replacing a
  brute-force search over breaker combinations (IEEE 30-bus); a graph autoencoder imputes stale measurements (30- and
  300-bus).
- Differs: It is the closest learning-based work on breaker errors that was found. It is a one-shot classifier feeding
  a model-based method, with no line-parameter errors, no sequence of decisions and no RL.

### Also checked (each against its abstract)

- Y. Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?,"
  NeurIPS 2025 (arXiv 2504.13837). RLVR-trained models win at small k, base models at large k, and the abilities stay
  bounded by the base model. This is the LLM-level evidence for (a).
- A. Agarwal, S. Kakade, J. Lee, G. Mahajan, arXiv 1908.00261. Policy-gradient guarantees depend on exploration through
  a condition number, and approximation is treated as supervised learning under distribution shift.
- X. Zhang et al., BREAD, arXiv 2506.17211, 2025. When the model's own traces fail it inserts short expert prefixes and
  lets the model finish. It shows SFT followed by RL can fail when the initial success likelihood is exponentially
  small.
- J. Yan et al., LUFFY, arXiv 2504.14945, 2025. It mixes off-policy traces into GRPO with policy shaping by regularized
  importance sampling, and trains weak models where on-policy RLVR fails.
- Z. Xi et al., R³, arXiv 2402.05808, 2024. It slides the start state from a demonstration's end to its beginning, so
  the outcome reward gives step-level signal: a restart distribution for LLM RL.
- A. Ecoffet et al., "First return, then explore" (Go-Explore), Nature 590, 2021 (arXiv 2004.12919). It remembers
  promising states, returns to them and explores from there.
- B. Jin et al., Search-R1, arXiv 2503.09516, 2025. Outcome-reward RL trains an LLM to issue search queries while it
  reasons. Return-only RL does learn read-type calls the model already samples; (a) concerns calls it almost never
  samples.
- D. Zhang, "Seen Is Set in Stone: Do LLM Agents Know When Not to Look?," arXiv 2611.41883, 2026. In its testbed,
  reading a record locks a fact, and agents read trap records and lose success. So "a read cannot damage the state" is
  a property of an environment, to be stated rather than assumed.
- A. Kovalenko, A. Redchych, "Small agents should know what their tools do," arXiv 2610.35981, 2026. Effect-typed tools
  declare what they read and write and whether they are idempotent. Positive examples carry the learning; suppression
  and preference objectives on verified negatives add nothing over SFT. That last point bears on the draft's deterrence
  channel.
- Q. Long et al., "Self-Verification Dilemma," arXiv 2602.03485, 2026. Most self-verification rechecks of reasoning
  models confirm rather than correct, and suppressing them saves tokens.
- J. Liu, "When May an Agent Stop? Evidence-Carrying Termination for Tool-Using LLMs," arXiv 2608.23623, 2026. An
  agent may complete only with a certificate that ties each claim to replayable trace evidence.
- Z. Laouar, Q. H. Ho, Z. Sunberg, "Leveraging the Value of Information in POMDP Planning," arXiv 2604.01434, 2026.
  The tree search branches on observations only where the value of information is high.
- Z. Lin et al., "Critical Tokens Matter," arXiv 2411.19943, 2024, and Z. Ruan et al., CFT, arXiv 2510.10974, 2025.
  Both find decisive tokens by rollouts after replacing them, or by counterfactual perturbation, and then train on
  them.
- H. Jin, K. Kim, J. Kwon, GridMind, arXiv 2509.02494, 2025, and Y. Zhang et al., Grid-Agent, arXiv 2508.05702, 2025.
  These are LLM agents that call power-flow, OPF and contingency solvers; Grid-Agent validates in a sandbox with
  rollback. Neither trains a diagnosis policy with RL.

## 2. Verdict per part

**(a) Known.**
- The mechanism: for a softmax policy, the expected gradient on an action's logit is the state's visitation weight
  times π(a|s)·A(s,a). So the push toward a call the policy almost never makes shrinks with its probability, and a
  sampled batch usually does not contain the call at all.
- The theory (Mei et al., 2020; Li et al., 2021) and the LLM evidence say the same: Yue et al. (2025), BREAD, EARL
  (whose counterfactual rollouts exist to reach rarely visited tool environments), and Look Before You Leap (narrow
  behavior after task RL).
- Not in prior work: the measurement that these diagnosis policies almost never read the breakers of the version they
  finish on (0 of 1,816 passing training stops; 4 to 8 of 300 development episodes look after their last change), and
  that return-only training did not raise it. That is a domain finding that motivates the method, not a contribution.

**(b) Partly anticipated, chiefly by PCCC-RL and EARL.**
- What exists:
  - Forcing an alternative at a restored state of the policy's own episode and letting the policy finish: rollout
    improvement (Bertsekas et al., already cited), TRPO's vine (every action, in small action spaces) and
    classification-based policy iteration (every action at every rollout state, regret-weighted targets).
  - The same for language agents: PCCC-RL for evidence-seeking decisions, with one frozen policy finishing both
    branches; C3 for messages in agent teams; EARL for a tool-routing action it designates per task and the policy
    rarely chooses.
  - Reading the branch value as a value of information: decision-theoretic troubleshooting compares expected cost with
    and without one more observation before the repair plan; ToolGate frames tool calls as value of information;
    IGPO and InfoPO credit turns by policy-relative information gain.
- What was not found:
  1. **Which call is forced, where, and why.** Designating the forced call is not new: EARL also designates it (a
     routing action selected per task, such as the calculator for arithmetic). Only PCCC-RL samples its alternative,
     from a fixed proposal. What was not found is the combination:
     - a call designated because it only reads;
     - forced at each state of the policy's own greedy episode on every drawn case, wherever the read adds evidence;
     - with the branch value read as that read's value of information under the current policy.

     EARL forces one step per rollout, drawn in proportion to the policy's own probability of the call. It uses the
     counterfactual only when no factual rollout of its group has a positive reward.
  2. **The target.** No prior work turns a positive forced read into a likelihood target instead of an advantage in a
     ratio-clipped update. My reading, not a claim of those papers: under a ratio clip such as 0.8 to 1.2, one rollout
     batch can raise a call's probability by at most about a factor of 1.2 over its old value. A call at probability
     1e-4 then needs dozens of batches to matter. The draft's positive row, −(Δ/L)·min(z, log 0.75), pulls the same way
     whatever the call's current probability until the 0.75 cap.
  3. **The safety argument.** A read leaves the state unchanged, so its branch differs from the own episode only in
     what the policy reads and one action's cost. Training it where it does not help therefore costs at most one
     action per look. Two works say why this must be measured, not assumed: reads are not harmless in every environment
     (Seen Is Set in Stone), and agents do not always act on what they read (Agents Explore but Agents Ignore). This
     simulator measured both: 383 of 385 forced looks leave a repaired finish repaired, and 94 of the 100 looks that
     show the wrong breaker first end repaired.

**(c) Partly anticipated in mechanism; the prescription was not found.**
- The mechanism is known in general form:
  - A target picked by its realized return on a case whose truth the policy does not see is learned at the rate it
    pays among states that look alike: the imitation gap (Weihs et al., 2021).
  - Imitating outcome-filtered or outcome-conditioned actions need not improve the policy (Eysenbach et al., 2022) and
    fails where returns owe to luck (Paster et al., 2022).
  - The draft defines a fork's value with the unchanged greedy policy after the forced call ("a one-step intervention
    with a multi-step evaluation", `method.tex`). A learned change that also moves later decisions leaves that
    setting, which is the "shift in follow-up" of (c).
- Splitting actions into kinds is known too: measuring versus control (ACNO-MDP, Act-Then-Measure), observation versus
  repair (troubleshooting), gathering versus executing (Look Before You Leap), effect-typed tools (EffectWorld).
- Not found: using the read/write split to decide which calls get counterfactual training targets, with evidence that
  forced targets for state-changing calls shift later decisions while forced reads leave repaired finishes repaired.
- The evidence is observational: one network, one simulator, stored records of past runs. The planned one-factor arm
  is what would test it.

**Area 4 (power systems): the application is new as far as this search reaches.** No learning-based sequential
diagnosis of compound topology, parameter and measurement errors was found. The closest works are:
- a one-shot graph network for breaker statuses that feeds the Lagrange-multiplier method (Yildiz et al., 2026);
- model-based joint identification (Kabiri and Amjady, already cited);
- LLM agents that orchestrate power-system solvers without an RL-trained diagnosis policy (GridMind, Grid-Agent, and
  those listed in the 2026-10-06 review).

## 3. Wording a paper could use

**Contribution (for the list in the introduction).**
> In reinforcement-learning fine-tuning of a tool-using language-model agent with a resettable diagnosis simulator, we
> find that return-only updates do not acquire a read-only check that the policy almost never makes, as expected from
> the dynamics of softmax policy gradients. We address it with counterfactual forcing restricted to read-only calls. At
> states of the policy's own greedy episode the simulator forces the read and the policy continues by itself. The
> difference in return, the value of that read under the current policy, becomes a likelihood target when it is
> positive. Because a read leaves the simulator state unchanged, a target that does not help costs one action. The same
> forcing applied to state-changing calls shifted the policy's later decisions, so we leave those calls to the
> group-relative return update.

**Positioning (for related work).**
> Forcing an alternative action at a restored state and completing the episode with the current policy is rollout
> policy improvement [Bertsekas] and the vine procedure of TRPO [Schulman]. Classification-based policy iteration
> trains toward the best rolled-out action with regret weights [Lazaric]. For language agents, counterfactual replay
> has credited evidence-seeking decisions [PCCC-RL], messages in agent teams [C3] and rarely used tool environments
> [EARL]. Information value has served as a turn-level reward [IGPO, InfoPO] and as a gate on proposed tool calls
> [ToolGate], in the tradition of decision-theoretic troubleshooting, which values an observation by the change it makes
> to the expected cost of repair [Heckerman]. Like EARL, we designate the call we force; we differ in which call, where,
> and how we train on it. We force only calls that read, which cost one action when they do not help. We force them at
> the states of the policy's own greedy episode, not at one step per rollout drawn in proportion to the policy's
> probability of the call. And we train on a positive branch with a likelihood target, not a clipped, KL-regularized
> advantage. Forced state-changing calls teach the call at its base rate among states that look alike, the imitation
> gap of targets chosen with hidden information [Weihs; Eysenbach].

**Must cite and distinguish (new).**
- Closest mechanism: PCCC-RL, EARL, C3, Toolformer.
- Value-of-information framing: ToolGate, IGPO (with InfoPO), Heckerman et al. 1995 and Breese and Heckerman 1996,
  Act-Then-Measure (with Nam et al. 2021).
- Branching baselines a reviewer will name: GiGPO, Tree-GRPO.
- Mechanism of (a): Mei et al. 2020, Yue et al. 2025.
- Mechanism of (c): Weihs et al. 2021, Eysenbach et al. 2022.
- Classical form of the targets: Lazaric et al. 2016.
- Caveats on (b): Seen Is Set in Stone; Agents Explore but Agents Ignore.
- Power systems: Yildiz et al. 2026, next to Kabiri and Amjady.

**Keep (already in the draft).** Bertsekas et al. 1997; Schulman et al. 2015 (the vine sentence can now name the
every-action case); VinePPO; DAgger; AggreVaTe; self-imitation learning; unlikelihood training; GRPO; DAPO; Kabiri and
Amjady 2018.

**Avoid.**
- "First to train language agents on counterfactual or forked tool calls": PCCC-RL, EARL and C3 precede it.
- "Chosen by tool type rather than sampled" as a difference from EARL. EARL also designates its forced call, so this
  sets the claim apart from PCCC-RL only.
- A new credit-assignment method in general.
- Presenting "return-only RL cannot learn rare actions" as our discovery.
- "Read-only calls are safe" without the scope "in a simulator where a read changes neither the state nor the options
  left".
- "Value of information" without a definition. Define it as Q^π(s, read) − V^π(s) under the current greedy
  continuation. It is relative to that policy and can be negative if the policy misuses what it reads; it is not the
  Bayesian value of information, which cannot be negative for free evidence. That last statement is usually cited to
  Good (1967), which was not opened.

**Questions a reviewer is likely to ask.**
- Why not EARL with the read as its designated call, or PCCC-RL with reads as its alternatives? Two arms would answer
  it:
  - the same forced reads trained as a clipped advantage instead of a likelihood target;
  - the read forced at one step per rollout, drawn in proportion to the policy's probability of it, instead of at each
    state of the greedy episode.
- How is "read-only" defined in general? As a call that changes neither the simulator state nor the set of states
  still reachable, at the cost of one action.
- Does the read/write rule hold beyond one network? The current evidence is IEEE 14-bus stored records.

## 4. What could not be verified

- R. A. Howard, "Information Value Theory," IEEE Transactions on Systems Science and Cybernetics, 1966: the IEEE page
  returned no content. ToolGate cites it for its value-of-information framing.
- I. J. Good, "On the Principle of Total Evidence," British Journal for the Philosophy of Science, 1967: the publisher
  page refused automated access. It is the usual citation for "free evidence has non-negative expected value".
- S. Kakade, J. Langford, "Approximately Optimal Approximate Reinforcement Learning," ICML 2002 (restart distribution,
  conservative policy iteration): pages returned 404 and 403. TRPO, which was opened, describes its mixture update.
- Gotti et al., deep-network topology identification for state estimation, IEEE TPS 2021: the repository returned 403.
  The graph-network topology works that Yildiz et al. cite (Zhao et al. 2025, Wang et al. 2021, Ebtia et al. 2024) were
  not opened. Deep-RL detection of false-data-injection attacks on state estimation appeared only in search results;
  it is about attacks, not modeling errors.
- PCCC-RL:
  - ACML 2026 acceptance rests on the arXiv comment.
  - An earlier v1 under another title, seen in search results, was not opened; cite v2.
  - Its appendices were read only in part.
  - Two works it names as closest were not opened: TEMPO (Tran et al., 2026) and IBPO (Ding et al., 2026).
- EARL:
  - Sections 4.2, 4.3, 5.1, 5.3 and Appendix G.2 of v2 were read at the source (HTML text, with the formulas'
    LaTeX); the other sections only through a summary.
  - An appendix statement that base models almost never use the tools was not checked.
  - Which routing action the counterfactual rollouts force in the sorting experiments is not stated in the text read:
    compare (reads the order) or swap (changes the hidden state). Section 4.2 gives only the calculator example, and
    the sorting run's command line in Appendix G.2 names both tools (`earl.training.tools=['swap','compare']`). No code
    link was found in the paper, and its configuration file was not opened.
- ToolGate: the tail of the paper was read only through a summary; its "tool-useful" label was not checked.
- Toolformer: the filtering rule was checked; its default thresholds were not.
- Mei et al. (NeurIPS 2020): the abstract only. A statement that escape time grows as the optimal action's probability
  falls was seen only in a search snippet and is not used above.
- Not reopened: the textbook term "exploring starts" (Monte Carlo ES, Sutton and Barto), and token-level work that also
  uses the word "forking". If the paper keeps "fork", that overlap is worth a check. Of the works the draft already
  cites, only TRPO was reopened; the others are described here as the draft describes them.
- Coverage: web search and arXiv only, with no direct search of IEEE Xplore or Google Scholar. Power-system coverage
  rests on web search and the 2026-10-06 review. Many entries are 2026 preprints that have not been peer reviewed.

## Search log (generic queries)

- Area 1: tree search and branching rollouts in LLM-agent RL; step-level Monte Carlo credit for multi-turn agents;
  group-in-group anchor-state advantages; counterfactual rollouts for LLM agents; MCTS with DPO for web agents; critical
  tokens by rollouts.
- Area 2: information-gain turn rewards; training LLM agents to gather information; value of information for tool
  calls; RL with costly observations; decision-theoretic troubleshooting; Toolformer filtering; read-only versus
  state-changing tools; explore-then-act agents; value of information of sensing actions under a base policy; checks
  before a final answer.
- Area 3: softmax policy gradient and low-probability optimal actions; restart distributions and the
  distribution-mismatch coefficient; classification-based policy iteration; RLVR and pass@k; off-policy guidance for
  GRPO; branched rollouts from expert prefixes; exploring starts and forced rare actions in LLM agents.
- Imitation with privileged teachers; outcome-conditioned imitation in stochastic environments.
- Area 4: RL for topology-error identification; learning-based joint topology, parameter and measurement error
  identification; LLM agents for state estimation and bad data; deep RL with normalized residuals; graph networks for
  breaker-status errors; RL-trained LLM agents for power-system diagnosis.

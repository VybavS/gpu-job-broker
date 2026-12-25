# Replaying the week: results

```
python -m broker.replay data/01a_trace.csv             # one run, per team
python -m broker.replay data/01a_trace.csv --compare   # both policies, 5 runs each
```

The simulated cloud provider includes random failures, such as missing capacity and nodes
that never start. One run could therefore be unusually lucky or unlucky, so the comparison
averages 5 runs, each with a different random seed. The same seed always gives the same
result, so both commands can be repeated with identical output.

## Data problems and what we did

The trace has 494 rows. We replay 478 and never edit the file. Each row left out is
printed with its line number and reason.

| Problem | Rows | Decision |
|---|---|---|
| Asks for 3 or 16 GPUs | 2 | Rejected, as the live service would |
| Repeats another row exactly, once times are in UTC | 14 | One of each pair is kept |
| Time not in UTC | 15 | Converted |
| Not in time order | some | Sorted |
| Runs far beyond its estimate (up to 48 times) | some | Kept, this is realistic |

The trace has no job id, so the repeats are a judgement. Eight of the 14 are inside
vision's burst, where so many similar jobs arrive that about 3 matching pairs would be
expected by chance. Those 8 jobs are about 4 of the 2,100 GPU-hours, so the choice hardly
affects the results. The live service never guesses: it uses the client key.

## Our policy compared with first come, first served

Waits are in minutes. "In 10 min" is the share of jobs that started within 10 minutes.

| Team | Median, ours | Median, FCFS | Longest, ours | Longest, FCFS | In 10 min, ours | In 10 min, FCFS |
|---|---|---|---|---|---|---|
| forecast | 1 | 1 | 33 | 33 | 90% | 89% |
| nlp | 6 | 6 | 43 | 33 | 85% | 90% |
| platform | 0 | 3 | **20** | **121** | 95% | 82% |
| speech | 6 | 6 | **35** | **105** | 88% | 89% |
| vision | 49 | 53 | 125 | 142 | 36% | 35% |
| **Total cost** | **3,155** | **3,097** | | | | |

- **What fairness buys:** on 5 March vision submits about 166 jobs in 5 minutes. With first
  come, first served, platform and speech then wait up to two hours. With our policy they
  wait at most about 35 minutes, for 2% more money.
- **What it does not buy:** nlp does slightly worse, and on ordinary days the two policies
  are about equal.
- **The 10-minute wish is not met for everyone.** Four teams start 85 to 95% of their jobs in
  time. Vision's burst cannot: it needs about 160 GPUs at once and 10 nodes have at most 80.
- **Idle money:** about 28% of the cost is unused time (startup, idle and empty GPUs). One
  team per node is a large part of that. We accept it as the price of Security's rule.

## How the replay changed the design

The first version limited each team to 6 nodes and kept small nodes for as long as they
were busy. Vision's median wait was 97 minutes (seed 1). The expected cause was launching
small nodes too early, so that waiting a minute first would help. The replay showed
otherwise: when the burst came, vision was already at its limit with mostly small nodes,
which its long queue kept busy, while other slots stayed empty.

We tried several changes in a prototype, averaged over 10 seeds:

| Change | Vision median wait | Longest wait, other teams | Cost |
|---|---|---|---|
| None | 115 | 60 | 3,062 |
| Wait a minute before launching | 113 | 43 | 3,083 |
| Limit of 8 nodes | 69 | 40 | 3,075 |
| Limit of 10 nodes (none) | 53 | 118 | 3,080 |
| Replace small nodes when the queue is long | 89 | 46 | 3,139 |
| **Limit of 8 and replace small nodes** | **48** | **42** | **3,140** |

We chose the last one.

## Limits of this result

- It is one week with one large burst. The limit of 8 was chosen on the same data it is
  measured on, so it should be checked again with real use.
- The capacity problems are our own model: about 5% of launches start an outage of 5 to 30
  minutes.
- Interruptible nodes, at 35% of the price, are not used. They are the largest saving left.

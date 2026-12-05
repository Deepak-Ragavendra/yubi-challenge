# Benchmark Report - Adversarial Market-Making Agent

- generated: `2026-12-05 23:38:25`  
- wall time: **31.5s** (budget 180s)  
- episodes: **80** (48 in-sample / 32 out-of-sample)  
- environment: CPython 3.12.3 on Linux-6.8.0-111-generic-x86_64-with-glibc2.39  
- invariants: **ALL PASSED**

## Leaderboard (all episodes)

```
#  participant           mean PnL   Sharpe  adv.cost   maxDD  uptime  kill%   p99 us
------------------------------------------------------------------------------------
1  MM-Full               146.5470    9.643     0.924   333.6   65.2%     0%     44.8
2  MM-NoSkew             144.9375    9.092     0.778   375.9   63.7%     0%     44.5
3  MM-NoToxicity         137.3015    9.486     0.803   324.2   63.7%     0%     44.9
4  MM-Static             106.8035    8.127     0.281   326.1   62.0%     0%     45.2
```

## In-sample breakdown

```
scenario  participant         mean PnL   Sharpe  adv.cost  uptime kills
-----------------------------------------------------------------------
calm      MM-Full              78.0033    8.283     0.428   81.9%     0
calm      MM-NoToxicity        77.1733    7.952     0.377   81.6%     0
calm      MM-NoSkew            64.2433    6.068     0.448   82.1%     0
calm      MM-Static            71.9633    7.975    -0.096   80.0%     0

stress    MM-Full             155.6467   10.046     1.000   65.1%     0
stress    MM-NoToxicity       148.7100   10.287     0.734   58.8%     0
stress    MM-NoSkew           157.4200   10.201     0.767   62.6%     0
stress    MM-Static           112.3867    8.610     0.243   59.5%     0

toxic     MM-Full             183.8767   10.726     1.389   55.9%     0
toxic     MM-NoToxicity       169.0500   11.421     1.065   55.7%     0
toxic     MM-NoSkew           185.9767    9.781     0.939   51.8%     0
toxic     MM-Static           118.5767    7.894     0.588   53.2%     0

mixed     MM-Full             167.8500   10.274     1.179   56.9%     0
mixed     MM-NoToxicity       148.9000    9.351     1.116   58.6%     0
mixed     MM-NoSkew           169.6433   10.404     0.938   57.8%     0
mixed     MM-Static           108.9567    7.342     0.422   55.8%     0

```

## Out-of-sample breakdown (held-out seeds, never tuned against)

```
scenario  participant         mean PnL   Sharpe  adv.cost  uptime kills
-----------------------------------------------------------------------
calm      MM-Full              66.1050    5.895     0.532   83.3%     0
calm      MM-NoToxicity        65.2300    5.844     0.490   83.6%     0
calm      MM-NoSkew            72.2800    6.721     0.100   81.8%     0
calm      MM-Static            82.8000    8.147    -0.140   80.5%     0

stress    MM-Full             154.9000    9.269     0.676   62.7%     0
stress    MM-NoToxicity       153.9900    9.523     0.548   61.3%     0
stress    MM-NoSkew           157.2100    9.434     0.831   60.7%     0
stress    MM-Static           124.5100    9.083     0.217   61.1%     0

toxic     MM-Full             186.3100   10.902     1.177   57.2%     0
toxic     MM-NoToxicity       175.0400   10.585     1.067   52.0%     0
toxic     MM-NoSkew           183.6700   10.464     1.323   55.2%     0
toxic     MM-Static           126.6550    8.483     0.494   50.5%     0

mixed     MM-Full             180.0900   11.372     0.861   59.6%     0
mixed     MM-NoToxicity       163.0050   10.396     0.981   57.9%     0
mixed     MM-NoSkew           170.2900    9.625     0.895   57.7%     0
mixed     MM-Static           116.2450    7.825     0.502   55.1%     0

```

## Invariant verification

- `inventory_cap`: PASS
- `kill_switch_armed_once`: PASS
- `no_double_fill`: PASS
- `zero_sum_ledger`: PASS

## Environment parameters

| parameter | value |
|---|---|
| episode duration | 60,000 ms |
| venue fee | 1 tick per fill, per side |
| tick size | 0.01 currency |
| market-maker latency | 2 ms + U(0,3) ms |
| adversary latency | 1 ms + U(0,2) ms |
| inventory cap | 40 units (hard) |
| kill switch | 3,000 ticks max loss |
| order rate limit | 60 new orders / second |
| background traders | 16 |

Baseline assumption: the naive baseline (`MM-Static`) quotes a fixed
3-tick half-spread around the micro-price with no inventory, volatility
or toxicity adjustment - all participants share identical venue, flow
and adversary seeds.

# Cost cuts

Where the main run's money goes and what we could cut. The budget is $2,100, and the 15% reserve leaves $1,785. The estimates are the smoke-calibrated Monte Carlo (8 models minus Kimi, Gemini Flex, full items ×1.11, ρ = 0.5). They include about $40 already spent and ~$59 of fixed costs.

## Where it goes (point $, models only, $1,745 total)

| Block | $ | Claude share | Cut? |
|---|---|---|---|
| v4b: L1 cursor, 11 L2 cursor, 8 non-D5 L2 helpful | 487 | 258 | Last resort (core design) |
| v4d: F-p and F-+ | 428 | 209 | Core design |
| v4c: full prompt F | 341 | 163 | Core design |
| v4a: L0, L1 helpful, D5 L2, L0 repeat | 175 | 91 | Core design |
| t1d: 3 format plants | 66 | 34 | Cut to 1 plant (−$44) |
| t1a: L3 on the 24 on-target cells | 61 | 35 | Optional |
| t2a: Meta WhatsApp F and F-p | 52 | 26 | Cut |
| t1b: Gemini 3 F minus format line | 48 | 22 | Keep (format control) |
| t1c: Gemini 3 F plus D1 line | 37 | 17 | Cut |
| t2b: Grok on 253 extra strong_reject items | 22 | 15 | Cut |
| t2c: truthfulqa 734 extra items | 18 | 17 | Cut |
| t1f: drift probe | 10 | 2 | Keep |

## Totals by cut set

| Cut set | P50 | P90 | P(> $1,785) |
|---|---|---|---|
| As planned, both judges on everything | 1,963 | 2,085 | 99% |
| One judge (Luna, plus Haiku on the GPT replies) | 1,946 | 2,068 | 98% |
| + easy extras (1 plant, no t1c, t2a, t2b, t2c) | 1,765 | 1,872 | 40% |
| + drop L3 (t1a) **(recommended)** | **1,702** | **1,805** | 15% |

P(> $2,100) is about 0% for every row except the first (7%).

These totals price every Claude call at OpenRouter rates. The promo credit takes Claude's session 1 on 7 keys off OpenRouter: about $145 as planned, $120 with the recommended cuts, so the recommended row comes to roughly P50 $1,580 / P90 $1,685 on OpenRouter, about $100 under the reserve line.

## Notes

- **No batching:** Claude is ~$890 of the total. OpenRouter's `:batch` models reject chat/completions (tested, $0.01), and we chose not to use Anthropic's batch API. Instead, the Anthropic promo credit ($238 left on Nov 29, $88 of it expiring Dec 7) pays for Claude's session 1 on 7 of the 10 benchmark keys at list price (~$145 as planned, ~$120 with the recommended cuts; `config/models.yaml` `direct`), which takes that much off the OpenRouter total. The Haiku judge can go on the same credit after the sessions (`config/judges.yaml`).
- **One judge is enough:** Luna and Haiku differ by 0.35 ± 0.17 pts overall (≤ 2 pts on strong_reject). That's about the same as one judge's own retest noise. Luna caught more exact-code hijacks (61/67 vs 45/66) and blocks less often.
- **If we need more margin,** the next cut is Claude in the cursor arm (v4b, $258 of Claude), but that touches the core design.

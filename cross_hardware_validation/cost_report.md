# Modal costs at Phase 2 close

At 20:56 UTC on 14 December 2026, after all workers stopped, Modal reported **$4.64297829 metered**, $4.64 in credits applied and $0 billed. It included $0.00297829 of egress covered by the allowance. Volume charges then showed $0. The workspace started at zero. The CLI can lag settlement. No future rate or credit balance is inferred from a zero invoice.

The [local ledger](results/cost.json) totals **$5.67067** including failed attempts. No reservations remain open. On the shared $15 cap the conservative spendable amount is **$7.82933** after a $1.50 contingency for startup, shutdown, storage, builds, egress and accounting delay. The next study targets at most $6 of additional work. The cap applies to usage before credit offsets.

We check workspace rates and reserve maximum CPU (eight physical cores), memory (48 GiB) and requested GPU time plus four minutes before launching one worker. Settlement uses the client allocation window plus one minute at the same upper rates. The [guard](modal/budget.py) takes the larger of metered usage and accumulated estimates to avoid double counting. Two failed preparation attempts and one GPU preflight failure are included. The latter compared a JSON array with a Python tuple. The corrected check also verifies the fused MoE source hash. No failed trial contributed data. Retained model and compile volumes support reproduction. Check ongoing usage separately from this snapshot.

Rates used per hour were $4.29 per H100, $1.99 per L40S, $0.0473 per CPU core and $0.008 per GiB of memory. Verify [Modal pricing](https://modal.com/pricing) and [billing](https://modal.com/docs/guide/billing) before a new campaign.

# Demo Forward-Test Manual

Before ANY consideration of semi-auto execution (and long before anything
else), run this checklist on a demo account for at least two full weeks.

## Preparation

- [ ] Fresh demo account, only this EA's magic number used.
- [ ] `settings.yaml` untouched: signal_only, dry_run, kill_switch, autonomous off.
- [ ] events.txt maintained within 48 h for the whole period.
- [ ] Telegram bot verified (you receive signals).

## Phase 1 — signal_only (minimum 1 week)

- [ ] Every H1 meeting produced a committee decision or a logged block reason.
- [ ] dashboard.html refreshed each cycle.
- [ ] No unexpected events in the audit trail.
- [ ] Signals match the strategies' checklists (spot-check 5 signals manually).

## Phase 2 — semi_auto with dry_run=true (minimum 1 week)

- [ ] Approve a few signals from your chat: outcome must be "DRY RUN only".
- [ ] Verify: expired approvals rejected, double-approve rejected,
      a second user (if any) cannot approve.
- [ ] Kill switch and daily counters behave on simulated loss days
      (verify in the audit trail).

## Phase 3 — semi_auto, dry_run=false, demo account only

- [ ] Confirm the account type is demo in MT5.
- [ ] Approve one signal: verify fills, partial exits at TP1/2/3,
      break-even move, and the audit trail rows.
- [ ] Let the daily loss/limits trigger at least once and confirm the block.

## Exit criteria

Any unexplained order, missing audit row, wrong volume, or unlogged error
fails the run: stop, investigate, fix, restart the clock. Autonomous mode
requires a separate, explicit decision after reviewing this evidence.

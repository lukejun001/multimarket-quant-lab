What does this change, and why?

- [ ] Offline tests pass: `MQLAB_OFFLINE=1 python -m pytest -m "not live"` (Windows PowerShell: `$env:MQLAB_OFFLINE = "1"; python -m pytest -m "not live"`)
- [ ] New behaviour comes with offline tests
- [ ] No keys, tokens, passwords or personal data anywhere in the change
- [ ] No licensed data (such as CRSP from WRDS) or its identifiers
- [ ] No code that places an order, and no adapter holds a live-trading key
- [ ] Model-written or submitted code still runs only in the Docker sandbox
- [ ] My own `experiments/ledger.jsonl` and `experiments/generated/` are not included

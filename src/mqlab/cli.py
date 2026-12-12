"""Command line: `python -m mqlab <command>` (or `mqlab <command>` once installed).

Start here.
  doctor                        is this machine ready, which keys are set (names only), what is unlocked, what to do next
  quickstart [--empty]          load the published ledger and reproduce one of its results in under a minute: no key, no
                                model, no Docker (--empty: judge one new idea in an empty ledger instead)

The pipeline (see mqlab/pipeline.py). `run` does all five stages; each stage also works alone.
  run                           ideate -> test -> promote -> paper -> status, once
  ideate                        propose hypotheses     --proposer template|spec|code|rdagent  --n N  --universe KEY  --llm SOURCE
  test [ID ...]                 backtest and judge what is untested (or the given ids; --retest to judge again)
  replicate ID                  run an idea's frozen rule once on unseen data: --start/--end, --instruments, or --universe KEY
                                (e.g. crsp/sp500_1995; without dates, the part of its span outside the idea's own sample)
  promote [ID ...]              freeze tested ideas for forward testing (no ids: every 'promising' one)
  paper [ID ...]                one forward step per completed bar on live quotes; --watch SECONDS keeps stepping
  status                        where every idea stands, and each forward test against its backtest
  stop DEPLOYMENT_ID            end a forward test and close its simulated positions
  allocate                      size the active forward tests as one book (risk parity, correlation clusters, volatility target)
  monitor                       write the forward-test report (data/monitor/forward_tests.md) and print its summary
  app [--no-open] [--out PATH]  every idea and its result in one page (data/app/ideas.html), opened in the browser
                                (--out writes it elsewhere, unopened; --published --out PATH: from the published ledger alone)
  universes [--refresh]         which markets new ideas may use under lab.toml (horizon, testable end to end), and why not the rest
  submit FILE                   run your own idea (FILE.py with an IDEA dict, or FILE.json) through the same gates; needs Docker
  daily [--force]               the scheduled research run on the free models in lab.toml: a few ideas each hour, up to the day's limit
  schedule ACTION               install | status | remove: forward steps every few minutes and the daily research run, without a terminal
  llm [SOURCE]                  which model the spec/code proposers use, and one real round trip to prove it answers
  bench [SOURCE ...]            which model writes code that does what it was asked: five rules with a known answer, per model
                                SOURCE: opencode:<provider>/<model> | claude | nvidia:<model> | <any OpenAI-compatible host>:<model>

Tools.
  adapters                      list adapters and whether they can run here
  verify [ID ...]               fetch real sample data for adapters, run their examples, update the registry
  coverage                      rebuild and print the coverage summary
  backtest STRATEGY ID [ID...]  run one backtest and print the summary
  ledger [--force]              export the experiment ledger (experiments/ledger.jsonl); --force: even over a larger one
  report                        rebuild coverage and write docs/COVERAGE.md from it
  rdagent ACTION                setup | health | status: the RD-Agent install behind `--proposer rdagent`

For the owner's optional extras (not needed to use the lab).
  sync [--status | --full]      copy the findings ledger to the hosted mirror named in .env (the local file stays the original)
  wrds login | check | status   a university WRDS subscription: store the login (you, in your own terminal), list what it can read
  crsp ...                      the local cache of licensed CRSP daily stock data behind the `crsp` adapter (mqlab/sources/crsp_cache.py)

Errors are printed as one line; set MQLAB_DEBUG=1 to see the full traceback.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from mqlab.api import Lab
from mqlab.metrics import to_py


def _print(obj) -> None:
    print(json.dumps(to_py(obj), indent=1, default=str), flush=True)


def _safe_console() -> None:
    """A console that cannot show a character (cp1252 on many Windows machines) prints a replacement, never crashes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if (getattr(stream, "encoding", "") or "").lower().replace("-", "") not in ("utf8", "utf_8"):
                stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def _one_line(exc: BaseException) -> tuple[str, int]:
    """(message, exit code) for an error a user can act on, worded as cause and fix."""
    from mqlab.adapters.base import AdapterUnavailable
    from mqlab.http import HttpError
    text = str(exc).strip().strip("'\"")
    if isinstance(exc, AdapterUnavailable):
        if "missing credential" in text:
            return f"{text}. Put the key(s) in .env (copy .env.example; the comments say where to get each, most are free) and run again.", 2
        return text, 2
    if isinstance(exc, HttpError) and exc.status is None:
        return f"network: could not reach {exc.url.split('/')[2] if '//' in exc.url else exc.url}. Check the internet connection, a proxy or a firewall.", 2
    if isinstance(exc, FileNotFoundError):
        return f"no such file: {exc.filename}", 2
    if isinstance(exc, KeyError):
        return text, 1
    return f"{type(exc).__name__}: {text}" if not isinstance(exc, (ValueError, RuntimeError)) else text, 1


def main(argv: list[str] | None = None) -> int:
    _safe_console()
    import requests
    try:
        return _main(argv)
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, RuntimeError, OSError, requests.RequestException) as exc:
        # Conditions a user can act on (a missing key, file, network, model or Docker) get one line. Anything else is a
        # bug and keeps its traceback, so the scheduled runs' logs still show where it happened.
        if os.environ.get("MQLAB_DEBUG") == "1":
            raise
        message, code = _one_line(exc)
        print(f"error: {message}", file=sys.stderr, flush=True)
        return code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mqlab", description="Multi-market quant research lab (research, backtest and paper trading only; "
                                                               "no code here places a real order).",
                                     epilog=__doc__.split("\n", 2)[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"mqlab {__import__('mqlab').__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    p = sub.add_parser("doctor", help="check this machine; key names only, never values; exit 0 when the keyless path works")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--offline", action="store_true", help="skip the network check")
    p = sub.add_parser("quickstart", help="load the published ledger (empty ledger only) and reproduce one published result: download, "
                                          "backtest after costs, judge; records nothing. No key, model or Docker")
    p.add_argument("--empty", action="store_true", help="start from an empty ledger instead: judge one new idea there and record it")
    for name, what in (("run", "ideate, test, promote, paper and status, once"), ("ideate", "propose new hypotheses")):
        p = sub.add_parser(name, help=what)
        p.add_argument("--proposer", choices=["template", "spec", "code", "rdagent", "claude"], default="template",
                       help="template: every built-in strategy on every universe (no model); spec: a model picks strategy and parameters; "
                            "code: a model writes new signal code (needs Docker); rdagent: RD-Agent drives the code-writing loop; claude: spec with --llm claude")
        p.add_argument("--llm", help="model for spec/code, e.g. openrouter:<model>, nvidia:<model>, ollama:<model>, claude (default: MQLAB_LLM)")
        p.add_argument("--n", "--ideas", dest="n", type=int, default=3, help="how many ideas to propose")
        p.add_argument("--universe", help="restrict proposals to one universe key (see `universes`)")
        p.add_argument("--adapters", nargs="*", help="restrict proposals to these adapter ids")
        if name == "run":
            p.add_argument("--capital", type=float, help="paper capital for each newly promoted idea (default: costs.account_size in lab.toml)")
    p = sub.add_parser("test", help="backtest and judge what is untested")
    p.add_argument("ids", nargs="*", type=int, help="idea ids (default: every untested idea)")
    p.add_argument("--limit", type=int, help="judge at most this many")
    p.add_argument("--retest", action="store_true", help="judge again ideas that already have a verdict (the new verdict becomes the idea's latest; it is not counted as another idea)")
    p = sub.add_parser("replicate", help="run an idea's frozen rule once on data it was not developed on")
    p.add_argument("id", type=int, help="the idea id (see `status` or `app`)")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--instruments", nargs="*", help="other instruments, in the order of the original's (default: the same ones, so give other dates)")
    p.add_argument("--universe", help="run it on this universe's instruments, e.g. crsp/sp500_1995 (without --start/--end: the part of its span "
                                      "outside the idea's own sample, at least three years, or refused)")
    p = sub.add_parser("promote", help="freeze tested ideas for a forward (paper) test")
    p.add_argument("ids", nargs="*", type=int, help="idea ids (default: every 'promising' one that passes the holdout and engine checks)")
    p.add_argument("--capital", type=float, help="default: costs.account_size in lab.toml")
    p = sub.add_parser("paper", help="one simulated forward step per completed bar, on live public quotes (never a real order)")
    p.add_argument("ids", nargs="*", type=int, help="idea ids (default: every active forward test)")
    p.add_argument("--watch", type=float, metavar="SECONDS", help="keep stepping every SECONDS until interrupted")
    sub.add_parser("status", help="where every idea stands, and each forward test against its backtest")
    p = sub.add_parser("stop", help="end a forward test and close its simulated positions")
    p.add_argument("deployment_id", type=int)
    p = sub.add_parser("allocate", help="size the active forward tests as one book")
    p.add_argument("--target-vol", type=float, help="annual volatility the book is scaled down to (default 0.10)")
    p.add_argument("--max-weight", type=float, help="largest share of the book one idea may take (default 0.35)")
    p.add_argument("--cluster-corr", type=float, help="correlation above which two ideas count as one bet (default 0.7)")
    sub.add_parser("monitor", help="write the forward-test report and print its summary")
    p = sub.add_parser("app", help="every idea and its result with details, as one page opened in the browser")
    p.add_argument("--no-open", action="store_true", help="write the page without opening a browser")
    p.add_argument("--out", metavar="PATH", help="write the page to PATH instead of data/app/ideas.html (and do not open a browser)")
    p.add_argument("--published", action="store_true",
                   help="build the page from the published ledger (experiments/ledger.jsonl) alone, in a throwaway database; needs --out")
    sub.add_parser("record", help="save data venues keep no history of (Coinbase US perpetual funding); the schedule runs it")
    sub.add_parser("costs", help="what one trade is charged on each instrument open for research, under lab.toml")
    p = sub.add_parser("universes", help="which markets new ideas may use under lab.toml, and why not the rest (first run: about 10 minutes)")
    p.add_argument("--refresh", action="store_true", help="probe the live sources again instead of using the 12-hour memory")
    p = sub.add_parser("submit", help="judge your own idea: a .py signal file with an IDEA dict (examples/my_first_idea.py) or a .json file; "
                                      "its code runs only in the Docker sandbox")
    p.add_argument("file", help="FILE.py (signal code plus IDEA = {title, reason, universe, instruments}) or FILE.json (one idea or a list)")
    p.add_argument("--source", default="pilot", help="who wrote it, recorded with the idea (default: pilot)")
    p.add_argument("--llm", help="model for the optional mechanism part of the novelty check (default: MQLAB_LLM, if set)")
    p.add_argument("--no-llm", action="store_true", help="never call a model: the novelty check compares wording only")
    p = sub.add_parser("daily", help="the scheduled research run (needs Docker and a model; says why not when either is missing)")
    p.add_argument("--force", action="store_true", help="run even if today's run already succeeded")
    p = sub.add_parser("schedule", help="install | status | remove the recurring jobs (Windows Task Scheduler; elsewhere it prints crontab lines)")
    p.add_argument("action", choices=["install", "status", "remove"])
    p.add_argument("--every", type=int, metavar="MINUTES", help="how often to step the forward tests (default: lab.toml [forward] schedule_minutes)")
    p.add_argument("--force", action="store_true", help="install or remove even when the tasks belong to another copy of the lab on this machine")
    p = sub.add_parser("bench", help="score models on five coding tasks with a known right answer (default: free_models in lab.toml)")
    p.add_argument("sources", nargs="*")
    p.add_argument("--tasks", nargs="*", default=None)
    p = sub.add_parser("llm", help="which model the spec/code proposers use, and one real call to prove it answers")
    p.add_argument("source", nargs="?")
    sub.add_parser("adapters", help="list market adapters and whether they can run here (a missing key is named)")
    p = sub.add_parser("verify", help="fetch real sample data for adapters, run their examples, update the registry")
    p.add_argument("ids", nargs="*")
    p.add_argument("--no-examples", action="store_true")
    p.add_argument("--no-coverage", action="store_true", help="write only this adapter's verification record; do not rebuild coverage.json")
    sub.add_parser("coverage", help="rebuild and print the coverage summary")
    p = sub.add_parser("backtest", help="run one built-in strategy on given instruments and print the summary")
    p.add_argument("strategy", help="a built-in strategy: ts_momentum, ma_cross, mean_reversion, xs_momentum, pairs, vol_target_trend, "
                                    "funding_carry, basis_carry, buy_and_hold, equal_weight_rebalanced")
    p.add_argument("instruments", nargs="+", help="instrument ids, e.g. yahoo:SPY binance_spot:BTCUSDT")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--interval", default="1d")
    p.add_argument("--engine", default="vector")
    p.add_argument("--param", action="append", default=[], help="name=value (JSON value), repeatable")
    p = sub.add_parser("ledger", help="export the experiment ledger to experiments/ledger.jsonl (refuses to replace it with a smaller one)")
    p.add_argument("--force", action="store_true", help="replace experiments/ledger.jsonl even when it holds more ideas than your ledger")
    sub.add_parser("report", help="rebuild coverage and write docs/COVERAGE.md")
    p = sub.add_parser("rdagent", help="the RD-Agent install (WSL2/Linux) behind `--proposer rdagent`")
    p.add_argument("action", choices=["setup", "health", "status"])
    p = sub.add_parser("sync", help="owner's extra: copy the ledger to a hosted mirror set in .env (TURSO_DATABASE_URL, TURSO_AUTH_TOKEN)")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="--status | --full")
    p = sub.add_parser("wrds", help="university subscribers only: WRDS login (run it yourself, in your own terminal) | check | status")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("crsp", help="university subscribers only: the local cache of licensed CRSP data (its own options: `crsp --help`)")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    return parser


def _main(argv: list[str] | None = None) -> int:
    parser = _parser()
    given = list(sys.argv[1:] if argv is None else argv)
    if given[:1] == ["sync"]:    # these read their own options (argparse would stop at `sync --status`)
        from mqlab import ledger_sync
        return ledger_sync.main(given[1:])
    if given[:1] == ["wrds"]:
        from mqlab.sources import wrds
        return wrds.main(given[1:])
    if given[:1] == ["crsp"]:
        from mqlab.sources import crsp_cache
        return crsp_cache.main(given[1:])
    args = parser.parse_args(argv)
    if args.command == "doctor":
        from mqlab import doctor
        return doctor.main((["--json"] if args.json else []) + (["--offline"] if args.offline else []))
    if args.command == "quickstart":
        from mqlab import quickstart
        try:
            quickstart.run(empty=args.empty)
        except quickstart.QuickstartError as exc:
            print(f"quickstart stopped: {exc}", file=sys.stderr, flush=True)
            return 2
        return 0
    if args.command == "rdagent":
        from mqlab import rdagent
        return rdagent.main(args.action)
    if args.command == "schedule":
        from mqlab import schedule
        result = {"install": lambda: schedule.install(args.every, force=args.force), "status": schedule.status,
                  "remove": lambda: schedule.remove(force=args.force)}[args.action]()
        _print(result)
        return 0 if result.get("ok", True) else 1
    if args.command == "llm":
        from mqlab import llm
        result = llm.describe(args.source)
        _print(result)
        return 0 if result["ok"] else 1
    if args.command == "bench":
        from mqlab.experiments import model_bench
        result = model_bench.run(args.sources or None, args.tasks)
        _print({**result, "models": [{k: m[k] for k in ("model", "passed", "of", "runnable", "seconds_per_task")}
                                     | {"failed": {t["task"]: t["problem"] for t in m["tasks"] if not t["passed"]}} for m in result["models"]]})
        return 0
    if args.command == "app":
        from mqlab import ideas_app
        if args.published:
            if not args.out:
                raise ValueError("app --published needs --out PATH (it never writes your own page, data/app/ideas.html)")
            _print(ideas_app.build_published(args.out))
            return 0
        # --out writes the page where you say and does not open a browser; without it nothing changes
        _print(ideas_app.open_app(Lab(), show=not (args.no_open or args.out), path=args.out))
        return 0
    lab = Lab()

    if args.command in ("run", "ideate", "test", "replicate", "promote", "paper", "status", "stop", "allocate", "monitor", "record", "costs", "universes", "submit", "daily"):
        from mqlab import pipeline
        try:
            if args.command == "run":
                _print(pipeline.run(lab, args.proposer, args.n, args.universe, args.capital, args.llm))
            elif args.command == "ideate":
                _print(pipeline.ideate(lab, args.proposer, args.n, args.universe, args.adapters or None, args.llm))
            elif args.command == "allocate":
                from mqlab import portfolio
                _print(portfolio.allocate(lab, target_vol=args.target_vol, max_weight=args.max_weight, cluster_corr=args.cluster_corr))
            elif args.command == "test":
                _print(pipeline.test(lab, args.ids or None, args.limit, args.retest))
            elif args.command == "replicate":
                result = pipeline.replicate(lab, args.id, args.start, args.end, args.instruments or None, args.universe)
                _print(result)
                if result.get("recorded") is False:         # cannot be replicated / not testable there: nothing was recorded
                    return 1
            elif args.command == "promote":
                _print(pipeline.promote(lab, args.ids or None, args.capital))
            elif args.command == "paper":
                while True:
                    _print(pipeline.paper(lab, args.ids or None))
                    if not args.watch:
                        break
                    time.sleep(max(args.watch, 1.0))
            elif args.command == "status":
                _print(pipeline.status(lab))
            elif args.command == "monitor":
                _print(pipeline.monitor(lab))
            elif args.command == "record":
                _print(pipeline.record(lab))
            elif args.command == "costs":
                _print(pipeline.costs(lab))
            elif args.command == "universes":
                from mqlab import settings
                from mqlab.experiments import workflow

                def listed(ids: list) -> object:            # a universe of hundreds as its size and a few examples; licensed ids not at all
                    if any(workflow.licensed(i) for i in ids):
                        return f"{len(ids)} instruments (licensed ids, not shown)"
                    return ids if len(ids) <= 40 else f"{len(ids)} instruments, for example {', '.join(ids[:6])}"
                open_, left_out = pipeline.research_universes(lab, refresh=args.refresh)
                _print({"horizon": settings.get("research", "horizon"), "testable_only": settings.get("research", "testable_only"),
                        "max_cost_to_move": settings.get("research", "max_cost_to_move"), "closed_venues": settings.get("access", "closed_venues"),
                        "open_for_research": {k: {"instruments": listed(u["instruments"]), "interval": u["interval"], "start": u.get("start"),
                                                  **({"can_be_quoted": u["quotable_members"]} if "quotable_members" in u else {}),
                                                  **({"cost_to_move": round(u["cost_to_move"], 3)} if "cost_to_move" in u else {})} for k, u in open_.items()},
                        "left_out": left_out})
            elif args.command == "submit":
                ideas = pipeline.read_ideas(args.file)
                _print(pipeline.submit(lab, ideas, args.source, args.llm, use_llm=not args.no_llm))
            elif args.command == "daily":
                result = pipeline.daily(lab, args.force)
                _print(result)
                return 0 if result["ok"] else 1
            else:
                _print(pipeline.stop(lab, args.deployment_id))
        except KeyboardInterrupt:
            return 130
        except (KeyError, ValueError, RuntimeError) as exc:
            _print({"ok": False, "error": str(exc).strip("'\"")})
            return 1
    elif args.command == "adapters":
        _print(lab.adapters())
    elif args.command == "verify":
        results = lab.verify(args.ids or None, run_examples=not args.no_examples, rebuild_coverage=not args.no_coverage)
        _print({k: {"data_ok": v["data"]["ok"], "example_ok": v["example"].get("ok"), "error": v["data"].get("error") or v["example"].get("error", ""),
                    "checks": [{x: c.get(x) for x in ("symbol", "kind", "rows", "first_ts", "last_ts", "ok", "error")} for c in v["data"]["checks"]]}
                for k, v in results.items()})
        return 0 if all(v["data"]["ok"] for v in results.values()) else 1
    elif args.command == "coverage":
        cov = lab.coverage()
        _print({"summary": cov["summary"], "market_types_operational": cov["market_types_operational"],
                "entries": [{k: e[k] for k in ("id", "status", "reason")} for e in cov["entries"]]})
    elif args.command == "backtest":
        params = {}
        for item in args.param:
            key, _, value = item.partition("=")
            try:
                params[key] = json.loads(value)
            except json.JSONDecodeError:
                raise ValueError(f"--param {item!r}: the value must be JSON, e.g. lookback=60 or allow_short=true") from None
        _print(lab.backtest(args.strategy, args.instruments, args.start, args.end, args.interval, params, args.engine).summary())
    elif args.command == "ledger":
        print(lab.db.export_jsonl(allow_shrink=args.force))
    elif args.command == "report":
        from mqlab.report import write
        print(write())
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Launch the installed RD-Agent workflow with the lab's proposal settings."""
from __future__ import annotations

import argparse
import asyncio

from dotenv import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loops", type=int, required=True)
    args = parser.parse_args()
    if args.loops < 1:
        parser.error("--loops must be positive")
    # Like the upstream CLI, load the working-dir config before RD-Agent creates its settings singletons.
    load_dotenv(".env")
    from rdagent.components.workflow.rd_loop import RDLoop
    from mqlab_rdagent.scenario import LabSettings

    loop = RDLoop(LabSettings())
    asyncio.run(loop.run(loop_n=args.loops))
    print(f"MQLAB_COMPLETE {len(loop.trace.hist)}", flush=True)
    if len(loop.trace.hist) != args.loops:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

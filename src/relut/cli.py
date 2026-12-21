"""Command-line interface for RELUT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from relut.pipeline import DEFAULT_CKPT, RelutPipeline
from relut.stage1.train import train_sprinkles


def main() -> None:
    parser = argparse.ArgumentParser(prog="relut", description="RELUT: Blind Log reconstruction & 3D LUT retracing")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="Trace a 3D .cube LUT from a graded video or image")
    p_trace.add_argument("input", help="Path to graded video or image")
    p_trace.add_argument("--profile", default="apple_log_2", help="Target Log profile (default: apple_log_2)")
    p_trace.add_argument("--out", required=True, help="Output .cube LUT path")
    p_trace.add_argument("--export-log", default=None, help="Optional path to export reconstructed Log video/image")
    p_trace.add_argument("--frames", type=int, default=24, help="Number of sampled frames")
    p_trace.add_argument("--width", type=int, default=480, help="Working frame width")
    p_trace.add_argument("--algo-only", action="store_true", help="Disable AI sprinkles (run main algorithm only)")
    p_trace.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Stage 1 sprinkles checkpoint path")

    p_train = sub.add_parser("train", help="Train Stage 1 AI sprinkles atop AlgorithmicDegrader")
    p_train.add_argument("--epochs", type=int, default=24)
    p_train.add_argument("--num-episodes", type=int, default=280)
    p_train.add_argument("--batch-size", type=int, default=8)

    p_serve = sub.add_parser("serve", help="Launch local FastAPI studio web interface")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("mcp", help="Run RELUT as a stdio MCP server")

    p_setup = sub.add_parser("setup", help="Install/verify RELUT, configure MCP client(s), and install the relut skill")
    p_setup.add_argument("--no-install", action="store_true", help="Skip pip install -e .")
    p_setup.add_argument("--no-mcp", action="store_true", help="Skip updating MCP config files")
    p_setup.add_argument("--no-skill", action="store_true", help="Skip installing skills/relut")
    p_setup.add_argument("--mcp-config", type=Path, default=None, help="Extra MCP config JSON path")
    p_setup.add_argument("--skill-dir", type=Path, default=None, help="Extra skill target directory")

    args = parser.parse_args()
    if args.cmd == "trace":
        if args.frames < 1:
            parser.error("--frames must be >= 1")
        if args.width < 2:
            parser.error("--width must be >= 2")
        pipe = RelutPipeline(
            profile_name=args.profile,
            checkpoint_path=args.ckpt,
            use_sprinkles=not args.algo_only,
        )
        res = pipe.trace_video(
            args.input,
            args.out,
            num_frames=args.frames,
            max_width=args.width,
            export_log_path=args.export_log,
        )
        summary = res.summary_dict()
        summary["mode"] = "algo_plus_ai" if pipe.reconstructor.sprinkles is not None else "algo_only"
        print(json.dumps(summary, indent=2))
    elif args.cmd == "train":
        if args.epochs < 1 or args.num_episodes < 1 or args.batch_size < 1:
            parser.error("--epochs, --num-episodes, and --batch-size must be >= 1")
        train_sprinkles(
            epochs=args.epochs,
            num_episodes=args.num_episodes,
            batch_size=args.batch_size,
        )
    elif args.cmd == "serve":
        if not (1 <= args.port <= 65535):
            parser.error("--port must be in [1, 65535]")
        import uvicorn
        uvicorn.run("relut.web.app:app", host=args.host, port=args.port, reload=False)
    elif args.cmd == "mcp":
        from relut.mcp_server import main as mcp_main
        mcp_main()
    elif args.cmd == "setup":
        from relut.setup_helper import run_setup
        res = run_setup(
            install_deps=not args.no_install,
            configure_mcp=not args.no_mcp,
            install_skills=not args.no_skill,
            extra_mcp_config=args.mcp_config,
            extra_skill_dir=args.skill_dir,
        )
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

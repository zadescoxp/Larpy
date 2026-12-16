import argparse
import json
import sys

from . import inventory
from .runtime import PROFILES, Runtime


def main():
    parser = argparse.ArgumentParser(prog="larpy", description="Run and measure local language models.")
    subs = parser.add_subparsers(dest="cmd", required=True)
    scan = subs.add_parser("scan", aliases=["models"], help="Discover local weights")
    scan.add_argument("--json", action="store_true")
    subs.add_parser("desktop", help="Open the native desktop app")
    chat = subs.add_parser("chat", help="Stream a conversation or a single prompt")
    chat.add_argument("model")
    chat.add_argument("prompt", nargs="?")
    chat.add_argument("--mtp", metavar="HEAD.safetensors",
                      help="Experimental Qwen3.5 0.8B, 2B or 4B Metal decoder with a local prediction head")
    chat.add_argument("--profile", choices=["Auto", *PROFILES], default="Auto")
    bench = subs.add_parser("bench", help="Compare balanced and low-memory profiles")
    bench.add_argument("model")
    bench.add_argument("--json", action="store_true")
    optimize = subs.add_parser("optimize", help="Benchmark and save a model's Auto profile")
    optimize.add_argument("model")
    optimize.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.cmd in ("scan", "models"):
        return inventory.main(["--json"] if args.json else [])
    if args.cmd == "desktop":
        from .desktop import launch
        try:
            return launch()
        except ModuleNotFoundError as exc:
            if exc.name != "webview":
                raise
            parser.exit(1, "Desktop support requires the desktop extra. Install with python -m pip install '.[desktop]' from the source directory.\n")
    engine = Runtime(mtp=getattr(args, "mtp", None))
    try:
        if args.cmd in ("bench", "optimize"):
            def progress(event):
                if not args.json:
                    if "measured" in event:
                        print(f"{event['measured']}: {event['tps']} tok/s · first token {event['first']}s")
                    else:
                        print(event["progress"], flush=True)
            if args.cmd == "optimize":
                choice = engine.optimize(args.model, progress)
                print(json.dumps({"model": args.model, "profile":choice}) if args.json else f"Auto profile saved for {args.model} · {choice}")
                return
            runs = engine.benchmark(args.model, progress)
            if args.json:
                print(json.dumps(runs, indent=2))
            return
        messages = []
        while True:
            question = args.prompt if args.prompt is not None else input("You › ")
            if question.strip() in ("/quit", "/exit"):
                break
            if not question.strip():
                if args.prompt is not None:
                    parser.error("Please supply a nonempty prompt.")
                continue
            messages.append(dict(role="user", content=question))
            parts = []
            def stream(event):
                parts.append(event["text"])
                print(event["text"], end="", flush=True)
            stats = engine.chat(args.model, messages, args.profile, stream)
            messages.append(dict(role="assistant", content="".join(parts)))
            sys.stdout.write("\n")
            sys.stdout.flush()
            if "proposed" in stats:
                print(f"Larpy Metal · accepted {stats['accepted']}/{stats['proposed']} drafts", file=sys.stderr)
            if metal := stats.get("metal"):
                schedule = "tuning Metal schedule"
                if metal.get("draft_depth"):
                    schedule = (f"Qwen3 0.6B draft · depth {metal['draft_depth']} · "
                                f"{metal['draft_accepted']} tokens accepted")
                elif metal["calibrated"]:
                    schedule = (f"dispatch every {metal['stride']} layers"
                                if metal["stride"] else "stock MLX dispatch")
                print(f"{metal['device']} · {metal['cache_mib']} MiB idle cache limit · {schedule}",
                      file=sys.stderr)
            print(f"{stats['tps']} tok/s · {stats['tokens']} tokens · first token {stats['first']}s · {stats['profile']} · {stats.get('cached', 0)} cached", file=sys.stderr)
            if args.prompt is not None:
                break
    except (EOFError, KeyboardInterrupt):
        print()
    except Exception as error:
        parser.exit(1, f"Larpy: {error}\n")
    finally:
        engine.close()

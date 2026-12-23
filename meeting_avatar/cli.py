from __future__ import annotations

import argparse
from pathlib import Path

from meeting_avatar.pipeline import prepare_avatar, speak
from meeting_avatar.runtime import ROOT, ensure_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MeetingAvatar offline talking-head broadcast")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="prepare avatar from one portrait and a driving video")
    p_prep.add_argument("--avatar", required=True)
    p_prep.add_argument("--portrait", required=True)
    p_prep.add_argument("--driving", required=True)

    p_speak = sub.add_parser("speak", help="synthesize minutes broadcast video")
    p_speak.add_argument("--avatar", required=True)
    p_speak.add_argument("--text", default="")
    p_speak.add_argument("--text-file", default="")
    p_speak.add_argument("--audio", default="")
    p_speak.add_argument("--out", required=True)

    p_run = sub.add_parser("run", help="prepare + speak in one shot")
    p_run.add_argument("--avatar", default="demo")
    p_run.add_argument("--portrait", required=True)
    p_run.add_argument("--driving", required=True)
    p_run.add_argument("--text", default="")
    p_run.add_argument("--text-file", default="")
    p_run.add_argument("--audio", default="")
    p_run.add_argument("--out", required=True)

    p_demo = sub.add_parser("demo", help="run bundled demo assets")
    p_demo.add_argument("--out", default=str(ROOT / "outputs" / "demo.mp4"))

    p_serve = sub.add_parser("serve", help="start the local web console")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv=None) -> None:
    ensure_env()
    args = build_parser().parse_args(argv)

    if args.cmd == "prepare":
        prepare_avatar(args.avatar, Path(args.portrait), Path(args.driving))
        return
    if args.cmd == "speak":
        speak(args.avatar, args.text, args.text_file, args.audio, Path(args.out))
        return
    if args.cmd == "run":
        prepare_avatar(args.avatar, Path(args.portrait), Path(args.driving))
        speak(args.avatar, args.text, args.text_file, args.audio, Path(args.out))
        return
    if args.cmd == "demo":
        prepare_avatar(
            "demo",
            ROOT / "assets" / "demo" / "portrait.jpg",
            ROOT / "assets" / "demo" / "driving.mp4",
        )
        speak(
            "demo",
            "",
            str(ROOT / "assets" / "demo" / "minutes.txt"),
            "",
            Path(args.out),
        )
        return
    if args.cmd == "serve":
        import uvicorn

        dist = ROOT / "web" / "dist" / "index.html"
        if not dist.exists():
            raise SystemExit("web UI is not built. Run: cd web && npm install && npm run build")
        uvicorn.run("meeting_avatar.server:app", host=args.host, port=args.port, reload=False)
        return
    raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()

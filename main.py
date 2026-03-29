"""
文件名: main.py
所属阶段: 公共模块
作用: CLI 入口，直接调用 LangGraph Pipeline 处理单个视频文件或 URL。

方法/类列表:
    download_video(url, output_dir) — 使用 yt-dlp 下载视频到本地临时目录
    main() — 解析命令行参数并执行完整 Pipeline
"""

import argparse
import os
import sys
import tempfile

from dotenv import load_dotenv

load_dotenv()

from graph.graph import run_pipeline


def download_video(url: str, output_dir: str) -> str:
    """
    使用 yt-dlp 下载视频到指定目录。

    Args:
        url: 视频 URL（支持 YouTube 等 yt-dlp 支持的平台）
        output_dir: 下载目标目录

    Returns:
        下载后的本地视频路径（.mp4）

    Raises:
        SystemExit: yt-dlp 未安装或下载失败时退出
    """
    try:
        import yt_dlp
    except ImportError:
        print("错误：未安装 yt-dlp，请运行 pip install yt-dlp", file=sys.stderr)
        sys.exit(1)

    output_template = os.path.join(output_dir, "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": output_template,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "quiet": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        if not filename.endswith(".mp4"):
            filename = os.path.splitext(filename)[0] + ".mp4"

    if not os.path.exists(filename):
        print(f"错误：视频下载失败，文件不存在: {filename}", file=sys.stderr)
        sys.exit(1)

    return filename


def main() -> None:
    """
    命令行入口：解析参数并执行完整 VideoAgent Pipeline。

    用法:
        python main.py --video-path /path/to/video.mp4
        python main.py --url https://www.youtube.com/shorts/Ylkxe9MYRto

    Args（命令行）:
        --video-path: 输入视频本地路径（与 --url 二选一）
        --url:        视频 URL，自动用 yt-dlp 下载后处理（与 --video-path 二选一）

    Returns:
        成功时打印 task_id 与输出目录；失败时打印错误信息并以退出码 1 退出。
    """
    parser = argparse.ArgumentParser(description="VideoAgent — 视频分镜复刻 Pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video-path", help="输入视频本地路径")
    group.add_argument("--url", help="视频 URL（YouTube 等，自动用 yt-dlp 下载）")
    args = parser.parse_args()

    if args.url:
        tmp_dir = tempfile.mkdtemp(prefix="videoagent_")
        print(f"正在下载视频: {args.url}")
        video_path = download_video(args.url, tmp_dir)
        print(f"下载完成: {video_path}")
    else:
        video_path = args.video_path
        if not os.path.exists(video_path):
            print(f"错误：视频文件不存在: {video_path}", file=sys.stderr)
            sys.exit(1)

    print(f"开始处理视频: {video_path}")
    final_state = run_pipeline(video_path)

    if final_state.get("error"):
        print(f"Pipeline 执行失败: {final_state['error']}", file=sys.stderr)
        sys.exit(1)

    task_id = final_state["task_id"]
    shots_count = len(final_state.get("shots", []))
    output_dir = os.path.join("output", task_id)

    print(f"完成！task_id: {task_id}")
    print(f"分镜数量: {shots_count}")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()

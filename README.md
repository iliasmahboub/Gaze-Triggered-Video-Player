# Gaze-Triggered Video Player

Play a video when you look away from the screen. Look back and it stops. Use any video you want—movie clips, sports highlights, music videos, whatever.

## Quick start

```bash
pip install -r requirements.txt
```

Put your video in the project folder as `video.mp4`, or pass any path:

```bash
python gaze_trigger.py --video path/to/your/video.mp4
```

You'll see a camera preview. Press **c** when you're looking straight at the screen to calibrate. Turn your head away—the video plays. Look back—it stops.

## Controls

- **q** — quit
- **c** — calibrate (set current head position as "looking at screen")
- **+** / **-** — adjust sensitivity (how far you need to turn before it triggers)

## Versions

- **gaze_trigger.py** — uses VLC. Best quality, instant start/stop. Requires [VLC](https://www.videolan.org/vlc/) installed.
- **gaze_video_pygame.py** — uses Pygame. No VLC needed. Good if you want to avoid extra apps.

Both accept:
- `--video` / `-v` — path to your video file
- `--camera` / `-c` — camera ID (default 0)

## Requirements

- Python 3.x
- OpenCV, MediaPipe, NumPy (see `requirements.txt`)
- VLC player (for gaze_trigger.py only)

Built with MediaPipe and OpenCV. Original gaze/face tracking code from [Python-Gaze-Face-Tracker](https://github.com/alireza787b/Python-Gaze-Face-Tracker).

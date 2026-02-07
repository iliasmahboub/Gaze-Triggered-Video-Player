# Gaze-triggered video player. Look away → video plays. Look back → video stops.
#
# Usage:
#   python gaze_trigger.py
#   python gaze_trigger.py --video path/to/your/video.mp4
#   python gaze_trigger.py --camera 1
#
# Keys: q=quit, c=calibrate, +/-=sensitivity

import cv2 as cv
import numpy as np
import mediapipe as mp
import vlc
import argparse
import sys
import os
import time
from collections import deque

DEFAULT_VIDEO = "./video.mp4"
DEFAULT_CAMERA = 0

YAW_THRESHOLD = 15
PITCH_THRESHOLD = 12
NO_FACE_FRAMES = 3
DEBOUNCE_FRAMES = 2
SMOOTHING_WINDOW = 5


class GazeTrigger:
    POSE_IDX = [1, 33, 61, 199, 263, 291]
    IRIS_L = [474, 475, 476, 477]
    IRIS_R = [469, 470, 471, 472]

    def __init__(self, video_path, camera_id):
        self.video_path = os.path.abspath(video_path)
        if not os.path.exists(self.video_path):
            print(f"Video not found: {self.video_path}")
            sys.exit(1)

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )

        self.cam = cv.VideoCapture(camera_id)
        if not self.cam.isOpened():
            print(f"Can't open camera {camera_id}")
            sys.exit(1)

        # VLC for fast start/stop
        self.vlc_instance = vlc.Instance([
            '--fullscreen', '--no-video-title-show', '--loop',
            '--no-osd', '--network-caching=0', '--file-caching=0'
        ])
        self.player = self.vlc_instance.media_player_new()
        self.player.set_media(self.vlc_instance.media_new(self.video_path))
        self.player.set_fullscreen(True)

        self.player.play()
        time.sleep(0.15)
        self.player.pause()
        self.player.set_position(0)

        self.angles = deque(maxlen=SMOOTHING_WINDOW)
        self.cal_pitch, self.cal_yaw = 0, 0
        self.calibrated = False
        self.away_count = 0
        self.look_count = 0
        self.no_face_count = 0
        self.is_looking = True
        self.video_on = False
        self.yaw_thresh = YAW_THRESHOLD
        self.pitch_thresh = PITCH_THRESHOLD

    def calibrate(self):
        if self.angles:
            avg = np.mean(list(self.angles), axis=0)
            self.cal_pitch, self.cal_yaw = avg
            self.calibrated = True
            print(f"Calibrated (pitch={self.cal_pitch:.1f}, yaw={self.cal_yaw:.1f})")

    def get_head_pose(self, landmarks_3d, w, h):
        pts_3d = np.multiply(landmarks_3d[self.POSE_IDX], [w, h, 1]).astype(np.float64)
        pts_2d = pts_3d[:, :2].astype(np.float64)
        cam = np.array([[w, 0, h/2], [0, w, w/2], [0, 0, 1]], dtype=np.float64)
        _, rvec, _ = cv.solvePnP(pts_3d, pts_2d, cam, np.zeros((4, 1)))
        rmat, _ = cv.Rodrigues(rvec)
        angles, *_ = cv.RQDecomp3x3(rmat)
        return angles[0] * 360, angles[1] * 360

    def process(self):
        ret, frame = self.cam.read()
        if not ret:
            return None

        h, w = frame.shape[:2]
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        looking_away = False
        reason = ""

        if result.multi_face_landmarks:
            self.no_face_count = 0
            lm = result.multi_face_landmarks[0].landmark
            mesh_3d = np.array([[p.x, p.y, p.z] for p in lm])
            mesh_2d = np.array([np.multiply([p.x, p.y], [w, h]).astype(int) for p in lm])

            pitch, yaw = self.get_head_pose(mesh_3d, w, h)
            self.angles.append([pitch, yaw])

            if len(self.angles) >= 2:
                pitch, yaw = np.mean(list(self.angles), axis=0)

            if self.calibrated:
                pitch -= self.cal_pitch
                yaw -= self.cal_yaw

            if abs(yaw) > self.yaw_thresh:
                looking_away, reason = True, f"YAW {yaw:+.0f}°"
            elif abs(pitch) > self.pitch_thresh:
                looking_away, reason = True, f"PITCH {pitch:+.0f}°"

            for iris in [self.IRIS_L, self.IRIS_R]:
                c, r = cv.minEnclosingCircle(mesh_2d[iris])
                cv.circle(frame, (int(c[0]), int(c[1])), int(r), (255, 0, 255), 2)

            col = (0, 0, 255) if looking_away else (0, 255, 0)
            cv.putText(frame, f"P:{pitch:+.0f} Y:{yaw:+.0f}", (10, h-40),
                      cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        else:
            self.no_face_count += 1
            if self.no_face_count >= NO_FACE_FRAMES:
                looking_away, reason = True, "NO FACE"
            cv.putText(frame, "NO FACE", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if looking_away:
            self.away_count += 1
            self.look_count = 0
            if self.away_count >= DEBOUNCE_FRAMES:
                self.is_looking = False
        else:
            self.look_count += 1
            self.away_count = 0
            if self.look_count >= DEBOUNCE_FRAMES:
                self.is_looking = True

        if self.is_looking:
            cv.putText(frame, "LOOKING AT SCREEN", (10, 30),
                      cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv.putText(frame, f"AWAY: {reason}", (10, 30),
                      cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        vid_text = "VIDEO: ON" if self.video_on else "VIDEO: OFF"
        vid_col = (0, 0, 255) if self.video_on else (100, 100, 100)
        cv.putText(frame, vid_text, (w - 120, 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, vid_col, 2)
        cv.putText(frame, f"Y={self.yaw_thresh} P={self.pitch_thresh}",
                  (10, h-10), cv.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        return frame

    def update_video(self):
        if not self.is_looking and not self.video_on:
            self.player.play()
            self.player.set_fullscreen(True)
            self.video_on = True
            print("Playing")
        elif self.is_looking and self.video_on:
            self.player.pause()
            self.player.set_position(0)
            self.video_on = False
            print("Stopped")

    def adjust_sensitivity(self, delta):
        self.yaw_thresh = max(5, self.yaw_thresh + delta)
        self.pitch_thresh = max(5, self.pitch_thresh + delta)
        print(f"Sensitivity: yaw={self.yaw_thresh}°, pitch={self.pitch_thresh}°")

    def cleanup(self):
        self.player.stop()
        self.player.release()
        self.cam.release()
        cv.destroyAllWindows()

    def run(self):
        print("\nGaze-triggered video")
        print("Look away → video plays, look back → stops")
        print("q=quit  c=calibrate  +/-=sensitivity\n")

        try:
            while True:
                frame = self.process()
                if frame is None:
                    break

                self.update_video()
                cv.imshow("Gaze Monitor [Q=quit, C=calibrate]", frame)

                key = cv.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    self.calibrate()
                elif key in [ord('+'), ord('=')]:
                    self.adjust_sensitivity(-2)
                elif key == ord('-'):
                    self.adjust_sensitivity(2)

        finally:
            self.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Gaze-triggered video player")
    parser.add_argument("--video", "-v", default=DEFAULT_VIDEO, help="Video file path")
    parser.add_argument("--camera", "-c", type=int, default=DEFAULT_CAMERA, help="Camera ID")
    args = parser.parse_args()

    app = GazeTrigger(args.video, args.camera)
    app.run()


if __name__ == "__main__":
    main()

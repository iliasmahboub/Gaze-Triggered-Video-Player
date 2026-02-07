@echo off
echo Gaze-triggered video player
echo [1] VLC   [2] Pygame   [3] Test gaze
set /p choice="Choice: "
if "%choice%"=="1" python gaze_trigger.py %*
if "%choice%"=="2" python gaze_video_pygame.py %*
if "%choice%"=="3" python test_gaze.py
pause

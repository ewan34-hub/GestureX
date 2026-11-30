# GestureX

Fruit Ninja game controlled by your index finger through the webcam. If the camera or mediapipe is not available, you can play with the mouse.

## Install

    pip install opencv-python numpy pygame mediapipe==0.10.14

mediapipe must be version 0.10.14 (the game uses `mp.solutions`).

## Run

    python fruit_ninja.py

## Features
- Index fingertip tracking only (other fingers are ignored)
- 3 levels (25 / 40 / 55 slices), Arcade mode, and the IMPOSSIBLE level
- Hearts are lost only when you hit a bomb
- Fruit Rain every 10 seconds
- Sounds generated in code (no audio files)
- Settings: difficulty, mute, volume
- Progress saved in `fruit_ninja_save.json` next to the script

## Keys
C camera | F fullscreen | V hide camera box | Q quit | ESC back | R restart | M mute | P pause | D debug | 1/2/3 levels | A arcade | I impossible | S settings

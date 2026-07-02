# ThirdPerson

Fly a drone by standing in front of it and using hand signs and body movement. No controller, no phone, just you.

This was my final year project (Trabajo Fin de Grado) at the Universidad Politécnica de Madrid. The target hardware is a DJI Tello, but you don't need one to try it out; there's a webcam simulation mode that runs the whole pipeline against your laptop camera.

The name comes from how it feels to use it: the drone watches you from a few metres away, like a third‑person camera in a video game, and you direct it with gestures.

<video src="docs/demo.mp4" controls muted width="640"></video>

*Flying the Tello through the gesture set. If the player above doesn't load, [watch the clip here](docs/demo.mp4).*

## What it does

Point your open palm at the drone and it flies forward. Make a fist and it stops. Thumbs up, it climbs; thumbs down, it descends. Thumb left or right and it strafes sideways. Do the "OK" sign and it lands.

There are two ways to fly:

- **Manual mode** – each gesture maps to a movement command that the drone holds until you give it another one.
- **Follow mode** – the drone locks onto your body and keeps you centred and at a set distance on its own. Gestures still work here, but instead of driving the drone directly they nudge how far away it should sit and where it should frame you.

You switch between the two with the "follow" gesture (pointing at yourself) or the `f` key.

## The gestures

| Hand sign | Command |
|---|---|
| Open palm facing the drone | Forward |
| Fist | Stop / hold |
| Thumbs up | Up |
| Thumbs down | Down |
| Palm, knuckles facing the drone | Back |
| Thumb pointing left | Left |
| Thumb pointing right | Right |
| Point at yourself | Toggle follow mode |
| "OK" sign | Land |

A few more gestures (a scripted half‑circle, a barrel roll, switching to a different person to follow) are in the code but disabled — they worked on and off and I ran out of runway before the deadline to make them reliable.

## How it works

The tricky part of gesture control at a distance is that hands are small and far from the camera, so a hand detector run on the whole frame tends to miss them or grab the wrong thing. ThirdPerson gets around this by leaning on the body pose first.

```mermaid
flowchart LR
    A[Camera frame<br/>Tello or webcam] --> B[Pose landmarker]
    B --> C[Crop region<br/>around right wrist]
    C --> D[Hand landmarker]
    D --> E[Keypoint classifier<br/>TFLite]
    E --> F[Gesture buffer<br/>majority vote]
    B --> G[Follow controller]
    F --> H[Command mapper]
    G --> H
    H --> I[send_rc_control<br/>to drone]
```

1. Every frame goes through MediaPipe's **pose landmarker** to find where the person is and where their limbs are.
2. From the pose I crop a small window around the right wrist and only run the **hand landmarker** on that crop. Much less to search, much more reliable at range.
3. The 21 hand landmarks get normalised (translated to the wrist, scaled) and fed to a small **TFLite classifier** I trained on my own recordings of each gesture.
4. Raw per‑frame predictions are noisy, so they go through a short **buffer** that only commits to a gesture once it's been the majority vote over the last several frames. This is what stops the drone from twitching every time the classifier flickers.
5. In follow mode, a separate controller uses the shoulder/nose landmarks to estimate how far away and off‑centre you are, and turns that into smooth velocity commands.

The drone itself sits behind an abstract interface (`DroneController`), so the real Tello and the webcam simulator are interchangeable. Everything upstream — pose, hands, gestures, GUI — has no idea whether it's talking to real hardware or a laptop camera.

## Running it

You'll need Python 3.9–3.11.

```bash
pip install -r requirements.txt
python main.py
```

Out of the box it starts in **simulation mode** (`"simulation": true` in `config.json`), which uses your webcam and just prints/draws what it would do without touching a drone. Stand back far enough that your upper body is in frame and try the gestures.

To fly a real Tello, connect to its Wi‑Fi, set `"simulation": false` in `config.json`, and run the same command. Takeoff is the space bar; `l` lands; `q` quits.

Everything is configurable from `config.json` — detection confidence thresholds, the follow distance, buffer length, movement speed, which webcam to use, and the model paths.

### Keyboard shortcuts

Handy while testing, and a fallback if the drone stops listening to your hands:

`space` take off · `l` land · `f` toggle follow · `wasd` move · `r`/`f` up/down · `k`/`l` rotate · `q` quit

## Layout

```
main.py                  # the loop that ties everything together
config.json              # all the knobs
drone_controller/        # DroneController interface + Tello and webcam implementations
mp_utils/                # MediaPipe pose and hand wrappers, plus the wrist-crop logic
neural_network/          # the TFLite gesture classifier
instructions/            # gesture -> command mapping, follow controller, smoothing buffer
gui/                     # the OpenCV windows (camera view, hand crop, status panel)
model/                   # trained classifier, MediaPipe .task files, training notebook
```

The classifier was trained in `model/Keypoint_model_training.ipynb` on landmark data I collected myself (`model/add_gesture.py` is the little tool I used to record new gestures).

## Built with

- [MediaPipe](https://developers.google.com/mediapipe) 0.10 for pose and hand landmarks
- TensorFlow / TFLite for the gesture classifier
- [djitellopy](https://github.com/damiafuentes/DJITelloPy) to talk to the Tello
- OpenCV for the camera handling and the interface

There's also a `Dockerfile` if you'd rather not install anything locally (X11 forwarding needed for the windows).

## A note on scope

This is research/hobby code written under a deadline, not a product. The tuning is done for indoor use at roughly 2–4 metres and it's happiest with a plain background. Flying a real drone with it means the drone will actually move — give yourself space and keep a hand near the keyboard.

## Background

Written as my bachelor's thesis in 2023–2024. The accompanying report goes into the design decisions, the comparison of detection approaches, and the follow‑controller maths in a lot more depth than a README should. Happy to share it on request.

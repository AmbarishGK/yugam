# Yugam

Yugam is an agentic harness for robot arms. A language model plans, calls tools, looks through cameras, and checks its own work. Every move goes through a safety guard before it reaches the robot.

The main demo is a small **industrial work cell**. Station 1 (arm A) takes a part off an infeed conveyor. Station 2 (arm B) loads it into a fixture. The part moves between the stations by a handover between the two arms, who talk to each other and check with cameras at every step. There is also a reject tray at station 1. The plain cube version of the same demo is kept as a fallback (`--scene cubes`).

How the handover works (the cube version uses the same steps, with "cube" for "part" and "blue tray" for "fixture"). Arm A picks the part and holds it out. It tells arm B where it is. Arm B finds the part with its own camera view, takes it and says "got it". A then checks with the cameras that the part is really between B's fingers, and asks a vision model for a second look. Only when both agree does A let go. B loads the part into the fixture and checks with the camera that it is there. If a part slips, the arm asks the cameras and the vision model where it went, picks it up again and carries on.

![industrial cell](docs/cell_frame.png)

It runs on a laptop with the MuJoCo simulator. It works offline with built in rule based planners, or with real models through Nebius Token Factory.

## What is inside

| Part | What it does |
| --- | --- |
| Arm model | Any serial arm with 3 to 7 joints. Built in presets `arm3` ... `arm7` and `so101`, or load your own `.urdf`. Forward and inverse kinematics, joint limits, gripper. |
| Simulator | MuJoCo scene with a table, colored cubes, trays, and overhead, front, side and wrist cameras (color and depth). One arm or two arms facing each other. |
| Perception | Color detector with 3D positions from depth (2 to 4 mm error in sim). Multi camera fusion to find an object in the air or in another gripper. Optional vision language model through Nebius for pointing, describing and checking. |
| Agent | Plan, call a tool, read the result, repeat. OpenAI style tool calling, with a plain JSON fallback for models without tool calling. Success comes from the camera check, not from what the model says. |
| Team | One agent per arm. A shared message channel (`send_message`, `wait_for_message`) and a shared board (`team_status`: where every arm is, what it holds, what anyone has seen). |
| Safety guard | Joint limits, biggest allowed joint jump, speed limits, workspace box, table height, keep out zones, distance to the other arm, and an optional "ask a human" mode. |
| Hardware hooks | LeRobot SO-101 (dry run by default) and ROS 2 `ros2_control` arms. Not tested on real robots yet. |
| Vision model | Nemotron 3.5 Super VL through Nebius gives a second look before the giver lets go, and helps find a dropped cube. An offline stand in does the same job without a key, so every step runs offline. |
| Logs | Every run writes `runs/<time>-<task>/`: events, camera pictures with detections, a video, and a summary. |
| Demo video | `yugam video` makes `demo.mp4`: the front camera, the overhead camera and what both arms think, do and say, side by side, with the result at the end. |
| Preflight | `yugam preflight` checks the install, the sim, rendering, video, the Nebius key and the model names, and says plainly what to fix. |

## Setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/AmbarishGK/yugam.git
cd yugam
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then put your Nebius key in .env
yugam preflight
```

`yugam preflight` checks everything you need on demo day, in about 10 seconds:

1. Python and every package, including the video writer.
2. Which way of drawing sim pictures works on this machine (`MUJOCO_GL` egl, osmesa or glfw).
3. A full offline handover, writing an MP4, and that the `runs/` folder is writable.
4. With a key: the key works, your planner and vision model names exist, the planner can call a tool, and the vision model can see a red cube in a sim picture.

Each problem comes with a "Fix:" line. It ends with "Ready" or a numbered list of what to fix. Use `yugam preflight --offline` to skip the Nebius calls.

If drawing pictures fails, preflight tells you what to do. In short:

* Linux with no screen: `export MUJOCO_GL=egl`. If that fails, `sudo apt install -y libegl1 libgl1 libosmesa6 xvfb` and try `MUJOCO_GL=osmesa`. Last option, a virtual screen: `Xvfb :99 &` then `export DISPLAY=:99 MUJOCO_GL=glfw`.
* Mac: `export MUJOCO_GL=glfw`.

The key lives only in `.env`. That file is in `.gitignore`. Never commit it.

## Run the demos

Main demo, the industrial cell, offline planners:

```bash
yugam handover                    # industrial cell (default)
yugam handover --scene cubes      # plain cube version, the fallback
```

In the cell the agents see the names `red_part`, `fixture` and `reject_tray`, and their prompt says which station has what. The physics are exactly the same as the cube scene, so the cell is just as reliable. Only the look and the names change. Inside, a small name layer (`yugam/names.py`) turns these names into the sim's color names and back.

You will see each arm think, call tools and send messages:

```
[A] [tool] present({})
[A] [tool] send_message({"to": "B", "text": "ready: I am holding the red_part at the handover point, take it", ...})
[B] [tool] recall({"object_name": "red_part"})
[B] [tool] receive({"object_name": "red_part"})
[B] [tool] send_message({"to": "A", "text": "got it: I am holding the red_part, you can let go"})
[A] [tool] check_partner_grip({"object_name": "red_part", "partner": "B"})
[A]    -> {"ok": true, "message": "cameras and vision model both see red_part between B's fingers", ...}
[A] [tool] release_and_retreat({})
[B] [tool] place({"target": "fixture"})
[B] [tool] verify({"object_name": "red_part", "target": "fixture"})
[team done] success=True (camera checked)
```

A short video is saved in `runs/.../video.gif`.

**The demo video for judges, one command:**

```bash
yugam video                  # makes runs/.../demo.mp4 (1280x720)
yugam video --chaos 0.5      # the gripper drops the part once, and you see the arm recover
yugam video --scene cubes    # the plain cube version
yugam video --seed 4 --arms arm4,arm7
```

The video shows the front camera, the overhead camera and a panel with what each arm thinks, which tools it calls, the results (green for ok, red for failed) and the messages between the arms (yellow). The bottom bar shows what each arm is doing. The result is shown at the end. `yugam handover --polished` does the same.

![demo video frame](docs/demo_frame.png)

Recovery: with `--chaos 0.5` a held cube slips once. The arm calls `diagnose`, which looks with all cameras and asks the vision model where the cube is and what went wrong. Then it picks the cube up again. This is the "vision helps only when something fails" part.

Same demo, but each arm is planned by a Nebius model:

```bash
yugam handover --llm nebius
yugam handover --llm nebius --model zai-org/GLM-5.4
yugam video --llm nebius --chaos 0.5
```

With `--llm nebius` the second look and the recovery use the real Nemotron vision model. With the offline planners they use the offline stand in. Pick one with `--vision mock`, `--vision nebius`, `--vision cosmos` or `--vision off`.

Arms with a different number of joints work together too:

```bash
yugam handover --arms arm4,arm7
```

One arm, one task:

```bash
yugam demo "put the red cube on the blue tray"
yugam demo "stack the yellow cube on the green cube" --arm arm4
yugam demo "sort all cubes onto the purple tray" --arm arm7
yugam demo "put the red cube on the blue tray" --llm nebius --vlm
```

Make the gripper sometimes drop things, to test recovery:

```bash
yugam demo "put the red cube on the blue tray" --chaos 0.5
```

Success rate over many runs (handy for comparing models):

```bash
yugam bench
yugam bench --llm nebius --seeds 5
```

## Nebius models

Nebius Token Factory speaks the OpenAI API. Yugam uses:

* `YUGAM_PLANNER_MODEL` for planning and tool calls. Default `Qwen/Qwen3.8-27B`.
* `YUGAM_VLM_MODEL` for camera questions. Default `nvidia/Nemotron-3.5-Super-VL`.

Run `yugam models` to see what your key can use, and change them in `.env`. If a model does not support tool calling, Yugam switches to a plain JSON format by itself.

The defaults come from the Nebius model page. They were not tried with a real key while building this, so run `yugam preflight` first. It tells you if a name is wrong and which names from your list are close.

## How it fits together

```
        task text
           |
   planner model (Nebius or offline)  <-----------------+
           |  tool call                                  |
   tools -> skills -> robot -> safety guard -> sim or real arm
           |  result + camera pictures                   |
           +---------------------------------------------+

   Team: one loop per arm, plus
     message channel   send_message / wait_for_message
     shared board      team_status (arms, held objects, seen objects, messages)
     shared memory     where every object was, who holds it, what each arm did,
                       and what happened in earlier runs (runs/memory.json)
     guards that know where the other arm is
```

An arm that is waiting for a message is paused and costs no model calls. If both arms wait at the same time, the oldest wait times out, so a run never hangs.

Tools each arm can call:

* Looking: `look`, `locate`, `locate_3d`, `describe_scene`, `verify`, `get_robot_info`
* Doing: `pick`, `place`, `move_to`, `move_joints`, `open_gripper`, `close_gripper`, `go_home`, `run_policy`
* Team: `send_message`, `wait_for_message`, `team_status`, `present`, `receive`, `check_partner_grip`, `release_and_retreat`
* Memory: `recall`, `what_did_i_do`, `last_failure`, `past_runs`
* Recovery: `diagnose`
* Done: `finish`

Two handover rules come from testing:

* The receiver always finds the cube with its own cameras. It does not trust a position sent in a message. (In a separate test, trusting a position that was 3 cm off worked 5 of 20 times. Checking with its own cameras worked 18 of 20.)
* The giver lets go only after a camera check that the cube is between the receiver's fingers. Finger width alone is not proof, because fingers can stop at a similar width when they touch the other gripper. The receiver grasps the cube center with its fingers turned 90 degrees from the giver's.

All positions are in meters in one world frame. Arm A's base is the origin. x points from A toward B, z points up, and the table top is z = 0.

## Memory

All arms in a run share one memory. Nothing in it needs a model, so it works the same offline and with Nebius.

* **Scene memory.** Every `look`, `locate_3d`, `verify` and `diagnose` stores where each object was seen, by which arm and camera, and when. After every action it also notes who holds what. A held object moves with the gripper that holds it. So an arm still knows where the cube is when no camera can see it (for example inside the other gripper). `look` adds `not_seen_now_but_remembered` for such objects.
* **Episode memory.** Every tool call and its result. `what_did_i_do` lists my last actions. `last_failure` gives the last failed step and whether a later try worked.
* **Earlier runs.** At the end of a run, a short summary is saved to `runs/memory.json`: the task, the result, each failure with what fixed it, and where the objects ended up. The next run loads it, puts the last 3 runs into each arm's prompt in short form, and `past_runs` and `recall` can read it.

```bash
yugam memory             # what the arms remember from earlier runs
yugam memory --clear     # forget all earlier runs
yugam handover --no-memory
```

The offline planners use it so you can see it: the giver calls `past_runs` at the start, and the receiver calls `recall` before it takes the cube. In the demo video, a box on the front camera shows what the arms remember at each moment. Set `YUGAM_MEMORY_FILE` in `.env` to keep the file somewhere else. Only the memory file is shared between runs; the camera still checks the table again, because things may have moved.

## Reasoning memory: the arms learn from their own runs

Turn it on with `--reasoning` (handover, video, demo, bench). The normal memory keeps what happened. The reasoning memory keeps why, checks it against what really happened, and learns from it. It is a self-feedback loop: the agent reads its own data and writes what it learned.

* **Step records.** Every action is saved as one record: the camera frame and arm state just before it, the reason the planner gave (its own words), how sure it was about the object, what it expected, what really happened, the arm state after, and whether it was a surprise. They go to `runs/<run>/reasoning/steps.jsonl`, with the frames next to them.
* **Beliefs.** For each object: where the arms think it is and how sure they are (0 to 1). The confidence drops with time, when a look does not see the object there, and when two views disagree by more than 3 cm. Below 0.6 the advice is "look again before acting".
* **Self-review.** After each run the agent reads its records and the result, and writes lessons. Example: "red_part slipped out of the gripper after a normal grasp. Grasp red_part with grip=firm next time." A lesson starts at 0.5. It goes up each time it is followed and works, and down when it does not. With `--llm nebius`, the planner model also reviews the records and adds up to 3 lessons of its own (they start at 0.4).
* **Use.** The top lessons and the last review go into each arm's prompt. Tools: `lessons_for`, `what_do_i_believe`, `why_did_i`. The video box shows the belief confidence and the lesson in use. Lessons and reviews are saved in the memory file, so they last across runs.

The demo of it, in one command:

```bash
yugam learn            # run 1: the first grasp slips, the review writes a lesson
                       # run 2: the arms read the lesson, grasp firmly, no slip
yugam learn --video    # same, with a video of each run
yugam memory           # lessons with their confidence, and the last reviews
```

It uses its own memory file (`runs/learn_memory.json`), so it starts fresh each time (`--keep` to keep the old lessons). The offline planners show the loop: the giver asks `what_do_i_believe`, looks, asks `lessons_for`, then picks with the grip the lesson gives, and says why.

### Export for reasoning models, VLAs and world action models

```bash
pip install -e ".[dataset]"                 # pyarrow for parquet files
yugam export-dataset --out runs/dataset
```

This turns every reasoning run into a dataset in the LeRobot v2.1 layout: one episode per run and arm, one row per action. Columns: `observation.images.front` (mp4), `observation.state` and `action` (joint angles and gripper width before and after), and extra fields `action.tool`, `action.args`, `reasoning.thought`, `reasoning.belief`, `reasoning.expected`, `reasoning.actual`, `reasoning.matched`, `reasoning.surprise`. The self-reviews are in `meta/self_reviews.jsonl`. You can use it to train or probe a reasoning VLA or a world action model, or to compare what an agent said it would do with what really happened. The layout follows LeRobot v2.1, but it is not yet checked with the lerobot loader, and one row is one action (not a fixed time step).

## What it is built with

* Python 3.10+, NumPy and SciPy for the arm math (forward and inverse kinematics).
* MuJoCo for the simulator, cameras with color and depth, and rendering (EGL, OSMesa or GLFW).
* The `openai` Python package pointed at Nebius Token Factory (OpenAI compatible). Planner `Qwen/Qwen3.8-27B`, vision `nvidia/Nemotron-3.5-Super-VL`, both changeable in `.env`.
* Pillow, imageio and imageio-ffmpeg for camera pictures and the demo video.
* pytest for tests. Optional: OpenCV for real cameras, LeRobot for the SO-101 arm, ROS 2 for `ros2_control` arms.
* Plain JSON files for logs and memory. No database.

## Code map

```
yugam/
  robot/spec.py         arm description, presets, URDF in and out
  robot/kinematics.py   forward kinematics, Jacobian, inverse kinematics
  robot/arm.py          Robot: safe moves, straight line moves, gripper
  robot/sim_mujoco.py   MuJoCo world, one or more arms, cameras
  robot/hardware.py     SO-101 (LeRobot) and ROS 2 backends
  robot/blupe.py        BluPe runner backend (dry run now, live part waits for their docs)
  perception/           color detector, depth to 3D, multi camera fusion, Nebius vision
  safety/guard.py       safety guard
  safety/limits.py      rate limiter: max 20 deg per joint in any 100 ms, workspace check on the path
  skills/               pick, place, verify, present, receive, ...
  agent/                tool list, prompts, agent loop
  team/                 message channel, shared board, team runner
  llm/                  Nebius client, offline planners
  policies/             learned or scripted policies (wave, LeRobot template)
  memory.py             shared scene memory, action history, earlier runs
  reasoning.py          reasoning memory: step records, beliefs, lessons, self-review
  dataset.py            export reasoning runs as a LeRobot style dataset
  demos.py              dense demos for ACT / DAgger with slip and recovery labels
  server.py             web dashboard and HTTP API (yugam serve)
  rerun_export.py       optional Rerun recording (--rerun)
  mcp_server.py         Yugam as an MCP server (yugam mcp)
  names.py              scene names the agents see (red_part, fixture) and the sim names
  harness.py            builds everything for one arm or a team
  video.py              the side by side demo video
  preflight.py          the demo day checks
  cli.py                the yugam command
tests/                  all tests run offline
```

## Use it in your own code

```python
from yugam.harness import build_team

h = build_team(("arm6", "arm6"), seed=1)
result = h.run("Hand the red cube from A to B, and B puts it on the blue tray.", llm="nebius")
print(result.success)
h.close()
```

To add a tool, add a function to `yugam/skills/manipulation.py` and register it in `yugam/agent/tools.py` (or `yugam/team/tools.py` for team tools). The model sees the name, the description and the argument schema.

To add a learned policy (for example a LeRobot ACT or SmolVLA policy), subclass `Policy` in `yugam/policies/base.py`. The agent can then call it with `run_policy`, and its commands still go through the safety guard.

## Real hardware (not tested yet)

Please start in dry run mode and with small moves.

SO-101 with LeRobot:

```bash
pip install -e ".[so101]"
```

```python
from yugam.harness import build
h = build("so101", backend="so101", hw_kwargs={"live": False, "port": "/dev/ttyACM0",
                                               "cameras_json": "configs/cameras_example.json"})
```

* `live=False` prints the commands and moves nothing. Set `live=True` only when the mapping is right.
* The `so101` preset has rough sizes. For real use, load the official SO-101 URDF: `build("path/to/so101.urdf", backend="so101", ...)`.
* LeRobot angles and Yugam angles can differ in sign and zero. Set `joint_map` (motor, sign, offset_deg) in `SO101Config`.
* There is an extra hardware limit of 8 degrees per command.
* A plain USB camera has no depth. Yugam then assumes objects lie on the table plane, so give it a measured camera pose in `configs/`.

ROS 2: source your ROS 2 setup, then `build("my_arm.urdf", backend="ros2", hw_kwargs={"controller": "/joint_trajectory_controller"})`. The gripper is a hook you still need to wire.

## Track 2: live BluPe stations (branch track2-blupe)

The Track 2 brief: the known scene is "sort industrial parts into bins, then park the arms", the unknown
scene is "bimanual assembly under obstacle constraints". Runs are live on YAM dual arms or SO-101
stations through the BluPe runner API, with hard safety caps: Cartesian workspace bounds, and no joint may
move more than 20 degrees in any 100 ms. Telemetry (cameras, end effector position, action log) must be
streamed, and the submission is a web dashboard or API that sends commands to the hardware.

What is here for it:

* **Speed cap on every command.** `--limits blupe` (the default for the commands below) passes every joint
  path through a rate limiter (`yugam/safety/limits.py`). It adds steps so no joint moves more than 20 deg
  in any 100 ms (we plan to stay under about 19), and it checks the tool against the workspace box on the path
  itself. A path outside the box is refused and nothing is sent. Set the box from their bounds:
  `export BLUPE_WORKSPACE="x0,y0,z0,x1,y1,z1"` (meters, arm base frame).
* **Safe park.** `Robot.park()` opens an empty gripper and goes slowly to the home pose. The planner parks
  at the end of a sort task.
* **Known scene practice in sim.**
  ```bash
  yugam sort                      # two YAM-like 6 joint arms side by side, each sorts its own parts
  yugam sort --arms so101         # one SO-101 sorts 3 parts into 2 bins
  yugam sort --polished --seed 2  # demo video
  ```
  The arms use the same perception, recovery (diagnose, look, pick again) and memory as the rest of Yugam.
* **BluPe backend.** `yugam/robot/blupe.py`. We do not have the BluPe API docs yet, so there are no
  endpoints in it, on purpose. `BluPeRemoteTransport` lists what we need and has TODO methods to fill in.
  Until then a dry run transport keeps a virtual arm, logs every command and counts cap breaches:
  ```bash
  yugam blupe-check --arm so101 --log runs/blupe_cmds.jsonl   # moves, gripper, park; 0 breaches expected
  ```
  `BluPeArm` checks the cap a second time just before sending, so a bad path is refused even if
  something above it is wrong.
* **Dashboard and HTTP API.** `yugam serve` then open http://127.0.0.1:8765. Live camera, end effector
  xyz and joints for each arm, fastest joint speed seen, the action log (every tool call, result and
  planner note), and buttons: run task, park, STOP, resume, and a box to send any tool command.
  API: `GET /api/state`, `GET /api/frame.jpg`, `GET /api/log?since=N`, `GET /api/tools`,
  `POST /api/command {"arm","tool","args"}`, `POST /api/task {"task"}`, `POST /api/park`,
  `POST /api/stop`, `POST /api/resume`. STOP refuses all new motion at once until park or resume.
  It listens on 127.0.0.1. If you open it to the network, set `YUGAM_API_TOKEN` and send it as the
  `X-Yugam-Token` header on every POST.
* **ACT / DAgger path.**
  ```bash
  yugam record-demos --episodes 50 --chaos 0.3 --out runs/demos
  ```
  records dense demos (10 fps) in the LeRobot v2.1 layout: camera video, joint state of every arm,
  action = next joint state, and labels: `label.tool` (the skill running), `label.slip` (the frame the
  part slipped) and `label.recovery` (from a failure until the next camera checked success: the agent
  correcting itself). The recovery frames are the DAgger style correction data. `yugam export-dataset`
  (one row per action, with the reasoning text) stays for reasoning models.

Train ACT on a Nebius GPU (not run yet; flags change between lerobot versions, check `--help` first):

```bash
# on a Nebius GPU VM (one GPU is enough: ACT is a small model)
pip install lerobot            # needs a recent Python and PyTorch with CUDA
rsync -a runs/demos/ gpu-box:~/demos/
lerobot-train --policy.type=act --dataset.repo_id=local/yugam_demos --dataset.root=~/demos \
  --steps=20000 --batch_size=8 --output_dir=outputs/act_yugam --policy.device=cuda
```

Then run the trained policy on our side and send its joint targets through the same rate limiter and
BluPe backend. When the policy fails, the agent takes over (recovery), those episodes are recorded, and
you train again: that loop is DAgger in spirit.

Still needed from the organizers before a live run: the BluPe API docs (address, WebSocket or HTTP,
auth, command and state messages, units, joint order, send rate, cameras, start, stop and emergency
stop), the workspace bounds in numbers, and the YAM arm model (URDF, joint names and limits, gripper).

## Hackathon tracks

* **Track 1, agentic harness:** this whole repo, shown on an industrial part transfer. Planning model, tool calling, sim, perception, safety, and two arms that coordinate through messages and shared vision.
* **Track 2, industrial policies:** see the Track 2 section above (BluPe speed cap, sort scene, dashboard, ACT demos). `yugam bench` gives success rates over seeds, arm types and drop rates.
* **Track 3, humanoid benchmark:** not covered. The arm model, safety guard and agent loop could drive one humanoid arm, but there is no Unity link.

## Optional: Rerun recording

[Rerun](https://rerun.io/) is a viewer for robot data. With `--rerun`, a run also saves `run.rrd`: both camera views, what the agents said and did, and the shared memory, all on one timeline you can scrub through. Good for the demo screen next to the video.

```bash
pip install -e ".[viewer]"                  # adds rerun-sdk, only needed for this
yugam video --rerun                          # demo.mp4 and run.rrd in the run folder
rerun runs/<run folder>/run.rrd              # opens the viewer
```

Without rerun-sdk installed, everything else works the same and `--rerun` just prints how to install it.

## Point sub-goals: pick by description

`locate` and `pick` also take a description like "the cube closest to the blue tray". The color detector cannot answer that, so the vision model marks one pixel on the camera picture, and the depth image turns that pixel into a 3D point for the arm (the idea from the X-Harness study). Offline, the stand in marks the pixel from the sim, so the pixel to 3D path is tested without a key. Plain names like "red cube" still use the color detector.

```bash
yugam demo "pick the cube closest to the blue tray and put it on the purple tray" --vision mock
```

## Use it from Claude or any MCP client

`yugam mcp` runs Yugam as an MCP server (stdio). An MCP client, for example Claude Desktop or Claude Code, then gets the arm tools (`look`, `pick`, `place`, `verify`, `diagnose`, `move_to`, memory tools and more) plus `camera_image`, which returns a camera picture. Every call goes through the same safety guard, so the client cannot move the arm outside the limits. It needs no extra package.

```bash
yugam mcp                       # one arm6 in the sim
yugam mcp --arm arm4 --seed 2   # another arm and table
```

Claude Code: `claude mcp add yugam -- yugam mcp` (run it inside the venv, or give the full path to `yugam`). Claude Desktop: add this to its MCP config, with your own path:

```json
{"mcpServers": {"yugam": {"command": "/path/to/yugam/.venv/bin/yugam", "args": ["mcp"],
                          "env": {"MUJOCO_GL": "egl"}}}}
```

On a Mac use `"MUJOCO_GL": "glfw"` or leave it out. Only the protocol goes to stdout, logs go to stderr.

## Optional: Cosmos 3 Reasoner as the vision model

Nemotron on Nebius stays the default. If you want NVIDIA Cosmos 3 Reasoner (`nvidia/cosmos3-nano-reasoner`, a physical reasoning model) for the second look and the rescue checks instead, use `--vision cosmos`. It is not on Nebius Token Factory, so there are two ways to reach it:

* **NVIDIA hosted API:** put `NVIDIA_API_KEY=` in `.env`. Yugam then uses NVIDIA's API at `https://integrate.api.nvidia.com/v1`. Note: NVIDIA's model page says the free hosted Reasoner endpoint will be removed on 2026-12-13, so it may not work on the day.
* **Your own server on a Nebius GPU** (with your GPU credits): start NVIDIA's Cosmos Reasoner NIM container or vLLM on a Nebius VM, then put `COSMOS_BASE_URL=http://YOUR-VM-IP:8000/v1` in `.env`. Change `COSMOS_MODEL=` if your server uses another name (for example the 32B `nvidia/cosmos3-super-reasoner`).

```bash
yugam preflight                     # shows a "Cosmos" section when it is set up
yugam handover --vision cosmos      # offline planners, Cosmos does the vision checks
```

Cosmos thinks first and then answers yes or no (`<think> ... </think> <answer> yes </answer>`). Yugam reads the answer and keeps the reasoning as the reason in the log. If Cosmos says no, the giver keeps holding the part, the same as with Nemotron.

## What is tested and what is not

Tested here, in simulation:

* Inverse kinematics on all presets, URDF round trip, safety guard rules.
* One arm: pick and place, sorting, stacking on 3 to 7 joint arms, verified by the camera.
* Two arms: handover passes on every combination tried (arm6 with arm6, arm4 with arm7, arm5 with arm6, arm7 with arm7, and more, several seeds each). If the receiver fails, or says it has the cube when it does not, or the vision model does not agree, the giver keeps holding the cube.
* Recovery: with `--chaos 0.5` the handover and one arm tasks succeeded on every seed tried, after the cube slipped.
* Industrial cell: every combination and seed tried passes (arm6 with arm6, arm4 with arm7, arm5 with arm6), also with `--chaos 0.5`. The cube scene still passes too.
* Memory: a run remembers where the cube ended (on the tray), and the next run loads it and puts it in the prompt. A broken memory file is ignored, not fatal.
* The demo video and `yugam preflight`, including a wrong model name and a broken `MUJOCO_GL`, against a fake Nebius endpoint.
* The Nebius client code with a fake endpoint, both with tool calling and with the JSON fallback.
* Rerun: `--rerun` writes a valid `run.rrd` (checked with `rerun rrd stats`); the tests skip this when rerun-sdk is not installed.
* Point sub-goals: "the cube closest to the blue tray" is found by a marked pixel plus depth (within 1 cm), then picked and verified.
* The MCP server: the tests speak JSON-RPC to it, and it was also checked with the official MCP Python client (version 2.3.0): list tools, pick, place, verify, camera picture, and the safety guard blocking a move below the table.
* Reasoning memory: with `--chaos 1.0`, run 1 slips and writes a lesson, run 2 reads it, grasps firmly, has no surprise, and the lesson confidence goes up. Beliefs drop with time, missed looks and camera conflicts. The export writes parquet files and mp4 videos with the reasoning columns. The model self-review was tested with a fake model.
* The Cosmos backend against a fake OpenAI compatible server: it sends the camera picture, reads `<think>` and `<answer>`, and a full cell handover uses it for the second look.

Not tested:

* Real Nebius calls and model quality (no key was used while building). Model names may need a change.
* A real Cosmos 3 Reasoner server (no NVIDIA key or Nebius GPU was used while building).
* The real Nemotron vision model for the second look, recovery, pointing and checking. Offline, a stand in that reads the sim answers instead, so it is always right. The real model may be slower and sometimes wrong. If it says no, the giver keeps holding the cube, which is safe.
* SO-101, ROS 2 and the LeRobot policy template on real robots.
* Loading the exported dataset with the lerobot library.
* On a real gripper, grip=firm needs a real setting (more force or a slower lift). In the sim it stops the injected slip.

Known limits:

* With `--chaos`, a cube slips at most once per run, and only over the open table.
* In the sim, arms take turns moving. They do not move at the same time.
* Grasping in the sim uses a helper that locks the cube to the gripper once it is well inside the fingers. Real grippers need real grasp checks.
* The color detector only knows red, green, blue, yellow, purple and orange. Use `locate` with the vision model for other things.
* The receiving arm needs 5 or more joints, so it can turn its fingers upright. The giving arm needs 4 or more.


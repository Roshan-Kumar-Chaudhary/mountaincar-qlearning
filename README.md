
#  MountainCar – Q-Learning from Scratch

A reinforcement learning agent that teaches itself to drive a car up a mountain, built with tabular Q-learning in Python.

The car's engine is too weak to drive straight up, so the agent has to learn to rock back and forth to build momentum.

![Training progress](mountaincar.png)

## How it works
- **Discretisation:** position and velocity are continuous, so I split them into 20 buckets each with `np.linspace` and map observations to buckets with `np.digitize`.
- **Q-table:** stores a value for every (state, action) pair. There are 3 actions: push left, do nothing, push right.
- **Epsilon-greedy:** starts fully random (exploration) and gradually shifts to using learned values (exploitation).
- **Update rule:** `Q(s,a) ← Q(s,a) + α [r + γ·max Q(s',a') − Q(s,a)]`

## Results
After training, the agent reaches the flag in about 140 steps. See `mountaincar.mp4` for a demo.

## Run it yourself
pip install numpy matplotlib "gymnasium[classic-control]"
Then open `mountaincar_qlearning.ipynb` in Jupyter and run all cells.

## Tech
Python · NumPy · Gymnasium · Matplotlib · Jupyter

from environment import GridWorld
from value_iteration import ValueIteration
from robot import Robot
from visualizer import Visualizer


def main():
    env = GridWorld()
    solver = ValueIteration(env)
    robot = Robot(env)

    viz = Visualizer(env, solver, robot)
    viz.run()


if __name__ == "__main__":
    main()

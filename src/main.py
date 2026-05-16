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
    try:
        main()
    except Exception as e:
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
        print("OCURRIÓ UN ERROR:")
        print(traceback.format_exc())
        input("Presiona Enter para salir...")
    except SystemExit as e:
        print(f"El programa intentó cerrarse con código: {e}")
        input("Presiona Enter para salir...")

import traceback
import sys

try:
    import src.main as m
    print("Import successful")
    m.main()
    print("Main finished")
except Exception as e:
    with open("error_log.txt", "w") as f:
        f.write(traceback.format_exc())
    print("Exception written to error_log.txt")

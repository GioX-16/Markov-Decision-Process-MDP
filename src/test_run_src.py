import traceback
import sys

try:
    import main as m
    m.main()
except Exception as e:
    with open("error_log.txt", "w") as f:
        f.write(traceback.format_exc())
